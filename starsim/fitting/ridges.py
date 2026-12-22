"""
Fitting methods that use the model's value at every data point, not only the score of a run: `method='gauss-newton'` (a best fit) and `method='emulator'` (a posterior)

Epidemic models often have many local optima (e.g. each phase of a damped cycle), and ridges along which the values trade off against
each other with hardly a change in the fit (e.g. the transmission and recovery rates of an SIR early in an outbreak). How each model value changes
with each parameter shows where a ridge is and which way it runs, from one more run per parameter; a search or sampler that sees only the score has to find
that out by trial and error. Both are functions of a Problem; see `ss.fitting` and `sim.fit()`.
"""
import time
import numpy as np
import sciris as sc
import scipy.special as spsp
import scipy.stats as sps
import starsim as ss


class Target(sc.prettyobj):
    """
    What these methods work on: a Problem, with the model's value at each data point (`mu`), on one of two scales (`v`):
    the bounds as 0 to 1 (on the scale searched on), or (`normal=True`) each value's prior as a standard normal

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        normal (bool): whether to use the second scale
    """
    def __init__(self, problem, normal=False):
        self.p = p = problem
        self.normal = normal
        self.d = len(p.names)
        self.low, self.high = (-6.0, 6.0) if normal else (0.0, 1.0)
        self.longest = 1.5 if normal else 0.3 # The longest step of a search in any value
        self.horizon = 1.0 # The fraction of each series that a search is scored on
        self.runs = 0
        self.last = None # The last run that did not raise an error
        self.mix = None # For a stochastic sim, what turns the residuals into independent ones, and a shift added to them first; see `fit_chance()`
        self.ends = [(f.cdf(lo), f.cdf(hi)) if f is not None else None for f,lo,hi in zip(p.frozen, p.lows, p.highs)] # The priors are truncated to the bounds
        return

    def x(self, v):
        """ The parameters' values at points (rows, or one point) """
        p = self.p
        if not self.normal:
            return p.decode(p.base_lows + np.clip(v, 0, 1)*p.span)
        u = np.clip(spsp.ndtr(v), 1e-15, 1 - 1e-15)
        cols = [f.ppf(e[0] + u[..., j]*(e[1] - e[0])) if f is not None else lo + u[..., j]*(hi - lo) for j,(f,lo,hi,e) in enumerate(zip(p.frozen, *self.limits, self.ends))]
        return np.clip(np.stack(cols, axis=-1), p.lows, p.highs)

    def v(self, x):
        """ The point at these values """
        p = self.p
        if not self.normal:
            return np.clip((p.encode(x) - p.base_lows)/p.span, 0, 1)
        u = np.array([(f.cdf(val) - e[0])/(e[1] - e[0]) if f is not None else (val - lo)/(hi - lo) for val,f,lo,hi,e in zip(x, p.frozen, *self.limits, self.ends)])
        return spsp.ndtri(np.clip(u, 1e-9, 1 - 1e-9))

    @property
    def limits(self):
        """ The limits of each uniform prior, within the bounds """
        p = self.p
        uniform = [q.prior is not None and f is None for q,f in zip(p.fitted.values(), p.frozen)]
        lows = [max(lo, q.prior.pars.low) if uni else lo for lo,q,uni in zip(p.lows, p.fitted.values(), uniform)]
        highs = [min(hi, q.prior.pars.high) if uni else hi for hi,q,uni in zip(p.highs, p.fitted.values(), uniform)]
        return lows, highs

    def prior(self, v):
        """ Minus the log of the prior at a point (and the penalty), up to a constant """
        p = self.p
        if self.normal:
            return 0.5*v @ v + (p.penalty_of(self.x(v)) if p.penalty_fn is not None else 0.0)
        return p.penalty(self.x(v))

    def prior_slopes(self, v):
        """ Its slope, and its curvature (a diagonal matrix, as a vector) """
        p = self.p
        g, h = (v.copy(), np.ones(self.d)) if self.normal else (np.zeros(self.d), np.zeros(self.d))
        if p.penalty_fn is not None or (p.use_map and not self.normal): # By central differences, which take no runs
            fn = (lambda v: p.penalty_of(self.x(v))) if self.normal else self.prior
            e, mid = 1e-4, fn(v)
            for j in range(self.d):
                c = v.copy()
                c[j] = np.clip(v[j], self.low + e, self.high - e) # Centered inside the bounds
                up, down = c.copy(), c.copy()
                up[j] += e
                down[j] -= e
                a, b = fn(up), fn(down)
                g[j] += (a - b)/(2*e)
                h[j] += max((a - 2*(mid if c[j] == v[j] else fn(c)) + b)/e**2, 0)
        return g, h

    def evaluate(self, x):
        """ The results of a run at these values, at each data point; see `run()` """
        p = self.p
        sim = p.run(x)
        pairs = ss.fitting.compare(sim)
        liks = ss.fitting.likelihoods(sim, likelihood=p.likelihood)
        nll, mu, g, info, resid, rest = [], [], [], [], [], 0.0
        for col,(obs,model) in pairs.items():
            weight = ss.fitting.series_weight(p.weights, col)
            model = np.array(model, dtype=float)
            for out,vals in zip([nll, g, info], point_slopes(liks[col], obs, model)):
                out.append(weight*vals)
            mu.append(model)
            if self.normal: # For the emulator (see Emulator)
                best = -ss.fitting.logpdf(liks[col], obs, obs if isinstance(liks[col], ss.normal) else np.maximum(obs, 1e-8)) # If the model matched the data
                resid.append(np.sign(model - obs)*np.sqrt(2*weight*np.maximum(nll[-1]/weight - best, 0)) if weight else 0*model)
                rest += weight*best.sum()
        resid = np.nan_to_num(np.concatenate(resid), nan=1e3, posinf=1e3) if resid else None
        if self.mix is not None: # Chance in the epidemic moves the model's values together, so they count for less than independent ones
            resid = self.mix[0] @ (resid + self.mix[1])
            return sc.objdict(nlls=[0.5*resid**2 + rest/len(resid)], mu=resid, g=resid, info=np.ones(len(resid)), resid=resid, rest=rest)
        return sc.objdict(nlls=nll, mu=np.concatenate(mu), g=np.concatenate(g), info=np.concatenate(info), resid=resid, rest=rest)

    def run(self, v):
        """
        A run at a point: `mu`, the model's values; `g` and `info`, the slope of minus the log-likelihood in each, and its curvature; and `cost`, what is minimized, on the data up to the horizon.
        If the run raised an error, the cost is very high, and `mu` is None (see `Problem.guard()`).
        """
        p = self.p
        self.runs += 1
        x = self.x(v)
        s = p.guard(self.evaluate, None)(x)
        if s is None:
            s = sc.objdict(nlls=None, mu=None)
            if self.normal and self.last is not None: # For the emulator, a very bad fit
                s.resid, s.rest = np.where(self.last.resid < 0, -1e3, 1e3), self.last.rest
        else:
            self.last = s
        s.update(v=v, prior=self.prior(v), J=None)
        s.nll = finite(sum(vals.sum() for vals in s.nlls)) if s.nlls else finite(np.inf)
        p.trials.append(dict(zip(p.names, x), objective=s.nll + p.penalty(x))) # The score on all the data, whatever is being searched on
        return self.score(s)

    def place(self, v):
        """ For points on the normal scale: the values between the bounds on the scale they are searched on (0 to about 1), and the slope of each """
        if not hasattr(self, 'table'):
            self.grid = np.linspace(-8, 8, 4001)
            p = self.p
            self.table = ((p.encode(self.x(np.tile(self.grid[:, None], self.d))) - p.base_lows)/p.span).T
            self.rise = np.gradient(self.table, self.grid, axis=1)
        return tuple(np.stack([np.interp(col, self.grid, t) for col,t in zip(v.T, tab)], axis=1) for tab in [self.table, self.rise])

    def check_residuals(self, runs):
        """ Whether the likelihood is highest where the model matches the data, as the emulator takes it to be """
        best = min(runs, key=lambda s: s.nll)
        if abs(0.5*np.sum(best.resid**2) + best.rest - best.nll) > 0.1:
            raise ss.CapabilityError('method="emulator" needs likelihoods that are highest where the model matches the data (e.g. ss.poisson(), ss.nbinom(), ss.normal(), ss.binom()); use method="nuts", "pmcmc", or "smc"')
        return

    def score(self, s):
        """ Score a run on the data up to the horizon: at least two points more than there are parameters in each series, so that a short part is not fitted exactly """
        if s.mu is None:
            s.cost = s.nll
            return s
        s.keep = np.concatenate([np.arange(len(vals)) < max(np.ceil(self.horizon*len(vals)), self.d + 2) for vals in s.nlls])
        s.cost = finite(np.concatenate(s.nlls)[s.keep].sum()) + s.prior
        return s

    def slopes(self, s, h=1e-5):
        """ The gradient and curvature of the log-likelihood at a run, from the change in each model value with each parameter: one more run per parameter """
        if s.J is None:
            s.J = np.empty((len(s.mu), self.d))
            s.own = np.zeros((2, self.d)) # The slope and curvature in a parameter of the likelihood itself (e.g. a dispersion), which changes no model value
            def near(j, e):
                v = s.v.copy()
                v[j] += e if v[j] + 2*abs(e) < self.high else -e
                return self.run(v), v[j] - s.v[j]
            for j in range(self.d):
                r, e = near(j, h)
                if r.mu is None: # The run raised an error: try the other side, else take this value not to matter here
                    r, e = near(j, -h)
                    if r.mu is None:
                        s.J[:, j] = 0
                        continue
                s.J[:, j] = (r.mu - s.mu)/e
                if r.nll != s.nll and not s.J[:, j].any():
                    (a, ea), (b, eb) = near(j, 1e-3), near(j, 2e-3) # A parabola through three points
                    fa, fb = (a.nll - s.nll)/ea, (b.nll - s.nll)/eb
                    curv = 2*(fb - fa)/(eb - ea)
                    s.own[:, j] = fa - curv*ea/2, max(curv, 0)
        J = s.J[s.keep]
        return J.T @ s.g[s.keep] + s.own[0], (J.T*s.info[s.keep]) @ J + np.diag(s.own[1])


def finite(val):
    """ A score, or a very bad one if it is not a number """
    return val if np.isfinite(val) else 1e30


def point_slopes(lik, obs, model):
    """ Minus the log-likelihood of each data point; its slope in the model's value; and its expected curvature, which is 1/variance: the slope over the residual, for the usual likelihoods (the observed curvature for others) """
    if not isinstance(lik, ss.normal):
        model = np.maximum(model, 1e-8)
    e = 1e-3*np.maximum(np.abs(model), 1e-8)
    with np.errstate(all='ignore'):
        low, mid, high = [-ss.fitting.logpdf(lik, obs, model + k*e) for k in [-1, 0, 1]]
        g = np.where(np.isfinite(high) & np.isfinite(low), (high - low)/(2*e), np.where(np.isfinite(low), (mid - low)/e, (high - mid)/e)) # One side, at the edge of what is possible
        curv = np.nan_to_num(np.maximum((high - 2*mid + low)/e**2, 0), posinf=0)
        resid = model - obs
        info = np.where(np.abs(resid) > 1e-3*np.maximum(np.abs(model), 1e-8), g/resid, curv)
        info = np.where(np.isfinite(info) & (info > 0), info, curv)
    return mid, np.nan_to_num(g, posinf=0, neginf=0), info


def search(target, s, maxiter=60, tol=1e-3):
    """
    Gauss-Newton with Levenberg and Marquardt's damping, from a run: solves for the step that would fit best if the model's values were linear in the parameters, shorter where they are not;
    a value that reaches a bound stays there while the others move on
    """
    damp, grow, small, reused = 1e-2, 2.0, 0, 0
    low, high = target.low, target.high
    for _ in range(maxiter):
        g, H = target.slopes(s)
        pg, ph = target.prior_slopes(s.v)
        g, H = g + pg, H + np.diag(ph)
        scale = np.diag(np.maximum(np.diag(H), 1e-8*max(np.diag(H).max(), 1e-12)))
        gain = None
        for _ in range(12):
            free = ~(((s.v <= low) & (g > 0)) | ((s.v >= high) & (g < 0)))
            step = np.zeros(target.d)
            while free.any():
                A = (H + damp*scale)[np.ix_(free, free)]
                step[free] = np.linalg.lstsq(A, -(g + H @ np.where(free, 0, step))[free], rcond=None)[0]
                out = free & ((s.v + step < low) | (s.v + step > high))
                if not out.any():
                    break
                step[out] = np.clip(s.v + step, low, high)[out] - s.v[out]
                free &= ~out
            step *= min(1, target.longest/max(np.abs(step).max(), 1e-300))
            expected = -(g @ step + 0.5*step @ H @ step)
            new = target.run(np.clip(s.v + step, low, high))
            if new.cost < s.cost:
                gain = s.cost - new.cost
                damp = max(damp*max(1/3, 1 - (2*min(gain/max(expected, 1e-300), 2) - 1)**3), 1e-12)
                grow = 2.0
                if gain > 0.5*expected and reused < 4 and gain > 10*tol: # The slopes foretold the step well, so correct them by what it showed (Broyden's update), which takes no runs
                    moved = new.v - s.v
                    new.J = s.J + np.outer(new.mu - s.mu - s.J @ moved, moved)/(moved @ moved)
                    new.own = s.own
                    reused += 1
                else:
                    reused = 0
                s = new
                break
            if expected < tol/10:
                break
            damp *= grow
            grow *= 2
        if gain is None:
            if reused: # With slopes of its own
                s.J, reused, damp, grow = None, 0, 1e-2, 2.0
                continue
            break
        small = small + 1 if gain < tol else 0
        if small == 2:
            break
    return s


def searches(target, starts, scan, rng, first=None, windows=(1/8, 1/4, 1/2, 1)):
    """
    The ends of searches (best first) from the best points of a scan that are apart, first on the start of each series, then on more of it; searches that meet go on as one.
    Later data depend on how well the earlier are fitted, so a search of all the data at once from far away stops where, e.g., the model's cycles are out of step with the data's.
    """
    points = sps.qmc.LatinHypercube(d=target.d, rng=rng).random(scan)
    if first is not None:
        points = np.vstack([first, points])
    runs = [s for s in [target.run(v) for v in points] if s.mu is not None]
    if not runs:
        raise RuntimeError(f'The sim raised an error at all {len(points)} points of the scan; the first: {target.p.raised[0]}')
    for window in windows:
        target.horizon = window
        ordered = sorted([target.score(s) for s in runs], key=lambda s: s.cost)
        apart = 0.1 if window == windows[0] else 0.02
        runs = []
        for s in ordered:
            if len(runs) < starts and all(np.abs(s.v - r.v).max() >= apart for r in runs):
                runs.append(s)
        runs = [search(target, s, **({} if window == 1 else dict(maxiter=10, tol=0.1))) for s in runs]
    return sorted(runs, key=lambda s: s.cost)


def check(problem, method):
    """ These methods need a likelihood for every series, and a run that is the same each time """
    if not problem.use_lik:
        raise ValueError(f'method="{method}" uses how likely each data point is, so it needs a likelihood for every data series (e.g. likelihood=ss.poisson())')
    if problem.sim_lik:
        raise ValueError(f'method="{method}" uses how likely each data point is, but {ss.fitting.problem.by_sim}; use {problem.posterior_methods(None)} for a posterior, or leave out method= for a best fit')
    if problem.stochastic and method == 'emulator':
        why = ss.fitting.ParticleFilter.reason(problem.runner) or (None if problem.can_restart else 'a fitted parameter is a sim parameter, or sets its mixing or the stages of a dwell time, so the sim is built again for each point')
        if why:
            raise ss.CapabilityError(f'method="emulator" needs a deterministic sim, or a stochastic compartmental one that the particle filter can run, but {why}; for this sim, use {problem.posterior_methods(why)}')
    elif problem.stochastic:
        raise ss.CapabilityError(f'method="{method}" needs a deterministic sim (solver=ode), since it compares runs at nearby values, which chance would swamp; for a stochastic sim, leave out method= for a best fit, or see sim.fit() for a posterior')
    return


def fit_gauss_newton(problem, scan=None, starts=8, rounds=6):
    """
    Gauss-Newton from many starts: rounds of searches, each from a new scan, until two rounds have found the same best value

    Each search uses how every model value changes with every parameter (one run per parameter), so it follows a ridge in a few steps. It is fitted
    first to the start of the data, then to more of it, which keeps it from stopping at a local optimum; see `searches()`.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        scan (int): the number of points in each round's scan (default: 10 per parameter, at least twice `starts`)
        starts (int): the number of searches that start in each round
        rounds (int): the most rounds
    """
    p = problem
    target = Target(p)
    rng = np.random.default_rng(p.rand_seed)
    scan = sc.ifelse(scan, max(10*target.d, 2*starts))
    ends, bests = [], []
    for r in range(rounds):
        new = searches(target, starts, scan, rng, first=target.v(p.x0) if r == 0 else None)
        ends = sorted(ends + new, key=lambda s: s.cost)
        bests = sorted(bests + [new[0].cost]) # Of each round: searches of one round can end together at a local optimum, since they can come from the same few points of its scan
        converged = len(bests) > 1 and bool(bests[1] - bests[0] < 0.1)
        if converged:
            break
    costs = sc.strjoin([f'{val:.4g}' for val in bests])
    why = f'{"two of" if converged else "no two of"} the {len(bests)} rounds of searches found the same best value, within 0.1 ({costs}; {target.runs} runs)'
    if not converged:
        why += ', so the best may be a local optimum; try more searches (starts=, rounds=)'
    notes = []
    tied = np.array([s.v for s in ends if s.cost - ends[0].cost < 0.1])
    names = [f'"{name}"' for name,width in zip(p.names, np.ptp(tied, axis=0)) if width > 0.1]
    if names:
        notes.append(f'searches that fit equally well ended far apart in {sc.strjoin(names)}, so the data may not determine {"it" if len(names) == 1 else "them"}; for the range of values that fit, use method="emulator"')
    return sc.obj(best=target.x(ends[0].v), converged=converged, why=why, notes=notes, runs=target.runs)


def pareto_k(logw):
    """ The shape of the tail of importance weights: their average can be trusted if it is below 0.7 (Vehtari et al. 2024) """
    m = int(min(0.2*len(logw), 3*np.sqrt(len(logw))))
    top = np.sort(logw)[::-1][:m+1]
    excess = np.exp(top[:m] - top[0]) - np.exp(top[m] - top[0])
    return float(sps.genpareto.fit(excess[excess > 0], floc=0)[0])


class Emulator:
    """
    A Gaussian process of what each run gives at every data point, and from it the log-posterior at any point, in well under a millisecond

    What is emulated is each data point's signed residual (half its square is how much less likely the data are than if the model matched them), as a few combinations that
    vary the most, not the score, which changes far faster. The inputs are the values on the scale they are searched on: on a log scale, a product of values
    is a straight line.

    Args:
        target (Target): what is fitted, with each value's prior as a standard normal
        runs (list): the runs to learn from (those far from the best count less)
        most (int): the most runs to use: the latest, at least half of them those that an earlier emulator was wrong about (`off`), if there are so many
    """
    def __init__(self, target, runs, most=2000):
        wrong = [s for s in runs[::-1] if s.get('off', 0) > 1][:most//2]
        right = [s for s in runs[::-1] if s.get('off', 0) <= 1][:most - len(wrong)]
        runs = sorted(wrong + right, key=lambda s: s.cost)
        costs = np.array([s.cost for s in runs])
        self.target = target
        X = target.place(np.array([s.v for s in runs]))[0]
        Y = np.array([s.resid for s in runs])
        most_in_fit = 4 + np.abs(Y[costs < costs[0] + 10]).max(axis=0) # Beyond what residuals are in a good fit, they grow as the log: it matters that a fit is bad there, not how bad
        Y = np.where(np.abs(Y) > most_in_fit, np.sign(Y)*most_in_fit*(1 + np.log(np.maximum(np.abs(Y)/most_in_fit, 1))), Y)
        rest = np.array([s.rest for s in runs]) # What a likelihood's own parameter adds
        n, d = X.shape
        near = np.exp(np.clip((costs[0] - costs)/8, -6, 0)) # How much each run counts
        share = near/near.sum()

        # The inputs, scaled to their spread; and the outputs, as the combinations that matter
        self.center = share @ X
        self.chol = np.linalg.cholesky(np.cov(X.T, aweights=near).reshape(d, d) + 1e-8*np.eye(d))
        self.A = A = self.white(X)
        self.mean = share @ Y
        _, size, V = np.linalg.svd((Y - self.mean)*np.sqrt(share)[:, None], full_matrices=False)
        keep = int(np.clip((np.sqrt(np.cumsum(size[::-1]**2)[::-1]) > 0.03).sum(), 1, 40)) # What is left out is well below the noise in the data, which is 1
        self.basis = V[:keep]
        self.offset = self.mean @ self.basis.T
        self.left = 0.5*np.sum((self.mean - self.offset @ self.basis)**2)
        self.rest = share @ rest
        T = np.column_stack([(Y - self.mean) @ self.basis.T, rest - self.rest])

        # A quadratic for the trend, with a Matern 5/2 process for the rest: longer along the directions in which the trend bends less
        self.pairs = np.triu_indices(d)
        w = np.sqrt(near)[:, None]
        bend = np.linalg.lstsq(self.trend(A, 2)*w, T*w, rcond=None)[0][1+d:]
        size = np.sum(bend**2, axis=1)*(1 + (self.pairs[0] == self.pairs[1]))
        rough = np.sqrt([size[(self.pairs[0] == a) | (self.pairs[1] == a)].sum() for a in range(d)])
        rough = np.maximum(rough/max(rough.max(), 1e-300), 0.1)
        self.rough = rough/np.exp(np.log(rough).mean())
        self.degree = 2 if n > 0.65*(d + 1)*(d + 2) else 1
        P = self.trend(A, self.degree)
        self.var = np.mean(np.var(T, axis=0))
        best = np.inf
        for length in [2, 4, 8, 16, 32]: # The length with the least error at each run when it is left out
            K = self.var*self.kernel(A, length)[0] + np.diag(0.02**2/near*near.max() + 1e-8*self.var)
            half = np.linalg.inv(np.linalg.cholesky(K))
            inv = half.T @ half
            iP = inv @ P
            H = np.linalg.inv(P.T @ iP + 1e-8*np.eye(P.shape[1]))
            beta = H @ (iP.T @ T)
            alpha = inv @ (T - P @ beta)
            error = share @ np.sum((alpha/(np.diag(inv) - np.sum((iP @ H)*iP, axis=1))[:, None])**2, axis=1)
            if error < best:
                best, self.length, self.beta, self.alpha, self.half = error, length, beta, alpha, half.astype(np.float32)
        return

    def white(self, X):
        return np.linalg.solve(self.chol, (X - self.center).T).T

    def trend(self, A, degree):
        """ The terms of a polynomial, constant first """
        cols = [np.ones((len(A), 1)), A] + ([A[:, self.pairs[0]]*A[:, self.pairs[1]]] if degree == 2 else [])
        return np.hstack(cols)

    def kernel(self, A, length):
        """ The kernel between points and the runs, and what its slope has in common """
        a, b = A*self.rough.astype(A.dtype)/length, self.A.astype(A.dtype)*self.rough.astype(A.dtype)/length
        r = np.sqrt(5*np.maximum(np.sum(a**2, axis=1)[:, None] + np.sum(b**2, axis=1) - 2*a @ b.T, 0))
        decay = np.exp(-r)
        return (1 + r + r*r/3)*decay, (1 + r)*decay, a, b

    def logpost(self, v, fast=False):
        """ The log-posterior at points (rows), and its slope (`fast`: the kernel in single precision, for where an error of rounding does not matter) """
        d = v.shape[1]
        X, slope = self.target.place(v)
        A = self.white(X)
        real = np.float32 if fast else float
        alpha = self.alpha.astype(real)
        K, common, a, b = self.kernel(A.astype(real), self.length)
        T = self.trend(A, self.degree) @ self.beta + self.var*(K @ alpha)
        out, rest = T[:, :-1] + self.offset, T[:, -1]
        pull = np.column_stack([out, np.ones(len(v))]) # The slope of minus the log-likelihood in each output
        H = (pull.astype(real) @ alpha.T)*common
        dA = -5/3*self.var*(a*H.sum(axis=1)[:, None] - H @ b)*self.rough/self.length + pull @ self.beta[1:1+d].T
        if self.degree == 2:
            for q,i,j in zip((pull @ self.beta[1+d:].T).T, *self.pairs):
                dA[:, i] += q*A[:, j]
                dA[:, j] += q*A[:, i]
        dv = np.linalg.solve(self.chol.T, dA.T).T*slope
        return -0.5*np.sum(out**2, axis=1) - self.left - rest - self.rest - 0.5*np.sum(v**2, axis=1), -dv - v

    def possible(self, v, most=10):
        """ The log-posterior if each output were allowed to be wrong by the emulator's own uncertainty there (up to a limit): high where a good fit has not been ruled out, as in history matching """
        A = self.white(self.target.place(v)[0])
        K = self.var*self.kernel(A, self.length)[0]
        out = (self.trend(A, self.degree) @ self.beta + K @ self.alpha)[:, :-1] + self.offset
        unsure = np.clip(self.var - np.sum((K.astype(np.float32) @ self.half.T)**2, axis=1), 0, most)
        return -0.5*np.sum(out**2, axis=1)/(1 + unsure) - 0.5*np.sum(v**2, axis=1), None

    def walk(self, v, rng, steps, temp=1.0, func=None):
        """ Move chains by the differences between other chains, which can carry them from one mode to another (`func`: what they follow, `logpost()` by default) """
        func = sc.ifelse(func, self.logpost)
        v = v.copy() # The draws given may be kept
        n, d = v.shape
        f = func(v)[0]
        for _ in range(steps):
            order = rng.permutation(n)
            for mine,others in [(order[:n//2], order[n//2:]), (order[n//2:], order[:n//2])]:
                a, b = rng.choice(others, (2, len(mine)))
                new = v[mine] + rng.choice([0.1, 0.3, 1, 1.7/np.sqrt(d)], (len(mine), 1))*(v[a] - v[b]) + 1e-5*rng.standard_normal((len(mine), d))
                fnew = np.where(np.abs(new).max(axis=1) < 6.5, func(np.clip(new, -6.5, 6.5))[0], -np.inf)
                ok = np.log(rng.random(len(mine))) < (fnew - f[mine])/temp
                v[mine[ok]], f[mine[ok]] = new[ok], fnew[ok]
        return v

    def glide(self, v, rng, rounds, temp, size, most=250):
        """ Move chains by Hamiltonian trajectories, which run along a ridge rather than diffuse; returns them, the log-posterior, and the size of step to start from next time """
        n, d = v.shape
        some = v[rng.choice(n, min(n, 60), replace=False)]
        e = 1e-3
        curv = np.mean([np.stack([(self.logpost(some + e*u)[1] - self.logpost(some - e*u)[1])/(-2*e) for u in np.eye(d)], axis=1)], axis=(0, 1)) # The average curvature: the step is limited by how narrow a ridge is, not by how long
        lam, U = np.linalg.eigh((curv + curv.T)/2)
        L = U/np.sqrt(np.maximum(lam, 1))
        long = np.sqrt(np.linalg.eigvalsh(np.cov((v @ U*np.sqrt(np.maximum(lam, 1))).T).reshape(d, d)).max())
        f, g = self.logpost(v)
        for r in range(rounds):
            p = rng.standard_normal((n, d))
            x, gx, q = v, g, p
            steps = int(np.clip(rng.uniform(0.5, 2)*long/size, 3, most))
            for i in range(steps):
                q = q + size/2*(gx @ L)/temp
                x = np.clip(x + size*q @ L.T, -8, 8)
                fx, gx = self.logpost(x, fast=i < steps - 1) # A move is accepted by how its end compares with its start, which are exact
                q = q + size/2*(gx @ L)/temp
            accept = np.exp(np.minimum(0, np.nan_to_num((fx - f)/temp + 0.5*np.sum(p**2 - q**2, axis=1), nan=-1e9)))
            ok = rng.random(n) < accept
            v, f, g = np.where(ok[:, None], x, v), np.where(ok, fx, f), np.where(ok[:, None], gx, g)
            size *= np.exp(1.5*np.clip(accept.mean() - 0.7, -0.5, 0.3)/np.sqrt(r + 1))
        return v, f, size


def normalize(logw):
    return np.exp(logw - spsp.logsumexp(logw))


def effective(weights):
    """ The number of equally weighted draws that are worth as much """
    return 1/np.sum(weights**2)


def explore(problem, samples, starts, rounds, chains, max_runs, max_time, chance=None):
    """
    Steps 1 to 3 of `fit_emulator()`: the draws, their weights, and the emulator they are from

    Args:
        problem (Problem): the fit, of a deterministic sim
        samples, starts, rounds, chains, max_runs, max_time: as for `fit_emulator()`
        chance (func): gives a Target's `mix` from it and some points, to allow for chance in the epidemic (default: none)
    """
    p = problem
    start = time.time()
    rng = np.random.default_rng(p.rand_seed)
    target, box = Target(p, normal=True), Target(p)
    d, batch = target.d, 100
    over = lambda: target.runs + box.runs + 1.1*batch > max_runs or (max_time is not None and time.time() - start > max_time)

    # The best fits, and others nearly as good
    ends, bests = [], []
    for r in range(rounds):
        new = searches(box, starts, max(10*d, 2*starts), rng, first=box.v(p.x0) if r == 0 else None)
        ends = sorted(ends + new, key=lambda s: s.cost)
        bests = sorted(bests + [new[0].cost])
        if (r and bests[1] - bests[0] < 0.1) or target.runs + box.runs > max_runs/2 or over():
            break
    modes = []
    for s in ends:
        if s.cost < ends[0].cost + 10 and all(np.abs(s.v - m).max() > 0.1 for m in modes) and len(modes) < 6:
            modes.append(s.v)
    modes = [search(target, target.run(np.clip(target.v(box.x(v)), -3, 3)), maxiter=15) for v in modes]
    if chance is not None: # Search again, allowing for chance as it is at the best fit so far
        for r in range(3): # Then as it is on average around there, as if the model were linear
            s = min(modes, key=lambda s: s.cost)
            points = [s]
            if r:
                z = rng.standard_normal((20, d)) @ np.linalg.inv(np.linalg.cholesky(target.slopes(s)[1] + np.eye(d)))
                near = [target.run(v) for v in np.clip(s.v + z, -6, 6)]
                points += [n for n in near if n.cost < s.cost + d + 10]
            target.mix = chance(target, [n.v for n in points])
            modes = [search(target, target.run(s.v), maxiter=15) for s in modes]
    best = min(s.cost for s in modes)
    modes = [s for s in modes if s.cost < best + 10]

    # Runs around each, as if the model were linear there, from closer to farther
    shapes = [np.linalg.cholesky(np.linalg.inv(target.slopes(s)[1] + np.eye(d))) for s in modes]
    def around(n, size):
        picks = rng.integers(len(modes), size=n)
        z = rng.standard_normal((n, d))/np.sqrt(rng.chisquare(5, (n, 1))/5)
        return np.clip([modes[k].v + size*shapes[k] @ zi for k,zi in zip(picks, z)], -6, 6)
    runs = modes + [target.run(v) for v in np.vstack([around(8*d, 1.5), around(4*d, 0.7)])]
    target.check_residuals(runs)
    inside, wide, size = around(chains, 0.7), around(chains, 1), 0.3

    def move(emulator, v, temp, rounds, most=250):
        nonlocal size
        v, f, size = emulator.glide(emulator.walk(v, rng, 30, temp), rng, rounds, temp, size, most)
        return v, f

    def learn(temp, rounds):
        """ An emulator of the runs so far, and the chains moved on it, some from where they were and some from the runs """
        nonlocal inside
        emulator = Emulator(target, runs)
        costs = np.array([s.cost for s in runs])
        V = np.array([s.v for s in runs])
        spread = np.linalg.cholesky(np.cov(V[np.argsort(costs)[:300]].T).reshape(d, d) + 1e-8*np.eye(d))
        fresh = V[rng.choice(len(runs), chains, p=normalize(-np.minimum(costs - costs.min(), 500)/max(temp, 2)))] + 0.05*rng.standard_normal((chains, d)) @ spread.T
        inside = emulator.walk(np.where(rng.random((chains, 1)) < 0.6, inside, fresh), rng, 100, temp)
        inside, f = move(emulator, inside, temp, rounds, most=50) # Short, since the emulator may not be worth more
        return emulator, f

    def sample(v):
        new = [target.run(vi) for vi in v]
        runs.extend(new)
        return new

    # Learn where the posterior is, from wider to closer
    final = 1/(1 - np.sqrt(0.45/max(d, 2))) # Draws wider than the posterior, so that no draw has a huge weight where the emulator thought too little of it: as wide as costs about a fifth of them (for a normal posterior)
    for temp in [4, 2*final, 2, final]:
        if not over():
            learn(temp, 4)
            sample(inside[rng.choice(chains, batch, replace=False)])

    # Draw from the emulator as it is, until there are enough or it has to learn more
    tries, kept, done = 0, None, False
    while not done:
        emulator, f = learn(final, 4)
        wide = emulator.walk(wide, rng, 100, func=emulator.possible)
        draws, logw, mixed = [], np.empty(0), False
        while True:
            picks = rng.choice(chains, batch, replace=False)
            new = sample(inside[picks])
            off = np.array([-s.cost for s in new]) - f[picks]
            for s,o in zip(new, off - np.median(off)):
                s.off = abs(o)
            draws += new
            logw = np.concatenate([logw, [-s.cost for s in new] - f[picks]/final])
            wide = emulator.walk(wide, rng, 20, func=emulator.possible)
            look = wide[rng.choice(chains, batch//10, replace=False)]
            new = sample(look)
            found = np.array([-s.cost for s in new])
            missed = bool(np.any((found > emulator.logpost(look)[0] + 3) & (found > f.mean() - 4)))
            ess, tail = effective(normalize(logw)), pareto_k(logw)
            share = ess/len(logw)
            good = share > (0.4 if tries < 4 else 0.15) and not (missed and tries < 25)
            if kept is None or (mixed and good and tail < 0.7) or (ess > kept.ess and not kept.good):
                kept = sc.objdict(draws=list(draws), logw=logw, ess=ess, good=mixed and good and tail < 0.7, emulator=emulator, inside=inside.copy(), temp=final, size=size)
            done = over() or (mixed and good and tail < 0.7 and ess >= samples)
            if done or not good or (tail > 0.7 and ess >= min(samples, 500)):
                break
            if mixed:
                inside, f = move(emulator, inside, final, 4)
            else: # Good enough to be worth long chains: move until each is no nearer to where it was than chance would have it, or it has not been along the whole ridge; then start the draws
                for _ in range(12):
                    was = inside
                    inside, f = move(emulator, inside, final, 10)
                    if max(abs(np.corrcoef(was[:, j], inside[:, j])[0, 1]) for j in range(d)) < 0.25:
                        break
                draws, logw, mixed = [], np.empty(0), True
        tries += 1
    kept.update(target=target, modes=modes, runs=target.runs + box.runs, rng=rng)
    return kept


def fit_emulator(problem, samples=1000, starts=4, rounds=6, chains=150, max_runs=None, max_time=None, particles=None, workers=None):
    """
    A posterior from an emulator of the model, with every draw checked by a run of the model itself

    1. Find the best fits, by rounds of Gauss-Newton searches until two agree (see `fit_gauss_newton()`).
    2. Learn what the model gives at each data point, from runs around the best fits and then from where the emulator puts the posterior; see `Emulator`.
    3. Draw from the emulator, by many long chains, which take no runs; and run the model at each draw, to weight it by how wrong the emulator was. If the weights are
       uneven, or if a run where the emulator is too unsure to rule out a good fit turns out to be one, learn from these runs and start this step again.

    For a stochastic compartmental sim, this is done with the ODE of the same model, and the draws are then moved to the posterior of the stochastic sim by the particle filter; see `fit_chance()`.

    The posterior is that of the model, not of the emulator, as long as the emulator's covers it. It suits up to about 10 parameters, and can miss a mode that no search finds.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        samples (int): the number of effective draws to reach, and of samples to return
        starts (int): the number of searches that start in each round
        rounds (int): the most rounds of searches
        chains (int): the number of chains on the emulator
        max_runs (int): the most runs of the sim (default: 20 for each sample); for a stochastic sim, of its ODE (default: 20,000), and of the particle filter (default: no limit)
        max_time (float): the most seconds to take (default: no limit)
        particles (int): for a stochastic sim, the particles of the filter that scores each draw (default: enough that its estimate of the log-likelihood varies by about 0.7)
        workers (int): for a stochastic sim, the processes that run the filter at once (default: one per CPU; 1 runs it in this process)
    """
    p = problem
    if p.stochastic:
        return fit_chance(p, samples, starts, rounds, chains, max_runs, max_time, particles, workers)
    if particles is not None or workers is not None:
        raise ValueError('particles= and workers= are for the particle filter, which a deterministic sim does not use: its likelihood is exact; leave them out')
    kept = explore(p, samples, starts, rounds, chains, sc.ifelse(max_runs, 20*samples), max_time)
    draws, logw, ess, target, rng, modes = kept.draws, kept.logw, kept.ess, kept.target, kept.rng, kept.modes
    weights, tail = normalize(logw), pareto_k(logw)
    converged = bool(kept.good and ess >= samples)
    n_runs = kept.runs
    why = f'{ess:.0f} effective draws of {len(draws)}, with {n_runs} runs in all, from {len(modes)} best fit{"s" if len(modes) != 1 else ""}; the tail of their weights has a Pareto k of {tail:.2f}'
    if not converged:
        why += f' (needs {samples}, and at most 0.7); try more runs (max_runs=)'
        ss.warn(f'the emulator has not converged: {why}', ss.errors.NotConverged)
    picks = rng.permutation(systematic(weights, samples, rng))
    zs = p.to_z(target.x(np.array([draws[i].v for i in picks])))
    x, frac = p.to_x(zs)
    logdens = p.logpriors(x) + p.logjac(x, frac) - np.array([draws[i].nll for i in picks])
    return sc.obj(zs=zs[None], logdens=logdens[None], ess=min(ess, samples), converged=converged, why=why, runs=n_runs)


def fit_chance(problem, samples, starts, rounds, chains, max_runs, max_time, particles=None, workers=None):
    """
    `fit_emulator()` for a stochastic compartmental sim: the posterior of its ODE, widened for chance, then moved to its own by the particle filter

    1. Find the best fits of the ODE, which allows for chance in the data but not in the epidemic.
    2. See how far chance in the epidemic moves each data point, and which move together, from runs of the stochastic sim around the best fit; and
       allow for it in the posterior of the ODE, found with an emulator.
    3. Move draws from that to the posterior of the stochastic sim itself, whose likelihood the particle filter estimates, by sequential Monte Carlo (see `ss.fitting.smc()`),
       which usually takes one step or two, since they start close; from the prior, as `method='smc'` starts, it takes many.

    Args: as for `fit_emulator()`
    """
    p = problem
    start = time.time()
    filt = ss.fitting.ParticleFilter(p.runner.restart(), likelihood=p.likelihood, weights=p.weights)

    def chance(target, points, n=400):
        """ How the stochastic sim's values at the data differ from the ODE's, over some points: the matrix that turns the residuals into independent ones, given how chance moves them; and their typical difference """
        target.mix = None
        moved = []
        for k,v in enumerate(points):
            x = target.x(v)
            p.restart(x)
            mu = filt.simulate(max(n//len(points), 20), rand_seed=p.rand_seed + k)
            ode = target.evaluate(x)
            lasting = mu.sum(axis=1) > 0.1*ode.mu.sum() # Not the epidemics that die out, which the data did not
            moved.append((mu[lasting if lasting.any() else slice(None)] - ode.mu)*np.sqrt(ode.info))
        moved = np.vstack(moved)
        shift = np.median(moved, axis=0)
        C = (moved - shift).T @ (moved - shift)/len(moved)
        return np.linalg.inv(np.linalg.cholesky(np.eye(len(C)) + C)), shift

    def point(x, seed, n=None):
        """ The filter's estimate of the log-likelihood at these values, and the run it draws """
        rng = np.random.default_rng(seed)
        p.runner.restart(pars=p.to_pars(x), rand_seed=int(rng.integers(2**31))) # With its own start, if the start is drawn
        return filt(n_particles=sc.ifelse(n, particles), rand_seed=int(rng.integers(2**31))), filt.path

    found = explore(p.as_ode(), 200, starts, rounds, chains, sc.ifelse(max_runs, 20_000), None if max_time is None else max_time/2, chance=chance)
    emulator, target, rng, v, step, temp = found.emulator, found.target, found.rng, found.inside, found.size, found.temp
    if p.verbose:
        print(f'Fitted the ODE ({found.runs} runs, {time.time() - start:.1f} s); now moving its draws to the posterior of the stochastic sim')
    size = -(-samples//4) # Four populations, as for method='smc'

    def draw(n, rng):
        """ Draws from the emulator: where its chains are, after they have moved """
        nonlocal v, step
        out = []
        for _ in range(-(-n//chains)):
            v, f, step = emulator.glide(emulator.walk(v, rng, 30, temp), rng, 4, temp, step, 100)
            out.append(v)
        return rng.permutation(np.vstack(out))[:n]

    def emulated(v):
        """ The log of the density of the draws from the emulator, which takes the place of the prior """
        return np.where(np.abs(v).max(axis=1) < 6.5, emulator.logpost(np.clip(v, -6.5, 6.5))[0]/temp, -np.inf)

    xs = target.x(draw(40, rng))
    best = xs[np.argmax([point(x, k, 100)[0] for k,x in enumerate(xs)])] # A good fit, by the filter
    if particles is None: # Enough that its estimate varies by about 0.7 there, about where the moves cost the least
        spread = np.var([point(best, k, 100)[0] for k in range(40)])
        particles = int(np.clip(200*spread, 30, 2000)) if np.isfinite(spread) else 2000
    noise = np.std([point(best, k)[0] for k in range(20)])

    outs = []
    with ss.fitting.Workers(p, point, workers) as pool:
        def evaluate(v, rng):
            """ How much more likely each point is than the emulator has it """
            ll, paths = pool.run(target.x(v), rng.integers(2**31, size=len(v)))
            p.trials.extend([dict(zip(p.names, x), objective=-l + p.penalty(x)) for x,l in zip(target.x(v), ll)])
            return ll - np.array([target.prior(vi) for vi in v]) - emulated(v), paths
        for c in range(4):
            left = None if max_time is None else max((max_time - (time.time() - start))/(4 - c), 0)
            outs.append(ss.fitting.smc(evaluate, emulated, draw, jumps=True, samples=size, ess=0.3, moved=0.7, final_moved=0.99, max_runs=max_runs/4 if max_runs is not None else None, max_time=left, rand_seed=rng.integers(2**31), verbose=p.verbose))
    beta, filters = min(out.beta for out in outs), sum(out.runs for out in outs)
    distinct = len(np.unique(np.vstack([out.z for out in outs]), axis=0))
    converged = bool(beta == 1 and noise <= ss.fitting.max_noise and distinct > 0.1*4*size)
    why = f'{found.runs} runs of the ODE and {filters} of the particle filter ({particles} particles, whose estimate of the log-likelihood varies by {noise:.2g})'
    if not converged:
        why += f', which brought in the filter\'s likelihood only as far as β = {beta:.2g}; try more runs or time (max_runs=, max_time=)' if beta < 1 else '; the populations are stuck at lucky estimates, so try more particles (particles=)'
        ss.warn(f'the emulator has not converged: {why}', ss.errors.NotConverged)
    zs = np.array([p.to_z(target.x(out.z)) for out in outs])
    x, frac = p.to_x(zs)
    logdens = p.logjac(x, frac) + np.array([p.logpriors(chain) + out.loglik + emulated(out.z) + [target.prior(vi) for vi in out.z] for chain,out in zip(x, outs)]) # With the filter's log-likelihood, which each point is kept relative to the emulator's
    return sc.obj(zs=zs, logdens=logdens, converged=converged, why=why, runs=found.runs + filters, acceptance=[out.stages[-1]['acceptance'] for out in outs], paths=[out.kept for out in outs])


def systematic(weights, n, rng):
    """ `n` picks in proportion to the weights, with as little chance as possible """
    return np.minimum(np.searchsorted(np.cumsum(weights), (rng.random() + np.arange(n))/n), len(weights) - 1)
