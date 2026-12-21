"""
The samplers, as functions of a log-likelihood and a prior, apart from any sim: ABC-SMC, SMC, particle MCMC, and NUTS; and whether chains have converged

`sim.fit()` runs these on a sim's parameters (see `problem.py`); they can also sample any other density, e.g. `ss.fitting.smc()`.

Used with: agents and compartments; declared and coded modules
"""
import os
import sys
import numpy as np
import scipy.stats as sps
import scipy.special as spsp
import scipy.fft as spfft
import sciris as sc
import starsim as ss

def abc_smc(distance, logprior, z0, samples=200, generations=8, quantile=0.5, tolerance=None, min_acceptance=0.02, max_time=None, rand_seed=None, verbose=True):
    """
    Approximate Bayesian computation by sequential Monte Carlo (Beaumont et al. 2009): a posterior without a likelihood

    A population of samples (parameter values) is drawn from the prior, and in each generation a new one is drawn
    from the last (each sample perturbed by a Gaussian kernel twice as wide as the population)
    and kept only if its run is within the tolerance of the data; the tolerance is the median
    distance of the last population, so it shrinks as the population moves toward the data. Weights
    correct for the samples not being drawn from the prior.

    Args:
        distance (func): the distance of a run from the data, given a point (on the sampler's scale) and a seed; or that and something to keep with the point if it is accepted (e.g. the run)
        logprior (func): the log of the prior density of a point, on the sampler's scale
        z0 (array): a point on the sampler's scale (only its length is used: the first generation is drawn uniformly on that scale and weighted by the prior)
        samples (int): the size of the population
        generations (int): the most generations; fewer if the tolerance or the acceptance rate says to stop
        quantile (float): the fraction of the last population's distances below the next tolerance
        tolerance (float): stop once the tolerance is this small
        min_acceptance (float): stop once a generation accepts fewer of its proposals than this
        max_time (float): the most seconds to take (default: no limit), checked before each generation
        rand_seed (int): the random seed
        verbose (bool): whether to say what is being done

    Returns the population (samples × values, on the sampler's scale), its normalized weights and
    distances, the tolerance and acceptance rate of each generation, and the number of runs; and if `distance` gives something
    to keep, what it gave with each sample of the population (or None for the first generation, whose are not kept).
    A point that the prior rules out (a log-density of -inf) is not run, and not counted as a run.
    """
    last = None # What distance gave with the last point besides the distance, if anything
    def measure(zi, seed):
        """ The distance of a point, keeping anything else that distance() gives in `last` """
        nonlocal last
        out = distance(zi, seed)
        if isinstance(out, tuple):
            out, last = out
        return out
    rng = np.random.default_rng(rand_seed)
    T = sc.timer()
    d = len(z0)
    seeds = iter(lambda: int(rng.integers(2**31)), None) # A seed for each run, drawn when it is needed
    # Generation 0: from the prior, by importance sampling of uniform draws on the sampler's scale (each value's logit between its bounds)
    z = rng.uniform(-6, 6, size=(samples, d)) # Within 0.25% of each bound
    logw = np.array([logprior(zi) for zi in z])
    dist = np.array([measure(zi, next(seeds)) if np.isfinite(lw) else np.inf for zi,lw in zip(z, logw)]) # Not run where the prior rules it out
    if not np.isfinite(logw).any():
        errormsg = f'None of the {samples} points of the first generation has a finite prior density, so ABC-SMC cannot start; check the bounds and priors'
        raise ValueError(errormsg)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    tolerances, acceptances = [np.inf], [1.0]
    n_runs = int(np.isfinite(logw).sum())
    runs = None # What distance gave with each sample of the population
    for g in range(generations):
        if max_time is not None and T.toc(output=True) > max_time:
            if verbose:
                print(f'ABC-SMC: stopped after {g} generation{"s" if g != 1 else ""}, at max_time={max_time} s')
            break
        eps = np.quantile(dist[np.isfinite(dist)], quantile) if np.isfinite(dist).any() else np.inf
        cov = 2*np.atleast_2d(np.cov(z.T, aweights=w)) + 1e-12*np.eye(d)
        chol = np.linalg.cholesky(cov)
        inv = np.linalg.inv(cov)
        new_z, new_dist, tried = [], [], 0
        new_runs, new_lp = [], []
        while len(new_z) < samples and tried < 50*samples:
            zi = z[rng.choice(samples, p=w)] + chol @ rng.standard_normal(d)
            tried += 1
            lpi = logprior(zi)
            if not np.isfinite(lpi): # Ruled out by the prior: not run
                continue
            n_runs += 1
            di = measure(zi, next(seeds))
            if di <= eps:
                new_z.append(zi)
                new_dist.append(di)
                new_runs.append(last)
                new_lp.append(lpi)
        if len(new_z) < samples: # Too few accepted: keep the last population
            break
        new_z = np.array(new_z)
        kern = np.exp(-0.5*np.einsum('ijk,kl,ijl->ij', new_z[:, None] - z[None], inv, new_z[:, None] - z[None])) @ w # The density each new particle was proposed with (up to a constant)
        logw = np.array(new_lp) - np.log(np.maximum(kern, 1e-300))
        w = np.exp(logw - logw.max())
        w /= w.sum()
        z, dist = new_z, np.array(new_dist)
        runs = new_runs if last is not None else None
        tolerances.append(eps)
        acceptances.append(samples/tried)
        if verbose:
            print(f'ABC-SMC generation {g+1}: tolerance {eps:.4g}, {acceptances[-1]:.0%} of proposals accepted, effective sample size {1/np.sum(w**2):.0f}')
        if (tolerance is not None and eps <= tolerance) or acceptances[-1] < min_acceptance:
            break
    if last is not None:
        return z, w, dist, tolerances[1:], acceptances[1:], n_runs, runs
    return z, w, dist, tolerances[1:], acceptances[1:], n_runs


def smc(evaluate, logprior, prior, samples=1000, ess=0.5, moved=0.95, max_moves=20, final_moves=3, max_runs=None, max_time=None, storage=None, rand_seed=None, verbose=True, jumps=False, final_moved=None):
    """
    Sample from a posterior by likelihood-tempered sequential Monte Carlo (Del Moral, Doucet & Jasra 2006; Chopin 2002)

    A population of `samples` points drawn from the prior moves to the posterior through prior × likelihood^β,
    β from 0 to 1. Each next β is the largest that keeps the effective sample size of the reweighted population
    at `ess` of the points that have a likelihood. The population is then resampled (systematically) and moved
    by random-walk Metropolis steps with the population's covariance, their size tuned toward 23% of proposals
    accepted, until each point has moved with a chance of at least `moved` (at most `max_moves` steps; at least
    `final_moves` at β = 1). Each step evaluates the whole population at once, so its runs can go to workers in parallel.

    Each point keeps its estimate of the log-likelihood, and each proposal has its own, so with an unbiased
    estimate of the likelihood (a particle filter's, or the mean likelihood of runs) the moves are pseudo-marginal:
    the posterior is exact in the limit however noisy the estimate, and a lucky estimate is left behind as the
    population moves. The log of the evidence (the marginal likelihood) comes from the reweighting.

    This targets the same posterior as incremental mixture importance sampling (IMIS; Raftery & Bao 2010), from the
    same kind of batches of runs, and also moves along curved ridges and between modes, and copes with a noisy likelihood.

    Args:
        evaluate (func): the log-likelihoods at points (rows, on the sampler's scale), given them and a random number generator to draw seeds from; returns them, or them and a list of something to keep with each point (e.g. its run)
        logprior (func): the log of the prior density at points (rows, on the sampler's scale)
        prior (func): `n` points drawn from the prior (rows, on the sampler's scale), given `n` and a random number generator
        samples (int): the size of the population, which are the draws of the posterior
        ess (float): the effective sample size to keep at each next β, as a fraction of the points with a likelihood
        moved (float): the chance that a point has moved, at which the steps at each β stop
        max_moves (int): the most steps at each β
        final_moves (int): the fewest steps at β = 1
        final_moved (float): `moved` at β = 1, where the draws kept are from (default: as `moved`)
        max_runs (int): the most points to evaluate (default: no limit); if reached before β = 1, the population is of the likelihood raised to β
        max_time (float): the most seconds to take (default: no limit), checked where `max_runs` is, before each step of the population; if reached before β = 1, the population is of the likelihood raised to β
        storage (str): a file where the state is kept after each step of the population, so that calling SMC again with it resumes where it stopped (with `max_runs` counting the runs before), giving what one call straight through would; a finished fit is given as it was. Delete the file to start again
        rand_seed (int): the random seed (not used when resuming, which continues the generator kept in `storage`)
        verbose (bool): whether to say what is being done
        jumps (bool): whether to also move by proposing new draws from the prior, at each β until fewer of them are accepted than of a random walk's steps at its best: for a "prior" that is already close to the posterior (as in `method='emulator'`)

    A point that the prior rules out (a log-density of -inf) is not evaluated: its log-likelihood is -inf, and it is not counted as a run.

    Returns:
        An objdict: the population (`z`, samples × values), the log-likelihood of each point (`loglik`), what `evaluate` kept with each (`kept`, or None),
        the final β (`beta`), the log of the evidence (`log_evidence`, of the likelihood raised to β if it is less than 1), the points evaluated (`runs`),
        what stopped it before β = 1 (`stopped`: 'max_runs', 'max_time', or None), and for each β, the share of proposals accepted and the number of steps (`stages`, a list of dicts)
    """
    rng = np.random.default_rng(rand_seed)
    max_runs = sc.ifelse(max_runs, np.inf)
    T = sc.timer()
    S = sc.objdict() # The state, which is all that storage= keeps: the population, β, and where it is in the steps at this β

    def run(Z, lp):
        """ The log-likelihoods at points, and what `evaluate` kept with each (None for none): only those the prior allows are evaluated, the rest are -inf """
        ll, kept = np.full(len(Z), -np.inf), [None]*len(Z)
        ok = np.flatnonzero(np.isfinite(lp))
        if len(ok):
            out = evaluate(Z[ok], rng)
            ll_ok, kept_ok = out if isinstance(out, tuple) else (out, None)
            ll[ok] = np.asarray(ll_ok, dtype=float)
            for i,k in zip(ok, kept_ok if kept_ok is not None else []):
                kept[i] = k
            S.runs += len(ok)
        return ll, kept

    def stop():
        """ What stops SMC before the next step of the population, if anything: the runs or the time it may take """
        if S.runs + len(S.z) > max_runs:
            return 'max_runs'
        elif max_time is not None and T.toc(output=True) > max_time:
            return 'max_time'
        return None

    def save():
        """ Keep the state, and the generator's, so that calling SMC again resumes from here (see storage=) """
        if storage is not None:
            sc.save(storage, S | dict(rng=rng.bit_generator.state))
        return

    def normalized(logw):
        w = np.zeros(len(logw))
        ok = np.isfinite(logw)
        if ok.any():
            w[ok] = np.exp(logw[ok] - logw[ok].max())
            w /= w.sum()
        return w

    def eff(logw):
        w = normalized(logw)
        return 1/np.sum(w**2) if w.any() else 0.0

    def next_beta(ll, beta):
        """ The largest β up to 1 at which the reweighted population keeps its effective sample size, by bisection """
        alive = np.isfinite(ll)
        target = ess*alive.sum()
        if eff(np.where(alive, (1 - beta)*ll, -np.inf)) >= target:
            return 1.0
        lo, hi = beta, 1.0
        for _ in range(60):
            mid = (lo + hi)/2
            lo, hi = (mid, hi) if eff(np.where(alive, (mid - beta)*ll, -np.inf)) >= target else (lo, mid)
        return max(lo, beta + 1e-12)

    if storage is not None and os.path.exists(storage): # Resume where the last call left off
        S.update(sc.load(storage))
        rng.bit_generator.state = S.pop('rng')
        n, d = S.z.shape
        if n != samples:
            errormsg = f'The storage "{storage}" holds an SMC population of {n}, not of samples={samples}; give the same samples= to resume it, or another storage= (or delete it) to start again'
            raise ValueError(errormsg)
        if not np.allclose(logprior(S.z), S.lp, equal_nan=True): # The same population under another prior: another fit's storage
            errormsg = f'The storage "{storage}" holds the population of another fit (its log-priors differ from those of this one); give another storage= (or delete it) to start again'
            raise ValueError(errormsg)
        if verbose:
            print(f'SMC: resuming from "{storage}", at β = {S.beta:.4g} after {S.runs} runs')
    else:
        S.runs = 0
        S.z = np.atleast_2d(prior(samples, rng))
        n, d = S.z.shape
        S.lp = logprior(S.z)
        S.ll, S.kept = run(S.z, S.lp)
        if not np.isfinite(S.ll).any():
            errormsg = f'None of the {n} draws from the prior has a finite log-likelihood, so SMC cannot start; check the bounds and priors, and the data'
            raise ValueError(errormsg)
        S.beta, S.log_evidence = 0.0, 0.0
        S.scale = 2.38/np.sqrt(d) # The usual size of a random-walk step, relative to the population's spread (Roberts et al. 1997)
        S.jump = jumps # Whether the next move is by draws from the prior
        S.stages = []
        S.moves = None # The steps taken at this β (None before it is chosen)
        S.done = False
        save()
    stopped = None
    while not S.done:
        if S.moves is None: # The next β
            if S.beta < 1: # Reweight to it, and resample
                new = next_beta(S.ll, S.beta)
                inc = np.where(np.isfinite(S.ll), (new - S.beta)*S.ll, -np.inf)
                S.log_evidence += spsp.logsumexp(inc) - np.log(n)
                w = normalized(inc)
                idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n))/n), n - 1) # Systematic resampling
                S.z, S.ll, S.lp = S.z[idx], S.ll[idx], S.lp[idx]
                S.kept = [S.kept[i] for i in idx]
                S.beta = new
            S.chol = np.linalg.cholesky(np.atleast_2d(np.cov(S.z.T)) + 1e-10*np.eye(d))
            S.stay, S.moves, S.accepted = 1.0, 0, []
            S.jump = jumps # Tried again at each β
            save()
        while S.moves < max_moves and (S.stay > 1 - (sc.ifelse(final_moved, moved) if S.beta == 1 else moved) or (S.beta == 1 and S.moves < final_moves)) and not stop():
            prop = S.z + S.scale*rng.standard_normal((n, d)) @ S.chol.T if not S.jump else np.atleast_2d(prior(n, rng))
            lp_prop = logprior(prop)
            ll_prop, kept_prop = run(prop, lp_prop)
            with np.errstate(invalid='ignore'):
                log_a = np.where(np.isfinite(ll_prop) & np.isfinite(lp_prop), S.beta*(ll_prop - S.ll) + (0 if S.jump else lp_prop - S.lp), -np.inf) # The prior cancels for a draw from it
            acc = np.log(rng.random(n)) < log_a
            S.z[acc], S.ll[acc], S.lp[acc] = prop[acc], ll_prop[acc], lp_prop[acc]
            S.kept = [kp if a else k for k,kp,a in zip(S.kept, kept_prop, acc)]
            rate = acc.mean()
            S.accepted.append(rate)
            S.stay *= 1 - rate
            if S.jump:
                S.jump = rate > 0.234 # If not, walk for the rest of this β: going back would leave the walk's scale as it is
            else:
                S.scale *= np.exp(rate - 0.234) # Toward the usual best acceptance of a random walk
            S.moves += 1
            save()
        stopped = stop() if S.beta < 1 else None
        if stopped: # Kept as it is, mid-way through this β, so that calling it again continues the steps
            break
        S.stages.append(dict(beta=S.beta, moves=S.moves, acceptance=float(np.mean(S.accepted)) if S.accepted else np.nan, runs=S.runs))
        if verbose:
            print(f'SMC: β = {S.beta:.4g}, {S.moves} step{"s" if S.moves != 1 else ""} of the population, {S.stages[-1]["acceptance"]:.0%} of proposals accepted, {S.runs} runs, {T.toc(output=True):.1f} s')
        S.moves = None
        S.done = S.beta == 1
        save()
    stages = S.stages + ([dict(beta=S.beta, moves=S.moves, acceptance=float(np.mean(S.accepted)) if S.accepted else np.nan, runs=S.runs)] if stopped else []) # With the β it stopped at
    kept = S.kept if any(k is not None for k in S.kept) else None
    return sc.objdict(z=S.z, loglik=S.ll, kept=kept, beta=S.beta, log_evidence=S.log_evidence, runs=S.runs, stopped=stopped, stages=stages)

RHAT_TARGET = 1.01 # A posterior's chains agree if the R-hat of every value is at most this (Vehtari et al. 2021)
ESS_TARGET = 400 # With draws='auto', sampling stops once every value has at least this many effective draws (about 5% of a posterior standard deviation as the error of its mean) and the chains agree
DENSE_MAX = 50 # NUTS learns a dense mass matrix (the correlations between values, too) for up to this many values, and a diagonal one for more, which needs fewer warm-up draws to estimate


def enough_draws(draws, ess=ESS_TARGET, rhat=RHAT_TARGET):
    """ Whether draws (chains × draws × values) are enough: the chains agree about every value, with at least `ess` effective draws of each (see `diagnose()`) """
    r, e = diagnose(draws)
    return bool(np.all(r <= rhat) and np.all(e >= ess))


def sampling_note(draws, max_draws, total, verbose, method, max_time=None):
    """ Say how many draws automatic stopping took, and warn if it reached the most it may take, or the time it may take (`max_time`, if it stopped it) """
    if draws == 'auto' and (total >= max_draws or max_time is not None):
        limit = f'max_time={max_time} s, with {total}' if max_time is not None else f'max_draws={max_draws}'
        ss.warn(f'{method}: stopped at {limit} draws in each chain without reaching an R-hat of at most {RHAT_TARGET} and {ESS_TARGET} effective draws of each value; see fit.table, and "Fit diagnostics" in the user guide for what to try', ss.errors.NotConverged)
    return


def check_max_time(max_time, auto):
    """ A time limit is checked between batches of draws, so it needs draws='auto' """
    if max_time is not None and not auto:
        errormsg = f'max_time={max_time} stops the sampling between batches of draws, which it takes only with draws="auto"; leave out draws= (or max_time=)'
        raise ValueError(errormsg)
    return


def pmmh(logpost, z0, draws='auto', warmup=1000, chains=4, particles=None, rand_seed=None, parallel=True, verbose=True, ess=ESS_TARGET, rhat=RHAT_TARGET, max_draws=20_000, batch=250, max_time=None):
    """
    Sample from a posterior by particle marginal Metropolis-Hastings: a random-walk Metropolis sampler on a log-density that is estimated by a particle filter (or is exact)

    Since the estimate of the likelihood is unbiased, the chains sample from the exact
    posterior (Andrieu, Doucet & Holenstein 2010), however noisy it is; more noise only
    makes them move more slowly. In the warm-up, the proposal's covariance is learned from
    the chain so far (Haario et al. 2001), and its scale is tuned toward accepting 15% of
    proposals (about the best when the estimate is noisy; Sherlock et al. 2015; 23.4% for an exact log-density). In the first
    half of the warm-up, the estimate where the chain is is made again at each step, so that
    a chain far from the posterior, where the estimate is noisiest, cannot be held by a lucky one.
    With `particles=0`, the log-density is exact (e.g. of an ODE), so it is worked out once at each point, and this is
    an adaptive random-walk Metropolis sampler. With `draws='auto'` (the default), the chains are taken further in rounds
    of `batch` draws until they agree, with enough effective draws (`rhat`, `ess`; see `enough_draws()`), or reach `max_draws`.

    Args:
        logpost (func): called with a point (an array, on an unbounded scale), a random number generator (`np.random.Generator`) to draw any seeds from, and the number of particles; returns an estimate of the log of the posterior density there, or that and something to keep with each draw at the point (e.g. a run of the sim drawn from the filter)
        z0 (array): the point to start each chain from, or a point for each chain (chains × values)
        draws (int/str): the draws to keep from each chain, or 'auto' to stop once they are enough
        warmup (int): the draws for the warm-up of each chain, which are not kept
        chains (int): the number of chains
        particles (int): the number of particles; by default, each chain uses 100 for the first half of its warm-up, and then enough that the variance of the estimate at the middle of where it has been lately is about 1 (Doucet et al. 2015); 0 for a log-density that is exact
        rand_seed (int): the random seed
        parallel (bool): whether to run the chains in parallel processes
        verbose (bool): whether to say what is being done
        ess (float): with `draws='auto'`, the effective draws of each value to stop at
        rhat (float): with `draws='auto'`, the R-hat to stop at
        max_draws (int): with `draws='auto'`, the most draws to take from each chain
        batch (int): with `draws='auto'`, the draws each chain takes between checks
        max_time (float): with `draws='auto'`, the most seconds to take, checked between batches, after the warm-up (default: no limit)

    Returns:
        An objdict: the draws (`draws`, chains × draws × values), the estimate of the log-density at each (`logdens`, chains × draws), the fraction of proposals accepted after the warm-up in each chain (`acceptance`), the number of particles that each chain used (`particles`), the number of times each chain evaluated `logpost` (`evals`: its cost, with the warm-up's),
        and if `logpost` gives something to keep, what it gave at each draw (`extras`: a list for each chain, in which a draw that stayed where the chain was holds the same object as the draw before; else None)
    """
    starts = np.broadcast_to(np.asarray(z0, dtype=float), (chains, np.shape(z0)[-1])) # Each chain's start
    d = starts.shape[1]
    target = 0.15 if particles != 0 else 0.234 # The fraction of proposals to accept: with an exact log-density, about the best for a random walk (Roberts et al. 1997)

    def new_chain(chain_seed, z0):
        """ A chain at its start, as an objdict that `advance()` takes further (and that can go to and from another process) """
        return sc.objdict(rng=np.random.default_rng(chain_seed), n=100 if particles is None else particles, z=z0.copy(), lp=None, extra=None, gives=False,
                    log_scale=np.log(2.38**2/d), cov=np.eye(d)*0.01, history=[], i=0, out=[], logdens=[], extras=[], accepted=0, evals=0)

    def advance(chain, count):
        """ Take a chain `count` steps further: the rest of its warm-up, then draws that are kept """
        c = chain
        rng = c.rng
        def evaluate(z):
            value = logpost(z, rng, c.n)
            c.evals += 1
            if isinstance(value, tuple):
                c.gives = True
                return value
            return value, None
        if c.lp is None:
            c.lp, c.extra = evaluate(c.z)
        for _ in range(count):
            i = c.i
            if i < warmup//2 and c.n: # Early in the warm-up, the estimate where the chain is is made again each time, so a lucky one cannot hold it (the draws are not kept)
                c.lp, c.extra = evaluate(c.z)
            elif particles is None and i == warmup//2: # Near the posterior by now, so the number of particles it needs there (at the middle of where the chain has been lately) can be found
                center = np.mean(c.history[len(c.history)//2:], axis=0)
                spread = np.var([evaluate(center)[0] for k in range(10)])
                c.n = int(np.clip(np.ceil(c.n*spread), 50, 5000)) if np.isfinite(spread) else 5000
                c.lp, c.extra = evaluate(c.z)
            prop = rng.multivariate_normal(c.z, np.exp(c.log_scale)*c.cov)
            lp_prop, extra_prop = evaluate(prop)
            accept = np.log(rng.random()) < lp_prop - c.lp
            if accept:
                c.z, c.lp, c.extra = prop, lp_prop, extra_prop
            if i < warmup: # Learn the shape of the posterior, and tune the scale
                c.history.append(c.z)
                c.log_scale += (float(accept) - target)/np.sqrt(i + 1)
                if i >= 50 and i % 10 == 0:
                    c.cov = np.cov(np.array(c.history[len(c.history)//2:]).T).reshape(d, d) + 1e-8*np.eye(d)
                if i == warmup - 1:
                    c.history = [] # Not needed after the warm-up
            else:
                c.out.append(c.z)
                c.logdens.append(c.lp)
                c.extras.append(c.extra)
                c.accepted += accept
            c.i += 1
        return c

    T = sc.timer()
    seeds = np.random.default_rng(rand_seed).integers(2**31, size=chains)
    if parallel and chains > 1 and 'jax' in sys.modules: # Forking a process that has started JAX can deadlock
        parallel = False
        if verbose:
            print('Particle MCMC: running the chains one after another, since JAX has been started in this process')
    parallel = parallel and chains > 1

    def take(chain_list, count):
        """ Take every chain `count` steps further, in parallel processes or one after another """
        if parallel:
            method = ss.solvers.backends.workers.start_method()
            with ss.solvers.backends.workers.starting_workers(method):
                return sc.parallelize(ss.solvers.backends.workers.worker(advance), iterarg=[(c, count) for c in chain_list], start_method=method)
        return [advance(c, count) for c in chain_list]

    auto = draws == 'auto'
    check_max_time(max_time, auto)
    timed_out = None # The max_time, if it stopped the sampling
    chain_list = take([new_chain(seed, z) for seed,z in zip(seeds, starts)], warmup + (batch if auto else draws))
    while auto:
        kept = len(chain_list[0].out)
        if kept >= max_draws or enough_draws(np.array([c.out for c in chain_list]), ess=ess, rhat=rhat):
            break
        if max_time is not None and T.toc(output=True) > max_time:
            timed_out = max_time
            break
        chain_list = take(chain_list, min(batch, max_draws - kept))
    out = np.array([c.out for c in chain_list])
    logdens = np.array([c.logdens for c in chain_list])
    n_kept = out.shape[1]
    accepted = np.array([c.accepted/n_kept for c in chain_list])
    n = np.array([c.n for c in chain_list])
    gives = chain_list[0].gives
    if verbose:
        what = f'particles: {sc.strjoin(n)}' if particles != 0 else 'exact likelihood'
        how = f'then {n_kept} draws' + (' (enough: see draws=)' if auto and n_kept < max_draws and timed_out is None else '')
        print(f'{"Particle MCMC" if particles != 0 else "MCMC (random-walk Metropolis)"}: {chains} chain{"s" if chains != 1 else ""}{" in parallel" if parallel else ""}, each of {warmup} warm-up draws and {how}, '
              f'in {T.tt(output=True):.1f} s; {what}; proposals accepted: {sc.strjoin([f"{a:.0%}" for a in accepted])}')
    sampling_note(draws, max_draws, n_kept, verbose, 'Particle MCMC', max_time=timed_out)
    return sc.objdict(draws=out, logdens=logdens, acceptance=accepted, particles=n, evals=np.array([c.evals for c in chain_list]), extras=[c.extras for c in chain_list] if gives else None)


def nuts(logdensity, z0, draws='auto', warmup=300, chains=4, traced=False, forward=True, rand_seed=None, verbose=True, ess=ESS_TARGET, rhat=RHAT_TARGET, max_draws=5000, batch=100, max_time=None):
    """
    Sample from a posterior with the No-U-Turn sampler (NUTS, from BlackJAX), with Stan's warm-up of the step size and the mass matrix

    The log-density is given in one of two ways. By default, as a function of NumPy arrays that
    returns its value and gradient, so it can be anything (here, a run of the sim, differentiated
    by `ss.fitting.gradients.gradient()`); it is called back from JAX, and the chains are run one after
    another. With `traced=True`, as a JAX function (see `ss.fitting.gradients.Density`), so that the whole
    of the sampling is compiled, with the chains run together (each on cores of its own); its
    gradient is taken in forward mode (one direction per parameter), which for a few parameters
    is much cheaper than reverse mode through the steps of an ODE, or with `forward=False` in
    reverse mode (one pass whatever their number, for many parameters). The mass matrix is dense
    (it learns the correlations between values, which a fit's often has) for up to `DENSE_MAX` values,
    and diagonal for more. With `draws='auto'` (the default), the chains are sampled in batches of `batch`
    draws until they agree, with enough effective draws (`rhat`, `ess`; see `enough_draws()`), or reach `max_draws`.

    Args:
        logdensity (func): called with a point (an array, on an unbounded scale); returns the log of the posterior density there and its gradient (or, with `traced=True`, the log-density alone, as a JAX function)
        z0 (array): the point to start each chain near, or a point for each chain (chains × values)
        draws (int/str): the draws to keep from each chain, or 'auto' to stop once they are enough
        warmup (int): the draws for the warm-up of each chain, which are not kept
        chains (int): the number of chains
        traced (bool): whether `logdensity` is a JAX function
        forward (bool): for a JAX function, whether its gradient is taken in forward mode (else reverse mode, for which it has to be differentiable)
        rand_seed (int): the random seed
        verbose (bool): whether to say what is being done
        ess (float): with `draws='auto'`, the effective draws of each value to stop at
        rhat (float): with `draws='auto'`, the R-hat to stop at
        max_draws (int): with `draws='auto'`, the most draws to take from each chain
        batch (int): with `draws='auto'`, the draws each chain takes between checks
        max_time (float): with `draws='auto'`, the most seconds to take, checked between batches (default: no limit); the warm-up, which is run whole, is not stopped by it (its time is printed)

    Returns:
        An objdict: the draws (`draws`, chains × draws × values), the log-density at each (`logdens`, chains × draws), whether each followed a divergent trajectory (`divergent`, chains × draws), and the number of times each chain evaluated the log-density and its gradient (`evals`: its integration steps, in its warm-up and its draws)
    """
    jax = ss.solvers.backends.jax.jax()
    import blackjax
    jnp = jax.numpy
    starts = np.broadcast_to(np.asarray(z0, dtype=float), (chains, np.shape(z0)[-1])) # Each chain's start
    d = starts.shape[1]
    check_max_time(max_time, draws == 'auto')
    stop = sc.objdict(auto=draws == 'auto', draws=draws, ess=ess, rhat=rhat, max_draws=max_draws, batch=batch, max_time=max_time, timer=sc.timer(), timed_out=None)
    x64 = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True) # For the whole run, since the callbacks are made from other threads, which jax.enable_x64() does not reach
    try:
        key = jax.random.key(rand_seed if rand_seed is not None else 0)
        if traced:
            out = nuts_traced(jax, blackjax, logdensity, starts, key, warmup, verbose, stop, forward=forward)
        else:
            out = nuts_callback(jax, blackjax, logdensity, starts, key, warmup, verbose, stop)
        sampling_note(draws, max_draws, out[0].shape[1], verbose, 'NUTS', max_time=stop.timed_out)
        return sc.objdict(zip(['draws', 'logdens', 'divergent', 'evals'], out))
    finally:
        jax.config.update('jax_enable_x64', x64)


def warming(verbose, chains, warmup, stop):
    """ Say that the warm-up is starting, which is run whole: so it prints nothing as it goes, and max_time= cannot stop it """
    if verbose:
        print(f'NUTS: warming up {chains} chain{"s" if chains != 1 else ""}, each of {warmup} draws' + ('; max_time= is checked once the draws start' if stop.max_time is not None else ''))
    return sc.timer()


def nuts_batches(sample, stop):
    """ Take batches of draws with `sample(n)` (which gives draws, log-densities, divergences, and integration steps, each chains × n) until there are enough (see `nuts()`), or one batch of `draws` """
    if not stop.auto:
        return sample(stop.draws)
    parts = []
    while True:
        parts.append(sample(min(stop.batch, stop.max_draws - sum(p[0].shape[1] for p in parts))))
        out = [np.concatenate([p[k] for p in parts], axis=1) for k in range(4)]
        if out[0].shape[1] >= stop.max_draws or enough_draws(out[0], ess=stop.ess, rhat=stop.rhat):
            return out
        if stop.max_time is not None and stop.timer.toc(output=True) > stop.max_time:
            stop.timed_out = stop.max_time
            return out


def nuts_callback(jax, blackjax, logdensity, starts, key, warmup, verbose, stop):
    """ `nuts()` with a log-density called back from JAX: each chain's warm-up, then batches of draws from all of them """
    jnp = jax.numpy
    chains, d = starts.shape
    shape = (jax.ShapeDtypeStruct((), jnp.float64), jax.ShapeDtypeStruct((d,), jnp.float64))

    def host(z):
        value, grad = logdensity(np.asarray(z, dtype=float))
        if not np.isfinite(value):
            return np.float64(-np.inf), np.zeros(d)
        return np.float64(value), np.asarray(grad, dtype=np.float64)

    @jax.custom_vjp
    def logp(z):
        return jax.pure_callback(host, shape, z)[0]

    def forward(z):
        value, grad = jax.pure_callback(host, shape, z)
        return value, grad

    def backward(grad, cotangent):
        return (cotangent*grad,)

    logp.defvjp(forward, backward)
    T = sc.timer()
    W = warming(verbose, chains, warmup, stop)
    states, steps, warm_steps = [], [], []
    for c in range(chains):
        key, start_key, warm_key = jax.random.split(key, 3)
        start = jnp.asarray(starts[c]) + 0.01*jax.random.normal(start_key, (d,)) # Each a little apart, even from the same point
        adapt = blackjax.window_adaptation(blackjax.nuts, logp, is_mass_matrix_diagonal=d > DENSE_MAX)
        (state, params), info = adapt.run(warm_key, start, num_steps=warmup)
        states.append(state)
        steps.append(jax.jit(blackjax.nuts(logp, **params).step))
        warm_steps.append(int(np.sum(info.info.num_integration_steps)))
        if verbose:
            print(f'NUTS: chain {c+1} of {chains} warmed up in {W.tt(output=True):.1f} s')

    def sample(n):
        nonlocal key
        out = np.zeros((chains, n, d)), np.zeros((chains, n)), np.zeros((chains, n), dtype=bool), np.zeros((chains, n), dtype=int)
        key, run_key = jax.random.split(key)
        for c, chain_key in enumerate(jax.random.split(run_key, chains)):
            for i, draw_key in enumerate(jax.random.split(chain_key, n)):
                states[c], info = steps[c](draw_key, states[c])
                out[0][c, i] = np.asarray(states[c].position)
                out[1][c, i] = float(states[c].logdensity)
                out[2][c, i] = bool(info.is_divergent)
                out[3][c, i] = int(info.num_integration_steps)
        return out

    zs, logdens, divergent, draw_steps = nuts_batches(sample, stop)
    if verbose:
        print(f'NUTS: {chains} chains one after another (Python in the loop), each of {warmup} warm-up draws and then {zs.shape[1]} draws, in {T.tt(output=True):.1f} s')
    return zs, logdens, divergent, np.array(warm_steps) + draw_steps.sum(axis=1)


def nuts_traced(jax, blackjax, logdensity, starts, key, warmup, verbose, stop, forward=True):
    """ `nuts()` with `traced=True`: the warm-up and each batch of draws compiled, with the chains run together """
    jnp = jax.numpy
    chains, d = starts.shape
    logdensity = jax.jit(logdensity) # Traced once, rather than wherever the sampler uses it

    if forward:
        @jax.custom_vjp
        def logp(z):
            return logdensity(z)

        def slopes(z): # The value and every partial derivative, in forward mode
            values, slopes = jax.vmap(lambda e: jax.jvp(logdensity, (z,), (e,)))(jnp.eye(d))
            return values[0], slopes

        def backward(slopes, cotangent):
            return (cotangent*slopes,)

        logp.defvjp(slopes, backward)
    else: # In reverse mode, as JAX takes it
        logp = logdensity

    def warm(key, start):
        adapt = blackjax.window_adaptation(blackjax.nuts, logp, is_mass_matrix_diagonal=d > DENSE_MAX)
        (state, params), info = adapt.run(key, start, num_steps=warmup)
        return state, params, info.info.num_integration_steps.sum()

    def draw_n(n):
        def sample(key, state, params):
            step = blackjax.nuts(logp, **params).step
            def body(state, key):
                state, info = step(key, state)
                return state, (state.position, state.logdensity, info.is_divergent, info.num_integration_steps)
            return jax.lax.scan(body, state, jax.random.split(key, n))
        return sample

    start_key, chain_key, key = jax.random.split(key, 3)
    starts = jnp.asarray(starts) + 0.01*jax.random.normal(start_key, (chains, d)) # Each a little apart, even from the same point
    devices = jax.devices('cpu')
    n_dev = max(k for k in range(1, min(len(devices), chains) + 1) if chains % k == 0) # Each device takes the same number of chains
    split = lambda tree: jax.tree_util.tree_map(lambda arr: arr.reshape((n_dev, chains//n_dev) + arr.shape[1:]), tree) if n_dev > 1 else tree
    join = lambda arr: np.asarray(arr).reshape((chains,) + arr.shape[2 if n_dev > 1 else 1:])
    together = lambda fn: jax.pmap(jax.vmap(fn), devices=devices[:n_dev]) if n_dev > 1 else jax.jit(jax.vmap(fn)) # Each device's chains on cores of its own

    T = sc.timer()
    warm_args = (split(jax.random.split(chain_key, chains)), split(starts))
    compiled = {}
    with ss.solvers.backends.timed_compile('the NUTS sampler', 'JAX', 1, 10):
        lowered = together(warm).lower(*warm_args)
        compiled['warm'] = lowered.compile()
        n0 = stop.batch if stop.auto else stop.draws
        held = lowered.out_info[:2] # The chains' states and settings, as the batches take them
        compiled[n0] = together(draw_n(n0)).lower(split(jax.random.split(jax.random.key(0), chains)), *held).compile()
    compiling = T.tt(output=True) # Which starts the timer again, for the sampling
    W = warming(verbose, chains, warmup, stop)
    state, params, warm_steps = jax.block_until_ready(compiled['warm'](*warm_args)) # Done, rather than only started, to be timed
    if verbose:
        print(f'NUTS: warmed up in {W.tt(output=True):.1f} s')

    def sample(n):
        nonlocal state, key
        if n not in compiled: # A last batch cut short by max_draws
            compiled[n] = together(draw_n(n))
        key, run_key = jax.random.split(key)
        state, (positions, logdens, divergent, steps) = compiled[n](split(jax.random.split(run_key, chains)), state, params)
        return join(positions), join(logdens), join(divergent), join(steps)

    zs, logdens, divergent, draw_steps = nuts_batches(sample, stop)
    if verbose:
        print(f'NUTS: {chains} chains on {n_dev} core{"s" if n_dev != 1 else ""}, each of {warmup} warm-up draws and then {zs.shape[1]} draws{" (enough: see draws=)" if stop.auto and zs.shape[1] < stop.max_draws and stop.timed_out is None else ""}: compiled in {compiling:.1f} s, sampled in {T.tt(output=True):.1f} s')
    return zs, logdens, divergent, join(warm_steps) + draw_steps.sum(axis=1)


def diagnose(draws):
    """
    The R-hat (near 1 if the chains agree) and the effective sample size of each value, from draws (chains × draws × values)

    Both are rank-normalized and from split chains (Vehtari et al. 2021, as in Stan, ArviZ and BlackJAX, whose results these match):
    the R-hat is the larger of that of the draws and that of their distance from the median, and the effective sample size is of the
    bulk. Both are NaN for chains of fewer than 4 draws, too short to tell. In NumPy, since in JAX they took seconds to compile.

    Args:
        draws (array): the draws, with shape (chains, draws, values)
    """
    draws = np.asarray(draws, dtype=float)
    if draws.shape[1] < 4:
        nans = np.full(draws.shape[2], np.nan)
        return nans, nans.copy()
    half = draws.shape[1] // 2 # Each chain split in two
    split = np.concatenate([draws[:, :half], draws[:, half:2*half]], axis=0)
    rhats, esss = [], []
    for v in range(draws.shape[2]):
        x = split[:, :, v]
        folded = np.abs(x - np.median(x))
        rhats.append(max(split_rhat(rank_normalize(x)), split_rhat(rank_normalize(folded))))
        esss.append(ess(rank_normalize(x)))
    return np.array(rhats), np.array(esss)


def rank_normalize(x):
    """ Draws (chains × draws) as normal scores of their ranks among all of them, with the Blom plotting position (Vehtari et al. 2021) """
    if np.isnan(x).any():
        return np.full(x.shape, np.nan)
    ranks = sps.rankdata(x, method='average').reshape(x.shape)
    return spsp.ndtri((ranks - 3/8)/(x.size + 1/4))


def split_rhat(x):
    """ The potential scale reduction of draws (chains × draws) """
    n = x.shape[1]
    between = n*x.mean(axis=1).var(ddof=1)
    within = x.var(axis=1, ddof=1).mean()
    ratio = between/within if within > 0 or between > 0 else 0.0 # Draws that never vary agree (as in BlackJAX)
    return np.sqrt((ratio + n - 1)/n)


def ess(x):
    """ The effective sample size of draws (chains × draws), from their autocorrelation, summed by Geyer's initial monotone sequence """
    m, n = x.shape
    if np.isnan(x).any():
        return np.nan
    varies = np.any(x != x[:, :1])
    means = x.mean(axis=1, keepdims=True)
    size = spfft.next_fast_len(2*n)
    f = np.fft.rfft(x - means, n=size, axis=1)
    autocov = (np.fft.irfft(f*np.conjugate(f), n=size, axis=1)[:, :n]/n).mean(axis=0)
    var0 = autocov[0]*n/(n - 1)
    degenerate = np.isfinite(var0) and (not varies or var0 <= 0)
    if degenerate:
        return 0.0
    weighted = var0*(n - 1)/n + (means.ravel().var(ddof=1) if m > 1 else 0)
    n_even = n - n % 2
    rho = np.concatenate([[1.0], 1 - (var0 - autocov[1:n_even])/weighted])
    even, odd = rho[0::2], rho[1::2]
    keep = np.logical_and.accumulate(even + odd > 0) # Up to the first pair whose sum is not positive
    last = np.flatnonzero(keep)[-1] if keep.any() else 0
    nxt = min(last + 1, len(even) - 1)
    odd = np.where(keep, odd, 0)
    keep_even = keep.copy()
    if last + 1 < len(even):
        keep_even[last + 1] = even[last + 1] > 0
    even = np.where(keep_even, even, 0)
    sums = even + odd
    carry = sums[0]
    for t in range(len(sums)): # Made monotone: no pair's sum above the one before
        if sums[t] > carry:
            even[t] = odd[t] = carry/2
        else:
            carry = sums[t]
    tau = max(-1 + 2*np.sum(even + odd) - even[nxt], 1/np.log10(m*n))
    return m*n/tau


def converged_label(converged):
    """ How a fit's `converged` reads: True, False, or None (not assessed, for ABC-SMC) """
    return 'Converged' if converged else 'Not converged' if converged is False else 'Convergence not assessed'
