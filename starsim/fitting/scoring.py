"""
Scoring a run against data: the loss, the likelihood of each data series, priors, and the particle filter that estimates the likelihood of a stochastic run

These are what every fitting method scores a set of values by. Reached as `ss.fitting.X` (e.g. `ss.fitting.loglik()`, `ss.fitting.ParticleFilter`).

Used with: agents and compartments; declared and coded modules
"""
import inspect
import numpy as np
import scipy.stats as sps
import scipy.special as spsp
import sciris as sc
import starsim as ss
from ..results import compare, lineup, match_name, parse_column, column_levels
from .gradients import Context

#%% Data and fitting for models with declared parameters

def mismatch(sim, data=None, weights=None, loss=None):
    """
    The loss of a sim against its data: the mismatch between them (smaller is better)

    By default, for each data series, the normalized absolute error: the mean of
    |model − data| divided by the mean of the data; the series are then averaged.
    A series whose data are all zero is divided by the mean of the model instead,
    so it adds at most 1 (not raw counts, which would swamp the other series).

    Args:
        sim (`ss.Sim`): a sim that has been run
        data (df): the data, if not the sim's
        weights (dict): the relative weight of each data series (default: equal)
        loss (str/func): 'nae' (default), 'rmse', or a function of the sim returning a number
    """
    check_loss(loss)
    if callable(loss):
        return loss(sim)
    total = 0.0
    wsum = 0.0
    for col,(expected,model) in compare(sim, data).items():
        scale = np.abs(expected).mean() or np.abs(model).mean() or 1.0 # An all-zero series by the model's own size, so it cannot swamp the others
        diff = model - expected
        value = np.sqrt(np.mean(diff**2))/scale if loss == 'rmse' else np.mean(np.abs(diff))/scale
        weight = series_weight(weights, col)
        total += weight*value
        wsum += weight
    return total/wsum if wsum else np.nan


def series_weight(weights, col):
    """ The weight of a data series: given for its column, or for its result (which applies to every stratum of it) """
    weights = weights or {}
    return weights.get(col, weights.get(parse_column(col)[0], 1.0))


def likelihoods(sim, data=None, likelihood=None):
    """ The likelihood of each data series: given at calibration time (one for every series, or by column or result name), else declared on the outcome, else None; all None with `likelihood=False` """
    data = sim.data if data is None else data
    out = sc.obj()
    for col in ([] if data is None else data.columns): # No data, with a loss that is a function of the sim
        name = parse_column(col)[0] # A stratum of a result has the likelihood of the result
        res = match_name(sim, name)
        if res is None: # A column that matches no result, which is not compared (see ss.results.check_data())
            continue
        if likelihood is False: # The declared likelihoods are switched off
            out[col] = None
            continue
        elif likelihood is not None and not isinstance(likelihood, dict): # One for every series
            given = likelihood
        else:
            by_name = likelihood or {}
            given = by_name.get(col, by_name.get(name, by_name.get(res.name)))
        if given is None:
            for mod in sim.declared:
                if mod.results.get(res.name) is res and res.name in mod.graph.outcomes: # By the result itself, since its module is a label
                    given = mod.graph.outcomes[res.name].likelihood
        out[col] = given
    return out


def of_sim(likelihood):
    """ Whether a likelihood given for a fit is a function of the sim, `fn(sim)`, returning the log-likelihood of the run; not a distribution, or a function of the observed and the model's values, `fn(observed, model)`, for each series """
    if isinstance(likelihood, ss.Dist) or not callable(likelihood):
        return False
    try:
        pars = inspect.signature(likelihood).parameters.values()
    except (TypeError, ValueError): # A builtin, whose arguments are not known
        return False
    return len([p for p in pars if p.default is p.empty and p.kind in [p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD]]) == 1


def lik_pars(lik):
    """ The parameters of a likelihood: a distribution's, or none for a function """
    return lik.pars if isinstance(lik, ss.Dist) else {}


def par_values(dist):
    """ The current values of a distribution's parameters (an `ss.par` as its value, and an expression of them, e.g. `ss.nbinom(n=1/k)`, worked out from them) """
    return {key:ss.internals.parameters.const_value(val) for key,val in dist.pars.items()}


lik_choices = 'ss.poisson(), ss.nbinom(n=...), ss.binom(n=...), ss.bernoulli(), ss.normal(std=...), or ss.lognormal(std=...)' # The distributions that can be likelihoods
no_lik = 'the data series have no likelihood (give one, e.g. likelihood=ss.poisson())'


def logpdf(dist, observed, model, xp=np, pars=None):
    """
    The log-likelihood of each observed value, when the model's value is the mean of the distribution

    The distribution's other parameters are taken as given (a parameter that is an
    `ss.par` takes its current value). Supported: `ss.poisson`, `ss.nbinom` (with
    `n` as the dispersion), `ss.binom` (with `n` the number of trials, the data the
    positives among them, as counts, and the model's value the probability),
    `ss.bernoulli` (an observation of 0 or 1, with the model's value its probability),
    `ss.normal` (with `scale`), and `ss.lognormal` (with `std`).
    The counts of a Poisson or negative binomial need not be whole numbers (e.g. weekly
    averages): the factorials are taken as gamma functions, which gives the same values
    for whole numbers.

    A likelihood can also be a function of the observed and the model's values,
    `fn(observed, model)`, returning the log-likelihood of each, for one the list above
    lacks (e.g. a normal whose variance grows with the mean). It is worked out with
    NumPy, so the log-density in JAX does not cover it: the default fit then uses
    Nelder-Mead, which needs no gradients, and NUTS samples with Python in the loop,
    which is much slower, only with `sim.fit(method='nuts', require_jax=False)`.

    Args:
        dist (`ss.Dist`/func): the likelihood
        observed (array): the data
        model (array): the model's values at the data
        xp (module): the array namespace: NumPy, or `jax.numpy` for the log-density in JAX (see `ss.fitting.gradients.Density`)
        pars (dict): the distribution's parameters, if not their current values (the log-density in JAX gives those that are fitted as JAX values)
    """
    if not isinstance(dist, ss.Dist):
        if not callable(dist):
            errormsg = f'A likelihood is a distribution (e.g. ss.poisson()) or a function fn(observed, model) returning the log-likelihood of each value, not {type(dist).__name__}'
            raise TypeError(errormsg)
        if xp is not np:
            raise ss.solvers.backends.jax.Unsupported(f'the likelihood {getattr(dist, "__name__", "")}(), a function')
        try:
            out = np.asarray(dist(np.asarray(observed), np.asarray(model)), dtype=float)
        except TypeError as e: # If it takes other arguments, say what it is given (checked only on failure, since it is called for every series of every run)
            try:
                inspect.signature(dist).bind(observed, model)
            except TypeError:
                name = getattr(dist, '__name__', 'function')
                errormsg = f'The likelihood {name}{inspect.signature(dist)} is called with the data and the model\'s values of one series, fn(observed, model); for a likelihood of the whole sim, give loss=lambda sim: -{name}(sim) instead'
                raise TypeError(errormsg) from e
            except ValueError: # No signature to check, e.g. a NumPy function
                pass
            raise
        return np.broadcast_to(out, np.broadcast_shapes(np.shape(observed), np.shape(model)))
    jsp = None if xp is np else ss.solvers.backends.jax.jax().scipy
    gammaln = spsp.gammaln if jsp is None else jsp.special.gammaln
    norm = sps.norm if jsp is None else jsp.stats.norm
    if pars is None:
        pars = par_values(dist)
    mean = xp.maximum(model, 1e-9)
    if isinstance(dist, ss.poisson):
        out = observed*xp.log(mean) - mean - gammaln(observed + 1)
        return xp.where(observed < 0, -np.inf, out) # A count cannot be negative
    elif isinstance(dist, ss.nbinom):
        n = pars['n']
        out = gammaln(observed + n) - gammaln(n) - gammaln(observed + 1) + n*xp.log(n/(n + mean)) + observed*xp.log(mean/(n + mean))
        return xp.where(observed < 0, -np.inf, out)
    elif isinstance(dist, ss.binom): # The positives among n, with the model's value as the probability
        n = pars['n']
        obs = np.asarray(observed) if isinstance(observed, (np.ndarray, list, tuple, int, float)) else None # Data, not a JAX value
        if obs is not None and np.any(np.isfinite(obs) & (obs % 1 != 0)):
            errormsg = f'ss.binom(n=...) as a likelihood takes counts, the positives among n, but the data include {obs[np.isfinite(obs) & (obs % 1 != 0)][0]:n}; for fractions, give the fraction times n'
            raise ValueError(errormsg)
        p = xp.clip(model, 1e-12, 1 - 1e-12)
        out = gammaln(n + 1) - gammaln(observed + 1) - gammaln(n - observed + 1) + observed*xp.log(p) + (n - observed)*xp.log1p(-p)
        return xp.where((observed < 0) | (observed > n), -np.inf, out)
    elif isinstance(dist, ss.bernoulli): # Whether something happened, with the model's value as its probability
        p = xp.clip(model, 1e-12, 1 - 1e-12)
        return observed*xp.log(p) + (1 - observed)*xp.log1p(-p)
    elif isinstance(dist, ss.normal):
        if sc.isnumber(pars.get('mean', 0)) and pars.get('mean', 0) != 0:
            errormsg = f'A normal likelihood is centered on the model\'s value, so it takes std= only, not mean={pars["mean"]}'
            raise ValueError(errormsg)
        return norm.logpdf(observed, model, pars['std'])
    elif isinstance(dist, ss.lognormal): # The log of the value is normal, with the model's value as the mean
        sigma2 = log_variance(dist, pars, mean, xp)
        logobs = np.log(np.where(observed > 0, observed, 1.0))
        return xp.where(observed > 0, norm.logpdf(logobs, xp.log(mean) - sigma2/2, xp.sqrt(sigma2)) - logobs, -np.inf)
    errormsg = f'{type(dist).__name__} cannot be used as a likelihood; use {lik_choices} (or log_std=...)'
    raise TypeError(errormsg)


def log_variance(dist, pars, mean, xp=np):
    """ The variance of the log of a lognormal likelihood: given as `log_std=`, or worked out from `std=` and the mean """
    return pars['log_std']**2 if dist.log_form else xp.log1p(pars['std']**2/mean**2)


def draw(dist, model, rng):
    """
    Values drawn from a likelihood, with the model's values as its mean, as `logpdf()` reads them: what `sim.to_synthetic_data(noise=)` draws

    Args:
        dist (`ss.Dist`): the likelihood (see `logpdf()`)
        model (array): the model's values
        rng (`np.random.Generator`): the random numbers
    """
    pars = par_values(dist)
    mean = np.maximum(model, 0)
    if isinstance(dist, (ss.binom, ss.bernoulli)) and np.any((np.asarray(model) < 0) | (np.asarray(model) > 1)):
        errormsg = f'ss.{type(dist).__name__}() draws with the model\'s value as a probability, but the values go up to {np.max(model):n}: use it for a fraction, such as a prevalence, and ss.poisson() or ss.nbinom() for a count'
        raise ValueError(errormsg)
    if isinstance(dist, ss.poisson):
        return rng.poisson(mean)
    elif isinstance(dist, ss.nbinom): # With n as the dispersion: a variance of mean + mean²/n
        return rng.negative_binomial(pars['n'], pars['n']/(pars['n'] + mean))
    elif isinstance(dist, ss.binom):
        return rng.binomial(pars['n'], model)
    elif isinstance(dist, ss.bernoulli):
        return (rng.random(np.shape(model)) < model).astype(float)
    elif isinstance(dist, ss.normal):
        return rng.normal(model, pars['std'])
    elif isinstance(dist, ss.lognormal):
        sigma2 = log_variance(dist, pars, np.maximum(mean, 1e-9))
        return rng.lognormal(np.log(np.maximum(mean, 1e-9)) - sigma2/2, np.sqrt(sigma2))
    errormsg = f'{type(dist).__name__} is not a likelihood to draw data from; use {lik_choices}; for other noise, give noise=None and add your own to the values, e.g. data["cases"] = np.random.default_rng(1).gamma(10, data["cases"]/10)'
    raise TypeError(errormsg)


def loglik(sim, data=None, likelihood=None, weights=None, by_series=False):
    """
    The log-likelihood of a sim's data (larger is better): the sum over the series, which are treated as independent

    Args:
        sim (`ss.Sim`): a sim that has been run
        data (df): the data, if not the sim's
        likelihood (`ss.Dist`/dict/func): the likelihood of every series (e.g. `ss.poisson()`), or of each by name (e.g. `dict(cases=ss.poisson())`), if not declared on its outcome; or a function of the sim that returns its log-likelihood
        weights (dict): a multiplier on each series' log-likelihood (default 1)
        by_series (bool): return a dict of the log-likelihood of each series instead of the total
    """
    if of_sim(likelihood):
        if data is not None or weights or by_series:
            raise ValueError('The likelihood is a function of the sim, which reads its own data and gives one number, so data=, weights=, and by_series= do not apply to it')
        return float(likelihood(sim))
    liks = likelihoods(sim, data, likelihood)
    out = sc.obj()
    for col,(expected,model) in compare(sim, data).items():
        if liks[col] is None:
            errormsg = f'The data series "{col}" has no likelihood; declare one on its outcome (ss.outcome(..., likelihood=ss.poisson())) or pass likelihood={{\'{col}\': ...}}, or likelihood=ss.poisson() for every series'
            raise ValueError(errormsg)
        out[col] = series_weight(weights, col)*logpdf(liks[col], expected, model).sum()
    return out if by_series else float(sum(out.values()))


def impossible_row(sim, likelihood=None):
    """ For a fit that cannot start: the first row of the data that its likelihood says cannot happen, and why """
    liks = likelihoods(sim, likelihood=likelihood)
    for col,(expected,model) in compare(sim).items():
        bad = np.flatnonzero(~np.isfinite(logpdf(liks[col], expected, model)))
        if len(bad):
            i = bad[0]
            obs, mod, lik = expected[i], model[i], liks[col]
            name = f'ss.{type(lik).__name__}()' if isinstance(lik, ss.Dist) else getattr(lik, '__name__', 'its likelihood')
            when = sim.data.index[lineup(sim)[col][2][i]]
            if obs < 0:
                why = 'a count cannot be negative'
            elif obs == 0 and isinstance(lik, ss.lognormal):
                why = 'a lognormal is for positive values only'
            else:
                why = f'the model gives {mod:n} there'
            return f', since the data on {col} at {when} is {obs:n}, which {name} cannot give ({why}); check that row of the data, or choose another likelihood'
    return '; check the data and the likelihoods'


def freeze_prior(par):
    """ A parameter's prior as SciPy's frozen distribution, for its density (None if it has no prior, or a uniform one, which `logprior()` handles itself) """
    prior = par.prior
    if prior is None or isinstance(prior, ss.uniform):
        return None
    frozen = sc.dcp(prior).init(force=True).dist # A copy, since initializing it changes it; costly (it copies what the prior refers to), so done once per fit (see Problem.frozen)
    if frozen is None:
        errormsg = f'The prior of "{par.name}" ({type(prior).__name__}) has no density to use; use e.g. ss.normal(), ss.lognormal(), ss.gamma(), ss.beta_dist(), or ss.uniform()'
        raise TypeError(errormsg)
    return frozen


def logprior(par, x, xp=np, frozen=None):
    """
    The log-density of a parameter's prior at a value: its `prior=` if it has one, else uniform over its bounds

    With `xp` as `jax.numpy`, in JAX (for the log-density in JAX), which covers normal, lognormal, gamma, beta, exponential, and uniform priors.
    `frozen` is the prior from `freeze_prior()`, if made already (it is costly to make, so a fit makes it once).
    """
    prior = par.prior
    low, high = [b.value if isinstance(b, ss.TimePar) else b for b in par.bounds] # Uniform over the bounds is a constant, so the unit of typed bounds does not matter
    if prior is None:
        return -np.log(high - low)
    stats = sps if xp is np else ss.solvers.backends.jax.jax().scipy.stats
    if isinstance(prior, ss.uniform):
        return stats.uniform.logpdf(x, prior.pars.low, prior.pars.high - prior.pars.low)
    if frozen is None:
        frozen = freeze_prior(par)
    if xp is np:
        return frozen.logpdf(x)
    name = getattr(getattr(frozen, 'dist', None), 'name', None) # In JAX: SciPy's distribution, by name
    kw = dict(loc=0.0, scale=1.0) | frozen.kwds
    args = frozen.args
    if name == 'norm':
        return stats.norm.logpdf(x, kw['loc'], kw['scale'])
    elif name == 'lognorm':
        s = args[0] if args else kw['s']
        return stats.norm.logpdf(xp.log(x - kw['loc']), xp.log(kw['scale']), s) - xp.log(x - kw['loc'])
    elif name == 'gamma':
        a = args[0] if args else kw['a']
        return stats.gamma.logpdf(x, a, kw['loc'], kw['scale'])
    elif name == 'beta':
        a, b = args if args else (kw['a'], kw['b'])
        return stats.beta.logpdf(x, a, b, kw['loc'], kw['scale'])
    elif name == 'expon':
        return stats.expon.logpdf(x, kw['loc'], kw['scale'])
    raise ss.solvers.backends.jax.Unsupported(f'the prior of "{par.name}" ({type(prior).__name__})')


class ParticleFilter(sc.prettyobj):
    """
    An estimate of the likelihood of a stochastic sim's data, from a bootstrap particle filter (see `sim.fit()` with `method='pmcmc'`)

    Many runs of the sim (the particles, `ss.solvers.Particles`) go forward together. At each data point, each is
    weighted by the likelihood of the data given its results, and when the weights become uneven, the runs are
    drawn again in proportion to them. The product over the data of the mean weight is an unbiased estimate of
    the likelihood (Andrieu, Doucet & Holenstein 2010), which is what particle MCMC needs.

    Each declared disease is filtered on its own, since the diseases of a sim that the kernels run
    whole do not affect each other, except those tracked jointly (see `ss.solvers.JointStates`), which are
    filtered together, as the runs of their program. An outcome is compared with the data as its expected number
    (rather than drawn, as a run of the sim draws it), as the likelihood would compare it.

    After each call, `path` is one run drawn from the filter: a particle at the last data point, drawn by its weight,
    and the particles it was copied from back to the start, as particle MCMC keeps with each draw (see `Fit.trajectories`). For each disease filtered (or diseases tracked jointly, by the first's name), it has the time point after the last
    step that its data read, `ti`; the compartments there, `y`; and, by disease, how many were in each state (`stocks`) and the flow along each
    transition (`flows`) at each time point before it (totals over the groups), as `ss.solvers.Compartmental.run_many()` takes them to continue the run.

    Each particle has random numbers of its own, so the particles are shared between threads
    (see `ss.options.threads`; one in the workers of `ss.parallel()` and of a calibration), and the
    estimate does not depend on how many there are.

    Args:
        sim (`ss.Sim`): the sim (initialized if it is not); it is restarted with each set of values before the filter is called
        likelihood (dict): the likelihood of each data series, if not declared on its outcome
        weights (dict): a multiplier on each series' log-likelihood (default 1)
    """
    def __init__(self, sim, likelihood=None, weights=None):
        if not sim.initialized:
            sim.init()
        liks = likelihoods(sim, likelihood=likelihood)
        missing = [col for col,lik in liks.items() if lik is None]
        why = self.reason(sim) or (f'the data series {sc.strjoin(missing)} have no likelihood' if missing else None)
        if why:
            errormsg = f'The particle filter cannot run this sim, since {why}; use method="optuna" instead'
            raise ValueError(errormsg)
        self.sim = sim
        mods = list(sim.declared)
        self.series = data_series(sim, liks, weights)
        for s in self.series:
            engine = mods[s.j].engine
            s.spans = [(np.flatnonzero(w).min(initial=len(w)) if w.any() else 0, np.flatnonzero(w).max(initial=0) + 1) for w in s.W] # The steps that each data point is worked out from
            s.read = self.reader(engine, s.name)
        self.engines = {j:mods[j].engine for j in sorted({s.j for s in self.series})}
        self.path = None
        return

    @staticmethod
    def reason(sim):
        """ Why the particle filter cannot run a sim (apart from any data series without a likelihood), if it cannot; the sim is initialized if it is not, as for `ss.solvers.why_not()` """
        if not sim.initialized: # The answer depends on what it is built into
            sim.init()
        if not sim.declared: # Labelled solver="ode", though its modules may draw at random
            return 'its modules are written as code, and the particle filter runs a declared model\'s compartments'
        elif not isinstance(sim.solver, (ss.solvers.binomial, ss.solvers.gillespie, ss.solvers.tau)):
            return f'it has solver="{sim.solver}", not a stochastic compartmental one'
        elif sim._compiled_reason() is not None:
            return f'it is not run whole, in one compiled call ({sim._compiled_reason()})'
        elif sim.data is None:
            return 'it has no data'
        for col in sim.data.columns:
            base, dims = parse_column(col)
            res = match_name(sim, base)
            mods = [mod for mod in sim.declared if mod.results.get(res.name) is res]
            if not mods:
                return f'the data series "{col}" is not a result of a declared disease'
            if dims and ParticleFilter.reader(mods[0].engine, res.name) is None:
                return f'the data series "{col}" is a stratum of "{res.name}", which is not a state or a transition'
        return None

    @staticmethod
    def reader(engine, name):
        """ Where a result is in the stocks or flows of a run, if it is read straight from them: ('stocks' or 'flows', indices to sum) """
        graph = engine.graph
        if name in graph.states:
            return 'stocks', [list(graph.states).index(name)]
        flows = engine.tr_index | engine.transfer_index
        if name in flows:
            return 'flows', [flows[name]]
        return None

    @staticmethod
    def reach(engine, name):
        """ For a result worked out from the others: how many steps before a time point its value there depends on the run, or None if on the whole run before it """
        outcomes = engine.outcomes
        if name in engine.graph.exprs or name == 'prevalence': # Of the stocks and flows at the time point
            return 0
        elif name not in outcomes: # E.g. the number in an outcome, which depends on how long people have stayed in it
            return None
        info = outcomes[name]
        reaches = [ParticleFilter.reach(engine, key) if key in outcomes else 0 for key,weight in info.sources]
        if None in reaches:
            return None
        return len(info.kernel) - 1 + max(reaches) # Its delay, after those of the outcomes it is worked out from

    @staticmethod
    def sources(engine, name):
        """ An outcome, and the outcomes it is worked out from """
        return {name}.union(*[ParticleFilter.sources(engine, key) for key,weight in engine.outcomes[name].sources if key in engine.outcomes])

    def simulate(self, n, rand_seed=None):
        """ What the model gives at every data point (in the order of `ss.fitting.compare()`) in `n` runs that do not follow the data, for the sim as it was last restarted: runs by data points """
        if self.sim.t.ti != 0:
            self.sim.restart()
        rng = np.random.default_rng(rand_seed)
        out = {}
        for js,joint,first in self.programs():
            series = [s for s in self.series if s.j in js]
            runs = ss.solvers.Particles(first, n, rng, by_group=any(s.keep is not None for s in series))
            runs.advance(max(hi for s in series for lo,hi in s.spans))
            view = self.viewer(joint, any(s.keep is not None for s in series))
            for s in series:
                s.back = None # Work each out from the whole run
                out[s.col] = np.stack([self.model_value(s, i, runs.stocks, runs.flows, view, runs.npts) for i in range(len(s.expected))], axis=1)
            runs.restore()
        return np.concatenate([out[s.col] for s in self.series], axis=1)

    def programs(self):
        """ What is filtered together: the positions of the diseases, their joint states (or None), and what runs them """
        out = []
        for j,engine in self.engines.items():
            joint = engine.joint
            js = [j] if joint is None else [i for i,e in self.engines.items() if e.joint is joint]
            if j == min(js): # Once for the diseases tracked jointly
                out.append((js, joint, engine if joint is None else joint))
        return out

    def viewer(self, joint, by_group):
        """ A function that gives the stocks and flows of a disease, as its engine has them """
        def view(j, arrays):
            if joint is None:
                return arrays
            k = joint.engines.index(self.engines[j])
            return (joint.engine_stocks(k, arrays[0], by_group), joint.engine_flows(k, arrays[1], by_group))
        return view

    def derive(self, s, stocks, flows):
        """ The values of a result worked out from the others, at the steps given: an outcome from the flows (and just the outcomes it needs), or anything else as a run works it out """
        engine = self.engines[s.j]
        if s.name in engine.outcomes and flows.shape[-1] == 1:
            new = sc.obj({name:flows[:, :, ind, 0] for name,ind in engine.tr_index.items()})
            return engine.derived_outcomes(new, expected=True, names=self.sources(engine, s.name))[s.name]
        return engine.collect(stocks, flows, expected=True)[s.name]

    def __call__(self, n_particles=100, rand_seed=None, swarm=None):
        """
        The estimate of the log-likelihood, for the sim as it was last restarted (a sim already run is restarted first, with the same values)

        Args:
            n_particles (int): the number of particles
            rand_seed (int): the random seed
            swarm (`Swarm`): for IF2, each particle's parameter values, which are perturbed before each data point (and at the start), and drawn again with the particles
        """
        if self.sim.t.ti != 0: # A sim already run (or stepped) holds its state at the end, from which the particles would start: back to its start, with the same values, as sim.run() does
            self.sim.restart()
        mods = list(self.sim.declared)
        for s in self.series: # How far back each data point reaches, which a fitted delay changes (see reach())
            s.back = 0 if s.read is not None else self.reach(mods[s.j].engine, s.name)
        rng = np.random.default_rng(rand_seed)
        total = 0.0
        self.path = None if swarm is not None else sc.obj()
        for js,joint,first in self.programs():
            total += self.filter(js, n_particles, rng, joint=joint, swarm=swarm)
        return total

    def filter(self, js, n, rng, joint=None, swarm=None):
        """ The estimate of the log-likelihood of the data of one disease (or of the diseases of joint states, run by its program) """
        series = [s for s in self.series if s.j in js]
        by_group = any(s.keep is not None for s in series)
        view = self.viewer(joint, by_group)
        runs = ss.solvers.Particles(self.engines[js[0]] if joint is None else joint, n, rng, by_group=by_group)
        resampled = [] # The particles picked at each resampling, and the first step they keep
        npts = runs.npts
        order, points, last, needed = self.schedule(series, npts)

        tables = fracs = None # The engine's own, the same for every particle (unless each has its own, for IF2)
        if swarm is not None:
            swarm.perturb(rng)
        logw = np.full(n, -np.log(n)) # The normalized log-weight of each particle
        total = 0.0
        row0 = 0
        for k,row in enumerate(order):
            if swarm is not None: # The rows of the tables (of those that vary in time) for the steps to this data point
                swarm.perturb(rng)
                row0 = runs.done
                tables = swarm.tables(rows=slice(row0, max(last[k] + 1, runs.done)))
                fracs = swarm.fracs() if swarm.moving else None
            runs.advance(last[k] + 1, tables, fracs, row0) # Through the step from the last time point the point reads, whose stock is at its start and flow over it
            obs = np.zeros(n)
            for s,i in points[row]:
                obs += s.weight*logpdf(s.lik, s.expected[i], self.model_value(s, i, runs.stocks, runs.flows, view, npts))
            obs = np.where(np.isnan(obs), -np.inf, obs)
            logjoint = logw + obs
            top = logjoint.max()
            if not np.isfinite(top) and swarm is not None: # For IF2, a data point that no run can give is skipped (as camdl does), rather than ending the pass
                continue
            elif not np.isfinite(top): # No run can give this data
                runs.restore()
                self.path = None
                return -np.inf
            norm = top + np.log(np.exp(logjoint - top).sum())
            total += norm
            logw = logjoint - norm
            weights = np.exp(logw)
            if (1/(weights**2).sum() < n/2 and k < len(order) - 1) or swarm is not None: # Too uneven (or for IF2, always): draw the runs again (systematically), and keep the steps that are still needed
                cum = np.cumsum(weights)
                picks = np.minimum(np.searchsorted(cum, (rng.random() + np.arange(n))/n*cum[-1]), n - 1)
                runs.select(picks, keep=needed[k])
                resampled.append((picks, needed[k]))
                if swarm is not None:
                    swarm.resample(picks)
                logw = np.full(n, -np.log(n))
        runs.restore()
        if self.path is not None:
            self.keep_path(js, runs, rng.choice(n, p=np.exp(logw)/np.exp(logw).sum()), resampled, joint, by_group)
        return total

    @staticmethod
    def schedule(series, npts):
        """
        The data points of some series in order: the rows of the data, and the series and positions read at each; for each point, the
        last step it needs (or any point before it needs), and the earliest step of the runs that the points after it read (`npts` for the last)
        """
        points = sc.ddict(list)
        for s in series:
            for i,row in enumerate(s.rows):
                points[row].append((s, i))
        order = sorted(points)
        last = np.maximum.accumulate([max(s.spans[i][1] - 1 for s,i in points[row]) for row in order])
        first = [min(max(s.spans[i][0] - s.back, 0) if s.back is not None else 0 for s,i in points[row]) for row in order]
        needed = np.append(np.minimum.accumulate(first[::-1])[::-1][1:], npts)
        return order, points, last, needed

    def model_value(self, s, i, stocks, flows, view, npts):
        """ Each particle's value of the result of series s at its data point i, as the data are compared with it, from the runs' stocks and flows (`view` gives a disease's own) """
        lo, hi = s.spans[i]
        if s.read is None: # A result worked out from the others, from the steps it depends on (or the whole run)
            start = max(lo - s.back, 0) if s.back is not None else 0
            end = hi if s.back is not None else npts
            vals = self.derive(s, *view(s.j, (stocks[:, start:end], flows[:, start:end])))[:, lo-start:hi-start]
        else:
            kind, inds = s.read
            arr = view(s.j, (stocks[:, lo:hi], flows[:, lo:hi]))[0 if kind == 'stocks' else 1][:, :, inds, :].sum(axis=2)
            vals = (arr*s.keep).sum(axis=-1) if s.keep is not None else arr.sum(axis=-1)
        return vals @ s.W[i, lo:hi]

    def keep_path(self, js, runs, b, resampled, joint=None, by_group=False):
        """
        Keep the run of particle `b` in `path`: its stocks and flows, by tracing the particles it was copied from at each
        resampling back to the start, and its compartments now. At a resampling, the runs keep the steps from `keep` on
        (which only grows), so a particle's own steps are those from the `keep` of the last resampling before it, to that of the next
        """
        stocks, flows = np.empty(runs.stocks.shape[1:]), np.empty(runs.flows.shape[1:])
        end = runs.done
        y = runs.ys[b].copy()
        for picks,keep in reversed(resampled):
            stocks[keep:end], flows[keep:end] = runs.stocks[b, keep:end], runs.flows[b, keep:end]
            end = min(end, keep)
            b = picks[b]
        stocks[:end], flows[:end] = runs.stocks[b, :end], runs.flows[b, :end]
        stocks, flows = stocks[:runs.done], flows[:runs.done]
        path = sc.obj(ti=runs.done, y=y, stocks=sc.obj(), flows=sc.obj())
        for k,engine in enumerate([self.engines[js[0]]] if joint is None else joint.engines): # Every disease the run has, including those of joint states with no data
            s, f = (stocks, flows) if joint is None else (joint.engine_stocks(k, stocks, by_group), joint.engine_flows(k, flows, by_group))
            path.stocks[engine.mod.name], path.flows[engine.mod.name] = s.sum(axis=-1), f.sum(axis=-1) # The totals, by time point and state (or flow)
        self.path[owner_name(self.engines[js[0]])] = path # By the module that runs the compartments, as ss.parallel() runs them
        return


def owner(engine):
    """ What runs an engine's compartments: its joint states, if it has them, else the engine itself """
    return engine.joint if engine.joint is not None else engine


def owner_name(engine):
    """ The name that the run of an engine's compartments is kept by: its module's, or for joint states, the first disease's """
    return engine.mod.name if engine.joint is None else engine.joint.names[0]


def data_series(sim, liks, weights):
    """
    Each data series of a sim, as an `sc.obj`: its column (`col`); the position in `sim.declared` of the module whose result it is
    (`j`, None if none); the result's name; the groups of its stratum (`keep`); what `ss.results.lineup()` gives for it (`W`,
    `expected`, `rows`); and its likelihood and weight
    """
    lined = lineup(sim)
    out = []
    for col in sim.data.columns:
        base, dims = parse_column(col)
        res = match_name(sim, base)
        owners = [j for j,mod in enumerate(sim.declared) if mod.results.get(res.name) is res] # By the result itself, since its module is a label
        W, expected, rows = lined[col]
        out.append(sc.obj(col=col, j=owners[0] if owners else None, name=res.name, keep=stratum_mask(sim, dims), W=W, expected=expected, rows=rows, lik=liks[col], weight=series_weight(weights, col)))
    return out


def stratum_mask(sim, dims):
    """ Which groups (1 or 0) are in the stratum of a data column, from its dimensions (see `ss.results.parse_column()`); None for everyone """
    if not dims:
        return None
    keep = np.ones(sim.groups.n_groups)
    for dim,level in column_levels(sim, dims).items():
        d = sim.groups.dim_index(dim)
        keep = keep*(sim.groups.group_levels[:, d] == sim.groups.strats[d].index(level))
    return keep


def data_end(sim):
    """ The time point after the last step that the data read (as `ss.fitting.ParticleFilter`'s runs end), where a run kept with a draw ends, so that a projection's scenarios differ after the data rather than after the sim's stop """
    return max(int(np.flatnonzero(np.any(W != 0, axis=0)).max(initial=-1)) + 1 for W,_,_ in lineup(sim).values())


def run_kept(sim, end):
    """
    Run a sim taken whole, in one compiled call (restarted), and keep its run up to time point `end` (see `data_end()`), as `ss.fitting.ParticleFilter`
    keeps the run it draws (see `path` there), to continue from there: the run is taken in two parts, the same as one, with the
    compartments of each engine or joint states at `end` between them
    """
    ys = {}
    engines = [mod.engine for mod in sim.declared]
    if 0 < end < sim.t.npts and all(e.joint is None and e.rows is None for e in engines): # The kernels take the run whole, in two parts, keeping the compartments where the first ends (much faster than a step at a time)
        for engine in engines:
            engine.keep_at, engine.kept_y = end, None
        try:
            sim.run()
        finally:
            for engine in engines:
                engine.keep_at = None
        ys = {e.mod.name:e.kept_y for e in engines}
        if any(y is None for y in ys.values()):
            errormsg = f'run_kept() needs a run taken whole, in one compiled call, but {sc.strjoin(k for k,y in ys.items() if y is None)} was run a step at a time'
            raise RuntimeError(errormsg)
    else:
        if 0 < end < sim.t.npts: # A step at a time up to end, for joint states or results by group kept every few steps
            sim.run(until=sim.t.timevec[end - 1]) # Through the step from end-1, so the compartments are those at end
            for mod in sim.declared:
                ys.setdefault(owner_name(mod.engine), np.array(owner(mod.engine).y))
        sim.run()
    out = sc.obj()
    for mod in sim.declared:
        engine = mod.engine
        key = owner_name(engine)
        ti = end if key in ys else mod.t.npts
        if key not in out:
            out[key] = sc.obj(ti=ti, y=ys.get(key, np.array(owner(engine).y)), stocks=sc.obj(), flows=sc.obj())
        res = mod.results
        flows = np.zeros((mod.t.npts, engine.n_trans + len(engine.movers))) # Movement between places is not a result, nor needed for the others
        for name,ind in (engine.tr_index | engine.transfer_index).items():
            flows[:, ind] = (res[name] if name in res else engine.held_flows[name]).values # Births and deaths of everyone are kept by the engine once the run is done (see ss.solvers.hold_flows())
        out[key].stocks[mod.name] = np.array([res[name].values for name in engine.graph.states], dtype=float).T[:ti]
        out[key].flows[mod.name] = flows[:ti]
    return sim, out


class Swarm(sc.prettyobj):
    """
    The parameter values of each particle of IF2, iterated filtering, and the rates of the run that they give (see `sim.fit()` with method='if2')

    Each particle carries values of its own, on the unbounded scale that the fit searches on, which a
    random walk perturbs at the start of each pass of the filter and before each data point, by steps that
    shrink geometrically, to `cooling` of their first size after 50 passes (as pomp's `mif2()` and camdl
    do; Ionides et al. 2015). The rates are worked out from each particle's values by the model's own
    expressions, so the kernels run each particle with its own, and they are checked against the sim's own.

    Args:
        sim (`ss.Sim`): the sim, initialized, with the data of one declared disease
        fitted (dict): the fitted parameters, by name
        set_pars (func): restarts the sim with an array of values
        to_x (func): gives the values (an array, or particles by values) from the search scale, and their places between the bounds
        z0 (array): the values the sim is restarted with now, on the search scale
        sd (float): the first size of a step of the random walk, on the search scale
        cooling (float): the fraction of the first size that a step has after 50 passes
        n_points (int): the data points in a pass
    """
    def __init__(self, sim, fitted, set_pars, to_x, z0, sd=0.05, cooling=0.5, n_points=1):
        self.sim = sim
        self.fitted = list(fitted.values())
        self.names = list(fitted.keys())
        self.to_x = to_x
        self.sd = sd
        self.factor = cooling**(1/(50*(1 + n_points))) # Each pass perturbs the values at the start and before each data point
        self.steps = 0
        self.z = None
        mods = [mod for mod in sim.declared if mod.engine.joint is None]
        engines = {id(mod.engine):mod.engine for mod in sim.declared}
        if len(engines) != 1 or not mods:
            errormsg = 'IF2 fits a sim with one declared disease (not tracked jointly with another); use method="pmcmc"'
            raise ValueError(errormsg)
        self.engine = engine = mods[0].engine
        self.index, modified = ss.fitting.gradients.fitted_index(self.names, self.fitted, [engine.mod], sim) # The parameter objects that stand for each fitted value, as in ss.fitting.gradients.Density
        if modified:
            errormsg = f'IF2 cannot fit "{modified[0]}", which a modifier changes; use method="pmcmc"'
            raise ValueError(errormsg)
        self.consts = {k:self.index[id(par)] for k,par in enumerate(engine.prog_pars) if id(par) in self.index}
        try: # The flows whose rate is worked out from fitted values alone, as in ss.fitting.gradients.Density
            flows = ss.fitting.gradients.rate_flows(engine, lambda leaf: id(leaf) in self.index)
        except ss.solvers.backends.jax.Unsupported as E:
            raise ValueError(f'IF2 cannot fit {E}; use method="pmcmc"') from E
        self.flows = [(f, flow, dw, np.broadcast_to(engine.flow_mult(flow), (engine.n_groups,)).astype(float)) for f,flow,dw in flows]

        # Each fitted value must set the rates of the run, or the time fraction between places, and nothing else: the rest is the same for every particle
        self.x0 = x0 = to_x(z0)[0]
        set_pars(x0)
        base = ss.solvers.backends.jax.capture(engine, compact=False).X
        self.base = [base[key] for key in ss.solvers.backends.jax.table_fields]
        self.sh0 = base['sh_val'] # The time fraction at x0, and its change with each value (see fracs())
        self.sh_slopes = np.zeros((len(self.names), len(self.sh0)))
        self.moving = False
        for i,name in enumerate(self.names):
            x = to_x(z0 + 0.5*np.eye(len(z0))[i])[0] # Another value of this one
            set_pars(x)
            X = ss.solvers.backends.jax.capture(engine, compact=False).X
            changed = [key for key in X if not np.array_equal(X[key], base[key])]
            others = [key for key in changed if key not in ['fixed', 'consts', 'sh_val']]
            if others or not changed:
                why = f'it sets {sc.strjoin(others)} of the run, not only its rates' if others else 'it is not a parameter of the rates of the run (e.g. it is one of how the data are observed)'
                errormsg = f'IF2 cannot fit "{name}" yet, since {why}; fit it with method="pmcmc", or fix it'
                raise ValueError(errormsg)
            got = self.tables(x[None])
            if not all(np.allclose(g[0], X[key], rtol=1e-9, atol=1e-12) for g,key in zip(got, ss.solvers.backends.jax.table_fields)):
                errormsg = f'IF2 cannot fit "{name}" yet, since the rates worked out from it differ from the sim\'s own; fit it with method="pmcmc"'
                raise ValueError(errormsg)
            if 'sh_val' in changed: # The movement between places, worked out for each particle from a straight line (as away= gives), which a third value checks
                self.sh_slopes[i] = (X['sh_val'] - self.sh0)/(x[i] - x0[i])
                self.moving = True
                x = to_x(z0 - 0.5*np.eye(len(z0))[i])[0]
                set_pars(x)
                if not np.allclose(self.fracs(x[None])[0], ss.solvers.backends.jax.capture(engine).X['sh_val'], rtol=1e-9, atol=1e-12):
                    errormsg = f'IF2 cannot fit "{name}" yet, since the movement between places does not change in proportion to it (as away= does); fit it with method="pmcmc", or fix it'
                    raise ValueError(errormsg)
        set_pars(x0)
        return

    def fracs(self, x=None):
        """ The time fraction between places of every particle, as `ss.solvers.numba.compartmental.advance()` takes it (particles by entries; default, the swarm's) """
        x = self.to_x(self.z)[0] if x is None else x
        return np.ascontiguousarray(self.sh0 + (x - self.x0) @ self.sh_slopes)

    def convert(self, i, val):
        """ A fitted value as the engine uses it: in the sim's unit, as `ss.fitting.gradients.Density.convert()` """
        return ss.fitting.gradients.convert_fitted(self.fitted[i].raw, val, self.sim.unit_base)

    def start(self, z, n):
        """ Start every one of n particles at the same values (on the search scale) """
        self.z = np.tile(np.asarray(z, dtype=float), (n, 1))
        self.steps = 0
        return

    def perturb(self, rng):
        """ A step of the random walk for every particle """
        self.z = self.z + rng.normal(size=self.z.shape)*self.sd*self.factor**self.steps
        self.steps += 1
        return

    def resample(self, picks):
        """ The values of the particles drawn again """
        self.z = self.z[picks]
        return

    def estimate(self):
        """ The values at the middle of the swarm (its mean on the search scale, as pomp's `coef()` of a `mif2()` fit) """
        return self.to_x(self.z.mean(axis=0))[0]

    def tables(self, x=None, rows=slice(None)):
        """ The parts of the program that vary in time, as `ss.solvers.numba.compartmental.advance()` takes them: for every particle, with its own values (particles by values; default, the swarm's), at some rows (of those that vary in time) """
        x = self.to_x(self.z)[0] if x is None else x
        n = len(x)
        ctx = ParticleCtx(self, self.engine, x.T[:, :, None, None], rows) # Each value as particles by 1 by 1, so a value by row and group broadcasts
        out = [(table[rows] if len(table) > 1 else table)[None] for table in self.base]
        if self.flows:
            out[0] = np.repeat(out[0], n, axis=0)
            for f,flow,dw,mult in self.flows:
                out[0][:, :, f, :] = ss.fitting.gradients.fixed_rate(flow, dw, ctx)*mult
        if self.consts:
            out[2] = np.repeat(out[2], n, axis=0)
            for k,i in self.consts.items():
                out[2][:, :, k, :] = self.convert(i, x[:, i])[:, None, None]
        return out


class ParticleCtx(Context):
    """ The context for the rates of each particle of IF2: the fitted values as arrays over the particles, the others as the engine has them (a value that varies in time, at some rows of the tables) """
    def __init__(self, swarm, engine, x, rows):
        self.density = swarm
        self.engine = engine
        self.x = x
        self.rows = rows
        self.n = None
        self.series = True
        self.xp = np
        return

    def value(self, p):
        i = self.density.index.get(id(p))
        if i is not None: # A fitted value, one for each particle
            return self.density.convert(i, self.x[i])
        kept = self.engine.series.get((id(p), 0.5)) # Any other value, as the engine has it: one that varies in time at the rows asked for (at the middle of each step: see ss.solvers.Compartmental.time_series())
        return kept[1][self.rows] if kept is not None else self.engine.value(p)


loss_names = ['nae', 'rmse'] # The losses that mismatch() knows


def check_loss(loss):
    """ Raise an error for a loss that is not known (rather than using the default in its place) """
    if loss is not None and not callable(loss) and loss not in loss_names:
        errormsg = f'Unknown loss="{loss}"; the choices are {sc.strjoin(loss_names)}, or a function of the sim that returns a number'
        raise ValueError(errormsg)
    return
