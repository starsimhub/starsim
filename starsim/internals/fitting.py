"""
Fitting sims to data: likelihoods, particle filters, samplers, and what `sim.fit()` runs

These exist so that a model can be fitted, with its uncertainty, in the same way whichever solver runs it. Parameters are chosen by giving them bounds (`ss.par`), in declared modules or in the parameters of modules written as code. Some methods are for some solvers only: gradients come from JAX, and particle filters need a stochastic compartmental solver.

Imported when it is first used (by `ss.fitting.X`, `sim.fit()`, or `sim.sensitivity_analysis()`), not by `import starsim`.

Used with: agents and compartments; declared and coded modules
"""
import os
import inspect
import sys
import tempfile
import warnings
import functools
import itertools
import importlib.util
import numpy as np
import pandas as pd
import scipy.stats as sps
import scipy.special as spsp
import scipy.fft as spfft
import sciris as sc
import starsim as ss
from . import ridges
from ..results import compare, lineup, match_column, match_name, parse_column, column_levels, flow_at_data

__all__ = ['method', 'mismatch', 'loglik', 'prior_draws', 'sensitivity', 'likelihood_profile', 'compare_models', 'split_data', 'diagnose', 'fit_stages',
           'abc_smc', 'smc', 'pmmh', 'nuts', 'Fit', 'maximize', 'minimize', 'Optimization', 'ModelComparison', 'ParticleFilter', 'Swarm']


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


def lik_pars(lik):
    """ The parameters of a likelihood: a distribution's, or none for a function """
    return lik.pars if isinstance(lik, ss.Dist) else {}


def par_values(dist):
    """ The current values of a distribution's parameters (an `ss.par` as its value) """
    return {key:(val.raw if isinstance(val, ss.par) else val) for key,val in dist.pars.items()}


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
        xp (module): the array namespace: NumPy, or `jax.numpy` for the log-density in JAX (see `ss.internals.gradients.Density`)
        pars (dict): the distribution's parameters, if not their current values (the log-density in JAX gives those that are fitted as JAX values)
    """
    if not isinstance(dist, ss.Dist):
        if not callable(dist):
            errormsg = f'A likelihood is a distribution (e.g. ss.poisson()) or a function fn(observed, model) returning the log-likelihood of each value, not {type(dist).__name__}'
            raise TypeError(errormsg)
        if xp is not np:
            raise ss.internals.gradients.Unsupported(f'the likelihood {getattr(dist, "__name__", "")}(), a function')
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
    jsp = None if xp is np else ss.internals.gradients.jax().scipy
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
        likelihood (`ss.Dist`/dict): the likelihood of every series (e.g. `ss.poisson()`), or of each by name (e.g. `dict(cases=ss.poisson())`), if not declared on its outcome
        weights (dict): a multiplier on each series' log-likelihood (default 1)
        by_series (bool): return a dict of the log-likelihood of each series instead of the total
    """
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
    stats = sps if xp is np else ss.internals.gradients.jax().scipy.stats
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
    raise ss.internals.gradients.Unsupported(f'the prior of "{par.name}" ({type(prior).__name__})')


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
        self.index, modified = ss.internals.gradients.fitted_index(self.names, self.fitted, [engine.mod], sim) # The parameter objects that stand for each fitted value, as in ss.internals.gradients.Density
        if modified:
            errormsg = f'IF2 cannot fit "{modified[0]}", which a modifier changes; use method="pmcmc"'
            raise ValueError(errormsg)
        self.consts = {k:self.index[id(par)] for k,par in enumerate(engine.prog_pars) if id(par) in self.index}
        try: # The flows whose rate is worked out from fitted values alone, as in ss.internals.gradients.Density
            flows = ss.internals.gradients.rate_flows(engine, lambda leaf: id(leaf) in self.index)
        except ss.internals.gradients.Unsupported as E:
            raise ValueError(f'IF2 cannot fit {E}; use method="pmcmc"') from E
        self.flows = [(f, flow, dw, np.broadcast_to(engine.flow_mult(flow), (engine.n_groups,)).astype(float)) for f,flow,dw in flows]

        # Each fitted value must set the rates of the run, or the time fraction between places, and nothing else: the rest is the same for every particle
        self.x0 = x0 = to_x(z0)[0]
        set_pars(x0)
        base = ss.internals.gradients.capture(engine, compact=False).X
        self.base = [base[key] for key in ss.internals.gradients.table_fields]
        self.sh0 = base['sh_val'] # The time fraction at x0, and its change with each value (see fracs())
        self.sh_slopes = np.zeros((len(self.names), len(self.sh0)))
        self.moving = False
        for i,name in enumerate(self.names):
            x = to_x(z0 + 0.5*np.eye(len(z0))[i])[0] # Another value of this one
            set_pars(x)
            X = ss.internals.gradients.capture(engine, compact=False).X
            changed = [key for key in X if not np.array_equal(X[key], base[key])]
            others = [key for key in changed if key not in ['fixed', 'consts', 'sh_val']]
            if others or not changed:
                why = f'it sets {sc.strjoin(others)} of the run, not only its rates' if others else 'it is not a parameter of the rates of the run (e.g. it is one of how the data are observed)'
                errormsg = f'IF2 cannot fit "{name}" yet, since {why}; fit it with method="pmcmc", or fix it'
                raise ValueError(errormsg)
            got = self.tables(x[None])
            if not all(np.allclose(g[0], X[key], rtol=1e-9, atol=1e-12) for g,key in zip(got, ss.internals.gradients.table_fields)):
                errormsg = f'IF2 cannot fit "{name}" yet, since the rates worked out from it differ from the sim\'s own; fit it with method="pmcmc"'
                raise ValueError(errormsg)
            if 'sh_val' in changed: # The movement between places, worked out for each particle from a straight line (as away= gives), which a third value checks
                self.sh_slopes[i] = (X['sh_val'] - self.sh0)/(x[i] - x0[i])
                self.moving = True
                x = to_x(z0 - 0.5*np.eye(len(z0))[i])[0]
                set_pars(x)
                if not np.allclose(self.fracs(x[None])[0], ss.internals.gradients.capture(engine).X['sh_val'], rtol=1e-9, atol=1e-12):
                    errormsg = f'IF2 cannot fit "{name}" yet, since the movement between places does not change in proportion to it (as away= does); fit it with method="pmcmc", or fix it'
                    raise ValueError(errormsg)
        set_pars(x0)
        return

    def fracs(self, x=None):
        """ The time fraction between places of every particle, as `ss.solvers.numba.compartmental.advance()` takes it (particles by entries; default, the swarm's) """
        x = self.to_x(self.z)[0] if x is None else x
        return np.ascontiguousarray(self.sh0 + (x - self.x0) @ self.sh_slopes)

    def convert(self, i, val):
        """ A fitted value as the engine uses it: in the sim's unit, as `ss.internals.gradients.Density.convert()` """
        return ss.internals.gradients.convert_fitted(self.fitted[i].raw, val, self.sim.unit_base)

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
                out[0][:, :, f, :] = ss.internals.gradients.fixed_rate(flow, dw, ctx)*mult
        if self.consts:
            out[2] = np.repeat(out[2], n, axis=0)
            for k,i in self.consts.items():
                out[2][:, :, k, :] = self.convert(i, x[:, i])[:, None, None]
        return out


class ParticleCtx(ss.internals.gradients.Context):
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
    by `ss.internals.gradients.gradient()`); it is called back from JAX, and the chains are run one after
    another. With `traced=True`, as a JAX function (see `ss.internals.gradients.Density`), so that the whole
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
    jax = ss.internals.gradients.jax()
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


class Fit(sc.prettyobj):
    """
    The result of fitting a sim to its data; see `sim.fit()`

    Attributes:
        sim (`ss.Sim`): the calibrated sim: a copy of the original with the best-fit values, already run
        pars (dict): the best-fit value of each fitted parameter of the sim, which can be passed to `ss.Sim(pars=...)`; a likelihood's own given to `sim.fit()` (e.g. a dispersion, which is not the sim's) is in `table` and `scoring` instead
        table (df): parameter, initial value, best fit, and bounds (and with `method='if2'`, the lowest and highest of the chains' estimates, as `spread_lower` and `spread_upper`)
        before (`ss.Sim`): the sim with the initial values, already run
        objective (float): what the fit minimized, for the calibrated sim: its loss, or its negative log-likelihood (or log-posterior) if the fit used likelihoods; for a stochastic sim, the particle filter's estimate of it (with Optuna, where the filter can run the sim), or else the mean over several runs of each run's
        measure (str): what `objective` measures, e.g. 'negative log-likelihood', or for a stochastic sim 'negative log-likelihood (estimated by a particle filter of 200 particles)' or 'negative mean log-likelihood of 4 runs' (which is not the likelihood: the mean of the logs, not the log of the mean)
        objective_before (float): the same, before the fit
        converged (bool): whether the searches from the best few points of the scan that are apart end at the same value (for SciPy; with a single search, SciPy's own stopping rule), stopped improving (for Optuna: by less than 1% over the last quarter of the trials), or has chains that agree (for NUTS and particle MCMC: an R-hat of at most `rhat=` (default 1.01), and no divergent draws; for IF2: chains from different starts that end within 2 of the best log-likelihood), or brought the likelihood wholly in without getting stuck (for SMC: β reached 1, not stopped by `max_runs=` or `max_time=`, and for a stochastic sim, an estimate of the log-likelihood that varies by at most 2 between runs); None for ABC-SMC, whose posterior is approximate, by an amount that depends on the tolerance it reached, with no rule for when it is close enough
        why (str): what `converged` is based on
        scores (list): the score of the best-fit values in each run (one for a deterministic sim, and one, the particle filter's, where it scored the points); `objective` is their mean, so it is the score that was minimized
        trials (df): every evaluation: the values, and the `objective` that the method minimized (what `measure` says; with `method='if2'`, also each pass of each chain: the middle of the swarm's values, and minus the log-likelihood of the pass, whose values were perturbed). A method that gives a posterior does not record what its sampler evaluates, only the points scored before it (the initial values, and a scan's); its draws are in `samples`
        samples (df): with `method='nuts'`, `'pmcmc'`, `'smc'`, `'abc-smc'`, or `'emulator'`, the draws from the posterior: one row per draw, with its chain, its number, and a column for each parameter; and, but for `'abc-smc'`, its log-likelihood (`loglik`, the particle filter's estimate for a stochastic sim) and the log of its posterior density (`logpost`: the log-likelihood plus the log of the prior, so not normalized)
        trajectories (list): for a stochastic compartmental sim with `method='pmcmc'`, `'smc'`, or `'abc-smc'`, the run of the sim that goes with each draw of `samples` (one per row), so that each pair is a draw from the posterior of the values and the epidemic together: with `'pmcmc'` (and `'smc'` where the particle filter runs the sim), a run drawn from the particle filter, up to the last data point (see `ss.fitting.ParticleFilter`); with `'smc'` otherwise, one of its runs, drawn by its likelihood; with `'abc-smc'`, the run that was accepted. Each is, by the module that runs the compartments, the time point it ends at (`ti`), the compartments there (`y`), and by disease how many were in each state (`stocks`) and the flow along each transition (`flows`) at each time point before it; a draw that the chain stayed at shares its run with the draw before. `fit.project()` continues them. (For a deterministic sim, the run at each draw is its trajectory, so none are kept)
        scoring (dict): how the fit scored a run, for `fit.loglik()` and `fit.mismatch()`: the `likelihood`, `weights`, and `loss` given to `sim.fit()`, and the best values of a likelihood's own parameters that were fitted (`lik_pars`, by name: the parameter and its value)
        stages (list): with a list of methods, the `Fit` of each stage that was run, in order (including this one), e.g. `fit.stages[0].samples` for the draws of a posterior method that came first; else None
        study (`optuna.Study`): with `method='optuna'`, Optuna's study, e.g. for its plots (`optuna.visualization.plot_param_importances(fit.study)`)
        diagnostics (dict): what else the method reports: `divergences` (with `method='nuts'`, the number of draws that followed a divergent trajectory, which suggests the sampler missed part of the posterior), `acceptance` (with `method='pmcmc'`, the fraction of proposals that each chain accepted after its warm-up; with `'abc-smc'`, that of its last generation), `tolerance` and `generations` (with `'abc-smc'`, the tolerance of its last generation, which sets how close its posterior is, and the number of generations run), `log_evidence`, `beta`, and `loglik_sd` (with `'smc'`, the log of the evidence, the marginal likelihood of the data, whose difference between two models fitted to the same data with the same likelihoods is the log of their Bayes factor; the final β, 1 unless `max_runs=` or `max_time=` stopped it; and for a stochastic sim, how much the estimate of the log-likelihood varies between runs at the best draw, which above 2 leaves the population stuck), `log_evidence_chains` (with `'smc'`, the log of the evidence from each chain; `log_evidence` is the log of their mean, and their spread shows how precise it is), `evaluations` (the points the method evaluated, each a run of the sim, or for a stochastic one `n_runs` runs or a particle filter, as it scores a point: its cost, apart from workers and the machine, in units that differ by method. For the SciPy methods and Optuna, the points in `trials` (with Optuna, including any trials kept in `storage=` from before); for `'nuts'`, the evaluations of the log-density and its gradient: the sampler's integration steps, in its warm-up and its draws, and the points in `trials` before it (the scan, and the searches for the optima its chains start near); for `'pmcmc'`, the points each chain evaluated, with the warm-up's and those in `trials` (the scan); for `'if2'`, the passes of the particle filter (of the chains, and those scoring the starts and the estimates); for `'smc'` and `'abc-smc'`, the points evaluated, over all chains), `raised` (the number of points whose run raised an error, scored as impossible: see `die=` of `sim.fit()`), and `band` (with a posterior, for each data series, the 2.5th and 97.5th percentiles of the model's value over draws from it, at each step, or for a flow with data at a longer period than the step, of its totals over the data's periods; with `'pmcmc'`, each from a run with a seed of its own, so the band includes chance)
    """
    def __init__(self, sim, before, pars, table, trials, method, objective, objective_before, measure, samples, diagnostics, converged, why, scores, scoring=None, study=None, trajectories=None):
        self.sim = sim
        self.before = before
        self.pars = pars
        self.table = table
        self.trials = trials
        self.method = method
        self.objective = objective
        self.objective_before = objective_before
        self.measure = measure
        self.samples = samples
        self.diagnostics = diagnostics
        self.converged = converged
        self.why = why
        self.scores = scores
        self.scoring = scoring or sc.obj(likelihood=None, weights=None, loss=None, lik_pars={})
        self.study = study
        self.trajectories = trajectories
        self.stages = None # Set by fit_stages()
        self._args = None # How it was made, for refit(): set by sim.fit()
        return

    def set_lik_pars(self):
        """ Set the likelihood's own fitted parameters (e.g. a negative binomial's dispersion) to their best values, which a later fit may have changed """
        for p,val in self.scoring.lik_pars.values():
            p.value = val
        return

    def loglik(self, data=None, by_series=False):
        """
        The log-likelihood of the calibrated sim (`fit.sim`) against its data (larger is better), by the likelihoods and weights the fit used; see `ss.fitting.loglik()`

        A likelihood's own fitted parameters (e.g. a negative binomial's dispersion) are at their best values. If the fit used no likelihood
        (a loss), those declared on the outcomes are used, and a data series without one is an error. For a stochastic sim, `fit.sim` is one run.

        Args:
            data (df): other data to score the sim against, e.g. data held out of the fit (default: the data it was fitted to)
            by_series (bool): return a dict of the log-likelihood of each series instead of the total

        Examples:
            ```python
            fit = sim.fit(likelihood=dict(cases=ss.nbinom(n=ss.par(5, bounds=[1, 100], name='dispersion'))))
            fit.loglik()
            ```
        """
        self.set_lik_pars()
        likelihood = self.scoring.likelihood
        likelihood = None if likelihood is False else likelihood # A fit without likelihoods: those declared, if any
        return loglik(self.sim, data=data, likelihood=likelihood, weights=self.scoring.weights, by_series=by_series)

    def mismatch(self, data=None, loss=None):
        """
        The loss of the calibrated sim (`fit.sim`) against its data (smaller is better), by the loss and weights the fit used; see `ss.fitting.mismatch()`

        Args:
            data (df): other data to score the sim against, e.g. data held out of the fit (default: the data it was fitted to)
            loss (str/func): the loss, if not the fit's: 'nae' (the default, also for a fit that used likelihoods), 'rmse', or a function of the sim

        Examples:
            ```python
            fit = sim.fit()
            fit.mismatch() # The normalized absolute error
            fit.mismatch(loss='rmse')
            ```
        """
        loss = sc.ifelse(loss, self.scoring.loss)
        if callable(loss) and data is not None:
            errormsg = 'fit.mismatch(data=...) compares the sim with other data, but the loss is a function of the sim, which reads its own data; give loss="nae" or loss="rmse"'
            raise ValueError(errormsg)
        return mismatch(self.sim, data=data, weights=self.scoring.weights, loss=loss)

    def project(self, scenarios=None, n_runs=None, rand_seed=None, restart=None, **kwargs):
        """
        Run the fitted model forward under each scenario, with the uncertainty in the fitted values: one run per draw from the posterior, each with a seed of its own (or runs of the best fit, each with its own seed, for a method that gives none), with the same draws and seeds in every scenario

        With a run kept for each draw (`fit.trajectories`), each run continues the draw's own, from where it ends (with a seed of
        its own for what follows): up to there it is the epidemic that the draw's values give with the data, and the scenarios
        differ only after it. With `restart=True`, each draw is run from the start instead, as for a fit that keeps no runs,
        so its course is not conditioned on the data, only its values are; this is also what happens, with a warning saying why,
        when the runs can't be continued (a scenario the kernels don't run whole, e.g. an intervention they do not take, or
        different time points). Either way, for a deterministic sim, the runs are the same.

        Args:
            scenarios (dict): for each scenario, what changes: None, an intervention or a list of them, or a dict of arguments for `sim.new()` (default: the fitted sim alone)
            n_runs (int): the number of runs of each scenario (default: 100; but one for the best fit of a deterministic sim (an ODE), whose runs would all be the same)
            rand_seed (int): the seed of the draws
            restart (bool): whether to run each draw from the start, rather than continue its run in `fit.trajectories` (if the fit kept them); by default, continue where the runs can be continued
            kwargs (dict): passed to `sim.new()` for every scenario, e.g. a later `stop=`

        Returns an `ss.MultiSim`, whose results have a run dimension labeled by scenario, with the draws as runs of each scenario (see `msim.to_df(quantiles=...)`, whose quantiles are over the draws).
        Runs that continue those of the draws are kept as results only (with no results by group), since a sim cannot start partway through.

        Examples:
            ```python
            fit = sim.fit(method='abc-smc')
            proj = fit.project(dict(baseline=None, vaccine=ss.vaccinate(...)), stop='2021-01-01')
            df = proj.to_df(quantiles=[0.05, 0.5, 0.95])
            ```
        """
        if 'n' in kwargs:
            raise TypeError('fit.project() takes n_runs= for the number of runs of each scenario, not n=')
        own = self.scoring.lik_pars # A likelihood's own parameters (e.g. a dispersion given to sim.fit()), which are not the sim's
        names = [name for name in self.table['par'] if name not in own] # With a parameter by level, one name for each level
        sims = []
        for label,change in (scenarios or dict(fit=None)).items():
            if change is None:
                change = {}
            elif not isinstance(change, dict):
                change = dict(interventions=change)
            sims.append(self.sim.new(label=label, **sc.mergedicts(dict(pars=dict(self.pars)), kwargs, change)))
        if self.samples is None:
            n_runs = sc.ifelse(n_runs, 1 if isinstance(self.sim.solver, ss.solvers.ode) else 100) # With no posterior, the runs differ only by their seeds
            return ss.parallel(*sims, n_runs=n_runs)
        n_runs = sc.ifelse(n_runs, 100)
        draws = self.samples.sample(n=n_runs, replace=len(self.samples) < n_runs, random_state=rand_seed)[names]
        if self.trajectories is None or restart:
            return ss.parallel(*sims, priors=draws) # Draws, not a sweep: runs of each scenario
        layouts = {owner_name(mod.engine):ss.solvers.compartmental.start_layout(owner(mod.engine)) for mod in self.sim.declared} # So a scenario laid out otherwise (e.g. with a vaccine, or a new state) can continue them (see relaid())
        starts = [{key:sc.mergedicts(start, dict(layout=layouts.get(key)), _copy=False) for key,start in self.trajectories[i].items()} for i in draws.index]
        ti = max(start.ti for start in starts[0].values()) # The time points before it are the fit's
        same = lambda sim: sim.t.npts >= ti and np.array_equal(sim.t.timevec[:ti], self.sim.t.timevec[:ti])
        restarted = None
        if not all(same(sim.new(verbose=0).init()) for sim in sims):
            why = 'a scenario has different time points from the fit up to its last data point (e.g. another start or step, or a stop before it)'
        else:
            try:
                restarted = ss.run.restart_runs(sims, 1, pars=draws.to_dict('records'), draws=True, starts=starts)
                why = 'a scenario is not a sim that runs whole, in one compiled call (e.g. it has an intervention that is taken a step at a time)' if restarted is None else None
            except ss.CapabilityError as E: # E.g. a delivery due before the point the runs continue from
                why = str(E)
        if why:
            if restart is False:
                raise ValueError(f'fit.project(restart=False) continues the runs of the draws, but {why}')
            ss.warn(f'fit.project() runs each draw from the start, not conditioned on the course of the epidemic in the data (only on its values), since {why}; restart=True does this without the warning')
            return ss.parallel(*sims, priors=draws)
        msim = ss.MultiSim(sims)
        msim.sims, msim.results, msim.runs = restarted
        return msim

    def _problem(self):
        """ The fit's problem made again (its parameters, data, and scoring), to run the sim at its values, as the checks of a fit do """
        if self._args is None:
            raise ValueError('This fit does not say how it was made, which fitting again needs; make it with sim.fit()')
        a = self._args
        return Problem(a.sim, pars=a.pars, data=a.data, weights=a.weights, likelihood=a.likelihood, loss=a.loss, penalty=a.penalty, priors=a.get('priors', True), rand_seed=a.rand_seed, verbose=False)

    def _points(self, p, n_runs, rng):
        """ The points that the checks run the fit's problem `p` at: draws from the posterior, or the best values (once, for a deterministic sim), each with a seed (see `check_seeds()`) """
        if self.samples is not None:
            xs = self.samples[p.names].values[rng.choice(len(self.samples), size=n_runs, replace=len(self.samples) < n_runs)]
        else:
            xs = np.tile([number(val) for val in self.table.best], (n_runs if p.stochastic else 1, 1))
        return xs, check_seeds(p, len(xs), rng)

    def refit(self, data):
        """
        The same fit (of the same sim, by the same method, settings, and scoring) to other data, as the checks of a fit make it (see `cross_validate()` and `check_recovery()`)

        A likelihood's own fitted parameters (e.g. a dispersion) start from their initial values, as in the fit, and a method's `storage=` is
        left out, so that the fit starts afresh rather than resuming the one kept there.

        Args:
            data (df): the data to fit to

        Examples:
            ```python
            fit = sim.fit(method='smc', likelihood=ss.poisson())
            early = fit.refit(sim.data.iloc[:20]) # The same fit to the first 20 rows of the data
            ```
        """
        self._problem() # Check that the fit says how it was made
        a = self._args
        first = (self.stages or [self])[0] # The first stage's initial values are the fit's
        initial = dict(zip(first.table.par, first.table.initial))
        for name,(p,val) in self.scoring.lik_pars.items():
            p.value = number(initial[name])
        unstored = lambda m: method(m.name, **{key:val for key,val in m.settings.items() if key != 'storage'})
        how = [unstored(m) for m in a.method] if isinstance(a.method, list) else unstored(a.method)
        kwargs = {key:val for key,val in a.items() if key not in ['sim', 'data', 'method', 'verbose']}
        return a.sim.fit(data=data, method=how, verbose=False, **kwargs)

    def check_predictive(self, data=None, n_runs=100, level=0.95, rand_seed=None):
        """
        Check the fit against its data by the posterior predictive: whether about `level` of the data points fall inside the range of data that the fitted model would give

        Each run is at a draw from the posterior (or, for a best fit, at the best values), with a seed of its own for a stochastic sim, and
        is not conditioned on the data (unlike the runs kept with the draws, `fit.trajectories`). At each data point, values are drawn
        from the fit's likelihood around the model's value, so the interval has the noise of the likelihood as well as the uncertainty
        in the values (and, for a stochastic sim, the chance in its runs); `fit.diagnostics.band` has the model's values alone, so the data
        are not expected to be inside it. Far fewer than `level` of the points inside means that the model, or its noise, is too narrow;
        nearly all of them, that the noise is too wide (e.g. a dispersion too small). A best fit of a deterministic sim (an ODE) is run once.
        The interval's bounds are values that were drawn, so for counts they are whole numbers.

        Args:
            data (df): the data points to check (default: those fitted to), e.g. data held out of the fit
            n_runs (int): the number of runs, each at a draw (and the number of draws of the noise at each point)
            level (float): the probability of the predictive interval
            rand_seed (int): the seed of the draws, the runs, and the noise (default: the fit's)

        Returns:
            For each data series, how many of its points are inside the interval, as text that shows itself (`ss.internals.display.Text`; `print()` it in a script),
            with the table behind it as `.table`: a row for each data point, with its `series`, `time`, and value (`data`), the median of the model's values there (`model`),
            the predictive interval (`lower` and `upper`), and whether the data point is inside it (`inside`); `check.table.groupby('series').inside.mean()` gives the fraction of each series inside

        Examples:
            ```python
            fit = sim.fit(method='smc', likelihood=ss.poisson())
            check = fit.check_predictive() # Shows, e.g., "cases: 50 of 52 points (96%) inside the 95% predictive interval"
            cases = check.table[check.table.series == 'cases']
            plt.fill_between(cases.time, cases.lower, cases.upper, alpha=0.3)
            plt.scatter(cases.time, cases.data, c=cases.inside.map({True: 'k', False: 'r'}))
            ```
        """
        data = sc.ifelse(data, self.sim.data)
        p = self._problem()
        rng = np.random.default_rng(sc.ifelse(rand_seed, p.rand_seed))
        xs, seeds = self._points(p, n_runs, rng)
        n_noise = n_runs if len(xs) == 1 else 1 # A single run has the noise drawn n_runs times
        models, draws = sc.ddict(list), sc.ddict(list)
        try:
            for x,seed in zip(xs, seeds):
                sim = p.run(x, seed=seed) # Each draw's likelihood has its own parameters (e.g. a dispersion), set by the run
                liks = series_likelihoods(self, sim)
                lined = lineup(sim, data) # The same rows for every run
                for col,(expected,model) in compare(sim, data).items():
                    models[col].append(model)
                    draws[col] += [draw(liks[col], model, rng) for i in range(n_noise)]
        finally:
            self.set_lik_pars() # Which the runs changed
        lo, hi = (1 - level)/2, (1 + level)/2
        parts = []
        for col in models:
            expected, rows = lined[col][1], lined[col][2]
            values = np.array(draws[col])
            lower, upper = np.quantile(values, lo, axis=0, method='lower'), np.quantile(values, hi, axis=0, method='higher') # Values that were drawn
            parts.append(pd.DataFrame(dict(series=col, time=data.index[rows], data=expected, model=np.median(models[col], axis=0), lower=lower, upper=upper, inside=(expected >= lower) & (expected <= upper))))
        df = pd.concat(parts, ignore_index=True)
        lines = [f'{col}: {part.inside.sum()} of {len(part)} points ({part.inside.mean():.0%}) inside the {level:.0%} predictive interval' for col,part in df.groupby('series', sort=False)]
        return ss.internals.display.Text('\n'.join(lines), table=df)

    def cross_validate(self, folds=3, holdout=0.25, n_runs=100, level=0.95, rand_seed=None):
        """
        Check how well the model predicts data it was not fitted to: by a rolling origin, fitting the same way (the same method and settings) to the data up to each origin, and predicting the next block of data

        The data are split by `ss.fitting.split_data()`: the last `holdout` of each series is cut into `folds` blocks, and fold j is fitted to
        everything before block j (with `refit()`), and predicts block j, by the posterior predictive (see `check_predictive()`). Each prediction is compared with
        persistence, the last value fitted to carried forward, by the skill score: 1 minus the ratio of their mean absolute errors (1 is perfect,
        0 no better than persistence, below 0 worse). Each fold is a whole fit, so this takes `folds` times as long as the fit did.
        `ss.fitting.compare_models()` splits the data and runs the fits the same way, but ranks several models by one number each (the log
        predictive density, or a loss), rather than checking one model's predictions against a baseline and its interval.

        Args:
            folds (int): the number of folds, each a fit
            holdout (float): the fraction of each series that the folds predict, between them
            n_runs (int): the number of runs of each fold's prediction (see `check_predictive()`)
            level (float): the probability of the predictive interval
            rand_seed (int): the seed of the predictions' draws (default: the fit's)

        Returns:
            The table, as text that shows itself (`ss.internals.display.Text`; `print()` it in a script), with `.table` (a row for each fold and series: the time of the last data point
            fitted to, `origin`; whether the fold's fit converged; the mean absolute error of its prediction, `error`, and of persistence; the skill score; and the fraction of the points
            predicted inside the predictive interval, `coverage`), `.predictions` (a row for each point predicted, as `check_predictive()` gives it, with its `fold` and the
            `persistence` value), and `.fits` (each fold's `ss.fitting.Fit`)

        Examples:
            ```python
            fit = sim.fit()
            cv = fit.cross_validate(folds=3)
            cv.table.skill.mean() # Above 0: better than persistence
            ```
        """
        rows, preds, fits = [], [], []
        try:
            for j,(train,test) in enumerate(split_data(self.sim.data, holdout=holdout, folds=folds)):
                fit = self.refit(train)
                pred = fit.check_predictive(data=test, n_runs=n_runs, level=level, rand_seed=rand_seed).table
                last = {col:train[col].dropna() for col in train.columns} # The data fitted to
                pred.insert(0, 'fold', j)
                pred['persistence'] = pred.series.map({col:vals.iloc[-1] for col,vals in last.items()})
                for col,part in pred.groupby('series', sort=False):
                    error = np.mean(np.abs(part.data - part.model))
                    base = np.mean(np.abs(part.data - part.persistence))
                    skill = 1 - error/base if base > 0 else np.nan # Persistence that is exact leaves nothing to compare with
                    rows.append(dict(fold=j, series=col, origin=last[col].index[-1], converged=fit.converged, error=error, persistence_error=base, skill=skill, coverage=part.inside.mean()))
                preds.append(pred)
                fits.append(fit)
        finally:
            self.set_lik_pars() # Which the fits of the folds changed
        table = pd.DataFrame(rows)
        text = table.to_string(index=False) + f"\nerror: the mean absolute error of the prediction (the median of the model's values); skill: 1 minus its ratio to that of persistence (the last value fitted to); coverage: the fraction inside the {level:.0%} predictive interval"
        return ss.internals.display.Text(text, table=table, predictions=pd.concat(preds, ignore_index=True), fits=fits)

    def check_recovery(self, reps=2, rand_seed=None):
        """
        Check that the fit can recover known values: data drawn from the fitted model, at the best values, refitted the same way (the same method and settings)

        Each set of data is drawn at the same points as the real data (not at every step, as `sim.to_synthetic_data()` draws it), from a run at the best
        values (with a seed of its own for a stochastic sim, which is none of those the fit scores points by), by the fit's likelihoods; then fitted as the
        real data were (with `refit()`). If the fit does not recover the values it found, it is unlikely to have found the truth from the real data; if it does,
        that is evidence that the data determine them, near these values. For a posterior, about 95% of the true values should be inside their 95% intervals,
        over many reps. Each rep is a whole fit, so this takes `reps` times as long as the fit did.

        Args:
            reps (int): the number of sets of data, each fitted
            rand_seed (int): the seed of the runs and the noise (default: the fit's)

        Returns:
            The table, as text that shows itself (`ss.internals.display.Text`; `print()` it in a script), with `.table` (a row for each parameter and rep: the `true` value,
            the best fit found, `estimate` (the median of the posterior, for a posterior), and for a posterior the 95% interval, `lower` and `upper`, and whether the true value
            is `inside` it), `.data` (each rep's data), and `.fits` (each rep's `ss.fitting.Fit`)

        Examples:
            ```python
            fit = sim.fit(method='nuts', likelihood=ss.poisson())
            rec = fit.check_recovery(reps=4)
            rec.table.groupby('par').inside.mean() # About 0.95 over many reps
            ```
        """
        p = self._problem()
        rng = np.random.default_rng(sc.ifelse(rand_seed, p.rand_seed))
        true = np.array([number(val) for val in self.table.best])
        rows, datas, fits = [], [], []
        try:
            for r,seed in enumerate(check_seeds(p, reps, rng)):
                sim = p.run(true, seed=seed)
                liks = series_likelihoods(self, sim)
                data = sim.data.copy().astype(float)
                data[:] = np.nan # Only the points that are compared, which are drawn
                compared = compare(sim)
                for col,(W,expected,where) in lineup(sim).items():
                    data.iloc[where, data.columns.get_loc(col)] = draw(liks[col], compared[col][1], rng)
                fit = self.refit(data)
                table = fit.table
                posterior = fit.samples is not None
                for i,(par,val) in enumerate(zip(table.par, true)):
                    row = dict(par=par, rep=r, true=self.table.best[i], estimate=table['median' if posterior else 'best'][i])
                    if posterior:
                        row.update(lower=table.lower[i], upper=table.upper[i], inside=bool(number(table.lower[i]) <= val <= number(table.upper[i])))
                    rows.append(row)
                datas.append(data)
                fits.append(fit)
        finally:
            self.set_lik_pars() # Which the fits of the reps changed
        table = pd.DataFrame(rows)
        return ss.internals.display.Text(table.to_string(index=False), table=table, data=datas, fits=fits)

    def summarize(self):
        """ Print the goodness of fit before and after, and return the estimates (a dataframe), which are printed too in a script (see `ss.utils.return_table()`) """
        evaluations = self.diagnostics.get('evaluations')
        print(f'Fitted {len(self.pars) + len(self.scoring.lik_pars)} parameter(s) by {self.method}' + (f', with {evaluations:,} evaluations' if evaluations is not None else ''))
        ss.utils.return_table(self.table, index=False) # Printed in a script; in a notebook, shown once, as what is returned
        print(f'{self.measure.capitalize()}: {self.objective_before:.4g} before, {self.objective:.4g} after') # The measure says how many runs, if several
        print(f'{converged_label(self.converged)}: {self.why}')
        if matching := ss.results.flow_matching(self.sim):
            print(matching)
        if 'spread_lower' in self.table:
            spread = "the chains' estimates" if self.method == 'if2' else 'the best 10% of the trials'
            print(f'spread_lower and spread_upper: the range of {spread}, an indication of the uncertainty only, not an interval')
        if self.samples is not None:
            n_chains = self.samples.chain.nunique()
            print(f'Posterior: {len(self.samples):,} draws from {n_chains} chain{"s" if n_chains != 1 else ""} (best: the draw with the highest posterior density; median, lower, and upper: the median and 95% interval of the posterior)')
            acceptance, divergences = self.diagnostics.acceptance, self.diagnostics.divergences
            if acceptance is not None and self.method not in ['smc', 'abc-smc']: # Theirs is in why
                print(f'Proposals accepted by each chain: {sc.strjoin([f"{a:.0%}" for a in acceptance])}')
            if self.diagnostics.get('log_evidence') is not None:
                print(f'Log of the evidence (the marginal likelihood of the data, to compare models fitted to the same data): {self.diagnostics.log_evidence:.4g}')
            rhat_target = self.diagnostics.get('rhat_target', RHAT_TARGET)
            unsettled = self.table.par[self.table.rhat > rhat_target].tolist() if 'rhat' in self.table else []
            if unsettled or divergences:
                ss.warn(f'{f"the chains disagree about {sc.strjoin(unsettled)} (R-hat above {rhat_target})" if unsettled else ""}{"; " if unsettled and divergences else ""}{f"{divergences} draws diverged" if divergences else ""}; '
                        f'try more warm-up (warmup=), or check that the parameters are identifiable', ss.errors.NotConverged)
        return self.table

    def to_df(self):
        """ Every evaluation: the parameter values tried, and the objective at each (`fit.trials`; for the draws of a posterior, see `fit.samples`) """
        return self.trials

    def plot(self, residuals=False, **kwargs):
        """
        Plot the results that have data against it, before and after fitting; a flow with data at a longer period than the step (e.g. weekly cases) is shown as its totals over the data's periods, as the fit compares them

        Args:
            residuals (bool): whether to add the residuals of the fitted model (the data minus the model, as the fit compares them) in axes below each result
            kwargs (dict): see `ss.plot_args()`, e.g. `figsize=(8, 4)`

        Example:
            ```python
            fit = sim.fit()
            fit.plot(residuals=True) # A pattern in the residuals points to the structure of the model
            ```
        """
        cols = list(self.sim.data.columns)
        times = plot_times(self.sim.data)
        kw = ss.plot_args(kwargs, alpha=0.8, data_color='k')
        k = 2 if residuals else 1 # Rows of axes for each row of results
        nrows, ncols = sc.getrowscols(len(cols))
        with ss.style(**kw.style):
            fig, axs = sc.getrowscols(k*nrows*ncols, nrows=k*nrows, make=True, squeeze=False, remove_extra=False, **(dict(height_ratios=[2, 1]*nrows) if residuals else {}), **kw.fig)
            main, below = axs[::k].flatten(), axs[1::2].flatten() if residuals else [] # The axes of the results, and of their residuals
            for ax in [*main[len(cols):], *below[len(cols):]]:
                fig.delaxes(ax)
            if residuals:
                lined, compared = lineup(self.sim), compare(self.sim)
                for ax,col in zip(below, cols):
                    expected, model = compared[col]
                    ax.scatter(times[lined[col][2]], expected - model, s=15, **kw.data)
                    ax.axhline(0, color='k', lw=0.5)
                    ax.sharex(main[cols.index(col)])
                    ax.set_title(f'{col}: data minus model')
                    sc.commaticks(ax)
            for ax,col in zip(main, cols):
                for sim,label in [(self.before, 'Before'), (self.sim, 'After')]:
                    res = match_column(sim, col)
                    summed = flow_at_data(sim, col, res)
                    x, y = (times[summed[0]], summed[1]) if summed is not None else (res.timevec, res.values)
                    ax.plot(x, y, label=label, **kw.plot)
                if self.diagnostics.band is not None:
                    ax.fill_between(x, *self.diagnostics.band[col], alpha=0.3, label='95% of the posterior')
                ax.scatter(times, self.sim.data[col], s=15, label='Data', zorder=10, **kw.data)
                ax.set_title(col + (f' ({ss.results.period_totals(times)})' if summed is not None else ''))
                ax.legend(frameon=False)
                sc.commaticks(ax)
            sc.figlayout(fig=fig)
        return ss.return_fig(fig, **kw.return_fig)


def number(val):
    """ A value of `fit.table` as a number: a date as a year """
    return ss.date(val).years if isinstance(val, ss.date) else float(val)


def check_seeds(p, n, rng):
    """ Seeds for the runs of the checks of a fit of problem `p`: drawn from `rng`, after those that the fit scored points by, so that no run is one of the fit's own; None for a deterministic sim """
    return [max(p.seeds) + 1 + int(seed) for seed in rng.integers(2**30, size=n)] if p.stochastic else [None]*n


def series_likelihoods(fit, sim):
    """ The likelihood of each data series of a run, as the fit scored it, for drawing data; a series without one is an error """
    likelihood = fit.scoring.likelihood
    liks = likelihoods(sim, likelihood=None if likelihood is False else likelihood)
    missing = [col for col,lik in liks.items() if lik is None]
    if missing:
        errormsg = f'Data are drawn by the likelihood of each data series, but {sc.strjoin(missing)} {"has" if len(missing) == 1 else "have"} none; fit with a likelihood, e.g. sim.fit(likelihood=ss.poisson())'
        raise ValueError(errormsg)
    functions = [col for col,lik in liks.items() if not isinstance(lik, ss.Dist)]
    if functions:
        errormsg = f'Data are drawn by the likelihood of each data series, but that of {sc.strjoin(functions)} is a function, which gives the log-likelihood of data but cannot draw them; fit with one of {lik_choices}'
        raise TypeError(errormsg)
    return liks


def plot_times(df):
    """ The times of data, as a sim's results have them (dates as an `ss.DateArray`), so they share an axis, with Starsim's date ticks """
    x = df.index
    return ss.DateArray([ss.date(t) for t in x]) if len(x) and isinstance(x[0], pd.Timestamp) else np.asarray(x)


def vector_labels(sim, by, key, strats=None):
    """ The labels of the values of a parameter with a value for each level of one stratification ("a"), or for each combination of levels of several, given as an array with dims= or as a table ("0-14,lo"); `strats`, the stratifications if the sim's groups are not made yet """
    strats = sim.groups.strats if strats is None else strats
    def labels(dim, n): # A stratification's labels, else the positions
        strat = next((strat for strat in strats if strat.name == dim), None)
        return [str(label) for label in strat.labels] if strat is not None else [str(i) for i in range(n)]
    if by.array is not None: # In the order of the array's elements
        return [','.join(combo) for combo in itertools.product(*[labels(dim, n) for dim,n in zip(by.dims, by.array.shape)])]
    elif by.table is not None: # By row
        return [','.join(str(row[dim]) for dim in by.dims) for _,row in by.table.iterrows()]
    elif by.dim is None: # Several dimensions as keywords, each group's value their product
        dims = sc.strjoin(by.dims)
        raise ss.CapabilityError(f'the parameter "{key}" is a product over {dims} (several dimensions as keywords), which a fit cannot split into values; for a value for each combination, give an array with dims=, e.g. ss.par(ss.by(np.full((2, 2), 0.3), dims={by.dims}), bounds=[0.1, 1])')
    if isinstance(by.given.get(by.dim), dict): # By label, in the order given, as its values are read
        return [str(label) for label in by.given[by.dim]]
    return labels(by.dim, len(by.items))


def with_level(raw, i, val, prev=None):
    """ A parameter with a value for each level (or combination of levels; see `vector_labels()`), with value i set; `prev` is the one with the values before it set already """
    if (raw.array is not None or raw.table is not None) and ss.internals.gradients.is_jax(val):
        raise ss.CapabilityError('a value for each combination of levels cannot be fitted in JAX yet (gradients, NUTS, L-BFGS-B); give method="nelder-mead" (or "optuna")')
    if raw.array is not None:
        arr = (prev if prev is not None else raw).array.copy()
        arr.flat[i] = val
        return ss.by(raw.wrap(arr) if raw.wrap else arr, dims=raw.dims)
    elif raw.table is not None:
        table = (prev if prev is not None else raw).table.copy()
        table.iloc[i, list(table.columns).index('value')] = val
        return ss.by(table)
    given = raw.given.get(raw.dim)
    if isinstance(given, dict): # By label: kept by label, since the labels' order need not be the stratification's
        vals = dict((prev if prev is not None else raw).given[raw.dim])
        vals[list(given)[i]] = val
        return ss.by(**{raw.dim:vals})
    return ss.by(**{raw.dim:(list(prev.values) if prev is not None else []) + [val]}) # Set in order


def product_pairs(sim, names):
    """
    The pairs of fitted parameters that appear in the model only multiplied together, or only one divided by the other, so that data can determine only their product (or ratio)

    Args:
        sim (`ss.Sim`): the sim, initialized
        names (list): the names of the fitted module parameters ("beta", or "sir.beta")

    Returns a list of (name, name, 'product' or 'ratio').
    """
    found = {}
    for name in names:
        modname, _, key = name.rpartition('.')
        found[name] = [mod.graph.pars[key] for mod in sim.declared if key in mod.graph.pars and modname in ['', mod.name]]
    uses = [] # Every expression that a parameter can appear in
    for mod in sim.declared:
        graph = mod.graph
        for tr in graph.transitions.values():
            uses += tr.exprs()
        for tf in graph.transfers.values():
            uses += [tf.rate, tf.dur] + sc.tolist(tf.p)
        for oc in graph.outcomes.values():
            source = [weight for _,weight in oc.source.items] if isinstance(oc.source, ss.internals.transitions.FlowSum) else [oc.source] # The weights of a sum of flows, e.g. rho in ss.outcome(rho*infection)
            uses += source + [oc.delay, oc.dur]
        uses += list(graph.exprs.values()) + [init for state in graph.states.values() for init in [state.init, state.init_n]]
    uses += [m.efficacy if isinstance(m, ss.products.Effect) else m.amount for mods in sim.modifiers.values() for m in mods] # A product's effect is its efficacy
    uses = [use for use in uses if isinstance(use, ss.internals.expressions.Expr)]

    def signs(expr, sign=1, out=None):
        """ The parameters that are factors of an expression: +1 for one it is multiplied by, -1 for one it is divided by """
        out = {} if out is None else out
        if isinstance(expr, ss.internals.expressions.BinOp) and expr.op in ['*', '/']:
            signs(expr.a, sign, out)
            signs(expr.b, sign if expr.op == '*' else -sign, out)
        elif isinstance(expr, ss.par):
            out[id(expr)] = out.get(id(expr), 0) + sign
        return out

    out = []
    for i,a in enumerate(names):
        for b in names[i+1:]:
            relation = None
            for use in uses:
                ids = [id(leaf) for leaf in use.leaves]
                n_a = sum(ids.count(id(p)) for p in found[a])
                n_b = sum(ids.count(id(p)) for p in found[b])
                if n_a == 0 and n_b == 0:
                    continue
                factors = signs(use)
                sa = sum(factors.get(id(p), 0) for p in found[a])
                sb = sum(factors.get(id(p), 0) for p in found[b])
                if n_a != 1 or n_b != 1 or abs(sa) != 1 or abs(sb) != 1 or relation not in [None, sa*sb]: # Each once, as a factor, the same way everywhere
                    relation = 0
                    break
                relation = sa*sb
            if relation:
                out.append((a, b, 'product' if relation > 0 else 'ratio'))
    return out


def correlated_pairs(names, values, threshold):
    """ The pairs of parameters whose values (one row each, e.g. draws from a posterior) are correlated beyond a threshold: (name, name, r) """
    out = []
    if len(names) > 1 and values.shape[1] > 2:
        r = np.corrcoef(values)
        for i in range(len(names)):
            for k in range(i+1, len(names)):
                if np.isfinite(r[i, k]) and abs(r[i, k]) > threshold:
                    out.append((names[i], names[k], r[i, k]))
    return out


loss_names = ['nae', 'rmse'] # The losses that mismatch() knows
max_scan = 100 # The most points a scan before a search tries by default: 10 per parameter up to 10 parameters
default_particles = 200 # The particles of the filter that scores each point of Optuna's search of a stochastic sim: on an SIR of 10,000 people with 12 weekly counts (#1578), its estimate varies by 0.1-0.3 log units near the best values (by 2 far from them, where the differences are tens), against 0.2-0.5 with 50, for 5-10 ms a point; more particles mostly sharpen points that the search discards
scipy_methods = ['nelder-mead', 'powell', 'l-bfgs-b', 'slsqp'] # With and without gradients, all keeping to the bounds


class Goal(sc.prettyobj):
    """ The goal of `sim.optimize()`: a result to make as large (`maximize`) or as small (`minimize`) as possible """
    sign = None # What the search minimizes is the sign times the result

    def __init__(self, result, at=None):
        self.result = result
        self.at = at
        return

    def __repr__(self):
        return f'ss.fitting.{type(self).__name__}({getattr(self.result, "__name__", repr(self.result))}' + (f', at={self.at!r}' if self.at is not None else '') + ')'


class maximize(Goal):
    """
    The goal of `sim.optimize()`: a result to make as large as possible

    Args:
        result (str/func): a result of a module (e.g. `'all_vs'`, or `'hiv.n_vs'`), or a function of the run sim that returns a number
        at (float/date): the time of the result (default: the end), read as any time is (see `ss.connectors.to_time()`: a bare number is a year if the sim has a calendar); without it, a function of the sim decides

    Example:
        ```python
        best = sim.optimize(ss.fitting.maximize('all_vs', at=2030), spend=['testing', 'art'])
        ```
    """
    sign = -1.0


class minimize(Goal):
    """
    The goal of `sim.optimize()`: a result to make as small as possible

    Args:
        result (str/func): a result of a module (e.g. `'sir.R'`), or a function of the run sim that returns a number
        at (float/date): the time of the result (default: the end); without it, a function of the sim decides

    Example:
        ```python
        best = sim.optimize(ss.fitting.minimize('sir.R'), spend=['tests', 'masks'])
        ```
    """
    sign = 1.0


class Optimization(sc.prettyobj):
    """
    The result of allocating spending to maximize (or minimize) a result; see `sim.optimize()`

    Attributes:
        alloc (dict): the best allocation, by program
        value (float): the result with it
        total (float): its total (with `target=`, the least that reaches the target)
        alloc_before (dict): the allocation before
        value_before (float): the result with it
        sim (`ss.Sim`): the sim run with the best allocation
        n_runs (int): the number of runs the search took
        what (str): the result optimized (or the name of the function)
        target (float): the value of the result to reach, if given
        converged (bool): whether SciPy's search converged
        why (str): SciPy's message about it
    """
    def __init__(self, alloc, value, total, alloc_before, value_before, sim, n_runs, what, target=None, converged=True, why=''):
        self.alloc = alloc
        self.value = value
        self.total = total
        self.alloc_before = alloc_before
        self.value_before = value_before
        self.sim = sim
        self.n_runs = n_runs
        self.what = what
        self.target = target
        self.converged = converged
        self.why = why
        return

    def summarize(self):
        """ Print the result before and after, and return the allocation before and after (a dataframe), which is printed too in a script (see `ss.utils.return_table()`) """
        df = pd.DataFrame(dict(before=self.alloc_before, after=self.alloc))
        ss.utils.return_table(df, float_format=lambda v: f'{v:,.0f}')
        print(f'{self.what}: {self.value_before:,.6g} before, {self.value:,.6g} after ({self.n_runs} runs)')
        if self.target is not None:
            print(f'The least total that reaches {self.target:,.6g}: {self.total:,.0f} (from {sum(self.alloc_before.values()):,.0f})')
        return df


def optimize(sim, goal, total=None, start=None, spend=None, bounds=None, target=None, maxiter=50, verbose=None):
    """
    Allocate spending between programs to reach a goal; see `sim.optimize()`, which takes the same arguments
    """
    import scipy.optimize as spo
    verbose = sc.ifelse(verbose, ss.options.verbose)
    if not isinstance(goal, Goal):
        errormsg = f'sim.optimize() takes goal=ss.fitting.maximize(...) or goal=ss.fitting.minimize(...): a result (e.g. goal=ss.fitting.maximize("all_vs", at=2030)) or a function of the sim, not {type(goal).__name__}'
        raise TypeError(errormsg)
    at = goal.at
    if spend is None:
        spend = getattr(sim, 'imported', {}).get('programs') if isinstance(getattr(sim, 'imported', None), dict) else None
        if not spend:
            errormsg = 'sim.optimize() needs the parameters of spending: give spend= (their names, or {program: name}), or import a program book'
            raise ValueError(errormsg)
    spend = dict(spend) if isinstance(spend, dict) else {name:name for name in sc.tolist(spend)}
    labels, names = list(spend.keys()), list(spend.values())
    probe = sim.new(verbose=0).init()
    current = {}
    for name in names:
        found = [mod.pars[name] for mod in probe.modules if isinstance(mod.pars, ss.Pars) and name in mod.pars] # Of a declared module, or one written as code (e.g. a keyword of a function given as a module)
        if not found:
            raise sc.KeyNotFoundError(f'sim.optimize() has spend="{name}", which is not a module parameter; the parameters are {sc.strjoin(dict.fromkeys(k for mod in probe.modules if isinstance(mod.pars, ss.Pars) for k in mod.pars))}')
        current[name] = found[0].raw if isinstance(found[0], ss.par) else found[0]
    to_time = lambda time: ss.connectors.to_time(probe, time) # On the sim's timeline: a date, or a duration on its own axis
    as_year = lambda time: time.years if isinstance(time, ss.date) else time.to('year').value
    t0 = probe.t.tvec[0]
    begin = None if start is None else to_time(start)
    def level(raw):
        """ A spending parameter's value at the start of the new allocation """
        if isinstance(raw, ss.timeseries):
            return float(raw.at(as_year(sc.ifelse(begin, t0)), probe))
        return float(raw.value if isinstance(raw, ss.TimePar) else raw)
    before = np.array([level(current[name]) for name in names])
    total = float(sc.ifelse(total, before.sum()))
    by_program = bounds if isinstance(bounds, dict) else {}
    unknown = set(by_program) - set(labels)
    if unknown:
        raise ValueError(f'sim.optimize() has bounds for {sc.strjoin(sorted(unknown))}, which {"is not a program" if len(unknown) == 1 else "are not programs"}; the programs are {sc.strjoin(labels)}')
    def limits(total):
        """ The least and most each program can have, of a total """
        pairs = [by_program.get(label, (None, None)) if isinstance(bounds, dict) else (bounds or (None, None)) for label in labels]
        lo = np.array([0.0 if a is None else float(a) for a,b in pairs])
        hi = np.array([total if b is None else min(float(b), total) for a,b in pairs])
        return lo, hi

    def values(amounts):
        """ The parameters for an allocation: from the start of the new allocation, if given """
        out = {}
        for name,val in zip(names, amounts):
            raw = current[name]
            if begin is None or begin <= t0:
                out[name] = float(val)
            else: # Keyed by times on the sim's timeline, so a sim with dates reads them as it should
                old = {k:v for k,v in zip(raw.times, raw.values) if to_time(k) < begin} if isinstance(raw, ss.timeseries) else {}
                old = old or {t0:float(raw.at(as_year(t0), probe)) if isinstance(raw, ss.timeseries) else level(raw)} # The value before the new allocation
                out[name] = ss.timeseries({**old, begin:float(val)})
        return out

    what = goal.result
    sign = goal.sign
    def read(run):
        if callable(what):
            return float(what(run))
        modname, _, key = str(what).rpartition('.')
        mod = run.diseases[modname] if modname else run.declared[0]
        vals = np.asarray(mod.results[key].values)
        i = len(vals) - 1 if at is None else int(np.argmin(abs(np.asarray(run.t.yearvec) - as_year(to_time(at)))))
        return float(vals[i])

    runner = sim.new(pars=values(before), verbose=0).init() # Built with the spending as it will be given, so a restart can change it
    restart = runner._compiled_reason() is None
    n_runs = 0
    def run(amounts):
        nonlocal n_runs
        n_runs += 1
        if restart:
            return runner.restart(pars=values(amounts)).run()
        return sim.new(pars=values(amounts), verbose=0).run()
    value_before = read(run(before))
    scale = max(abs(value_before), 1e-12)

    def allocate(total, x0):
        """ The best allocation of a total (as amounts), its value, its run, and SciPy's result, from a starting allocation (as fractions) """
        lo, hi = limits(total)
        if total <= 0:
            best = run(np.zeros(len(names)))
            return np.zeros(len(names)), read(best), best, None
        objective = lambda x: sign*read(run(x*total))/scale
        res = spo.minimize(objective, x0, method='SLSQP', bounds=list(zip(lo/total, hi/total)),
                           constraints=[dict(type='eq', fun=lambda x: x.sum() - 1)], options=dict(maxiter=maxiter))
        x = np.clip(res.x, lo/total, hi/total)
        x = x/x.sum()
        best = run(x*total)
        return x*total, read(best), best, res

    T = sc.timer()
    fracs = before/before.sum() if before.sum() > 0 else np.full(len(names), 1/len(names)) # The current fractions, which the search starts from
    if target is None:
        alloc, value, best, res = allocate(total, fracs)
        scaled = fracs*total # The current allocation, scaled to the total
        lo, hi = limits(total)
        if total > 0 and np.all((lo <= scaled) & (scaled <= hi)): # The search can end worse than it started
            start_value = value_before if np.allclose(scaled, before) else read(run(scaled))
            if sign*value > sign*start_value:
                alloc, value, best = scaled, start_value, run(scaled)
    else:
        reached = lambda value: sign*value <= sign*target
        most = limits(np.inf)[1].sum() # The most that can be spent, if every program has an upper bound
        least = limits(0)[0].sum() # And the least
        tried = lambda tot, value: print(f'  Total {tot:,.6g}: {what} {value:,.6g} at best ({"reaches" if reached(value) else "does not reach"} {target:,.6g})') if verbose else None
        high = min(max(total, least), most)
        out = allocate(high, fracs)
        tried(high, out[1])
        low = least
        for i in range(10): # Double the total until it reaches the target
            if reached(out[1]):
                break
            if high >= most:
                break
            low, high = high, min(2*high, most)
            out = allocate(high, out[0]/out[0].sum() if out[0].sum() > 0 else fracs)
            tried(high, out[1])
        if not reached(out[1]):
            raise ValueError(f'sim.optimize() could not reach {what} = {target:,.6g}: the best allocation of {high:,.6g} gives {out[1]:,.6g}')
        for i in range(30): # Halve the interval between a total that does not reach the target and one that does
            if high - low <= 0.01*high:
                break
            mid = (low + high)/2
            trial = allocate(mid, out[0]/out[0].sum())
            tried(mid, trial[1])
            if reached(trial[1]):
                high, out = mid, trial
            else:
                low = mid
        alloc, value, best, res = out
    if verbose:
        print(f'Optimized {what}: {value_before:,.6g} to {value:,.6g}' + (f', with a total of {alloc.sum():,.6g}' if target is not None else '') + f', in {n_runs} runs ({T.toc(output=True):.1f} s)')
    return Optimization(alloc=dict(zip(labels, alloc)), value=value, total=float(alloc.sum()), target=target, alloc_before=dict(zip(labels, before)), value_before=value_before,
                        sim=best, n_runs=n_runs, what=str(getattr(what, '__name__', what)), converged=bool(res.success) if res is not None else True, why=str(res.message) if res is not None else 'nothing to allocate')


def log_scale(lows, highs):
    """ Which values are searched (and sampled) on a log scale: those with wide positive bounds """
    return (lows > 0) & (highs/np.maximum(lows, 1e-300) >= 10)


def central_slopes(fn, x, hs):
    """ The derivative of fn (a number or an array) along each value of x, by central differences with steps hs """
    return np.array([(fn(x + h*e) - fn(x - h*e))/(2*h) for h,e in zip(hs, np.eye(len(x)))])


def bound_value(b, raw):
    """ A bound of a parameter in the unit of its value: a typed bound (e.g. `ss.days(3)`) is converted to the type of the parameter, and a bound of a date (e.g. "2024-01-01") to a year, as the date is fitted """
    if ss.internals.timeline.is_date(raw):
        return ss.date(b).years
    return (type(raw)(b) if isinstance(raw, ss.TimePar) else b).value if isinstance(b, ss.TimePar) else b


def set_bounds(probe, name, bounds):
    """ Give the parameter of this name (or 'module.name') in an initialized sim these bounds, as `sim.fit(pars=dict(beta=[0.1, 1]))` does """
    found = [p for mod in probe.declared for n,p in mod.graph.pars.items() if name in (n, f'{mod.name}.{n}')]
    found += [p for mod in probe.modules if isinstance(mod.pars, ss.Pars) for n,p in mod.pars.bounded().items() if name in (n, f'{mod.name}.{n}')]
    found += [p for n,p in probe.pars.bounded().items() if n == name]
    if not found:
        errormsg = f'pars= gives bounds for "{name}", which is no parameter of a declared module, nor one given as ss.par; give it as one to fit it, e.g. ss.Sim(..., pars={{"{name}": ss.par(0.3, bounds={list(bounds)})}})'
        raise ValueError(errormsg)
    for p in found:
        p.bounds = ss.par(p.raw, bounds=bounds).bounds # Checked as ss.par() checks them
    return


def bounded_pars(probe, pars=None, unused=()):
    """
    The parameters with bounds in an initialized sim, as `sim.fit()` and `sim.sensitivity_analysis()` vary them

    Args:
        probe (Sim): an initialized sim
        pars (list or dict): the names to take (default: all with bounds), or their bounds by name, e.g. dict(beta=[0.1, 1])
        unused (set): the ids of parameters to leave out (those of likelihoods not used)

    Returns the parameters by name, and the names of those that set the mixing when the sim is built: of networks that a compartmental run turns into contact rates (those of the movement between places are worked out again on a restart: see `ss.Sim.restart()`).
    """
    given = dict(pars) if isinstance(pars, dict) else {} # Bounds given with the names, e.g. pars=dict(beta=[0.1, 1])
    if pars is not None: # A module by its default name, e.g. 'sir.beta' for an ss.SIR called measles
        pars = [name.name if isinstance(name, ss.par) and name.name else name for name in pars] # A parameter itself, by its name
        if bad := [name for name in pars if not isinstance(name, str)]:
            errormsg = f'pars= takes the names of parameters, not {bad[0]} ({type(bad[0]).__name__}); a fit varies parameters, not an expression of them; for a product, whose factors the data cannot tell apart, fit one and hold the other, e.g. pars=["beta"]'
            raise TypeError(errormsg)
        pars = [ss.utils.own_name(probe.modules, name) for name in pars]
    for name,b in zip(pars or [], given.values()): # Set on the probe's own copy of each parameter, which the fit reads them from
        if b is not None:
            set_bounds(probe, name, b)
    fitted = ss.internals.gradients.declared_pars(probe, lambda mod, name, p: id(p) not in unused and p.bounds is not None and (pars is None or name in pars or f'{mod.name}.{name}' in pars)) # Leaving out the parameters of likelihoods not used in this fit
    mixed = getattr(probe, 'mixed', []) if not probe.solver.agents else [] # Networks that a compartmental run turns into contact rates
    contacts = [] # Their parameters that are fitted, which set the contact rates when the sim is built
    coded = [(mod, name, p) for mod in list(probe.modules) + mixed if isinstance(mod.pars, ss.Pars) for name,p in mod.pars.bounded().items()] # A parameter that a module's code reads (written as code, or the coded part of a declared one), given as ss.par with bounds, e.g. ssl.HIV(beta=ss.par(0.01, bounds=[0.001, 0.1])); see ss.Pars.bounded()
    for mod,name,p in coded:
        if any(p is q for q in fitted.values()): # One ss.par shared by several modules (e.g. a beta for every genotype) is fitted once
            continue
        if p.bounds is not None and (pars is None or name in pars or f'{mod.name}.{name}' in pars):
            taken = name in fitted or any(name in m.pars for m in probe.declared if m is not mod) or any(n == name and q is not p for m,n,q in coded) # Named with its module if the name alone is ambiguous, e.g. "hpv16.rel_beta"
            fitted[f'{mod.name}.{name}' if taken else name] = p
            if any(mod is net for net in mixed):
                contacts.append(f'{mod.name}.{name}')
    for name,p in (probe.pars.bounded() | getattr(probe, 'built_pars', {})).items(): # A sim parameter given as ss.par, e.g. ss.Sim(n_agents=ss.par(5000, bounds=[1000, 20000])), or one read when the sim is built (see ss.solvers.build.adopt_built_pars()): each value is a new sim (see ss.Sim.new())
        if p.bounds is not None and (pars is None or name in pars) and name not in fitted:
            fitted[name] = p
    return fitted, contacts


def staged_pars(probe, fitted):
    """ The names of the fitted parameters inside a dwell time that is a distribution (e.g. `ss.gamma(mean=ss.par(...), std=...)`), which a compartmental run lays out as Erlang stages when the sim is built (see `ss.solvers.Engine.init_dwells()`), so a new value needs a new sim """
    if probe.solver.agents:
        return []
    durs = [x.dur for mod in probe.declared for x in list(mod.graph.transitions.values()) + list(mod.graph.transfers.values()) if x.dur is not None]
    inside = {id(val) for dur in durs if isinstance(dist := ss.internals.transitions.by_dist(dur.raw), ss.Dist) for val in dist.pars.values()}
    return [name for name,p in fitted.items() if id(p) in inside]


def expand(probe, fitted):
    """
    Each parameter that has several values as one entry for each, as a fit fits them and a gradient is taken with respect to them

    A value for each level of one stratification (`ss.par(ss.by(patch=[...]), bounds=)`) is "beta[a]", "beta[b]", ...,
    with the same bounds and prior; an array with bounds for each element (`ss.par(np.array([...]), bounds=[lows, highs])`)
    is "knots[0]", "knots[1]", ..., except the elements whose bounds are equal (fixed); and a time series
    (`ss.par(ss.timeseries(...), bounds=)`) is "R[0]", "R[7]", ..., by its times. A parameter without bounds has every element.

    Returns the parameters by name, with those as their entries; the position of each level, by name; and each element (of an array
    or a time series) as an `sc.obj` with `key` (the parameter's name), `i` (the position), `low` and `high` (the bounds), by name
    """
    out, levels, elements = sc.obj(), {}, {}
    for key,p in fitted.items():
        raw = p.raw
        if isinstance(raw, ss.by):
            for i,label in enumerate(vector_labels(probe, raw, key)):
                out[f'{key}[{label}]'] = p
                levels[f'{key}[{label}]'] = i
        elif isinstance(raw, (np.ndarray, ss.timeseries)):
            n = len(raw.values) if isinstance(raw, ss.timeseries) else raw.size
            bounds = p.bounds if p.bounds is not None else [-np.inf, np.inf]
            lows, highs = [np.broadcast_to(np.asarray([bound_value(v, element(raw, 0)) for v in np.ravel(b)] if isinstance(b, (list, np.ndarray)) else bound_value(b, element(raw, 0)), dtype=float), n) for b in bounds]
            labels = [str(t) for t in raw.times] if isinstance(raw, ss.timeseries) else range(n)
            for i,label in zip(np.flatnonzero(lows < highs), np.asarray(labels, dtype=object)[lows < highs]):
                out[f'{key}[{label}]'] = p
                elements[f'{key}[{label}]'] = sc.obj(key=key, i=i, low=lows[i], high=highs[i]) # The parameter's name, the position, and the bounds
        else:
            out[key] = p
    return out, levels, elements


def element(raw, i):
    """ Element i of an array, or value i of a time series """
    return raw.values[i] if isinstance(raw, ss.timeseries) else raw.flat[i]


def with_element(raw, i, val, whole=None):
    """ An array or a time series with element i set to val: in `whole` if given (a copy made by an earlier call), else in a copy of raw """
    if whole is None:
        if isinstance(raw, ss.timeseries):
            whole = ss.timeseries(list(raw.times), list(raw.values), interpolation=raw.interpolation, period=raw.period)
        else:
            whole = np.array(raw, dtype=float)
    if isinstance(whole, ss.timeseries):
        if ss.internals.gradients.is_jax(val): # While the model is traced: the values as a list, which can hold it
            whole.values = list(whole.values)
        whole.values[i] = val
    elif ss.internals.gradients.is_jax(val) or ss.internals.gradients.is_jax(whole): # While the model is traced (see ss.internals.gradients.tracing())
        jnp = ss.internals.gradients.jax().numpy
        whole = jnp.asarray(whole).ravel().at[i].set(val).reshape(np.shape(whole))
    else:
        whole.flat[i] = val
    return whole


def typed(val, cls):
    """ A value as a number, or as the type of a typed parameter (see `start_values()`) """
    return cls(val) if cls is not None else val if ss.internals.gradients.is_jax(val) else float(val)


def to_pars(names, fitted, x, types, elements=None, external=None, levels=None):
    """
    The values of the modules' parameters, for `sim.new(pars=...)`: a level by its name ("beta[a]"), an array or a time series whole (with the elements not fitted as they were)

    Args:
        external (list): for each, whether it is a likelihood's own parameter, which is left out (see `Problem.set_lik_pars()`)
        levels (dict): the position of each level (see `expand()`), to gather the levels of a parameter as it was given, `ss.by(patch=[...])`, rather than by name
    """
    out = {}
    for k,(name,p,val) in enumerate(zip(names, fitted.values(), x)):
        val = typed(val, types[k])
        if external is not None and external[k]:
            continue
        elif levels and name in levels: # One value per level, gathered as the parameter was given
            key = name.rpartition('[')[0]
            out[key] = with_level(p.raw, levels[name], val, out.get(key))
        elif elements and name in elements:
            el = elements[name]
            out[el.key] = with_element(p.raw, el.i, val, out.get(el.key))
        else:
            out[name] = val
    return out


def entry(name, p, levels=None, elements=None):
    """ The value of an entry of `expand()`, as the parameter holds it (e.g. typed) """
    if levels and name in levels:
        return p.raw.items[levels[name]]
    elif elements and name in elements:
        return element(p.raw, elements[name].i)
    return p.raw


def type_of(raw):
    """ The type of a typed value (to keep its unit, or give a date), or None """
    return type(raw) if isinstance(raw, ss.TimePar) else ss.date if ss.internals.timeline.is_date(raw) else None


def start_values(raws):
    """ The values of entries of `expand()` as numbers (a date as a year), and the type of each typed one (see `type_of()`) """
    x0 = np.array([raw.value if isinstance(raw, ss.TimePar) else ss.date(raw).years if ss.internals.timeline.is_date(raw) else raw for raw in raws], dtype=float)
    return x0, [type_of(raw) for raw in raws]


def sensitivity(sim, pars=None, results=None, n=100, rand_seed=None, verbose=None):
    """
    Which parameters matter: Latin hypercube samples over the bounds of the parameters, with the partial rank correlation of each with a summary of each result

    Needs no data. A result is summarized by its peak and its final value (a flow by its peak and its
    total). A partial rank correlation near 1 or -1 means the result goes up or down with the parameter,
    with the others held fixed; near 0, that it does not matter, so it cannot be fitted either.

    Args:
        sim (`ss.Sim`): the sim, which is not changed
        pars (list): the names of the parameters (default: all that have bounds)
        results (list): the results, e.g. `['I']` (default: every count of a state, and every flow)
        n (int): the number of samples
        rand_seed (int): the seed of the samples
        verbose (bool): whether to print the table

    Returns a dataframe of the partial rank correlations, with a row for each parameter and a column for each summary of a result.
    """
    probe = sim.new(verbose=0).init()
    bounded = bounded_pars(probe, pars)[0]
    if not bounded:
        raise ValueError('sensitivity() needs parameters with bounds, e.g. beta = ss.par(0.3, bounds=[0.1, 0.5]).')
    names = list(bounded.keys())
    lows, highs = [np.array([float(bound_value(p.bounds[k], p.raw)) for p in bounded.values()]) for k in [0, 1]]
    logs = log_scale(lows, highs) # Sampled on a log scale, as fit() searches them
    unit = sps.qmc.LatinHypercube(d=len(names), seed=rand_seed if rand_seed is not None else 1).random(n)
    lo, hi = lows.copy(), highs.copy()
    lo[logs], hi[logs] = np.log(lows[logs]), np.log(highs[logs])
    X = lo + unit*(hi - lo)
    X[:, logs] = np.exp(X[:, logs]) # Only where on a log scale, since exp() of e.g. a year overflows
    types = [type_of(p.raw) for p in bounded.values()] # Each sample in the unit of its parameter, as its bounds are, not as a bare number in the sim's
    msim = ss.parallel(sim.new(verbose=0), pars={name:[typed(v, cls) for v in X[:, j]] for j,(name,cls) in enumerate(zip(names, types))}, verbose=False) # The samples are not scenarios to list
    summaries = sc.obj()
    counts = set() # The counts of a state, by module and name
    for mod in probe.modules:
        graph = getattr(mod, 'graph', None)
        states = [s.name for s in mod.auto_state_list] + (list(graph.states) if graph is not None else [])
        counts |= {(mod.name, state) for state in states}
    for modname,key,res in msim.sims[0].results.walk(): # Run by run, since the runs can differ in length (e.g. fitting the start)
        if modname is None or res.columns is not None:
            continue
        if results is not None and key not in results:
            continue
        if results is None and not ((modname, key) in counts or res.kind == 'flow'):
            continue
        vals = [np.asarray(s.results[modname][key].values) for s in msim.sims]
        summaries[f'{modname}.{key} peak'] = np.array([v.max() for v in vals])
        summaries[f'{modname}.{key} {"total" if res.kind == "flow" else "final"}'] = np.array([v.sum() if res.kind == 'flow' else v[-1] for v in vals])
    ranks = lambda v: sps.rankdata(v)
    RX = np.column_stack([ranks(X[:, j]) for j in range(len(names))])
    table = sc.dataframe(index=names)
    for label,y in summaries.items():
        ry = ranks(y)
        col = []
        for j in range(len(names)): # The correlation of what is left of the parameter and the result once the other parameters are regressed out
            others = np.column_stack([np.ones(n), np.delete(RX, j, axis=1)])
            res_x = RX[:, j] - others @ np.linalg.lstsq(others, RX[:, j], rcond=None)[0]
            res_y = ry - others @ np.linalg.lstsq(others, ry, rcond=None)[0]
            denom = np.sqrt((res_x**2).sum()*(res_y**2).sum())
            col.append(float(res_x @ res_y/denom) if denom > 0 else 0.0)
        table[label] = col
    if sc.ifelse(verbose, ss.options.verbose):
        print(f'Partial rank correlations, from {n} samples over the bounds:')
        print(table.round(2).to_string())
    return table


def likelihood_profile(sim, par, values=None, level=0.95, **kwargs):
    """
    The profile likelihood of one parameter: at each of its values, the others refitted by maximum likelihood (`sim.fit(pars=...)`), and the confidence interval it gives

    The interval is the values whose negative log-likelihood is within half the chi-squared quantile with one
    degree of freedom (1.92 for 95%) of the lowest. Unlike the spread of a point estimate, it also shows whether
    the data determine the parameter at all: a profile that stays flat to a bound does not end within it.

    For a deterministic sim (an ODE) whose data series all have a likelihood, and parameters with no priors, or with
    `priors=False` (so each refit is the maximum likelihood); a stochastic sim's estimates of the likelihood are noisy, and
    need a smoothed profile, which is not yet supported.

    Args:
        sim (`ss.Sim`): the sim, with data, which is not changed
        par (str): the name of the parameter to profile, one with a single value
        values (list): its values (default: the best fit of every parameter, 10 points spread over the bounds of this one, on the scale it is searched on, then 10 more at a time over the interval and the points next to it, until 5 are within it, at most 4 times)
        level (float): the confidence level of the interval
        kwargs (dict): passed to `sim.fit()` for each fit, e.g. `likelihood=`, `pars=` (the parameters to refit; default: all that have bounds), or `priors=False` (to profile the likelihood alone, for parameters that have priors)

    Returns an objdict with `table` (a dataframe with a row for each value: the value, the refitted values of the
    others, the negative log-likelihood `nll`, and whether the value is in the interval), `best` (the value with
    the lowest), `interval` (its low and high ends, where the profile crosses the threshold, interpolated between
    the values; an end that the values do not reach is the outermost of them, with a warning), and `threshold`.

    Examples:
        ```python
        prof = ss.fitting.likelihood_profile(sim, 'beta', likelihood=dict(cases=ss.poisson()))
        prof.interval # The 95% confidence interval of beta
        prof.table.plot('beta', 'nll')
        ```
    """
    kwargs.setdefault('verbose', 0)
    given = as_method(kwargs.get('method')) if not isinstance(kwargs.get('method'), (list, tuple)) else None
    problem = Problem(sim, **{k:kwargs[k] for k in ['pars', 'data', 'weights', 'likelihood', 'loss', 'penalty', 'priors', 'rand_seed'] if k in kwargs}, **(given.scoring if given is not None else {}), verbose=0)
    name_of = lambda key: key.rpartition('[')[0] if key in problem.levels else key
    if par in problem.levels or any(name_of(key) == par for key in problem.levels): # Before the check below, which "beta" for "beta[a]" fails
        level = par if par in problem.levels else next(key for key in problem.levels if name_of(key) == par)
        errormsg = f'likelihood_profile() takes a parameter with a single value, but "{par}" has a value for each level; to profile one by hand, refit the other parameters at each value v and score the fit: fit = sim.new(pars={{"{level}": v}}).fit(pars=[...]), then ss.fitting.loglik(fit.sim)'
        raise ValueError(errormsg)
    if par not in problem.names[:problem.n_model] and values is None:
        errormsg = f'likelihood_profile() takes a module parameter that is fitted (one with bounds), or its values=; "{par}" is not one of {sc.strjoin(dict.fromkeys(map(name_of, problem.names)))}'
        raise ValueError(errormsg)
    if problem.stochastic:
        errormsg = f'likelihood_profile() needs solver="ode", not solver="{problem.runner.solver}", whose likelihoods are noisy estimates; to profile by hand, estimate each: sim.init(); pf = ss.fitting.ParticleFilter(sim); then sim.restart(pars=dict({par}=v)) and pf(200) at each value v'
        raise ValueError(errormsg)
    others = [key for key in dict.fromkeys(map(name_of, problem.names)) if key != par]
    if not problem.use_lik or any(has for key,has in zip(problem.names, problem.priors) if name_of(key) in others):
        why = no_lik if not problem.use_lik else 'a parameter refitted has a prior, so a fit would maximize the posterior; give priors=False to fit without them, or refit only those without one, holding the rest at their values, with pars=[...]'
        raise ValueError(f'likelihood_profile() maximizes the likelihood, but {why}')
    calibrate = dict(kwargs, pars=others)
    cls = problem.types[problem.names.index(par)] if par in problem.names else None # Keep the unit of a typed value

    def point(value):
        """ The others refitted with the parameter fixed at this value """
        fixed = sim.new(pars={par:cls(value) if cls is not None else float(value)}, verbose=0)
        fixed.data = kwargs.get('data', sim.data)
        if others:
            with warnings.catch_warnings(): # Far from the best, the others are expected to end at their bounds
                warnings.simplefilter('ignore', ss.errors.AtBound)
                fit = fixed.fit(**calibrate)
            return dict({par:float(value)}, **dict(zip(fit.table.par, fit.table.best)), nll=fit.objective)
        return {par:float(value), 'nll':-loglik(fixed.run(), likelihood=kwargs.get('likelihood'), weights=kwargs.get('weights'))}

    threshold = sps.chi2.ppf(level, 1)/2
    if values is not None:
        rows = [point(v) for v in values]
    else:
        fit = sim.fit(**sc.mergedicts(kwargs, dict(pars=others + [par]) if 'pars' in kwargs else {}))
        best = dict(zip(fit.table.par, fit.table.best))
        rows = [dict({par:float(best[par])}, **{k:v for k,v in best.items() if k != par}, nll=fit.objective)]
        i = problem.names.index(par)
        lo, hi = problem.encode(problem.lows)[i], problem.encode(problem.highs)[i]
        decode = lambda z: float(np.exp(z) if problem.logs[i] else z)
        rows += [point(decode(z)) for z in np.linspace(lo, hi, 10)]
        for j in range(4): # Then 10 more over the interval and the points next to it, until there are 5 within it
            df = pd.DataFrame(rows).sort_values(par)
            within = np.flatnonzero(df.nll.values - df.nll.min() <= threshold)
            if len(within) >= 5:
                break
            zs = np.log(df[par].values) if problem.logs[i] else df[par].values
            zlo, zhi = zs[max(within[0] - 1, 0)], zs[min(within[-1] + 1, len(df) - 1)]
            rows += [point(decode(z)) for z in np.linspace(zlo, zhi, 12)[1:-1]] # Between the points already run
    table = pd.DataFrame(rows).sort_values(par).drop_duplicates(par).reset_index(drop=True)
    x, nll = table[par].values, table.nll.values
    table['within'] = nll - nll.min() <= threshold
    k = int(np.argmin(nll))
    ends = []
    for side in [-1, 1]: # Outward from the best, to where the profile first rises above the threshold
        j = k
        while 0 <= j + side < len(x) and nll[j + side] - nll[k] <= threshold:
            j += side
        if 0 <= j + side < len(x):
            a, b = nll[j] - nll[k], nll[j + side] - nll[k]
            ends.append(float(x[j] + (threshold - a)/(b - a)*(x[j + side] - x[j])))
        else:
            ss.warn(f'the profile of "{par}" stays within {threshold:.3g} of its lowest up to {x[j]:n}, the {"lowest" if side < 0 else "highest"} value, so the interval may extend beyond it; consider wider bounds or more values', ss.errors.AtBound)
            ends.append(float(x[j]))
    return sc.obj(table=table, best=float(x[k]), interval=tuple(ends), threshold=float(threshold))


def prior_draws(sim, n, rand_seed=None):
    """
    Values of the modules' parameters drawn from their priors (`ss.par(prior=...)`, truncated to the bounds if it has them, as the samplers use it; or uniform over the bounds of one with bounds and no prior), for `ss.parallel(sim, priors=True)`

    The draws are a Latin hypercube, as in `sim.sensitivity_analysis()`: each parameter's range is cut into
    `n` slices of equal probability with one draw in each, which covers it evenly in few runs.

    Returns a dict with a list of `n` values for each parameter that has a prior or bounds;
    a parameter with a value for each level (`ss.par(ss.by(age=[...]), prior=...)`) has a draw
    for each level, as "beta[a]", "beta[b]", ..., as `fit()` fits it.
    """
    probe = sim.new(verbose=0).init()
    drawn = sc.objdict() # The parameter behind each draw, named as sim.new() takes it ("a.beta" if another module has a beta of its own)
    for name,p in ss.internals.gradients.declared_pars(probe, lambda mod, name, p: p.prior is not None or p.bounds is not None).items():
        keys = [f'{name}[{label}]' for label in vector_labels(probe, p.raw, name)] if isinstance(p.raw, ss.by) else [name]
        drawn.update({key:p for key in keys})
    out = sc.obj()
    if drawn:
        unit = sps.qmc.LatinHypercube(d=len(drawn), seed=rand_seed).random(n)
    for (key,p),quantiles in zip(drawn.items(), unit.T if drawn else []):
        bounds = [bound_value(b, p.raw) for b in p.bounds] if p.bounds is not None else None # In the unit of the value, as the prior is
        if p.prior is None:
            vals = bounds[0] + quantiles*(bounds[1] - bounds[0])
        else:
            prior = sc.dcp(p.prior)
            prior.strict = False
            prior.init(trace=f'prior_{key}', seed=0, force=True)
            if p.bounds is not None: # The prior truncated to the bounds, as the samplers use it: the quantiles between those of the bounds
                try:
                    ends = [prior.cdf(b) for b in bounds]
                except NotImplementedError as e:
                    errormsg = f'The prior of "{key}" ({type(prior).__name__}) has no distribution function to truncate it to its bounds with; use e.g. ss.normal(), ss.lognormal(), ss.gamma(), ss.beta_dist(), or ss.uniform()'
                    raise TypeError(errormsg) from e
                quantiles = ends[0] + quantiles*(ends[1] - ends[0])
            vals = prior.ppf(quantiles)
        out[key] = [typed(v, type_of(p.raw)) for v in vals] # Typed, so a rate per year stays one in a sim in days
    if not out:
        errormsg = 'priors=True needs parameters with a prior or bounds, e.g. ss.par(0.3, prior=ss.normal(0.3, 0.05)) or ss.par(0.3, bounds=[0.1, 0.5])'
        raise ValueError(errormsg)
    return out


def fit_stages(sim, stages, verbose=None, **kwargs):
    """
    Staged fitting: run each method in turn, each starting from the best fit of the one before; see `sim.fit()` with `method=` a list

    Each stage is a method's name, or `ss.fitting.method()` with that method's settings. A stage
    that does not converge still hands its best point to a local search after it (a SciPy method,
    e.g. a Nelder-Mead polish after Optuna, which is needed most then); before any other method,
    or with no finite score, it stops the sequence (with a warning), and the fit returned is that
    of the last stage that converged, or else the best attempt. Whether the fit converged is the
    last stage's. The fit of every stage is kept, in `fit.stages`.

    Args:
        sim (Sim): the sim to fit
        stages (list): the stages, each a method's name, or an `ss.fitting.method()`
        verbose (bool): whether to say what is being done (default: `ss.options.verbose`)
        kwargs (dict): passed to `sim.fit()` for every stage

    Examples:
        ```python
        import starsim as ss

        beta = ss.par(0.3, bounds=[0.1, 1])
        S, I, R = ss.states('S I R')
        infection = S >> I @ beta*I
        sir = ss.Disease(infection, I >> R @ ss.days(8), init=dict(I=0.01), name='sir')
        pars = dict(total_pop=10_000, unit='day', stop=60)
        data = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().to_synthetic_data('I')
        fit = ss.Sim(sir, data=data, **pars).fit(method=[ss.fitting.method('optuna', n_trials=30), ss.fitting.method('nelder-mead', maxiter=100)]) # A search, then a polish
        print(fit.pars)
        ```
    """
    verbose = sc.ifelse(verbose, ss.options.verbose)
    stages = [as_method(stage) for stage in stages]
    fit, good, good_i = None, None, None
    fits = [] # Every stage's
    current = sim
    for i,stage in enumerate(stages):
        if verbose:
            print(f'Stage {i+1} of {len(stages)}: {stage.name}' + (f', started from stage {i}' if i else ''))
        fit = current.fit(method=stage, verbose=verbose, **kwargs)
        fits.append(fit)
        if fit.converged is False and i < len(stages) - 1: # Not None, which makes no claim (ABC-SMC)
            if stages[i+1].name in scipy_methods and np.isfinite(fit.objective):
                ss.warn(f'stage {i+1} ({stage.name}) did not converge ({fit.why}); stage {i+2} ({stages[i+1].name}) starts from its best point')
            else:
                ss.warn(f'stage {i+1} ({stage.name}) did not converge ({fit.why}), so the stages after it were not run; returning {"stage " + str(good_i) if good is not None else "its best attempt"}')
                fit = good if good is not None else fit
                break
        if fit.converged is not False:
            good, good_i = fit, i + 1
        current = fit.sim.new() # With the best-fit values
    fit.stages = fits
    return fit


def check_loss(loss):
    """ Raise an error for a loss that is not known (rather than using the default in its place) """
    if loss is not None and not callable(loss) and loss not in loss_names:
        errormsg = f'Unknown loss="{loss}"; the choices are {sc.strjoin(loss_names)}, or a function of the sim that returns a number'
        raise ValueError(errormsg)
    return


def check_likelihoods(liks, likelihood=None, loss=None, sim=None, verbose=None):
    """
    The likelihoods a fit uses, for every data series or for none: those found (see `likelihoods()`), or none if `loss=` is given
    over likelihoods declared on the outcomes, which is noted. Raises an error for some series with a likelihood and some without,
    or for likelihoods given with `likelihood=` together with `loss=`
    """
    having = [col for col,lik in liks.items() if lik is not None]
    missing = [col for col,lik in liks.items() if lik is None]
    if having and loss is not None:
        if likelihood is not None:
            errormsg = (f'loss= is the measure of a fit without likelihoods, but likelihood= gives the data series {sc.strjoin(having)} {"one" if len(having) == 1 else "likelihoods"}; '
                        f'the fit uses one or the other: leave out loss= or likelihood=')
            raise ValueError(errormsg)
        ss.note(f'the fit minimizes loss={loss if isinstance(loss, str) else getattr(loss, "__name__", "the function")!r}, in place of the likelihood{"s" if len(having) > 1 else ""} declared for {sc.strjoin(having)} (likelihood=False says so with no note)', sim=sim, verbose=verbose)
        return sc.obj({col:None for col in liks})
    if having and missing:
        errormsg = (f'The data series {sc.strjoin(having)} {"has" if len(having) == 1 else "have"} a likelihood but {sc.strjoin(missing)} {"does" if len(missing) == 1 else "do"} not, and a fit uses likelihoods for every series or for none; '
                    f'give the others one, e.g. likelihood=dict({missing[0]}=ss.poisson()), or one for every series, likelihood=ss.poisson(); or fit without likelihoods, with loss= or likelihood=False')
        raise ValueError(errormsg)
    return liks


def no_jax():
    """ Why there are no gradients in JAX regardless of the model, if there is a reason: JAX is not installed (a fit then takes them by finite differences) """
    return 'JAX is not installed' if importlib.util.find_spec('jax') is None else None


def default_method(sim, use_lik, no_grad=None, n_pars=None):
    """
    The fitting method that suits a sim, and why: always a point estimate (a posterior is asked for by name), so that what is installed does not change what a fit gives; see `sim.fit()`

    Args:
        sim (`ss.Sim`): the sim, initialized
        use_lik (bool): whether every data series has a likelihood (the fit is then the maximum likelihood, or the most probable values if there are priors)
        no_grad (str): why there are no gradients, if the fit knows a reason the sim does not (e.g. a parameter that sets contact rates)
        n_pars (int): the number of fitted parameters; a point estimate of one or two uses Nelder-Mead even with gradients, since it is faster there
    """
    no_grad = no_grad or ss.solvers.why_not(sim, 'jax') or no_jax()
    few = n_pars is not None and n_pars <= 2
    if not isinstance(sim.solver, ss.solvers.ode):
        method, why = 'optuna', 'a stochastic sim'
        posterior = 'pmcmc' if use_lik and ParticleFilter.reason(sim) is None else 'abc-smc'
    elif no_grad: # A random walk on the exact likelihood for a posterior (ABC-SMC gives none for a deterministic sim; see Problem.choose()), unless its modules are written as code, whose likelihood is that of one run
        method = 'nelder-mead' if few else 'l-bfgs-b'
        why = f'no gradients in JAX, since {no_grad}; ' + (f'{n_pars} fitted parameter{"s" if n_pars != 1 else ""}' if few else 'gradients by finite differences')
        posterior = 'pmcmc' if sim.declared else None
    else:
        method = 'nelder-mead' if few else 'l-bfgs-b'
        why = f'{n_pars} fitted parameter{"s" if n_pars != 1 else ""}, for which it is faster than gradients' if few else 'gradients by automatic differentiation'
        posterior = 'nuts'
    if use_lik and not few and sim.declared and isinstance(sim.solver, ss.solvers.ode): # It needs no gradients, and finds the best of several optima more often
        method, why = 'gauss-newton', 'a deterministic sim with a likelihood'
    if posterior in ['nuts', 'pmcmc'] and n_pars is not None and 3 <= n_pars <= 12 and sim.declared: # Chains on the sim itself are slow along the ridges that several parameters make
        posterior = 'emulator'
    if use_lik and posterior: # Every series has a likelihood, so a posterior can be asked for
        why += f'; for a posterior, method="{posterior}"'
    return method, why


class Problem(sc.prettyobj):
    """
    What a fit works on, built once: the fitted parameters (with their bounds, priors, scales, and levels), the data and how it is scored, and how the sim is run; see `sim.fit()`

    Each fitting method (see `methods`) is a function of a problem. Values are on one of three scales:
    the values themselves (`x`); the scale an optimizer searches on (`encode()`, the log of a value with wide
    positive bounds); and the scale a sampler or random walk moves on, on which every value is allowed
    (`to_z()`, the logit of each value's place between its bounds, of its log for wide bounds).

    Args: as for `sim.fit()`
    """
    def __init__(self, sim, pars=None, data=None, weights=None, likelihood=None, loss=None, penalty=None, priors=True, n_runs=None, reseed=None, particles=None, rand_seed=None, require_jax=True, die=False, verbose=None):
        pars = [pars] if isinstance(pars, str) else pars # One name, or several (or their bounds by name)
        if not priors: # A copy, since the priors of a likelihood's own parameters are cleared below, and these are the user's
            likelihood = sc.dcp(likelihood)
        base = sim.new(verbose=0)
        self.require_jax = require_jax
        self.die = die # Whether a run that raises stops the fit; if not, its point is scored as impossible, and the error kept in self.raised
        self.raised = []
        self.rand_seed = sc.ifelse(rand_seed, base.pars.rand_seed) # A fit is reproducible, as a sim is
        if data is not None:
            base.data = data
        probe = sim.new(verbose=0) # To find the parameters and check the data
        if data is not None:
            probe.data = data
        probe.init()
        if probe.data is None and not callable(loss): # A loss that is a function of the sim brings its own data
            raise ValueError('fit() needs data: attach it to the sim with ss.Sim(..., data=...), with one column named like each result to fit; or give loss= as a function of the sim that returns the loss.')
        self.verbose = verbose = sc.ifelse(verbose, ss.options.verbose)
        check_loss(loss)
        if probe.data is not None and not callable(loss): # Every column is compared with its result, so one that matches none is an error; a loss that is a function of the sim reads what it needs
            ss.results.check_data(probe, probe.data, die=True)
        self.base, self.likelihood, self.weights, self.loss = base, likelihood, weights, loss

        # The parameters
        liks = check_likelihoods(likelihoods(probe, likelihood=likelihood), likelihood=likelihood, loss=loss, verbose=verbose)
        self.use_lik = use_lik = any(lik is not None for lik in liks.values())
        used = [id(val) for lik in liks.values() if use_lik and lik is not None for val in lik_pars(lik).values()]
        unused = [id(val) for mod in probe.declared for oc in mod.graph.outcomes.values() if oc.likelihood is not None for val in lik_pars(oc.likelihood).values() if id(val) not in used]
        fitted, contacts = bounded_pars(probe, pars, unused)
        staged = staged_pars(probe, fitted)
        settings = [key for key in fitted if key in probe.pars.bounded() or key in getattr(probe, 'built_pars', {})] # Sim parameters, and those read when the sim is built, for which it is built again
        fitted, self.levels, self.elements = expand(probe, fitted) # A value for each level, an array, or a time series: each value fitted on its own
        levels, elements = self.levels, self.elements
        self.n_model = len(fitted)
        if use_lik:
            for col,lik in liks.items(): # A parameter of a likelihood given at calibration time, with bounds, is fitted too
                for key,val in lik_pars(lik).items():
                    if isinstance(val, ss.par) and val.module is None and val.bounds is not None and (pars is None or val.name in pars):
                        fitted[val.name or f'{col}_{key}'] = val
            if verbose:
                print(f'Using the likelihood: the sum of the log-likelihoods of {sc.strjoin(liks.keys())}, treated as independent' + (' (weighted)' if weights else ''))
        if not fitted:
            raise ValueError('fit() found no parameter with bounds; give the parameters to fit bounds, e.g. beta = ss.par(0.1, bounds=[0.01, 0.5]).')
        if not priors: # Each uniform over its bounds; the probe's copies (and the likelihood's), which only the fit reads priors from
            for p in fitted.values():
                p.prior = None
        self.fitted = fitted
        self.names = names = list(fitted.keys())
        self.products = product_pairs(probe, names[:self.n_model]) # Parameters that the data cannot tell apart, from the model
        self.penalty_fn = penalty
        raws = [entry(name, p, levels, elements) for name,p in fitted.items()]
        bounds = [(elements[name].low, elements[name].high) if name in elements else [bound_value(b, raw) for b in p.bounds] for name,p,raw in zip(names, fitted.values(), raws)]
        self.lows, self.highs = [np.array([b[k] for b in bounds], dtype=float) for k in [0, 1]]
        self.x0, self.types = start_values(raws) # Keep the unit of typed values
        self.logs = logs = log_scale(self.lows, self.highs)
        if verbose and logs.any():
            print(f'Searching on a log scale: {sc.strjoin(np.array(names)[logs])}')
        self.external = [i >= self.n_model for i in range(len(fitted))] # Parameters of a likelihood given at calibration time
        self.priors = [p.prior is not None for p in fitted.values()]
        self.frozen = [freeze_prior(p) for p in fitted.values()] # Each prior as SciPy's distribution, made once: making one copies the prior, which takes far longer than a run
        self.use_map = False # Set with the method; see choose()
        self.base_lows = self.encode(self.lows) # The scale for sampling and random walks: see to_x()
        self.span = self.encode(self.highs) - self.base_lows
        self.search_bounds = list(zip(self.base_lows, self.encode(self.highs))) # For SciPy, on the scale searched on

        # How it is run and scored
        self.stochastic = not isinstance(probe.solver, ss.solvers.ode)
        self.n_runs = sc.ifelse(n_runs, 4 if self.stochastic and not probe.solver.agents else 1) # A stochastic compartmental sim is scored over several runs, so the fit is not to one draw of chance; agents, whose runs are slow, by one run a point, as Optuna's search averages over nearby points
        self.seeds = [sc.ifelse(base.pars.rand_seed, 1) + i for i in range(self.n_runs)] # The same seeds at every point (common random numbers), so the score changes only with the values
        self.reseed = reseed
        self.fresh = False # Whether each evaluation takes seeds of its own; see choose()
        self.given = sc.objdict(n_runs=n_runs, particles=particles) # How points are scored, if given; see choose()
        self.particles = None # The particles of the filter that scores each point, if one does; see choose()
        self.runner = runner = base.new() # If the sim is nothing but compartments, it is built once and restarted for each evaluation
        runner.data = base.data
        self.can_restart = runner.init()._compiled_reason() is None and not contacts and not settings and not staged # The mixing is worked out when the sim is built, as are its sim parameters and the stages of its dwell times, so a new value needs a new sim
        self.no_grad = (ss.solvers.why_not(runner, 'jax') or (f'{contacts[0]} sets the mixing when the sim is built' if contacts else None) or (f'{settings[0]} is a sim parameter' if settings else None)
                        or (f'{staged[0]} sets the stages of a dwell time when the sim is built' if staged else None) or no_jax()) # Why there are no gradients, if there are not
        self.trials = [] # Every evaluation
        return

    def choose(self, method=None):
        """ The fitting method: the one given, checked against what the sim allows, or the default (see `default_method()`) """
        verbose = self.verbose
        if method is None:
            method, why = default_method(self.runner, self.use_lik, no_grad=self.no_grad, n_pars=len(self.fitted))
            if verbose:
                print(f'Fitting by {method} ({why}; override with method=)')
        self.method = method
        if method in ['gauss-newton', 'emulator']:
            ridges.check(self, method)
        self.use_map = self.use_lik and any(self.priors) and method not in sampling_methods and method != 'if2' # A posterior method uses the priors itself, and IF2 finds the maximum likelihood
        self.fresh = self.stochastic and sc.ifelse(self.reseed, method == 'optuna') # Optuna's search learns from nearby points, so with fresh seeds at each it averages over chance, rather than fitting one seed's realization; a local method needs the same seeds, or its steps follow the noise
        filtered = ParticleFilter.reason(self.runner)
        self.choose_scoring(method, filtered)
        if verbose and self.stochastic and method not in ['pmcmc', 'smc', 'abc-smc', 'if2', 'emulator']: # Which take a run of their own for each point
            seeds = 'fresh seeds at each point' if self.fresh else ('the same seeds at every point' if self.n_runs > 1 and not self.particles else 'the same seed at every point')
            options = 'particles=..., n_runs=..., reseed=...' if method == 'optuna' else 'n_runs=..., reseed=...'
            print(f'Scoring each point by {self.scored_by()}, with {seeds} (override with sim.fit(method="{method}", {options}))')
        if verbose and self.use_map:
            print(f'Minimizing the negative log-posterior, since {sc.strjoin(np.array(self.names)[self.priors])} {"has a prior" if sum(self.priors) == 1 else "have priors"}')
        if self.penalty_fn is not None and method in ['nuts', 'if2']: # With the other posterior methods, it is minus the log of a factor of the prior (see Problem.logprior())
            why = 'finds the maximum likelihood, without the priors' if method == 'if2' else 'needs the prior as a function in JAX'
            raise ValueError(f'penalty= is added to what a best fit minimizes, and with a posterior method is minus the log of a factor of the prior, but method="{method}" {why}; use method="smc" or "pmcmc", or give the parameters priors (ss.par(..., prior=...))')
        elif method == 'nuts' and (not self.use_lik or self.no_grad):
            why = no_lik if not self.use_lik else f'it has no gradients, since {self.no_grad}'
            other = f'; for this sim, use {self.posterior_methods(filtered)}' if self.use_lik else ''
            raise ValueError(f'method="nuts" gives a posterior, which needs a likelihood for every data series and the gradients of a sim run in JAX, but {why}{other}.')
        elif method == 'pmcmc' and (not self.use_lik or ((self.stochastic or not self.runner.declared) and filtered)): # A deterministic sim's likelihood is exact, so it needs no filter; that of modules written as code is one run's
            why = no_lik if not self.use_lik else filtered
            other = f'; for this sim, use {self.posterior_methods(filtered)}' if self.use_lik else ''
            raise ValueError(f'method="pmcmc" gives a posterior, which needs a likelihood for every data series and a declared model, deterministic (an ODE) or stochastic compartments that run whole, in one compiled call, but {why}{other}.')
        elif method == 'smc' and not self.use_lik:
            raise ValueError(f'method="smc" gives a posterior, which needs a likelihood for every data series, but {no_lik}; for a posterior without one, use method="abc-smc" (for a stochastic sim)')
        elif method == 'abc-smc' and not self.stochastic: # Every run at the same values is the same, so the tolerance shrinks toward zero and the population with it, by as much as the generations allow
            errormsg = ('method="abc-smc" gives no posterior for a deterministic sim (solver=ode): its runs have no chance in them, so the width of what it gives is set by the number of generations, not by the data. '
                        + ('For a posterior, use the likelihood: method="pmcmc" (a random walk on the exact likelihood) or method="nuts" (with gradients).' if self.use_lik else
                           'A posterior needs a likelihood for every data series (e.g. likelihood=ss.poisson()), and then method="pmcmc" or method="nuts"; for a best fit by a loss, leave out method=.'))
            raise ss.CapabilityError(errormsg)
        elif method == 'if2' and (not self.use_lik or filtered or self.levels or self.elements or self.n_model < len(self.fitted)):
            why = no_lik if not self.use_lik else filtered or ('a parameter has several values' if self.levels or self.elements else 'a parameter of a likelihood is fitted')
            other = f'; for this sim, use {self.posterior_methods(filtered)}' if self.use_lik else ''
            raise ValueError(f'method="if2" needs a likelihood for every data series and a stochastic compartmental sim that runs whole, in one compiled call, and fits the parameters of the modules\' rates, but {why}{other}')
        return method

    def posterior_methods(self, filtered):
        """ The methods that give a posterior of this sim, which has a likelihood for every data series, for a message about one that cannot (see `choose()`) """
        if (not self.stochastic and self.runner.declared) or not filtered: # As choose() allows particle MCMC
            return 'method="emulator", "pmcmc", or "smc"'
        elif not self.stochastic:
            return 'method="smc"'
        return 'method="smc" (on the mean likelihood of several runs) or "abc-smc" (on a distance from the data); for a best fit, method="optuna"'

    def choose_scoring(self, method, filtered):
        """
        How Optuna (and particle MCMC, for the points it starts its chains from, and SMC, for the score it reports) scores each point of a stochastic sim: by default, where the particle filter can run the sim, by its estimate of the
        log-likelihood (the log of the mean over the runs the parameters could give of the likelihood of the data), with `particles` particles;
        otherwise (agents, a loss, or a sim the filter cannot run, or with `n_runs=` given) by the mean of the runs' log-likelihoods (or losses)
        """
        given = self.given
        if given.particles is not None and given.n_runs is not None:
            raise ValueError('method="optuna" scores each point by a particle filter (particles=) or by the mean of several runs (n_runs=), not both')
        if method not in ['optuna', 'pmcmc', 'smc', 'emulator'] or not self.stochastic or given.n_runs is not None:
            return
        why = filtered or ('the data series have no likelihood' if not self.use_lik else None) or (None if self.can_restart else 'a fitted parameter is a sim parameter, or sets its mixing or the stages of a dwell time, so the sim is built again for each point')
        if given.particles is not None and why:
            raise ValueError(f'particles= scores each point by a particle filter, which cannot run this sim, since {why}; leave out particles= to score it by the mean of several runs (n_runs=)')
        if why is None:
            self.particles = sc.ifelse(given.particles, default_particles)
            self.pfilter = ParticleFilter(self.runner.restart(), likelihood=self.likelihood, weights=self.weights)
        return

    def scored_by(self):
        """ How each point is scored, in words: a particle filter, the mean of several runs, or one run """
        if self.particles:
            return f'a particle filter of {self.particles} particles'
        return f'the mean of {self.n_runs} runs' if self.n_runs > 1 else 'one run'

    @property
    def label(self):
        """ What the objective measures, as it is printed and kept as `fit.measure`; e.g. for a stochastic sim without a particle filter, the mean log-likelihood of runs, which is not the likelihood (the log of the mean) """
        kind = 'log-posterior' if self.use_map else 'log-likelihood'
        if not self.stochastic:
            return f'negative {kind}' if self.use_lik else 'loss'
        elif self.particles:
            return f'negative {kind} (estimated by {self.scored_by()})'
        elif self.n_runs > 1:
            return f'negative mean {kind} of {self.n_runs} runs' if self.use_lik else f'mean loss of {self.n_runs} runs'
        return f'negative {kind} of one run' if self.use_lik else 'loss of one run'

    def to_pars(self, x):
        """ The values of the modules' parameters, for `sim.new(pars=...)` (see `to_pars()`); the values of a likelihood's own parameters are set on them """
        self.set_lik_pars(x)
        return to_pars(self.names, self.fitted, x, self.types, self.elements, self.external, levels=self.levels)

    def set_lik_pars(self, x):
        """ Set the values of the likelihoods' own parameters (those given at calibration time), which are not module parameters """
        for p,val,cls,ext in zip(self.fitted.values(), x, self.types, self.external):
            if ext:
                p.value = typed(val, cls)
        return

    def as_ode(self):
        """ The same fit of the sim's ODE, with its own record of evaluations (for a stochastic sim) """
        ode = sc.cp(self)
        ode.base = self.base.new(solver='ode')
        ode.base.data = self.base.data
        ode.runner = ode.base.new()
        ode.runner.data = ode.base.data
        ode.runner.init()
        ode.stochastic, ode.particles, ode.n_runs, ode.trials = False, None, 1, []
        return ode

    def guard(self, fn, bad):
        """ `fn`, a function that runs the sim at a point and scores it, which with `die=False` returns `bad` (the score of an impossible point) if the run raises, keeping the error """
        def guarded(*args, **kwargs):
            if self.die:
                return fn(*args, **kwargs)
            try:
                return fn(*args, **kwargs)
            except ss.CapabilityError: # What the solver cannot run, or not compiled (see ss.options.require_compiled), which is not about the point
                raise
            except Exception as e:
                self.raised.append(f'{type(e).__name__}: {e}')
                return bad
        return guarded

    def restart(self, x):
        """ The runner, restarted with these values """
        return self.runner.restart(pars=self.to_pars(x))

    def run(self, x, seed=None, fresh=False):
        """ A run of the sim with these values: the runner restarted if it can be, else a new sim """
        if self.can_restart and not fresh:
            return self.runner.restart(pars=self.to_pars(x), rand_seed=seed).run()
        kw = {} if seed is None else dict(rand_seed=seed)
        new = self.base.new(pars=self.to_pars(x), **kw)
        new.data = self.base.data
        return new.run()

    def measure(self, sim):
        """ The score of a run: minus its log-likelihood, or its loss """
        return -loglik(sim, likelihood=self.likelihood, weights=self.weights) if self.use_lik else mismatch(sim, weights=self.weights, loss=self.loss)

    def logprior(self, x):
        """ The log of the prior's density at these values: each parameter's own, times exp(-penalty) for a penalty (see `sim.fit()`) """
        out = sum(logprior(p, val, frozen=f) for p,val,f in zip(self.fitted.values(), x, self.frozen))
        return out - self.penalty_of(x) if self.penalty_fn is not None else out

    def logpriors(self, X):
        """ The same at each of several points (rows) """
        out = sum(logprior(p, X[:, j], frozen=f) for j,(p,f) in enumerate(zip(self.fitted.values(), self.frozen)))
        return out - np.array([self.penalty_of(x) for x in X]) if self.penalty_fn is not None else out

    def penalty_of(self, x):
        """ The penalty given on these values (`penalty=`), as a number """
        return float(self.penalty_fn(self.to_pars(x)))

    def penalty(self, x):
        """ Minus the log of the priors, so that with likelihoods an optimizer finds the most probable values (the maximum a posteriori) rather than ignoring the priors; plus the penalty given on the values (`penalty=`) """
        out = -sum(logprior(p, val, frozen=f) for p,val,f,has in zip(self.fitted.values(), x, self.frozen, self.priors) if has) if self.use_map else 0.0
        return out + (self.penalty_of(x) if self.penalty_fn is not None else 0.0)

    def scores(self, x, number=None):
        """ The scores of these values: minus the particle filter's estimate of the log-likelihood (one score), or the score of each run. With fresh seeds, evaluation `number` (default: the next) takes seeds after those of the evaluations before it """
        return self.guard(self._scores, [np.inf])(x, number)

    def _scores(self, x, number=None):
        """ The scores of these values (see `scores()`), raising if a run does """
        offset = sc.ifelse(number, len(self.trials)) if self.fresh else 0 # Seeds of this evaluation's own
        if self.particles:
            seed = self.seeds[0] + offset
            self.runner.restart(pars=self.to_pars(x), rand_seed=seed) # With its own start, if the start is drawn
            return [-self.pfilter(self.particles, rand_seed=seed)]
        return [self.measure(self.run(x, seed=seed + self.n_runs*offset)) for seed in self.seeds]

    def objective(self, x, number=None):
        """ What an optimizer minimizes: the mean of the scores (see `scores()`), plus the penalty of the priors; each evaluation is recorded """
        value = float(np.mean(self.scores(x, number))) + self.penalty(x)
        self.trials.append(dict(zip(self.names, x), objective=value))
        return value

    def jax_density(self):
        """
        Minus the log-likelihood and its gradient as one compiled function in JAX (see `ss.internals.gradients.Density`), or None if the
        model is not covered (or not every series has a likelihood); built the first time it is asked for. With many values it is
        differentiated in reverse mode, in one pass, rather than in one direction per value
        """
        return self.compiled_density

    @functools.cached_property
    def compiled_density(self):
        """ The function that `jax_density()` gives, compiled when first called, or None """
        if not self.use_lik:
            return None
        density = self.density
        if isinstance(density, ss.internals.gradients.Unsupported):
            self.python_in_loop(f'the log-likelihood in JAX does not cover {density} yet', 'the gradients')
            return None
        density.priors = False
        jax = ss.internals.gradients.jax()
        d = len(self.x0)
        reverse = self.reverse_mode(density)
        adaptive = [run for run in density.runs if not run.n_sub] # The runs whose substeps are worked out as the run goes
        compiled = []
        if reverse: # Each step takes a fixed number of substeps, as reverse mode needs: as many as the run at the start needs (an optimizer, unlike a sampler, needs no one function over the bounds), and more if a step needs them (see call())
            with jax.enable_x64(True):
                need = float(jax.jit(lambda x: density.evaluate(x)[1])(jax.numpy.asarray(self.x0, dtype=float)))
            density.reverse()
            for run in adaptive:
                run.n_max = int(2**np.ceil(np.log2(max(need, 1))))
            def fn(x):
                (value, need), grad = jax.value_and_grad(lambda x: density.evaluate(x), has_aux=True)(x)
                return -value, -grad, need
        else:
            def fn(x): # Every partial derivative, in forward mode
                (values, needs), (slopes, _) = jax.vmap(lambda e: jax.jvp(density.evaluate, (x,), (e,)))(jax.numpy.eye(d))
                return -values[0], -slopes, 0
        def call(x):
            with jax.enable_x64(True):
                while True:
                    if not compiled: # A new function each time, since JAX keeps the trace of one it has seen, with the old n_max in it
                        compiled.append(ss.solvers.backends.timed_first_call(jax.jit(lambda x: fn(x)), 'the gradient of the log-likelihood', 'JAX', 0.5, 5))
                    value, grad, need = compiled[0](jax.numpy.asarray(x, dtype=float))
                    if not reverse or not adaptive or need <= min(run.n_max for run in adaptive):
                        return float(value), np.array(grad, dtype=float) # A copy, since JAX's is read-only
                    for run in adaptive: # Taken again with more substeps, rounded up so that it is compiled again only a few times
                        run.n_max = max(run.n_max, int(2**np.ceil(np.log2(float(need)))))
                    compiled.clear()
        return call

    def new_density(self):
        """ The log of the posterior density in JAX (see `ss.internals.gradients.Density`); raises `ss.internals.gradients.Unsupported` if it does not cover the model """
        return ss.internals.gradients.Density(self.runner, self.fitted, self.x0, self.restart, likelihood=self.likelihood, weights=self.weights, external=self.external, bounds=(self.lows, self.highs))

    @functools.cached_property
    def density(self):
        """ The log-likelihood in JAX (see `new_density()`), built once, for `jax_density()`; or the `ss.internals.gradients.Unsupported` error that says what it does not cover """
        try:
            return self.new_density()
        except ss.internals.gradients.Unsupported as E:
            return E

    def reverse_mode(self, density):
        """ Whether the gradient of a log-density is taken in reverse mode (one pass) rather than forward mode (one direction per value): forward takes about as long as the values times the compartments; reverse, about the same whatever the number of values """
        return len(self.x0)*sum(X['y'].size for X in density.X0) >= reverse_min

    def jax_uncovered(self):
        """ What the log-likelihood in JAX does not cover (e.g. a likelihood given as a function), or None if it covers the model, for choosing the default method """
        density = self.density
        return str(density) if isinstance(density, ss.internals.gradients.Unsupported) else None

    def python_in_loop(self, why, what):
        """ Take something (e.g. the gradients) with Python in the loop, which is much slower, only if `require_jax=False`; otherwise say why it can't be taken in JAX """
        if self.require_jax:
            errormsg = f'The fit would take {what} with Python in the loop, which is much slower, since {why}; to fit this way anyway, use sim.fit(method="{self.method}", require_jax=False)'
            raise ss.CapabilityError(errormsg)
        if self.verbose:
            print(f'Note: taking {what} with Python in the loop, which is slower, since {why}')
        return

    def with_gradient(self, x):
        """ The objective and its gradient, through the run in JAX: the log-likelihood as one function in JAX if the model allows (see `jax_density()`), else the run differentiated with Python either side (see `ss.internals.gradients.gradient()`) """
        density = self.jax_density()
        if density is not None:
            value, derivs = density(x)
        else:
            value, derivs = ss.internals.gradients.gradient(self.runner, self.restart, x, self.measure)
            derivs = np.array(derivs, dtype=float)
        if self.use_map or self.penalty_fn is not None: # The slope of the priors and the penalty, numerically
            derivs += central_slopes(self.penalty, x, 1e-6*np.maximum(np.abs(x), 1e-6))
        value = float(value) + self.penalty(x)
        self.trials.append(dict(zip(self.names, x), objective=value))
        return value, derivs

    def start(self):
        """ The objective at the initial values, which has to be finite """
        die, self.die = self.die, True # A run that raises here is an error in the setup, not a point to skip
        try:
            self.objective_before = value = self.objective(self.x0)
        finally:
            self.die = die
        if not np.isfinite(value): # Nothing can be compared with it, so the fit would wander
            errormsg = f'The fit cannot start: its {self.label} at the starting values is {value}'
            raise ValueError(errormsg + (impossible_row(self.run(self.x0), self.likelihood) if self.use_lik else '; check the data and the loss'))
        return value

    def encode(self, x):
        """ Values on the scale an optimizer searches on """
        return np.where(self.logs, np.log(np.maximum(x, 1e-300)), x)

    def decode(self, z):
        """ Values from the scale an optimizer searches on """
        return np.clip(np.where(self.logs, np.exp(np.minimum(z, 700)), z), self.lows, self.highs)

    def to_x(self, z, xp=np):
        """ Values from the scale a sampler moves on, and each one's place between its bounds (xp: NumPy, or `jax.numpy`) """
        frac = xp.clip(1/(1 + xp.exp(-z)), 1e-12, 1 - 1e-12)
        pos = self.base_lows + self.span*frac
        return xp.where(self.logs, xp.exp(pos), pos), frac

    def frac_of(self, x):
        """ The place of each value between its bounds, on the scale it is searched on """
        return np.clip((self.encode(x) - self.base_lows)/self.span, 1e-9, 1 - 1e-9)

    def draw_priors(self, n, rng):
        """ `n` draws of the values (rows) from their priors, truncated to the bounds (uniform over the bounds for a value without one), as `logprior()` gives their density """
        u = rng.random((n, len(self.names)))
        out = np.empty_like(u)
        for j,(par,f,lo,hi) in enumerate(zip(self.fitted.values(), self.frozen, self.lows, self.highs)):
            if f is not None: # Truncated to the bounds: between the quantiles of the bounds
                ends = f.cdf([lo, hi])
                out[:, j] = f.ppf(ends[0] + u[:, j]*(ends[1] - ends[0]))
            else:
                a, b = (max(lo, par.prior.pars.low), min(hi, par.prior.pars.high)) if par.prior is not None else (lo, hi) # A uniform prior, or none
                out[:, j] = a + u[:, j]*(b - a)
        return out

    def to_z(self, x):
        """ Values on the scale a sampler moves on """
        frac = self.frac_of(x)
        return np.log(frac/(1 - frac))

    def dxdz(self, x, frac, xp=np):
        """ The derivative of each value with respect to the scale a sampler moves on """
        return self.span*frac*(1 - frac)*xp.where(self.logs, x, 1.0)

    def logjac(self, x, frac, xp=np):
        """ The log of dx/dz, which turns a density of the values into one on the scale a sampler moves on """
        return xp.log(self.dxdz(x, frac, xp)).sum(axis=-1)

    def dlogjac(self, frac):
        """ The derivative of `logjac()` with respect to the scale a sampler moves on """
        return 1 - 2*frac + np.where(self.logs, self.span*frac*(1 - frac), 0.0)

    def logpost(self, z):
        """ The log of the posterior density at a point on the scale a sampler moves on, from a run of the sim (exact for a deterministic sim) """
        x, frac = self.to_x(z)
        lp = self.logprior(x) + self.logjac(x, frac)
        return -self.guard(lambda: self.measure(self.run(x)), np.inf)() + lp if np.isfinite(lp) else -np.inf # Not run where the prior rules it out

    def z_gradient(self, x, frac, dnll):
        """ The gradient of the log of the posterior density on the sampler's scale, from that of minus the log-likelihood (`dnll`) with respect to the values """
        return (self.prior_slopes(x) - np.asarray(dnll, dtype=float))*self.dxdz(x, frac) + self.dlogjac(frac)

    def prior_slopes(self, x):
        """ The derivative of the log of each value's prior, by central differences (0 for one without a prior) """
        hs = 1e-6*np.maximum(np.abs(x), 1e-6)
        return np.array([(logprior(q, val + h, frozen=f) - logprior(q, val - h, frozen=f))/(2*h) if q.prior is not None else 0.0 for q,val,h,f in zip(self.fitted.values(), x, hs, self.frozen)])

    def search_grad(self, z):
        """ The objective and its gradient with respect to the scale searched on: d/dz = x d/dx where x = exp(z) """
        x = self.decode(z)
        value, grad = self.with_gradient(x)
        return value, grad*np.where(self.logs, x, 1.0)

    def spread(self, n):
        """ Points spread over the bounds (by a Latin hypercube, on the scale searched on) """
        sampler = sps.qmc.LatinHypercube(d=len(self.names), seed=self.rand_seed if self.rand_seed is not None else 1)
        lo, hi = self.encode(self.lows), self.encode(self.highs)
        return self.decode(lo + sampler.random(n)*(hi - lo))

    def scan_size(self, n=None):
        """ The number of points of a scan: `n`, or by default 10 per parameter, but at most `max_scan`, since a random scan of many parameters costs more runs than it finds (with a note when capped) """
        if n is None:
            n = min(10*len(self.names), max_scan)
            if n < 10*len(self.names):
                ss.note(f'the scan before the search tries {n} points, not 10 for each of the {len(self.names)} parameters; set scan= to change it', verbose=self.verbose)
        return n

    def scan(self, n=None, top=None):
        """ The best of the initial values and `n` points spread over the bounds (default: see `scan_size()`), since a fit can have several local optima; with `top`, the best few of them that are apart (at least a tenth of the bounds in some parameter), best first """
        n = self.scan_size(n)
        points = np.vstack([self.x0, self.spread(n)]) if n else self.x0[None]
        values = [self.objective_before] + [self.objective(x) for x in points[1:]]
        order = np.argsort(values, kind='stable') # The initial values first among equals
        if top is None:
            return points[order[0]]
        chosen = []
        for i in order:
            if all(np.abs(self.frac_of(points[i]) - self.frac_of(points[j])).max() >= 0.1 for j in chosen):
                chosen.append(i)
            if len(chosen) == top:
                break
        return points[chosen]

    def shown(self, i, val, spec='.4g'):
        """ Value i as a message shows it: a date as a date, not a year """
        return str(ss.date(val)) if self.types[i] is ss.date else format(val, spec)

    def dated(self, table):
        """ The table of the fitted parameters, with the values of a date (e.g. the start) as dates, not years """
        rows = [i for i,cls in enumerate(self.types) if cls is ss.date]
        cols = [col for col in ['initial', 'best', 'low', 'high', 'median', 'lower', 'upper', 'spread_lower', 'spread_upper'] if col in table]
        if rows:
            table[cols] = table[cols].astype(object)
            for i in rows:
                for col in cols:
                    table.at[i, col] = ss.date(table.at[i, col])
        return table

    def par_table(self, best):
        """ The table of the fitted parameters: each one's starting value, best value, and bounds, with its label if any has one """
        table = pd.DataFrame(dict(par=self.names, initial=self.x0, best=best, low=self.lows, high=self.highs))
        labels = [getattr(p, 'label', None) or '' for p in self.fitted.values()]
        if any(labels):
            table.insert(1, 'label', labels)
        return table

    def posterior(self, method, out):
        """ The draws of a sampler, as the best values, a table, and the samples, with the R-hat and effective sample size; and the band of the results over them """
        names = self.names
        zs = out.zs
        xs = np.array([[self.to_x(z)[0] for z in chain] for chain in zs])
        logjac = self.logjac(xs, self.frac_of(xs))
        logpost = (out.logdens - logjac).reshape(-1) # Of the values themselves, not on the sampler's scale
        out.best = xs.reshape(-1, len(names))[np.argmax(logpost)] # The draw with the highest posterior density
        n_chains, n_draws = zs.shape[:2]
        rhat, n_eff = diagnose(xs)
        out.samples = samples = pd.DataFrame(xs.reshape(-1, len(names)), columns=names)
        samples.insert(0, 'chain', np.repeat(np.arange(n_chains), n_draws))
        samples.insert(1, 'draw', np.tile(np.arange(n_draws), n_chains))
        if method != 'abc-smc': # Which has no likelihood
            samples['loglik'] = logpost - self.logpriors(samples[names].values)
            samples['logpost'] = logpost
        out.divergences = divergences = int(out.divergent.sum()) if 'divergent' in out else None
        out.table = table = self.par_table(out.best)
        table['median'] = np.median(samples[names].values, axis=0)
        table['lower'], table['upper'] = np.percentile(samples[names].values, [2.5, 97.5], axis=0)
        table['rhat'], table['ess'] = rhat, n_eff
        if 'ess' in out: # ABC-SMC, or the emulator of a deterministic sim: one population of weighted draws, so no R-hat, and the effective sample size of the weights; the method says whether it converged
            out.table = table.drop(columns='rhat')
            out.table['ess'] = out.ess
        elif method in ['smc', 'emulator']: # Populations, which the method says whether have converged
            table['distinct'] = distinct = [samples[name].nunique() for name in names] # At least the effective sample size
            if n_chains == 1: # Neither an R-hat nor an effective sample size from one population
                out.table = table = table.drop(columns=['rhat', 'ess'])
            else:
                table['ess'] = np.minimum(n_eff, distinct) # Populations are not ordered chains, so the estimate can exceed the draws that are distinct
            if n_chains > 1 and out.converged:
                unsettled = [name for name,r in zip(names, rhat) if not r <= RHAT_TARGET]
                out.why += f'; the {n_chains} chains have an R-hat of at most {np.max(rhat):.3f} and an effective sample size of at least {np.min(table.ess):.0f}'
                if unsettled:
                    out.converged = False
                    ss.warn(f'the {n_chains} chains disagree about {sc.strjoin(unsettled)} (R-hat above {RHAT_TARGET}); try a larger population (samples=)' + (' or more steps at each temperature (max_moves=)' if method == 'smc' else ''), ss.errors.NotConverged)
        else:
            out.converged = bool(np.all(rhat <= out.get('rhat_target', RHAT_TARGET))) and not divergences # NaN (chains too short to tell) is not converged; the R-hat is the one sampling stopped at (rhat=)
            out.why = f'R-hat at most {np.max(rhat):.3f} and effective sample size at least {np.min(n_eff):.0f}'
            out.why += f', with {divergences} divergent draws' if divergences is not None else f', with {sc.strjoin([f"{a:.0%}" for a in out.acceptance])} of proposals accepted'
        picks = samples[names].values[np.linspace(0, len(samples) - 1, min(100, len(samples))).astype(int)] # Spread evenly over the draws
        values = sc.ddict(list)
        for k,x in enumerate(picks):
            sim = self.run(x, seed=k + 1 if method == 'pmcmc' or (method == 'emulator' and self.stochastic) else None) # A stochastic run takes a seed of its own, so the band includes chance
            for col in sim.data.columns:
                summed = flow_at_data(sim, col) # A flow with data at a longer period: its totals over the data's periods, as compared
                values[col].append(summed[1] if summed is not None else np.array(match_column(sim, col).values, dtype=float))
        out.band = {col:np.percentile(vals, [2.5, 97.5], axis=0) for col,vals in values.items()}
        return out

    def unidentifiable(self, best, samples=None, by_slopes=False):
        """ Notes on the parameters that the data cannot tell apart: from the model, from the posterior, or from the slopes of the results at the best fit """
        names = self.names
        out = []
        for a,b,how in self.products:
            va, vb = best[names.index(a)], best[names.index(b)]
            out.append(f'"{a}" and "{b}" appear in the model only {"multiplied together" if how == "product" else "one divided by the other"}, so the data can determine only their {how} '
                       f'({va*vb if how == "product" else va/vb:.3g}), not each of them; fit one and fix the other')
        known = [{a, b} for a,b,how in self.products]
        if samples is not None: # From the fit: parameters almost perfectly correlated over the posterior (of their logs, for those searched on a log scale)
            draws = np.where(self.logs[:, None], np.log(np.maximum(samples[names].values.T, 1e-300)), samples[names].values.T)
            for a,b,r in correlated_pairs(names, draws, 0.95):
                if {a, b} not in known:
                    out.append(f'"{a}" and "{b}" are almost perfectly correlated in the posterior (r = {r:.3f}), so the data determine a combination of them rather than each')
        elif by_slopes and len(names) > 1: # Or parameters that change the fitted results in almost the same way at the best fit
            def read(sim):
                parts = [model/max(np.abs(expected).mean(), 1e-12) for expected,model in compare(sim).values()]
                return np.concatenate(parts)
            value, derivs = ss.internals.gradients.gradient(self.runner, self.restart, best, read)
            slopes = np.array([d*x for d,x in zip(derivs, best)]) # Relative to each value, so the scale of a parameter does not matter
            norms = np.linalg.norm(slopes, axis=1)
            for i in range(len(names)):
                for k in range(i+1, len(names)):
                    cos = slopes[i] @ slopes[k]/(norms[i]*norms[k]) if norms[i]*norms[k] > 0 else 0.0
                    if abs(cos) > 0.999 and {names[i], names[k]} not in known:
                        out.append(f'"{names[i]}" and "{names[k]}" change the fitted results in almost the same way at the best fit (r = {cos:.4f}), so the data can hardly tell them apart')
        return out

    def result(self, method, out):
        """ The `ss.fitting.Fit` from what a method found """
        names = self.names
        if 'zs' in out: # Draws from a posterior
            self.posterior(method, out)
        else:
            out.table = self.par_table(out.best)
            if out.get('spread') is not None: # Not a posterior, but some indication of the uncertainty
                out.table['spread_lower'], out.table['spread_upper'] = out.spread
        best = out.best
        notes = self.unidentifiable(best, samples=out.get('samples'), by_slopes=method in grad_methods and not self.no_grad) + out.get('notes', [])
        seeds = self.seeds
        before = self.run(self.x0, seed=seeds[0], fresh=True)
        after = self.run(best, seed=seeds[0], fresh=True) # A run at the best values, for plotting; also the last, so a likelihood's own parameters keep their best values
        scores = self.scores(best, number=0) if self.particles else [self.measure(after)] + [self.measure(self.run(best, seed=seed)) for seed in seeds[1:]] # The score of the best values, as in the search, with the seeds of the initial values
        for msg in notes:
            ss.note(msg, sim=after, verbose=self.verbose)
        zs, zlo, zhi = self.encode(best), self.encode(self.lows), self.encode(self.highs) # On the scale searched on, so a value near the low end of a log scale is not at its bound
        for i,(name,z,lo,hi,val,low,high) in enumerate(zip(names, zs, zlo, zhi, best, self.lows, self.highs)):
            if min(z - lo, hi - z) < 0.01*(hi - lo):
                ss.warn(f'the best-fit value of "{name}" ({self.shown(i, val, "n")}) is at one of its bounds [{self.shown(i, low, "n")}, {self.shown(i, high, "n")}]; consider widening them', ss.errors.AtBound)
        final = float(np.mean(scores)) + self.penalty(best)
        more = 'try more trials (n_trials=) or ' + ('more particles (particles=)' if self.particles else 'more runs a point (n_runs=)')
        tried = [t['objective'] for t in self.trials if np.isfinite(t['objective'])] if method != 'if2' else [] # IF2's trials score its passes, with the values perturbed, not points
        trial = min(tried, default=np.inf) # The best score of the search, which the rerun should come near
        if self.stochastic and 'zs' not in out: # A best fit of a stochastic sim, whose scores are noisy
            if final - trial > max(abs(trial), 1): # E.g. a run that dies out, where the best trial did not
                ss.warn(f'rerun, the best values score {final:.4g}, far worse than the best trial ({trial:.4g}), so fit.sim may not show the fit; {more}')
                out.converged = False
                out.why += f'; but rerun, the best values score {final:.4g}, far worse than the best trial ({trial:.4g})'
            elif out.converged and final >= self.objective_before: # It did not find better values
                out.converged = False
                out.why += f'; but rerun with the same seeds, the best values score {final:.4g}, no better than the initial values ({self.objective_before:.4g}), so the best trial may have been chance; {more}'
        if self.raised:
            ss.warn(f'the sim raised an error at {len(self.raised)} of the points the fit tried, which were scored as impossible (die=True stops at the first); the first: {self.raised[0]}')
        if self.verbose:
            print(f'{converged_label(out.converged)}: {out.why}')
            print(f'The {self.label} is {final:.4g} at the best values and {self.objective_before:.4g} at the initial values')
        best_pars = sc.obj(to_pars(names, self.fitted, best, self.types, self.elements, external=self.external, levels=self.levels)) # The sim's, with levels gathered as the parameter was given; a likelihood's own are in scoring
        diagnostics = sc.obj(divergences=out.get('divergences'), acceptance=out.get('acceptance'), tolerance=out.get('tolerance'), generations=out.get('generations'), band=out.get('band'), rhat_target=out.get('rhat_target', RHAT_TARGET),
                             log_evidence=out.get('log_evidence'), log_evidence_chains=out.get('log_evidence_chains'), beta=out.get('beta'), loglik_sd=out.get('loglik_sd'), evaluations=out.runs, raised=len(self.raised))
        lik_pars = {name:(p, float(val)) for name,p,val,ext in zip(names, self.fitted.values(), best, self.external) if ext} # Set on the parameter itself, see to_pars()
        scoring = sc.obj(likelihood=self.likelihood, weights=self.weights, loss=self.loss, lik_pars=lik_pars)
        trajectories = None
        if out.get('paths') is not None: # A run kept with each draw, in the order of the samples (chain by chain)
            trajectories = [path for chain in out.paths for path in chain]
        return Fit(sim=after, before=before, pars=best_pars, table=self.dated(out.table), trials=pd.DataFrame(self.trials), method=method,
                   objective=final, objective_before=self.objective_before,
                   measure=self.label,
                   samples=out.get('samples'), diagnostics=diagnostics, converged=out.converged, why=out.why, scores=scores, scoring=scoring, study=out.get('study'), trajectories=trajectories)


#%% The fitting methods: each a function of a Problem, returning the best values (or draws from a posterior), whether it converged, and why

def fit_scipy(problem, method='nelder-mead', scan=None, restarts=None, **options):
    """
    A method of `scipy.optimize.minimize` (one of `scipy_methods`), from each of the best few points of a scan that are apart (`restarts`), with gradients
    from JAX for the methods that use them; it has converged if the best two searches end at the same value. By default 3 searches,
    or 1 for a single parameter of a deterministic sim, where the scan already finds the right valley and SciPy's own stopping rule is enough.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        method (str): the method of `scipy.optimize.minimize`
        scan (int): the number of points in the scan (default: see `Problem.scan_size()`)
        restarts (int): the number of searches
        options (dict): passed to `scipy.optimize.minimize` as `options=`, e.g. `maxiter=500`; see `scipy.optimize.show_options()` (a setting SciPy does not know is an error)
    """
    import scipy.optimize as spo
    p = problem
    restarts = sc.ifelse(restarts, 1 if len(p.names) == 1 and not p.stochastic else 3)
    bounds = p.search_bounds
    options = sc.mergedicts(dict(xatol=1e-4, fatol=1e-6) if method == 'nelder-mead' else None, options)
    if method in grad_methods and not p.no_grad:
        search = lambda start: spo.minimize(p.search_grad, p.encode(start), method=method, jac=True, bounds=bounds, options=options)
    else:
        search = lambda start: spo.minimize(lambda z: p.objective(p.decode(z)), p.encode(start), method=method, bounds=bounds, options=options)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='Unknown solver options') # SciPy would only warn about a setting it does not know
        try: # Checked on a trivial function first, so that a misspelled setting raises before the scan's runs
            spo.minimize(lambda z: np.sum(z**2), p.encode(p.x0), method=method, bounds=bounds, options=sc.mergedicts(options, dict(maxiter=1)))
        except spo.OptimizeWarning as E:
            raise TypeError(f'The fitting method "{method}" takes scan=, restarts=, n_runs=, reseed=, and the options of this SciPy method (see `scipy.optimize.show_options()`); SciPy says: {E}') from E
    starts = p.scan(scan, top=restarts)
    results = sorted([search(start) for start in starts], key=lambda res: res.fun)
    result = results[0]
    best = p.decode(result.x)
    if not p.stochastic: # A search can end short of the best point it tried (e.g. if a line search fails); a deterministic sim's scores are exact, so take that point
        scores = [trial['objective'] for trial in p.trials]
        tried = int(np.nanargmin(scores))
        if scores[tried] < result.fun:
            best = np.array([p.trials[tried][name] for name in p.names])
    evals = sum(res.nfev for res in results)
    if len(results) == 1: # Nothing to compare it with, so SciPy's own stopping rule
        return sc.obj(best=best, converged=bool(result.success), why=f'{result.message} ({evals} evaluations)', runs=len(p.trials))
    tol = 0.1 if p.use_lik else max(1e-3*abs(result.fun), 1e-6) # A tenth of a unit of log-likelihood, or 0.1% of a goodness of fit (which can be 0)
    at = lambda res: f' at {sc.strjoin([f"{name}={p.shown(i, val)}" for i,(name,val) in enumerate(zip(p.names, p.decode(res.x)))])}' if len(p.names) <= 3 else '' # Where each search ended, if that is short
    ends = sc.strjoin([f'{res.fun:.4g}{at(res)}' for res in results], sep='; ')
    converged = bool(results[1].fun - result.fun <= tol)
    notes = []
    if converged:
        why = f'the best two of {len(results)} searches, from points of the scan that are apart, ended within {tol:.2g} of each other (objective values {ends}; {evals} evaluations)'
        tied = np.array([res.x for res in results if res.fun - result.fun <= tol]) # Where the searches that agree on the value ended, on the scale searched on
        lows, highs = np.array(bounds).T
        apart = np.flatnonzero(tied.max(axis=0) - tied.min(axis=0) > 0.1*(highs - lows)) # As far apart as points of the scan that are apart
        if len(apart):
            ranges = sc.strjoin([f'"{p.names[i]}" from {p.shown(i, p.decode(tied.min(axis=0))[i])} to {p.shown(i, p.decode(tied.max(axis=0))[i])}' for i in apart])
            notes.append(f'the searches that ended within {tol:.2g} of the best ended far apart in {ranges}, so the data may not determine {"it" if len(apart) == 1 else "them"}: '
                         f'the best values are one of many that fit about as well; see ss.fitting.likelihood_profile() (with priors=False, for parameters with priors)')
    else:
        why = f'the {len(results)} searches, from points of the scan that are apart, ended at different objective values ({ends}; {evals} evaluations), so the best may be a local optimum; try a larger scan (scan=) or more searches (restarts=)'
        if not p.use_lik and 0 <= result.fun < results[1].fun/10:
            why += '. The best is far below the others, which may have stalled where the fit is flat (e.g. where there is no epidemic), so it is likely the best there is'
    return sc.obj(best=best, converged=converged, why=why, notes=notes, runs=len(p.trials)) # The scan's and the searches'


def smoothed_best(zs, values):
    """
    The index of the point whose neighbors score lowest, among the best tenth of the points (at least 5), for scores from fresh
    random seeds, whose lowest value picks out chance as much as the values: each of their scores is replaced by the mean of all
    scores weighted by a Gaussian kernel of the distance between points (on the scale searched on), with a width for each
    parameter by Scott's rule from the spread of those best points
    """
    n, d = zs.shape
    best = np.argsort(values, kind='stable')[:max(5, n//10)]
    width = np.maximum(zs[best].std(axis=0), 1e-6)*len(best)**(-1/(d + 4)) # Scott's rule, for each parameter
    dists = (((zs[best,None,:] - zs[None,:,:])/width)**2).sum(axis=-1)
    weights = np.exp(-0.5*dists)
    smoothed = (weights*values[None,:]).sum(axis=1)/weights.sum(axis=1)
    return int(best[np.argmin(smoothed)])


def optuna_study(problem, storage=None, worker=0, sampler=None):
    """ The Optuna study of a fit: new, or loaded from `storage` (see `fit_optuna()`), with the sampler given, or Optuna's TPE sampler seeded for this worker so that workers propose different points """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if isinstance(storage, (str, os.PathLike)) and '://' not in str(storage): # A file name: an Optuna journal, which processes can share without a database
        storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(storage)))
    sampler = sampler if sampler is not None else optuna.samplers.TPESampler(seed=sc.ifelse(problem.rand_seed, 0) + worker)
    return optuna.create_study(sampler=sampler, storage=storage, study_name='calibrate', load_if_exists=True)


def optuna_trial(problem, trial):
    """ The objective at the values a trial proposes, with the trial's own seeds if each point takes fresh ones """
    p = problem
    x = [trial.suggest_float(name, lo, hi, log=bool(log)) for name,lo,hi,log in zip(p.names, p.lows, p.highs, p.logs)]
    return p.objective(np.array(x), number=trial.number)


def optuna_worker(worker, n, problem, storage, kwargs, sampler=None):
    """ One worker process of a fit by Optuna: `n` trials, shared with the others through the storage """
    study = optuna_study(problem, storage, worker=worker, sampler=sampler)
    study.optimize(functools.partial(optuna_trial, problem), n_trials=n, **kwargs)
    return


def fit_optuna(problem, n_trials=None, workers=None, storage=None, max_time=None, sampler=None, **kwargs): # The search starts from the initial values, not from a scan
    """
    Optuna's tree-structured Parzen estimator, from the initial values: a best fit, with the spread of the best trials, and Optuna's study (`fit.study`)

    For a stochastic sim, each point is scored (see `Problem.choose_scoring()`) by the particle filter's estimate of the log-likelihood,
    where it can run the sim and every data series has a likelihood; otherwise by the mean over several runs of each run's log-likelihood
    (or loss), which is not the likelihood (the log of the mean over runs), and favors values whose typical run looks like the data.

    Args:
        n_trials (int): the number of trials (each one point), including any already in `storage` (default: 50 per fitted parameter, at least 100)
        workers (int): the number of processes that propose and run trials at once, sharing what they have learned (default 1)
        storage (str): where the trials are kept, so that a fit that stopped can be resumed by calling it again with the same storage:
            a file name (kept as an Optuna journal), a database URL (e.g. `'sqlite:///fit.db'`), or an Optuna storage
        max_time (float): the most seconds to take (default: no limit), as Optuna's `timeout=` (of each worker, with several)
        sampler (optuna.samplers.BaseSampler): Optuna's sampler (default: its TPE sampler, seeded by the fit), e.g. `optuna.samplers.QMCSampler(seed=1)`; with several workers, each has a copy
        kwargs (dict): Optuna's own keywords for `study.optimize()`, e.g. `gc_after_trial=True`
        problem (Problem): the fit, as `sim.fit()` sets it up

    It has not converged if the best trial is the initial values or one of the first 10 (which are random), or if the best improved
    by 1% or more over the last quarter of the trials.
    """
    import optuna
    p = problem
    n_trials = sc.ifelse(n_trials, max(100, 50*len(p.names)))
    if max_time is not None:
        kwargs['timeout'] = max_time # Optuna's name for it
    workers = workers or 1
    temp = None
    if workers > 1 and storage is None: # The workers share their trials through a file, deleted afterwards
        storage = temp = os.path.join(tempfile.gettempdir(), f'starsim_fit_{sc.uuid().hex}.log')
    try:
        study = optuna_study(p, storage, sampler=sampler)
        if not study.trials: # The initial values, already scored by Problem.start()
            dists = {name:optuna.distributions.FloatDistribution(lo, hi, log=bool(log)) for name,lo,hi,log in zip(p.names, p.lows, p.highs, p.logs)}
            study.add_trial(optuna.trial.create_trial(params=dict(zip(p.names, p.x0)), distributions=dists, value=p.objective_before))
        remaining = n_trials - len(study.trials)
        if remaining > 0 and workers > 1:
            fracs = [len(part) for part in np.array_split(np.arange(remaining), workers)]
            method = ss.solvers.backends.workers.start_method()
            with ss.solvers.backends.workers.starting_workers(method): # The workers share the cores, so each takes one thread, as in ss.parallel()
                sc.parallelize(ss.solvers.backends.workers.worker(optuna_worker), iterarg=list(enumerate(fracs)), kwargs=dict(problem=p, storage=storage, kwargs=kwargs, sampler=sampler), ncpus=workers, start_method=method)
            study = optuna_study(p, storage, sampler=sampler)
        elif remaining > 0:
            study.optimize(functools.partial(optuna_trial, p), n_trials=remaining, **kwargs)
        if temp is not None: # Kept in memory, since the file is deleted
            kept = optuna.create_study(sampler=study.sampler, study_name=study.study_name)
            kept.add_trials(study.trials)
            study = kept
    finally: # The temporary file is deleted even if a worker fails
        for path in ([temp, temp + '.lock'] if temp is not None else []):
            if os.path.exists(path):
                os.remove(path)
    done = [t for t in study.trials if t.value is not None] # In the order they were started, from every worker and every earlier fit with this storage
    p.trials = [dict(t.params, objective=t.value) for t in done]
    tried = pd.DataFrame(p.trials)
    values = tried.objective.values
    i = int(np.argmin(values))
    if p.fresh and len(values) >= 10: # With fresh seeds the lowest trial is the luckiest, which favors values whose runs vary most, so take the trial whose neighbors score lowest
        i = smoothed_best(p.encode(tried[p.names].values), values)
    best = tried[p.names].values[i]
    early = values[:max(1, int(np.ceil(0.75*len(values))))].min() # The best before the last quarter of the trials
    gain = (early - values.min())/max(abs(early), 1e-12)
    n_random = 10 # Optuna's first trials, which are random (TPESampler's n_startup_trials)
    if i == 0:
        converged, why = False, f'the best of the {len(values)} trials was the initial values, so the search found nothing better; try more trials (n_trials=)'
    elif i < n_random:
        converged, why = False, f'the best of the {len(values)} trials was trial {i}, one of the first {n_random}, which are random, so the search did not improve on them; try more trials (n_trials=)'
    else:
        converged = bool(gain < 0.01) # Not NumPy's, since a staged fit stops where it is False
        why = f'the best score improved by {gain:.1%} over the last quarter of the {len(values)} trials' + ('' if converged else '; try more trials (n_trials=)')
    spread = None
    if len(p.trials) >= 10: # Not a posterior, but some indication of the uncertainty: the spread of the best trials
        top = tried.nsmallest(max(5, len(tried)//10), 'objective')
        spread = top[p.names].min().values, top[p.names].max().values
    return sc.obj(best=best, converged=converged, why=why, spread=spread, study=study, runs=len(p.trials))


def fit_if2(problem, particles=1000, iterations=50, cooling=0.5, sd=0.05, chains=4):
    """
    Maximum likelihood by iterated filtering (IF2; Ionides et al. 2015): passes of a particle filter in which each particle's values are perturbed by a shrinking random walk, and selected with it (see `Swarm`)

    For a stochastic compartmental sim that runs whole, in one compiled call, with a likelihood for every data series, and parameters
    that are single values of the model's rates. It gives the best values, not a posterior, with the range of the chains' estimates
    in `fit.table`; for a posterior, use `method='pmcmc'`. It has converged if the chains end within 2 of each other in log-likelihood.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        particles (int): the number of particles in each pass; more gives a less noisy likelihood
        iterations (int): the number of passes of the filter in each chain
        cooling (float): the fraction of its first size that a step has after 50 passes, as `cooling.fraction.50` in pomp
        sd (float): the first size of a step of the random walk, on the scale searched on: the logit of each value's place between its bounds, or of its log for wide bounds
        chains (int): the number of chains, each from its own start: one of the best few of the initial values and a spread of points over the bounds
    """
    p = problem
    filt = ParticleFilter(p.runner.restart(), likelihood=p.likelihood, weights=p.weights)
    swarm = Swarm(p.runner, p.fitted, p.restart, p.to_x, p.to_z(p.x0), sd=sd, cooling=cooling, n_points=len({row for s in filt.series for row in s.rows}))
    rng = np.random.default_rng(p.rand_seed)
    T = sc.timer()
    points = [p.x0] + list(p.spread(10*len(p.names))) # Each chain starts from one of the best few of the initial values and a spread of points (by the filter's estimate; particle MCMC's start from the best that are apart), since IF2 from far off can follow the late data away from the best values
    scores = []
    for x in points:
        p.restart(x)
        scores.append(filt(min(particles, 200), rand_seed=int(rng.integers(2**31))))
    starts = [p.to_z(points[k]) for k in np.argsort(scores)[::-1][:chains]]
    ests = []
    for c,z in enumerate(starts):
        swarm.start(z, particles)
        p.restart(p.to_x(z)[0]) # The values that are the same for every particle
        for m in range(iterations):
            ll = filt(particles, rand_seed=int(rng.integers(2**31)), swarm=swarm)
            p.trials.append(dict(zip(p.names, swarm.estimate()), objective=-ll, chain=c, iteration=m + 1)) # The log-likelihood of the pass, with the values perturbed
        ests.append(swarm.estimate())
    lls = [] # Each chain's estimate, by the filter without perturbations
    n_scores = 5 # The passes that score each estimate
    for x in ests:
        p.restart(x)
        lls.append(np.mean([filt(particles, rand_seed=int(rng.integers(2**31))) for r in range(n_scores)]))
    gap = max(lls) - min(lls)
    converged = bool(chains > 1 and gap < 2)
    if chains == 1:
        why = f'one chain ({iterations} passes with {particles} particles), so nothing to compare it with; use chains=4'
    elif converged:
        why = f'the {chains} chains (from different starts, each of {iterations} passes with {particles} particles) end within {gap:.2f} of the best log-likelihood ({max(lls):.2f})'
    else:
        why = f'the {chains} chains end {gap:.2f} apart in log-likelihood (best {max(lls):.2f}); try more passes (iterations=) or particles (particles=)'
    if p.verbose:
        print(f'IF2: {chains} chain{"s" if chains != 1 else ""} of {iterations} passes with {particles} particles in {T.tt(output=True):.1f} s; log-likelihood at each estimate: {sc.strjoin([f"{ll:.2f}" for ll in lls])}')
    runs = len(points) + len(starts)*iterations + n_scores*len(ests) # The passes of the filter: scoring the starts, of the chains, and scoring their estimates
    return sc.obj(best=ests[int(np.argmax(lls))], converged=converged, why=why, spread=(np.min(ests, axis=0), np.max(ests, axis=0)), runs=runs)


def fit_pmcmc(problem, scan=None, particles=None, draws='auto', warmup=1000, chains=4, parallel=True, ess=ESS_TARGET, rhat=RHAT_TARGET, max_draws=20_000, batch=250, max_time=None):
    """
    Particle MCMC: a random walk, on a likelihood estimated by a particle filter (see `pmmh()`), each chain from one of the best points of a scan that are apart

    For a stochastic compartmental sim that runs whole, in one compiled call, with a likelihood for every data series. It gives a posterior (`fit.samples`),
    and with each draw a run of the sim drawn from the filter, which follows the data (`fit.trajectories`; Andrieu, Doucet & Holenstein 2010),
    from which `fit.project()` continues. For a deterministic sim (an ODE), whose likelihood is exact, the same random walk on that likelihood
    (adaptive random-walk Metropolis), with no particles: for an ODE that JAX cannot run, which NUTS needs.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        scan (int): the number of points of the scan for the chains' starts (default: see `Problem.scan_size()`), each scored as a best fit scores a point (see `n_runs`)
        particles (int): the number of particles (default: chosen by each chain in its warm-up); not for a deterministic sim
        draws (int/str): the number of draws in each chain, after the warmup, or 'auto' (the default) to take them until the chains agree, with enough effective draws (see `pmmh()`)
        warmup (int): the number of draws to discard at the start of each chain
        chains (int): the number of chains
        parallel (bool): whether to run the chains in parallel
        ess, rhat, max_draws, batch, max_time: with `draws='auto'`, when to stop (see `pmmh()`)
    """
    p = problem
    if p.stochastic:
        filt = ParticleFilter(p.runner.restart(), likelihood=p.likelihood, weights=p.weights)
        def logpost(z, rng, n): # The filter's estimate, and the run it draws, kept with the draw
            x, frac = p.to_x(z)
            lp = p.logprior(x) + p.logjac(x, frac)
            if not np.isfinite(lp): # Not run where the prior rules it out
                return -np.inf, None
            p.runner.restart(pars=p.to_pars(x), rand_seed=int(rng.integers(2**31))) # Each with its own start, if the start is drawn
            return filt(n_particles=n, rand_seed=int(rng.integers(2**31))) + lp, filt.path
        logpost = p.guard(logpost, (-np.inf, None))
    else: # A deterministic sim: the exact log-likelihood of its run, in place of the filter's estimate
        if particles is not None:
            raise ValueError('particles= is the number of particles of the particle filter, which a deterministic sim does not use: its likelihood is exact; leave particles= out')
        particles = 0
        logpost = lambda z, rng, n: p.logpost(z)

    starts = p.scan(scan, top=chains) # The best points of a scan that are apart, a chain from each (several from one if there are fewer than chains), so that chains caught in different modes disagree
    z0 = np.array([p.to_z(starts[c % len(starts)]) for c in range(chains)])
    out = pmmh(logpost, z0, draws=draws, warmup=warmup, chains=chains, particles=particles, rand_seed=p.rand_seed, parallel=parallel, verbose=p.verbose, ess=ess, rhat=rhat, max_draws=max_draws, batch=batch, max_time=max_time)
    return sc.obj(zs=out.draws, logdens=out.logdens, acceptance=out.acceptance, paths=out.extras, rhat_target=rhat, runs=len(p.trials) + int(out.evals.sum())) # With the scan's


def fit_abc_smc(problem, samples=200, generations=8, quantile=0.5, tolerance=None, max_time=None):
    """
    A posterior without a likelihood, by approximate Bayesian computation (see `abc_smc()`): the runs within a shrinking distance of the data

    For a stochastic sim, including agents (for a deterministic one it gives no posterior, since the width of what it gives is set by the number
    of generations, not by the data: use `method='pmcmc'` or `'nuts'` with a likelihood). The distance is the loss (`loss=`), and each generation
    takes many runs of the sim. The posterior is approximate, and how close it is depends on the tolerance reached, so its convergence is not
    assessed (`fit.converged` is None); the final tolerance, the fraction of proposals accepted, and the number of generations are in `fit.diagnostics`.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        samples (int): the number of parameter values kept in each generation, which are the draws of the posterior
        generations (int): the most generations
        quantile (float): the quantile of the distances that sets the next generation's tolerance
        tolerance (float): the distance to stop at (default: run every generation)
        max_time (float): the most seconds to take (default: no limit), checked before each generation
    """
    p = problem
    keep = p.stochastic and p.can_restart # A run that the kernels take whole can be kept, to continue (see Fit.trajectories)
    end = data_end(p.runner) if keep else None
    def distance(z, seed):
        if keep: # Kept up to the last data point, so that projections continue from there
            sim, kept = run_kept(p.runner.restart(pars=p.to_pars(p.to_x(z)[0]), rand_seed=seed), end)
            return p.measure(sim), kept
        return p.measure(p.run(p.to_x(z)[0], seed=seed if p.stochastic else None)) # A stochastic run takes a seed of its own, so the posterior includes chance
    distance = p.guard(distance, (np.inf, None) if keep else np.inf)

    def logprior_z(z):
        x, frac = p.to_x(z)
        return p.logprior(x) + p.logjac(x, frac)

    pop, weights, dists, tolerances, acceptance, n_abc, *runs = abc_smc(distance, logprior_z, p.to_z(p.x0), samples=samples, generations=generations, quantile=quantile, tolerance=tolerance, max_time=max_time, rand_seed=p.rand_seed, verbose=p.verbose)
    picks = np.random.default_rng(p.rand_seed).choice(len(pop), size=len(pop), p=weights) # Equal weights, as draws
    paths = [[runs[0][i] for i in picks]] if runs and runs[0] is not None else None # The run accepted with each draw
    zs = pop[picks][None] # One chain
    logdens = (np.array([p.logjac(*p.to_x(z)) for z in zs[0]]) - dists[picks])[None] # So the best draw is the closest run
    ess = 1/np.sum(weights**2)
    final = tolerances[-1] if tolerances else np.inf # Without a generation, the population is the prior's
    rate = acceptance[-1] if acceptance else None
    why = (f'ABC-SMC gives an approximate posterior, whose accuracy depends on the tolerance it reached ({final:.4g}, after {len(tolerances)} generation{"s" if len(tolerances) != 1 else ""} and {n_abc} runs'
           + (f', with {rate:.0%} of the last generation\'s proposals accepted' if rate is not None else '') + f', and an effective sample size of {ess:.0f}); '
           'there is no rule for when it is close enough, so its convergence is not assessed; a smaller tolerance (more generations, generations=) brings it closer to the posterior, at the cost of more runs')
    return sc.obj(zs=zs, logdens=logdens, ess=ess, converged=None, why=why, tolerance=final, generations=len(tolerances), acceptance=[rate] if rate is not None else None, paths=paths, runs=n_abc) # Never "converged": a tolerance that stops shrinking says only that the runs can come no closer to the data


smc_point = None # What a worker of fit_smc() evaluates a point with, set as the worker starts
max_noise = 2.0 # SMC on a stochastic sim is stuck if its estimate of the log-likelihood varies by more than this (standard deviation) between runs at the same values: lucky estimates then hold its population (pseudo-marginal methods want about 1; Doucet et al. 2015)


class Workers:
    """
    Processes that run a function of a point's values and a seed at many points at once, for a fit; used as `with Workers(...) as pool:`

    Args:
        problem (Problem): the fit, which keeps the errors of the runs
        point (func): called with the values and a seed; returns the log-likelihood and the run kept with it
        workers (int): the number of processes (default: one per CPU; 1 runs the points in this process)
    """
    def __init__(self, problem, point, workers=None):
        p = problem
        def guarded(x, seed): # With the errors of a worker's runs given back, since its copy of the problem keeps them
            before = len(p.raised)
            out = p.guard(point, (-np.inf, None))(x, seed)
            return (*out, p.raised[before:])
        self.p, self.point = p, guarded
        self.workers = sc.ifelse(workers, sc.cpu_count())
        self.pool = None

    def __enter__(self):
        if self.workers > 1:
            import multiprocess as mp # Pickles by value (as sc.parallelize does), so a fit set up in a notebook or with functions of its own can go to workers started afresh
            method = ss.solvers.backends.workers.start_method()
            with ss.solvers.backends.workers.starting_workers(method):
                self.pool = mp.get_context(method).Pool(self.workers, initializer=ss.solvers.backends.workers.worker(smc_worker_start), initargs=(self.point,))
        return self

    def __exit__(self, *args):
        if self.pool is not None:
            self.pool.terminate()

    def run(self, points, seeds):
        """ The log-likelihood at each point (a row), and what is kept with each """
        tasks = list(zip(points, seeds))
        if self.pool is not None:
            chunks = [[tasks[i] for i in c] for c in np.array_split(np.arange(len(tasks)), 4*self.workers) if len(c)] # A few chunks per worker, so that slow points even out
            out = [r for chunk in self.pool.map(smc_points, chunks, chunksize=1) for r in chunk]
            self.p.raised += [err for o in out for err in o[2]]
        else:
            out = [self.point(x, seed) for x,seed in tasks]
        return np.nan_to_num(np.array([o[0] for o in out], dtype=float), nan=-np.inf), [o[1] for o in out]


def smc_worker_start(point):
    """ Start a worker of `fit_smc()`: keep the function it evaluates points with, so that it is sent once, not with every point """
    global smc_point
    smc_point = point
    return


def smc_points(tasks):
    """ Evaluate points in a worker of `fit_smc()`: each a point and its seed """
    return [smc_point(z, seed) for z,seed in tasks]


def fit_smc(problem, samples=1000, chains=4, particles=None, workers=None, max_moves=20, max_runs=None, max_time=None, storage=None):
    """
    A posterior by likelihood-tempered sequential Monte Carlo (see `smc()`): a population drawn from the prior, moved to the posterior as the likelihood is brought in

    For any sim with a likelihood for every data series whose estimate varies little between runs at the same values. The likelihood of a point is exact for
    a deterministic sim, the particle filter's estimate for a stochastic compartmental sim that it can run (see `ss.fitting.ParticleFilter`), and otherwise
    the mean likelihood of `n_runs` runs, which for agents is usually far too noisy (runs not conditioned on the data rarely follow it): after the fit, the best draw is
    evaluated 10 times, and if its estimate varies by more than 2 (`fit.diagnostics.loglik_sd`), or few draws are distinct, the population is stuck at lucky
    estimates, and the fit warns and is not converged; with a particle filter, or a stochastic sim that the kernels run whole, each draw keeps a run
    (`fit.trajectories`), which `fit.project()` continues. Each step evaluates the whole population, so its runs go to `workers` processes at once.
    It also gives the log of the evidence, the marginal likelihood of the data (`fit.diagnostics.log_evidence`), for comparing models fitted to the same
    data with the same likelihoods: the log of their Bayes factor is the difference.

    SMC is run `chains` times (4 by default), each a population of its own (a share of `samples`) from a seed of its own (as PyMC's SMC runs several), and the
    populations are pooled as the posterior; the chains give an R-hat and an effective sample size (see `diagnose()`, with each population in its order),
    the fit has converged only if the chains agree (an R-hat of at most 1.01), and the log of the evidence is that of the mean of the chains' evidence
    (each chain's is in `fit.diagnostics.log_evidence_chains`). One population can report that it has converged when it has not: on a posterior that is a
    narrow ridge, populations from different seeds can each settle in a different part of it, which only several chains show. Splitting the population
    between chains costs nothing more, since the runs are the same in all. With `chains=1`, there is no R-hat or effective sample size, and `fit.table`
    gives the number of distinct values of each parameter among the draws (`distinct`), which is at least its effective sample size.

    It suits a sim without gradients (with gradients, NUTS is usually faster), and posteriors with ridges or several modes. It is used in place of
    incremental mixture importance sampling (IMIS), which targets the same posterior from the same kind of batches of runs but misses curved ridges
    with no sign of it, and whose weights collapse when the likelihood is noisy.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        samples (int): the size of the population, over all the chains (split equally between them, rounded up), which are the draws of the posterior
        chains (int): the number of populations, each moved to the posterior on its own and pooled, for an R-hat and an effective sample size
        particles (int): the particles of the filter that estimates the likelihood of a stochastic compartmental sim (default 200); not for a deterministic sim, or one the filter cannot run
        workers (int): the processes that evaluate points at once (default: one per CPU; 1 runs them in this process)
        max_moves (int): the most steps of the population at each temperature
        max_runs (int): the most points to evaluate (default: no limit), shared equally among the chains; if reached before the likelihood is wholly brought in (β = 1), the population is of the likelihood raised to β, with a warning
        max_time (float): the most seconds to take (default: no limit), shared equally among the chains, checked before each step of the population; if reached before β = 1, as for `max_runs`
        storage (str): a file where the population is kept after each step, so that calling the fit again with it resumes where it stopped (e.g. after `max_runs` or `max_time`), giving what one fit straight through would; delete it to start again. With several chains, each has a file of its own, numbered (e.g. `fit_1.obj` for `storage='fit.obj'`)
    """
    p = problem
    why_not = ParticleFilter.reason(p.runner) if p.stochastic else 'the sim is deterministic'
    if particles is not None and why_not:
        errormsg = f'particles= is the number of particles of the particle filter, which cannot run this sim, since {why_not}; leave particles= out' + ('' if not p.stochastic else ' to estimate the likelihood by the mean of several runs (n_runs=)')
        raise ValueError(errormsg)
    filt = ParticleFilter(p.runner.restart(), likelihood=p.likelihood, weights=p.weights) if not why_not else None
    particles = sc.ifelse(particles, default_particles)
    keep = p.stochastic and (filt is not None or p.can_restart) # A run kept with each point, to continue (see Fit.trajectories)
    end = data_end(p.runner) if keep and filt is None else None

    def point(z, seed):
        """ The log-likelihood of a point (on the sampler's scale), and the run kept with it """
        x = p.to_x(z)[0]
        rng = np.random.default_rng(seed)
        if filt is not None:
            p.runner.restart(pars=p.to_pars(x), rand_seed=int(rng.integers(2**31))) # With its own start, if the start is drawn
            return filt(n_particles=particles, rand_seed=int(rng.integers(2**31))), filt.path
        if not p.stochastic:
            return -p.measure(p.run(x)), None
        lls, paths = [], []
        for k in range(p.n_runs): # The log of the mean likelihood of the runs, which is unbiased for the likelihood, as the moves need
            seed_k = int(rng.integers(2**31))
            if keep:
                sim, path = run_kept(p.runner.restart(pars=p.to_pars(x), rand_seed=seed_k), end)
            else:
                sim, path = p.run(x, seed=seed_k), None
            lls.append(-p.measure(sim))
            paths.append(path)
        lls = np.nan_to_num(np.array(lls), nan=-np.inf)
        ll = spsp.logsumexp(lls) - np.log(len(lls)) if np.isfinite(lls).any() else -np.inf
        pick = rng.choice(len(lls), p=np.exp(lls - spsp.logsumexp(lls))) if np.isfinite(ll) else 0 # The run kept, drawn by its likelihood, so it is a draw of the epidemic given the data
        return ll, paths[pick]

    def own_logprior_z(Z):
        """ The log of the density of each parameter's own prior at points (rows), on the sampler's scale """
        x, frac = p.to_x(Z)
        lp = sum(logprior(par, x[:, j], frozen=f) for j,(par,f) in enumerate(zip(p.fitted.values(), p.frozen)))
        return lp + p.logjac(x, frac)

    def factor_z(Z, rng=None):
        """ The log of the prior's factor from the penalty (see `sim.fit()`) at points (rows), on the sampler's scale """
        return -np.array([p.penalty_of(x) for x in p.to_x(Z)[0]])

    def logprior_z(Z):
        return own_logprior_z(Z) + factor_z(Z) if p.penalty_fn is not None else own_logprior_z(Z)

    def draw_prior(n, rng):
        """ `n` points (rows, on the sampler's scale) drawn from the prior: from each parameter's own, and with a penalty, moved by SMC to the whole prior, with its factor as the likelihood (no runs of the sim) """
        z = p.to_z(p.draw_priors(n, rng))
        if p.penalty_fn is None:
            return z
        out = smc(factor_z, own_logprior_z, lambda n, rng: z, samples=n, rand_seed=int(rng.integers(2**31)), verbose=False)
        if p.verbose:
            print(f'SMC: drew the population from the prior with the penalty\'s factor, over {len(out.stages)} temperature{"s" if len(out.stages) != 1 else ""}')
        return out.z

    with Workers(p, point, workers) as pool:
        def evaluate(Z, rng):
            lls, kept = pool.run(Z, rng.integers(2**31, size=len(Z)))
            return lls, (kept if keep else None)
        outs = []
        seeds = [p.rand_seed, *np.random.default_rng(p.rand_seed).integers(2**31, size=chains-1)] # Each from a seed of its own, the first from the fit's, the others drawn from it (as particle MCMC's chains)
        size = -(-samples//chains) # The population split between the chains, the same in each (so at least samples in all)
        for c,seed in enumerate(seeds):
            if p.verbose and chains > 1:
                print(f'SMC: chain {c+1} of {chains}')
            root, ext = os.path.splitext(storage) if storage is not None else (None, None)
            kept = f'{root}_{c+1}{ext}' if storage is not None and chains > 1 else storage
            outs.append(smc(evaluate, logprior_z, draw_prior, samples=size, max_moves=max_moves, max_runs=max_runs/chains if max_runs is not None else None,
                            max_time=max_time/chains if max_time is not None else None, storage=kept, rand_seed=seed, verbose=p.verbose))
        z = np.concatenate([out.z for out in outs])
        noise = None
        if p.stochastic: # How much the estimate of the log-likelihood varies between runs at the same values: at the best draw, 10 times
            best = z[np.argmax(np.concatenate([out.loglik for out in outs]) + logprior_z(z))]
            again = evaluate(np.repeat(best[None], 10, axis=0), np.random.default_rng(p.rand_seed))[0]
            noise = float(np.std(again)) if np.isfinite(again).all() else np.inf
    beta = min(out.beta for out in outs)
    runs = sum(out.runs for out in outs)
    distinct = len(np.unique(z, axis=0))
    acceptance = [out.stages[-1]['acceptance'] for out in outs]
    temperatures = sc.strjoin([len(out.stages) for out in outs])
    over = f'over {temperatures} temperature{"s" if temperatures != "1" else ""}' if chains == 1 else f'in {chains} chains, over {temperatures} temperatures'
    why = f'brought the likelihood in {over} ({runs} runs), with {sc.strjoin([f"{a:.0%}" for a in acceptance])} of the last proposals accepted and {distinct} distinct values among the {len(z)} draws'
    if noise is not None and noise <= max_noise: # Else said as the reason it is stuck
        why += f'; at the best draw, its estimate of the log-likelihood varies by {noise:.2g} (standard deviation) between runs'
    converged = beta == 1
    stuck = (noise is not None and noise > max_noise) or distinct < 0.1*len(z) # A noisy estimate holds the population at lucky values, so it is not the posterior
    log_evidences = [out.log_evidence for out in outs]
    log_evidence = spsp.logsumexp(log_evidences) - np.log(chains) # Of the mean of the chains' estimates of the evidence, each unbiased
    if not converged:
        stopped = [out.stopped for out in outs if out.stopped][0]
        limit = f'max_runs={max_runs}' if stopped == 'max_runs' else f'max_time={max_time}'
        why = f'SMC stopped at β = {beta:.3g}, not 1, after {runs} runs ({limit}), so the draws are of the likelihood raised to {beta:.3g}, wider than the posterior; it ' + why
        ss.warn(f'SMC reached {limit} before bringing the likelihood wholly in (β = {beta:.3g}, not 1), so its draws are wider than the posterior, and its log of the evidence is not that of the data; raise {limit.split("=")[0]}=, or leave it out' + ('; calling the fit again with the same storage= resumes it' if storage is not None else ''), ss.errors.NotConverged)
    elif stuck:
        converged = False
        cause = f'its estimate of the log-likelihood varies by {noise:.2g} between runs at the same values (more than {max_noise})' if noise is not None and noise > max_noise else f'only {distinct} of its {len(z)} draws are distinct'
        fix = f'more particles (particles=, now {particles})' if filt is not None else f'more runs per point (n_runs=, now {p.n_runs})' if p.stochastic else 'more samples (samples=) or steps at each temperature (max_moves=)'
        why = f'SMC is stuck, since {cause}; it ' + why
        ss.warn(f'SMC is stuck: {cause}, so lucky estimates hold its population, and its draws and log of the evidence are not reliable; use {fix}, or for a sim with no affordable likelihood, method="abc-smc"', ss.errors.NotConverged)
    else:
        why = f'SMC {why}; the log of the evidence is {log_evidence:.4g}' + (f' (of the chains: {sc.strjoin([f"{le:.4g}" for le in log_evidences])})' if chains > 1 else '')
    zs = np.array([out.z for out in outs])
    logdens = np.array([out.loglik + logprior_z(out.z) for out in outs]) # The log of the posterior density of each draw, on the sampler's scale
    paths = [out.kept for out in outs] if outs[0].kept is not None else None
    return sc.obj(zs=zs, logdens=logdens, converged=converged, why=why, acceptance=acceptance, paths=paths, log_evidence=log_evidence,
                  log_evidence_chains=log_evidences, beta=beta, loglik_sd=noise, runs=runs)


def laplace_starts(problem, optima, chains, curvature, inflate=2.0):
    """
    A start for each chain of NUTS: a draw from the Laplace approximation of the posterior at one of the optima in turn (on the
    sampler's scale), with the covariance inflated by `inflate`, so that the chains start apart (so R-hat can tell if they fail
    to mix) but in the bulk of the posterior, rather than in its tails, where an ODE can be stiff and a chain slow to find its way back

    Args:
        problem (Problem): the fit
        optima (list): the values (not on the sampler's scale) of the optima to start from, best first
        chains (int): the number of chains
        curvature (func): the Hessian of the log of the posterior density at a point on the sampler's scale
        inflate (float): the factor by which the covariance is inflated
    """
    p = problem
    rng = np.random.default_rng(p.rand_seed)
    chols = {}
    z0 = []
    for c in range(chains):
        i = c % len(optima)
        z = p.to_z(optima[i])
        if i not in chols:
            H = -curvature(z)
            H = (H + H.T)/2
            vals, vecs = np.linalg.eigh(H) if np.isfinite(H).all() else (np.full(len(z), -1.0), None)
            if vals.min() > 0: # Positive definite: the Laplace approximation, with each curvature at least 1, so a direction the data hardly constrain (e.g. at a bound, where the sampler's scale stretches out) starts within a few units of the logit, not far out on it
                chols[i] = vecs*np.sqrt(inflate/np.maximum(vals, 1))
            else: # Not positive definite (e.g. the optimum is a saddle on the sampler's scale), or not finite: each value apart, by its own curvature (its absolute value), or by the old jitter of 0.01 where that is zero or not finite
                diag = np.abs(np.diag(H))
                sd = np.where(np.isfinite(diag) & (diag > 0), np.sqrt(inflate/np.maximum(diag, 1)), 0.01)
                chols[i] = np.diag(sd)
        z0.append(z + chols[i] @ rng.standard_normal(len(z)))
    return np.array(z0)


def fit_nuts(problem, draws='auto', warmup=300, chains=4, scan=None, ess=ESS_TARGET, rhat=RHAT_TARGET, max_draws=5000, batch=100, max_time=None):
    """
    The No-U-Turn sampler, each chain from a draw near an optimum found from one of the best points of a scan that are apart: the best, and others nearly as good (so that chains caught in different modes disagree, and none starts in a mode far below the best), drawn from the Laplace approximation there, made wider (see `laplace_starts()`), on the log-density as one function in JAX if the model allows (see `ss.internals.gradients.Density`), else with Python in the loop (only with `require_jax=False`)

    For a deterministic sim with gradients, with a likelihood for every data series. It gives a posterior (`fit.samples`), and needs JAX and BlackJAX.

    Args:
        problem (Problem): the fit, as `sim.fit()` sets it up
        draws (int/str): the number of draws in each chain, after the warmup, or 'auto' (the default) to take them until the chains agree, with enough effective draws (see `nuts()`)
        warmup (int): the number of warmup steps of each chain
        chains (int): the number of chains
        scan (int): the number of points in the scan (default: see `Problem.scan_size()`)
        ess, rhat, max_draws, batch, max_time: with `draws='auto'`, when to stop (see `nuts()`)
    """
    p = problem
    sampling = dict(draws=draws, warmup=warmup, chains=chains, ess=ess, rhat=rhat, max_draws=max_draws, batch=batch, max_time=max_time)
    import scipy.optimize as spo
    optima = [p.decode(spo.minimize(p.search_grad, p.encode(x), method='l-bfgs-b', jac=True, bounds=p.search_bounds).x) for x in p.scan(scan, top=max(chains, 3))] # The optimum near each of the best points of the scan that are apart
    scores = np.array([p.objective(x) - p.logprior(x) for x in optima]) # Minus the log of the posterior density at each
    starts = []
    for i in np.argsort(scores, kind='stable'): # The chains start at the best optimum, and at others only if they are nearly as good, so they cannot all sit in a mode far below the best, while chains in modes that compete disagree
        if scores[i] - scores.min() <= 5 and all(np.abs(p.frac_of(optima[i]) - p.frac_of(x)).max() >= 0.01 for x in starts):
            starts.append(optima[i])

    def logpost(z): # The log of the posterior density and its gradient, on the sampler's scale, with Python in the loop
        x, frac = p.to_x(z)
        value, derivs = ss.internals.gradients.gradient(p.runner, p.restart, x, p.measure)
        return -float(value) + p.logprior(x) + p.logjac(x, frac), p.z_gradient(x, frac, derivs)

    try: # The log-density as one function in JAX, if the model allows (a new one, since it may be reversed); otherwise each gradient is worked out with Python in the loop
        density = p.new_density()
    except ss.internals.gradients.Unsupported as E:
        density = None
        p.python_in_loop(f'the log-density in JAX does not cover {E} yet', 'the posterior')
    compiled = p.jax_density() if density is not None else None # The log-likelihood and its gradient, compiled already for the optima

    def gradient(z): # Of the log of the posterior density, on the sampler's scale, as logpost() gives it
        if compiled is None:
            return logpost(z)[1]
        x, frac = p.to_x(z)
        return p.z_gradient(x, frac, compiled(x)[1])

    def curvature(z): # The Hessian by central differences of that gradient: 2 gradients for each value, rather than compiling the Hessian (seconds), for starts that need only be roughly right
        return central_slopes(gradient, z, 1e-4*np.maximum(np.abs(z), 1))

    z0 = laplace_starts(p, starts, chains, curvature) # Each chain's start
    runs = len(p.trials) # The scan's and the searches' for the optima; then the sampler's
    if density is not None:
        jnp = ss.internals.gradients.jax().numpy
        forward = not p.reverse_mode(density) # As for a best fit (see Problem.jax_density())
        if not forward:
            density.reverse()
        def logpost_jax(z):
            x, frac = p.to_x(z, xp=jnp)
            return density(x) + p.logjac(x, frac, xp=jnp)
        out = nuts(logpost_jax, z0, traced=True, forward=forward, rand_seed=p.rand_seed, verbose=p.verbose, **sampling)
        runs += int(out.evals.sum())
        flat_z, flat_lp = out.draws.reshape(-1, len(p.names)), out.logdens.reshape(-1)
        for i in np.linspace(0, len(flat_lp) - 1, 3).astype(int): # The JAX log-density is the one the sim gives, at a few of the draws
            expected = p.logpost(flat_z[i])
            if not np.isclose(flat_lp[i], expected, rtol=1e-6, atol=1e-6):
                p.python_in_loop(f'the log-density in JAX ({flat_lp[i]:.10g}) differs from the one from the sim ({expected:.10g}) at {dict(zip(p.names, p.to_x(flat_z[i])[0]))}', 'the posterior again')
                density = None
                break
    if density is None:
        out = nuts(logpost, z0, rand_seed=p.rand_seed, verbose=p.verbose, **sampling)
        runs += int(out.evals.sum())
    return sc.obj(zs=out.draws, logdens=out.logdens, divergent=out.divergent, rhat_target=rhat, runs=runs)


reverse_min = 5000 # The values times the compartments at which a gradient of one number is taken in reverse mode (one pass) rather than forward mode (one direction per value): forward is faster for 40 values of an SIR (3.1 ms against 14 ms), and for 20 places (5 against 20 ms); reverse for 100 places (26 against 117 ms)
grad_methods = ['l-bfgs-b', 'slsqp'] # The SciPy methods that use gradients, when the sim has them
sampling_methods = ['nuts', 'pmcmc', 'smc', 'abc-smc', 'emulator'] # The methods that give a posterior
methods = {'nuts':fit_nuts, 'pmcmc':fit_pmcmc, 'smc':fit_smc, 'abc-smc':fit_abc_smc, 'if2':fit_if2, 'optuna':fit_optuna, 'gauss-newton':ridges.fit_gauss_newton, 'emulator':ridges.fit_emulator} | {name:functools.partial(fit_scipy, method=name) for name in scipy_methods} # The methods that sim.fit() knows, by name


problem_settings = dict( # The settings of how points are scored, which go to the Problem rather than to the method's function, and the methods that use them
    n_runs = scipy_methods + ['optuna', 'pmcmc', 'smc'], # Those that score points by runs of the sim (particle MCMC, for its start; SMC, by the mean likelihood of runs where the particle filter cannot run the sim)
    reseed = scipy_methods + ['optuna'],
    particles = ['optuna'], # The particles of the filter that scores each point (for 'pmcmc' and 'if2', a setting of the method itself)
    require_jax = grad_methods + ['nuts'], # Those that take gradients
)


def method_options(name):
    """ The settings that a fitting method takes: its own, those of how points are scored, and Optuna's for Optuna; a SciPy method also takes SciPy's, which SciPy checks (see `fit_scipy()`) """
    options = [key for key,par in inspect.signature(methods[name]).parameters.items() if key not in ['problem', 'method'] and par.kind != par.VAR_KEYWORD]
    options += [key for key,names in problem_settings.items() if name in names]
    if name == 'optuna':
        import optuna
        options += [key for key in inspect.signature(optuna.Study.optimize).parameters if key not in ['self', 'func', 'n_trials', 'timeout']] # Its timeout is max_time=, as for the other methods
    return options


own_method = 'for another optimizer or sampler, give it the score of a run, e.g. runner = sim.init(), then scipy.optimize.differential_evolution(lambda x: -ss.fitting.loglik(runner.restart(pars=dict(beta=x[0])).run()), bounds=[(0.1, 1)])' # The way round a method that is not one of these


class method(sc.prettyobj):
    """
    A fitting method and its settings, for a stage of `sim.fit(method=[...])`

    `sim.fit(method='pmcmc')` uses a method with its default settings, and `sim.fit(method='pmcmc', particles=500, chains=2)`
    gives them; this is what those keywords make. A list of methods, which runs each from the best fit of the one before, gives each
    stage's settings with it: `sim.fit(method=[ss.fitting.method('optuna', n_trials=200), 'nelder-mead'])`. A setting the method
    does not take is an error that lists those it does.

    Args:
        name (str): the method (see `sim.fit()`): 'nelder-mead', 'powell', 'l-bfgs-b', 'slsqp' (SciPy), 'optuna', 'nuts', 'pmcmc', 'if2', 'smc', 'abc-smc', 'gauss-newton', or 'emulator'
        settings (dict): the method's settings; those of each method, with their defaults:

            - SciPy methods: `scan` (the points spread over the bounds to try first: 10 per parameter, at most 100), `restarts` (the searches from the best of them that are apart: 3, or 1 for one parameter of a deterministic sim), and SciPy's own options, e.g. `maxiter=500` (see `scipy.optimize.show_options()`)
            - `'optuna'`: `n_trials` (default: 50 per fitted parameter, at least 100), `particles` (for a stochastic sim that the particle filter can run, with a likelihood for every data series: the particles of the filter that scores each point, 200; see `ss.fitting.ParticleFilter`), `workers` (processes that run trials at once, sharing what they learn: 1), `storage` (a file name, a database URL, or an Optuna storage, where the trials are kept so that calling the fit again resumes it), `max_time` (the most seconds to take, as Optuna's `timeout`), `sampler` (Optuna's sampler: its TPE sampler, seeded by the fit), and Optuna's own keywords for `study.optimize()`, e.g. `gc_after_trial=True`
            - `'nuts'`: `draws='auto'` (until the chains agree, with an R-hat of at most 1.01, and every value has 400 effective draws; or a number), `warmup=300`, `chains=4`, `scan` (each chain starts from one of the best points of a scan that are apart), and for `draws='auto'`: `ess=400`, `rhat=1.01`, `max_draws=5000`, `batch=100`, `max_time` (the most seconds to take, checked between batches of draws, not during the warm-up: no limit)
            - `'pmcmc'`: `draws='auto'` (as for NUTS), `warmup=1000`, `chains=4`, `max_draws=20000`, `batch=250`, `max_time` (as for NUTS), `particles` (of the particle filter: by default chosen by each chain in its warm-up; see `ss.fitting.pmmh()`; none for a deterministic sim, whose likelihood is exact), `scan` (each chain starts from one of the best points of a scan that are apart), `parallel=True` (to run the chains in parallel processes)
            - `'if2'`: `particles=1000` (of the particle filter), `iterations=50` (passes of the filter in each chain), `cooling=0.5` (the fraction of the first size of the random walk's steps that is left after 50 passes, as pomp's `cooling.fraction.50`), `sd=0.05` (that first size, on the scale searched on), `chains=4`
            - `'smc'`: `samples=1000` (the population, over all the chains, which are the draws of the posterior), `chains=4` (populations, each a share of `samples` moved on its own, pooled, for an R-hat and an effective sample size; 1 for none), `particles` (of the particle filter that estimates the likelihood of a stochastic compartmental sim: 200; none for a deterministic sim, or one the filter cannot run, whose likelihood is the mean over `n_runs` runs), `workers` (processes that evaluate points at once: one per CPU; 1 runs them in this process), `max_moves=20` (steps of the population at each temperature), `max_runs` (the most points to evaluate: no limit), `max_time` (the most seconds to take, checked before each step of the population: no limit); if either stops SMC before β = 1, it warns; `storage` (a file where the population is kept after each step, so that calling the fit again resumes it, as for Optuna)
            - `'gauss-newton'`: `starts=8` (the searches that start in each round), `rounds=6` (at most; it stops when two have found the same best value), `scan` (the points each round's searches start from; default: 10 per parameter)
            - `'emulator'`: `samples=1000` (the effective draws to reach, and the draws to return), `starts=4` and `rounds=6` (as for `'gauss-newton'`), `chains=150` (on the emulator, which take no runs), `max_runs` (default: 20 per sample); and for a stochastic sim, `particles` (of the particle filter: by default chosen by the fit) and `workers` (processes that run it at once: one per CPU; 1 runs it in this process)
            - `'abc-smc'`: `samples=200` (the parameter values kept in each generation, which are the draws of the posterior), `generations=8`, `quantile=0.5` (of the distances, which sets the next tolerance), `tolerance` (the distance to stop at), `max_time` (the most seconds to take, checked before each generation: no limit)
            - for a stochastic sim, how each point is scored (SciPy methods and Optuna; `n_runs` also for particle MCMC's start, and for SMC where the particle filter cannot run the sim): `n_runs` (runs per point: 4 for a stochastic compartmental sim, 1 for agents and for a deterministic one; every point is scored by the mean over the same seeds of each run's score; for Optuna, giving it scores by runs in place of the particle filter), and `reseed` (whether each point takes fresh seeds: by default only for Optuna, whose search then averages over chance)
            - a time limit: `max_time` (seconds) for 'smc', 'abc-smc', 'emulator', 'nuts' and 'pmcmc' (with `draws='auto'`), and 'optuna' (as Optuna's `timeout`); each stops at its next check and returns what it has, with a warning if that is not converged. The SciPy methods take `maxiter`, and 'if2' `iterations`, in its place
            - for the methods with gradients ('l-bfgs-b', 'slsqp', 'nuts'): `require_jax=True` (whether the gradients have to be taken with the log-likelihood as one function in JAX; with `False`, something JAX does not cover yet is taken with Python in the loop instead, which is much slower)

    Examples:
        ```python
        import starsim as ss

        beta = ss.par(0.3, bounds=[0.1, 1])
        S, I, R = ss.states('S I R')
        infection = S >> I @ beta*I
        sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases', likelihood=ss.poisson()), init=dict(I=0.01), name='sir')
        pars = dict(total_pop=10_000, unit='day', stop=60, solver='binomial')
        data = ss.Sim(sir, pars=dict(beta=0.5), rand_seed=2, **pars).run().to_synthetic_data('cases', resample='week')
        sim = ss.Sim(sir, data=data, **pars)
        fit = sim.fit(method='optuna', n_trials=50, n_runs=4)
        post = sim.fit(method='pmcmc', draws=200, warmup=200, chains=2, particles=100)
        staged = sim.fit(method=[ss.fitting.method('optuna', n_trials=50), 'nelder-mead']) # Each stage with its own settings
        ```
    """
    def __init__(self, name, **settings):
        if not isinstance(name, str):
            errormsg = f'ss.fitting.method() takes the name of a method first, e.g. ss.fitting.method("pmcmc", chains=2), not {type(name).__name__}; {own_method}'
            raise TypeError(errormsg)
        name = name.lower()
        if name not in methods:
            errormsg = f'Unknown fitting method "{name}"; the choices are {sc.strjoin(methods.keys())}; {own_method}'
            raise ValueError(errormsg)
        options = method_options(name)
        unknown = [key for key in settings if key not in options]
        if unknown and name not in scipy_methods: # SciPy checks its own options (see fit_scipy())
            errormsg = f'The fitting method "{name}" takes {sc.strjoin([f"{key}=" for key in options])}, not {sc.strjoin([f"{key}=" for key in unknown])}'
            raise TypeError(errormsg)
        misplaced = [key for key in settings if key in problem_settings and name not in problem_settings[key] and key not in options]
        if misplaced: # E.g. n_runs= for a SciPy method of a deterministic sim is fine, but require_jax= for Nelder-Mead does nothing
            errormsg = f'The fitting method "{name}" takes {sc.strjoin([f"{key}=" for key in options if key not in problem_settings or name in problem_settings[key]])}, not {sc.strjoin([f"{key}=" for key in misplaced])}, which is for {sc.strjoin(problem_settings[misplaced[0]])}'
            raise TypeError(errormsg)
        self.name = name
        self.settings = settings
        return

    def __repr__(self):
        return f'ss.fitting.method({self.name!r}' + ''.join(f', {key}={val!r}' for key,val in self.settings.items()) + ')'

    @property
    def scoring(self):
        """ The settings of how points are scored, for the Problem """
        return {key:val for key,val in self.settings.items() if self.name in problem_settings.get(key, [])}

    @property
    def options(self):
        """ The settings for the method's own function """
        return {key:val for key,val in self.settings.items() if self.name not in problem_settings.get(key, [])}


def as_method(obj):
    """ A method given to `sim.fit()`: None (the default, chosen by the fit), a name, or an `ss.fitting.method()` """
    if obj is None or isinstance(obj, method):
        return obj
    elif isinstance(obj, dict):
        errormsg = f'A stage of a fit is a method\'s name or ss.fitting.method(), e.g. ss.fitting.method({obj.get("method", "nelder-mead")!r}, ...), not a dict'
        raise TypeError(errormsg)
    return method(obj)


def split_data(data, holdout=0.25, folds=None):
    """
    Split data into the part to fit to and the part to predict, for each fold

    Each series is split on its own times. With a fraction, the last `holdout` of
    each series' points is held out; with `folds=k`, that part is cut into k blocks,
    and fold j fits to everything before block j and predicts block j. With a date
    or time, everything from it on is held out.

    Returns a list of (fitting data, held-out data) pairs, one per fold.

    Args:
        data (dataframe): the data
        holdout (float/date): the fraction of each series to hold out, or the date or time from which to hold out everything
        folds (int): the number of folds
    """
    df = data
    k = folds or 1
    out = []
    for j in range(k):
        train = df.copy().astype(float)
        test = df.copy().astype(float)
        for col in df.columns:
            ok = np.flatnonzero(np.isfinite(df[col].values.astype(float)))
            if sc.isnumber(holdout) and 0 < holdout < 1:
                n_out = max(k, int(np.ceil(holdout*len(ok))))
                blocks = np.array_split(ok[len(ok)-n_out:], k)
                predict = blocks[j]
            else:
                if k > 1:
                    errormsg = 'folds= needs holdout= to be a fraction'
                    raise ValueError(errormsg)
                index = df.index.values
                after = (np.array([ss.date(t).years for t in index]) >= ss.date(holdout).years) if not sc.isnumber(index[0]) else (index.astype(float) >= float(holdout))
                predict = ok[after[ok]]
            if not len(predict) or predict[0] == ok[0]:
                errormsg = f'Holding out {holdout} leaves no data to fit to, or none to predict, for "{col}"'
                raise ValueError(errormsg)
            fit_part = ok[ok < predict[0]]
            train.iloc[np.setdiff1d(np.arange(len(df)), fit_part), train.columns.get_loc(col)] = np.nan
            test.iloc[np.setdiff1d(np.arange(len(df)), predict), test.columns.get_loc(col)] = np.nan
        out.append((train, test))
    return out


class ModelComparison(sc.prettyobj):
    """
    The result of comparing models by how well they predict held-out data; see `ss.fitting.compare_models()`

    Attributes:
        fits (dict): each model's `ss.fitting.Fit` (a list of them, one per fold, if there are several folds)
        table (df): the fitted parameters, the error on the data fitted to, the prediction error, and the rank of each model
        holdout (str): a description of what was held out
        measure (str): how the fit error and the prediction error are measured (the same for every model)
        splits (list): the data fitted to and the data held out, for each fold
        clear (bool): whether the best model is clearly better, given the spread across folds
    """
    def __init__(self, fits, table, holdout, measure, splits, clear=True):
        self.fits = fits
        self.table = table
        self.holdout = holdout
        self.measure = measure
        self.splits = splits
        self.clear = clear
        return

    def summarize(self):
        """ Print what was held out, and return the table, which is printed too in a script (see `ss.utils.return_table()`) """
        print(f'held out: {self.holdout}')
        ss.utils.return_table(self.table)
        print(f'fit error and prediction error are {self.measure}, on the data fitted to and on the held-out data (lower is better)')
        if not self.clear:
            print('the spread of the prediction error across folds is larger than the difference between the best two models, so there is no clear difference between them')
        return self.table

    def to_df(self):
        """ The table, as a dataframe """
        return self.table

    def plot(self, **kwargs):
        """ Plot each model's fit and prediction against the data, with the held-out data hollow; kwargs are as for `ss.plot_args()`

        Args:
            kwargs (dict): passed to `ss.plot_args()`
        """
        train, test = self.splits[-1]
        cols = list(train.columns)
        kw = ss.plot_args(kwargs, alpha=0.8)
        with ss.style(**kw.style):
            fig, axs = sc.getrowscols(len(cols), make=True, squeeze=False, **kw.fig)
            for ax,col in zip(axs.flatten(), cols):
                for label,fits in self.fits.items():
                    fit = sc.tolist(fits)[-1]
                    res = match_column(fit.sim, col)
                    ax.plot(res.timevec, res.values, label=label, **kw.plot)
                ax.scatter(plot_times(train), train[col], c='k', s=15, label='Fitted to', zorder=10)
                ax.scatter(plot_times(test), test[col], facecolors='none', edgecolors='k', s=15, label='Held out', zorder=10)
                ax.set_title(col)
                ax.legend(frameon=False)
                sc.commaticks(ax)
            sc.figlayout(fig=fig)
        return ss.return_fig(fig, **kw.return_fig)


def compare_models(sims, data=None, holdout=0.25, folds=None, n_runs=None, **kwargs):
    """
    Compare models by how well they predict data they were not fitted to

    Each model is fitted (with `sim.fit()`) to all but the last part of each
    data series, run forward over that part, and scored on it: by the default
    goodness of fit, or by the log predictive density if every series of every model
    has a likelihood; the same measure is used for every model. A model with more
    parameters usually fits better; the prediction error needs no separate penalty
    for them.

    A stochastic model is run `n_runs` times at its best-fit values (or a model fitted with a posterior method, at `n_runs` draws
    from its posterior), with seeds of their own, as `fit.check_predictive()` runs it, and scored by the log of the mean over the runs
    of the likelihood (or by the mean loss), since its predictive probability is the average over the epidemics it could give,
    and a single run scores worse than that average. The runs start at the beginning and are not conditioned on the data
    fitted to (as a particle filter would condition them), so a run that drifts early is still scored on the held-out part,
    which is harsher on a stochastic model than on a deterministic one. To check one model's predictions against a baseline
    (persistence) and its predictive interval, fold by fold, see `fit.cross_validate()`, which splits the data the same way.

    Args:
        sims (list/dict): the sims to compare; labeled by their `label`, else by position (or by the keys of a dict)
        data (df/str): the data, attached to every sim (default: each sim's own data, which must be the same for all)
        holdout (float/date): the fraction of each series to hold out (default: the last 25%), or the date (or time) from which to hold it out
        folds (int): if given, repeat the comparison with this many cut points over the held-out part (fit to the first part, predict the next block), and report the mean and spread of the prediction error
        n_runs (int): the number of runs of a stochastic model that it is scored by (default: 100, as for `fit.project()`; a deterministic one is run once at its best-fit values)
        kwargs (dict): passed to `sim.fit()`, e.g. `weights=`

    Returns:
        An `ss.fitting.ModelComparison`; `comp.fits` holds each model's fit

    Examples:
        ```python
        comp = ss.fitting.compare_models([sim_sir, sim_seir], data=df)
        comp.summarize()
        comp.plot()
        ```
    """
    if isinstance(sims, dict):
        labels, sims = list(sims.keys()), list(sims.values())
    else:
        sims = sc.tolist(sims)
        labels = [sim.label or f'model {i+1}' for i,sim in enumerate(sims)]
    if len(set(labels)) < len(labels):
        labels = [f'{label} ({i+1})' for i,label in enumerate(labels)]

    # Find the data
    probes = []
    for sim in sims:
        probe = sim.new(verbose=0)
        if data is not None:
            probe.data = data
        probes.append(probe.init())
    dfs = [probe.data for probe in probes]
    if any(df is None for df in dfs):
        raise ValueError('compare_models() needs data: pass data=, or attach the same data to every sim.')
    if data is None and not all(df.equals(dfs[0]) for df in dfs[1:]):
        errormsg = 'The sims have different data; pass data= to compare them on the same data'
        raise ValueError(errormsg)
    df = dfs[0]
    splits = split_data(df, holdout=holdout, folds=folds)

    # Describe what was held out
    train, test = splits[-1] if folds is None else (splits[0][0], pd.concat([s[1] for s in splits]).groupby(level=0).first())
    spans = []
    for col in df.columns:
        times = test.index[np.isfinite(test[col].values.astype(float))]
        fmt = lambda t: f'{round(t, 6):g}' if sc.isnumber(t) else str(t)
        spans.append(f'{col}: {fmt(times[0])} to {fmt(times[-1])}')
    what = f'the last {holdout:.0%} of each series' if sc.isnumber(holdout) and 0 < holdout < 1 else f'from {holdout}'
    desc = f'{what}{f", in {folds} folds" if folds else ""} ({"; ".join(spans)})'

    # Fit and predict
    liks = [check_likelihoods(likelihoods(probe, likelihood=kwargs.get('likelihood')), likelihood=kwargs.get('likelihood'), loss=kwargs.get('loss'), verbose=kwargs.get('verbose', False)) for probe in probes] # With loss=, none (as for one fit)
    has = [any(lik is not None for lik in lk.values()) for lk in liks]
    if any(has) and not all(has): # One measure for every model
        errormsg = (f'compare_models() scores every model by the same measure, but {sc.strjoin([l for l,h in zip(labels, has) if h])} {"has" if sum(has) == 1 else "have"} likelihoods and {sc.strjoin([l for l,h in zip(labels, has) if not h])} not; '
                    f'give every model a likelihood (e.g. likelihood=ss.poisson(), for every series of every model), or score them all by a loss, with loss= (e.g. loss="nae") or likelihood=False')
        raise ValueError(errormsg)
    use_lik = all(has)
    if not use_lik:
        kwargs['loss'] = kwargs.get('loss') or 'nae'
    fits = sc.obj()
    rows = []
    for label,sim,probe in zip(labels, sims, probes):
        fold_fits = []
        fit_errors = []
        errors = []
        for train,test in splits:
            fit = sim.fit(data=train, **sc.mergedicts(dict(verbose=False), kwargs)) # A point estimate, for each fold, by the method sim.fit() chooses (e.g. Nelder-Mead for one or two parameters)
            fold_fits.append(fit)
            p = fit._problem()
            xs, seeds = fit._points(p, sc.ifelse(n_runs, 100), np.random.default_rng(p.rand_seed)) # As the checks of a fit run it
            scores = [], []
            for x,seed in zip(xs, seeds):
                run = p.run(x, seed=seed)
                for df_part,out in zip([train, test], scores): # Each scored the same way
                    out.append(loglik(run, data=df_part, likelihood=kwargs.get('likelihood'), weights=kwargs.get('weights')) if use_lik else mismatch(run, data=df_part, weights=kwargs.get('weights'), loss=kwargs['loss']))
            fit.set_lik_pars() # Which the runs changed
            for vals,out in zip(scores, [fit_errors, errors]): # Minus the log of the mean likelihood over the runs, or the mean loss
                out.append(-(spsp.logsumexp(vals) - np.log(len(vals))) if use_lik else np.mean(vals))
        fits[label] = fold_fits if folds else fold_fits[0]
        row = dict(model=label, fitted_pars=len(fold_fits[0].pars), fit_error=np.mean(fit_errors), prediction_error=np.mean(errors))
        if folds:
            row['spread'] = np.std(errors)
        rows.append(row)
    table = pd.DataFrame(rows).set_index('model')
    table['rank'] = table['prediction_error'].rank(method='min').astype(int)
    table = table.sort_values('rank')

    # Check whether the difference is larger than the spread
    clear = True
    if folds and len(table) > 1:
        diff = table['prediction_error'].iloc[1] - table['prediction_error'].iloc[0]
        clear = diff > table['spread'].iloc[:2].max()
    measure = 'the negative log predictive density' if use_lik else 'the normalized absolute error' if kwargs['loss'] == 'nae' else f'the loss ({kwargs["loss"]})'
    if not all(isinstance(probe.solver, ss.solvers.ode) for probe in probes):
        measure += f' ({"of the mean likelihood" if use_lik else "the mean"} over {sc.ifelse(n_runs, 100)} runs at the best-fit values or draws from the posterior, for a stochastic model)'
    comp = ModelComparison(fits=fits, table=table, holdout=desc, measure=measure, splits=splits, clear=clear)
    return comp
