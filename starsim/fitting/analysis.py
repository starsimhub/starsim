"""
What else is done with a sim and its data: the sensitivity of results to parameters, likelihood profiles, draws from the prior, comparing models by how well they predict data held out, and choosing how to spend on interventions (`sim.optimize()`)

Used with: agents and compartments; declared and coded modules
"""
import warnings
import numpy as np
import pandas as pd
import scipy.stats as sps
import scipy.special as spsp
import sciris as sc
import starsim as ss
from ..results import match_column
from .scoring import likelihoods, loglik, mismatch, no_lik, of_sim
from .problem import Problem, as_method, bound_value, bounded_pars, check_likelihoods, log_scale, plot_times, split_data, type_of, typed, vector_labels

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
    for name,p in ss.solvers.backends.jax.declared_pars(probe, lambda mod, name, p: p.prior is not None or p.bounds is not None).items():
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
    if of_sim(kwargs.get('likelihood')):
        raise ValueError('compare_models() scores each model on data left out of its fit, which a likelihood that is a function of the sim cannot take; give a likelihood for each data series, e.g. likelihood=ss.poisson()')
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
