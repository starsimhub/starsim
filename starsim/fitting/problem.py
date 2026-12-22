"""
What `sim.fit()` runs: the fit as a problem (the parameters fitted, their bounds and scales, and the score of a run at any values), each fitting method as a function of it, and what a fit returns (`Fit`)

Used with: agents and compartments; declared and coded modules
"""
import os
import inspect
import tempfile
import warnings
import functools
import itertools
import importlib.util
import numpy as np
import pandas as pd
import scipy.stats as sps
import scipy.special as spsp
import sciris as sc
import starsim as ss
from . import ridges
from ..results import compare, lineup, match_column, flow_at_data
from .scoring import ParticleFilter, Swarm, check_loss, data_end, draw, freeze_prior, impossible_row, lik_choices, lik_pars, likelihoods, loglik, logprior, mismatch, no_lik, of_sim, owner, owner_name, run_kept
from .samplers import ESS_TARGET, RHAT_TARGET, abc_smc, converged_label, diagnose, nuts, pmmh, smc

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

    def _need_series(self, what):
        """ Raise an error if the fit has no data series, as when its loss or likelihood is a function of the sim """
        if self.sim.data is None or of_sim(self.scoring.likelihood):
            raise ValueError(f'{what} compares the fit with its data series, but it was fitted to a function of the sim; plot or check fit.sim against your data instead')
        return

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
        self._need_series('fit.cross_validate()')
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
        self._need_series('fit.plot()')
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
    if of_sim(likelihood):
        raise ValueError(f'Data are drawn by the likelihood of each data series, but {by_sim}')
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
    if (raw.array is not None or raw.table is not None) and ss.solvers.backends.jax.is_jax(val):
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
max_scan = 100 # The most points a scan before a search tries by default: 10 per parameter up to 10 parameters
default_particles = 200 # The particles of the filter that scores each point of Optuna's search of a stochastic sim: on an SIR of 10,000 people with 12 weekly counts (#1578), its estimate varies by 0.1-0.3 log units near the best values (by 2 far from them, where the differences are tens), against 0.2-0.5 with 50, for 5-10 ms a point; more particles mostly sharpen points that the search discards
scipy_methods = ['nelder-mead', 'powell', 'l-bfgs-b', 'slsqp'] # With and without gradients, all keeping to the bounds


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
    fitted = ss.solvers.backends.jax.declared_pars(probe, lambda mod, name, p: id(p) not in unused and p.bounds is not None and (pars is None or name in pars or f'{mod.name}.{name}' in pars)) # Leaving out the parameters of likelihoods not used in this fit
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
        if p.bounds is not None and (pars is None or name in pars) and not any(p is q for q in fitted.values()): # One also used in the model (total_pop=N, with N in a rate) is fitted once, by its own name
            if name in fitted:
                errormsg = f'Two parameters to fit are both called "{name}": one of the model, and one that sets the sim up (e.g. a time in when=, or a sim parameter); give one of them another name, e.g. ss.par(..., name="{name}2")'
                raise ValueError(errormsg)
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
        if ss.solvers.backends.jax.is_jax(val): # While the model is traced: the values as a list, which can hold it
            whole.values = list(whole.values)
        whole.values[i] = val
    elif ss.solvers.backends.jax.is_jax(val) or ss.solvers.backends.jax.is_jax(whole): # While the model is traced (see ss.solvers.backends.jax.tracing())
        jnp = ss.solvers.backends.jax.jax().numpy
        whole = jnp.asarray(whole).ravel().at[i].set(val).reshape(np.shape(whole))
    else:
        whole.flat[i] = val
    return whole


def typed(val, cls):
    """ A value as a number, or as the type of a typed parameter (see `start_values()`) """
    return cls(val) if cls is not None else val if ss.solvers.backends.jax.is_jax(val) else float(val)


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


by_sim = 'the likelihood is a function of the sim, not of each data point' # Why a method that uses each data point (or the particle filter) cannot run


def default_method(sim, use_lik, no_grad=None, n_pars=None, sim_lik=False):
    """
    The fitting method that suits a sim, and why: always a point estimate (a posterior is asked for by name), so that what is installed does not change what a fit gives; see `sim.fit()`

    Args:
        sim (`ss.Sim`): the sim, initialized
        use_lik (bool): whether every data series has a likelihood (the fit is then the maximum likelihood, or the most probable values if there are priors)
        no_grad (str): why there are no gradients, if the fit knows a reason the sim does not (e.g. a parameter that sets contact rates)
        n_pars (int): the number of fitted parameters; a point estimate of one or two uses Nelder-Mead even with gradients, since it is faster there
        sim_lik (bool): whether the likelihood is a function of the sim, which gives no value for each data point
    """
    no_grad = no_grad or ss.solvers.why_not(sim, 'jax') or no_jax()
    few = n_pars is not None and n_pars <= 2
    if not isinstance(sim.solver, ss.solvers.ode):
        method, why = 'optuna', 'a stochastic sim'
        posterior = 'smc' if sim_lik else 'pmcmc' if use_lik and ParticleFilter.reason(sim) is None else 'abc-smc'
    elif no_grad: # A random walk on the exact likelihood for a posterior (ABC-SMC gives none for a deterministic sim; see Problem.choose()), unless its modules are written as code, whose likelihood is that of one run
        method = 'nelder-mead' if few else 'l-bfgs-b'
        why = f'no gradients in JAX, since {no_grad}; ' + (f'{n_pars} fitted parameter{"s" if n_pars != 1 else ""}' if few else 'gradients by finite differences')
        posterior = 'pmcmc' if sim.declared else None
    else:
        method = 'nelder-mead' if few else 'l-bfgs-b'
        why = f'{n_pars} fitted parameter{"s" if n_pars != 1 else ""}, for which it is faster than gradients' if few else 'gradients by automatic differentiation'
        posterior = 'nuts'
    if use_lik and not few and not sim_lik and sim.declared and isinstance(sim.solver, ss.solvers.ode): # It needs no gradients, and finds the best of several optima more often
        method, why = 'gauss-newton', 'a deterministic sim with a likelihood'
    if posterior in ['nuts', 'pmcmc'] and not sim_lik and n_pars is not None and 3 <= n_pars <= 12 and sim.declared: # Chains on the sim itself are slow along the ridges that several parameters make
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
        self.sim_lik = sim_lik = of_sim(likelihood) # Whether the likelihood is a function of the sim, not of each data series
        whole = sim_lik or callable(loss) # A measure of the whole sim, which brings its own data
        if probe.data is None and not whole:
            raise ValueError('fit() needs data: attach it to the sim with ss.Sim(..., data=...), with one column named like each result to fit; or give loss= as a function of the sim that returns the loss, or likelihood= as one that returns its log-likelihood.')
        if sim_lik and (loss is not None or weights):
            raise ValueError(f'likelihood= is a function of the sim, which is all the fit maximizes, so {"loss" if loss is not None else "weights"}= does not apply; leave it out')
        self.verbose = verbose = sc.ifelse(verbose, ss.options.verbose)
        check_loss(loss)
        if probe.data is not None and not whole: # Every column is compared with its result, so one that matches none is an error; a function of the sim reads what it needs
            ss.results.check_data(probe, probe.data, die=True)
        self.base, self.likelihood, self.weights, self.loss = base, likelihood, weights, loss

        # The parameters
        liks = sc.obj() if sim_lik else check_likelihoods(likelihoods(probe, likelihood=likelihood), likelihood=likelihood, loss=loss, verbose=verbose)
        self.use_lik = use_lik = sim_lik or any(lik is not None for lik in liks.values())
        leaves = lambda lik: [leaf for val in lik_pars(lik).values() for leaf in getattr(val, 'leaves', []) if isinstance(leaf, ss.par)] # The parameters in a likelihood's arguments, e.g. k in ss.nbinom(n=1/k)
        used = [id(p) for lik in liks.values() if use_lik and lik is not None for p in leaves(lik)]
        unused = [id(p) for mod in probe.declared for oc in mod.graph.outcomes.values() if oc.likelihood is not None for p in leaves(oc.likelihood) if id(p) not in used]
        fitted, contacts = bounded_pars(probe, pars, unused)
        staged = staged_pars(probe, fitted)
        settings = [key for key,p in fitted.items() if any(p is q for q in [*probe.pars.bounded().values(), *getattr(probe, 'built_pars', {}).values()])] # Sim parameters (also by the name of one used in the model too), and those read when the sim is built, for which it is built again
        fitted, self.levels, self.elements = expand(probe, fitted) # A value for each level, an array, or a time series: each value fitted on its own
        levels, elements = self.levels, self.elements
        self.n_model = len(fitted)
        if use_lik:
            for col,lik in liks.items(): # A parameter of a likelihood given at calibration time, with bounds, is fitted too
                for key,val in lik_pars(lik).items():
                    for p in getattr(val, 'leaves', []):
                        if isinstance(p, ss.par) and p.module is None and p.bounds is not None and (pars is None or p.name in pars):
                            fitted[p.name or f'{col}_{key}'] = p
            if verbose and sim_lik:
                print(f'Using the likelihood: {getattr(likelihood, "__name__", "the function given")}(sim)')
            elif verbose:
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
        self.no_grad = (by_sim if sim_lik else None) or (ss.solvers.why_not(runner, 'jax') or (f'{contacts[0]} sets the mixing when the sim is built' if contacts else None) or (f'{settings[0]} is a sim parameter' if settings else None)
                        or (f'{staged[0]} sets the stages of a dwell time when the sim is built' if staged else None) or no_jax()) # Why there are no gradients, if there are not
        self.trials = [] # Every evaluation
        return

    def choose(self, method=None):
        """ The fitting method: the one given, checked against what the sim allows, or the default (see `default_method()`) """
        verbose = self.verbose
        if method is None:
            method, why = default_method(self.runner, self.use_lik, no_grad=self.no_grad, n_pars=len(self.fitted), sim_lik=self.sim_lik)
            if verbose:
                print(f'Fitting by {method} ({why}; override with method=)')
        self.method = method
        if method in ['gauss-newton', 'emulator']:
            ridges.check(self, method)
        self.use_map = self.use_lik and any(self.priors) and method not in sampling_methods and method != 'if2' # A posterior method uses the priors itself, and IF2 finds the maximum likelihood
        self.fresh = self.stochastic and sc.ifelse(self.reseed, method == 'optuna') # Optuna's search learns from nearby points, so with fresh seeds at each it averages over chance, rather than fitting one seed's realization; a local method needs the same seeds, or its steps follow the noise
        filtered = by_sim if self.sim_lik else ParticleFilter.reason(self.runner)
        if self.sim_lik and method == 'abc-smc':
            raise ValueError(f'method="abc-smc" compares each run with the data series, but {by_sim}; use method="smc"')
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
            return 'method="pmcmc" or "smc"' if self.sim_lik else 'method="emulator", "pmcmc", or "smc"'
        elif not self.stochastic:
            return 'method="smc"'
        elif self.sim_lik:
            return 'method="smc" (on the mean likelihood of several runs); for a best fit, method="optuna"'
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
        Minus the log-likelihood and its gradient as one compiled function in JAX (see `ss.fitting.gradients.Density`), or None if the
        model is not covered (or not every series has a likelihood); built the first time it is asked for. With many values it is
        differentiated in reverse mode, in one pass, rather than in one direction per value
        """
        return self.compiled_density

    @functools.cached_property
    def compiled_density(self):
        """ The function that `jax_density()` gives, compiled when first called, or None """
        if not self.use_lik or self.sim_lik:
            return None
        density = self.density
        if isinstance(density, ss.solvers.backends.jax.Unsupported):
            self.python_in_loop(f'the log-likelihood in JAX does not cover {density} yet', 'the gradients')
            return None
        density.priors = False
        jax = ss.solvers.backends.jax.jax()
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
        """ The log of the posterior density in JAX (see `ss.fitting.gradients.Density`); raises `ss.solvers.backends.jax.Unsupported` if it does not cover the model """
        return ss.fitting.gradients.Density(self.runner, self.fitted, self.x0, self.restart, likelihood=self.likelihood, weights=self.weights, external=self.external, bounds=(self.lows, self.highs))

    @functools.cached_property
    def density(self):
        """ The log-likelihood in JAX (see `new_density()`), built once, for `jax_density()`; or the `ss.solvers.backends.jax.Unsupported` error that says what it does not cover """
        try:
            return self.new_density()
        except ss.solvers.backends.jax.Unsupported as E:
            return E

    def reverse_mode(self, density):
        """ Whether the gradient of a log-density is taken in reverse mode (one pass) rather than forward mode (one direction per value): forward takes about as long as the values times the compartments; reverse, about the same whatever the number of values """
        return len(self.x0)*sum(X['y'].size for X in density.X0) >= reverse_min

    def jax_uncovered(self):
        """ What the log-likelihood in JAX does not cover (e.g. a likelihood given as a function), or None if it covers the model, for choosing the default method """
        density = self.density
        return str(density) if isinstance(density, ss.solvers.backends.jax.Unsupported) else None

    def python_in_loop(self, why, what):
        """ Take something (e.g. the gradients) with Python in the loop, which is much slower, only if `require_jax=False`; otherwise say why it can't be taken in JAX """
        if self.require_jax:
            errormsg = f'The fit would take {what} with Python in the loop, which is much slower, since {why}; to fit this way anyway, use sim.fit(method="{self.method}", require_jax=False)'
            raise ss.CapabilityError(errormsg)
        if self.verbose:
            print(f'Note: taking {what} with Python in the loop, which is slower, since {why}')
        return

    def with_gradient(self, x):
        """ The objective and its gradient, through the run in JAX: the log-likelihood as one function in JAX if the model allows (see `jax_density()`), else the run differentiated with Python either side (see `ss.fitting.gradients.gradient()`) """
        density = self.jax_density()
        if density is not None:
            value, derivs = density(x)
        else:
            value, derivs = ss.fitting.gradients.gradient(self.runner, self.restart, x, self.measure)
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
            raise ValueError(errormsg + (impossible_row(self.run(self.x0), self.likelihood) if self.use_lik and not self.sim_lik else f'; check the data and the {"likelihood" if self.sim_lik else "loss"}'))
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
            for col in ([] if self.sim_lik else sim.data.columns): # A likelihood that is a function of the sim has no data series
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
            value, derivs = ss.fitting.gradients.gradient(self.runner, self.restart, best, read)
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
    why_not = (by_sim if p.sim_lik else ParticleFilter.reason(p.runner)) if p.stochastic else 'the sim is deterministic'
    if particles is not None and why_not:
        errormsg = f'particles= is the number of particles of the particle filter, which cannot run this sim, since {why_not}; leave particles= out' + ('' if not p.stochastic else ' to estimate the likelihood by the mean of several runs (n_runs=)')
        raise ValueError(errormsg)
    filt = ParticleFilter(p.runner.restart(), likelihood=p.likelihood, weights=p.weights) if not why_not else None
    particles = sc.ifelse(particles, default_particles)
    keep = p.stochastic and (filt is not None or p.can_restart) # A run kept with each point, to continue (see Fit.trajectories)
    end = (p.runner.t.npts if p.sim_lik else data_end(p.runner)) if keep and filt is None else None # A likelihood that is a function of the sim may read all of it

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
    The No-U-Turn sampler, each chain from a draw near an optimum found from one of the best points of a scan that are apart: the best, and others nearly as good (so that chains caught in different modes disagree, and none starts in a mode far below the best), drawn from the Laplace approximation there, made wider (see `laplace_starts()`), on the log-density as one function in JAX if the model allows (see `ss.fitting.gradients.Density`), else with Python in the loop (only with `require_jax=False`)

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
        value, derivs = ss.fitting.gradients.gradient(p.runner, p.restart, x, p.measure)
        return -float(value) + p.logprior(x) + p.logjac(x, frac), p.z_gradient(x, frac, derivs)

    try: # The log-density as one function in JAX, if the model allows (a new one, since it may be reversed); otherwise each gradient is worked out with Python in the loop
        density = p.new_density()
    except ss.solvers.backends.jax.Unsupported as E:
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
        jnp = ss.solvers.backends.jax.jax().numpy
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
