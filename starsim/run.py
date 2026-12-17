"""
Running many sims: ss.parallel() and ss.MultiSim

These exist so that a model can be run many times, across seeds, parameter values, or scenarios, with the results gathered in one place for comparing and plotting.

Used with: agents and compartments; declared and coded modules
"""
import collections.abc as cabc
import os
import pickle
import tempfile
import time
import functools as ft
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ['MultiSim', 'parallel', 'Branching'] # The public names, shown in the API reference; the rest are helpers


run_options = ['workers', 'par_args', 'shrink', 'verbose', 'until', 'run_args', 'die', 'allow_rebuild'] # How to run the sims, as opposed to which runs to take


def labeled(sims):
    """ The sims of a dict by label, each labeled by its key, e.g. `{'Baseline': s1, 'Vaccine': s2}` """
    out = []
    for label,sim in sims.items():
        if not isinstance(sim, ss.Sim):
            errormsg = f'The sims are given as a dict of them by label, so "{label}" must be a sim, not {type(sim)}'
            raise TypeError(errormsg)
        sim.label = label
        out.append(sim)
    return out


def as_sims(*args):
    """ The sims given to a MultiSim (or `ss.parallel()`) as one list: sims, lists of them, dicts of them by label, and MultiSims (their sims) """
    sims = []
    for arg in args:
        if isinstance(arg, ss.Sim):
            sims.append(arg)
        elif isinstance(arg, MultiSim):
            sims.extend(arg.sims)
        elif isinstance(arg, dict):
            sims.extend(labeled(arg))
        elif isinstance(arg, (list, tuple)):
            sims.extend(as_sims(*arg))
        else:
            errormsg = f'A MultiSim is made of sims, lists of them, dicts of them by label, or MultiSims, not {type(arg)}'
            raise TypeError(errormsg)
    return sims


def check_run_options(kwargs, options=run_options, call=(None, 'parallel')):
    """ A clear error for a keyword that is not an option for running many sims: one of Starsim v3's, a sim given by keyword, or an unknown one; `call` is the (class, method) it was given to, as `ss.internals.v3_deprecations.check()` takes them """
    for key,val in kwargs.items():
        ss.internals.v3_deprecations.check(*call, [key])
        if isinstance(val, ss.Sim):
            errormsg = f'Sims are not given to {ss.internals.v3_deprecations.call_name(*call)} by keyword ({key}=...): give them as a dict by label, e.g. ss.parallel({{"{key}": sim, ...}}), so that keywords are only options for running them'
            raise TypeError(errormsg)
    unknown = set(kwargs) - set(options)
    if unknown:
        errormsg = f'Unknown argument{"s" if len(unknown) > 1 else ""} {sc.strjoin(sorted(unknown))} for running many sims; the options are n_runs, pars, priors, inplace, and {sc.strjoin(options)}{ss.internals.v3_deprecations.hint(keys=sorted(unknown), call=ss.internals.v3_deprecations.call_name(*call)[:-2])}'
        raise TypeError(errormsg)
    return


class MultiSim:
    """
    The runs of one or more sims: every result of the sims with a run axis first, and the sims that were run

    Made and run by `ss.parallel()`, the way to run many sims; `ss.MultiSim(...)` with the same arguments,
    then `msim.run()`, does the same (and is the class to subclass). Each sim is run once unless `n_runs`,
    `pars`, or `priors` is given: a single sim, `ss.MultiSim(sim)`, is one run. To make and initialize the sim of each run without running them, use
    `msim.init_sims()`.

    Args:
        sims (Sim/list/dict): a single sim, a list/tuple of sims, a dict of sims by label, or another MultiSim (or list of MultiSims); the first is `msim.base_sim`, whose label and sim parameters the MultiSim shows. Several can also be given one after another, as for `ss.parallel()`, e.g. `ss.MultiSim(s1, s2)`
        label (str): the name of the multisim (by keyword)
        n_runs (int): the number of runs of each sim, each with its own seed (by default, 1)
        pars (dict/list): sets of values of parameters to run each sim with; see `ss.parallel()`
        priors (bool/dict): draw `n_runs` sets of values from the priors of the parameters, or the draws to run; see `ss.parallel()`
        inplace (bool): whether to update sims that are run as they are (with no `n_runs` or `pars`) with their results (default True)
        kwargs (dict): how to run the sims, as for `ss.parallel()`: `workers` (the number of worker processes: by default one per CPU; 1 runs them one after another in this process), `until` and `verbose` (as for `sim.run()`), `shrink`, `par_args`, `run_args`, `die`, and `allow_rebuild`

    By default (`verbose` not given: the sims' own `verbose`, if they share one, else `ss.options.verbose`) the runs print
    nothing of their own, and the MultiSim shows their progress: nothing for
    runs that are done within a second, a bar for each run if there are up to 10 that each take more than 10 seconds, and
    otherwise one bar with the number of runs done (to a file, a line every tenth); then a line on what was run.

    Once run, a MultiSim has:

    - `results`: every result with a run axis first (see `ss.Result`), e.g. `msim.results.sir.I.quantiles()`;
    - `runs`: one row per run, with its scenario (the label of its sim), the values of any parameters swept or drawn, and its seed (`rand_seed`);
    - `sims`: the sims that were run (for runs restarted from one compartmental sim, that sim, as it was after its last run).

    `len(msim)` is the number of runs.

    A subclass changes the sim of each run by overriding `make_run()`, and can take options of its own for it by adding
    them to `run_options` (see the last example).

    Examples:
        ```python
        import numpy as np
        import starsim as ss

        s1 = ss.Sim(networks='random', diseases=ss.SIS(beta=0.02), label='Low transmission')
        s2 = ss.Sim(networks='random', diseases=ss.SIS(beta=0.05), label='High transmission')
        msim = ss.parallel(s1, s2, n_runs=5)
        msim.plot() # The median and a 95% interval of each scenario
        msim.results.sis.prevalence.select(scenario='Low transmission').median()

        class NoisyMultiSim(ss.MultiSim): # Each run with its own beta, drawn around 0.05
            run_options = ss.MultiSim.run_options + ['noise']

            def make_run(self, sim, values, seed, noise=0.1):
                beta = 0.05*np.exp(noise*np.random.default_rng(seed).normal())
                return super().make_run(sim, dict(values or {}, beta=beta), seed)

        msim = NoisyMultiSim(s1, n_runs=10, noise=0.2).run()
        ```
    """
    run_options = run_options # Those of a subclass go to its make_run()

    def __init__(self, sims=None, *more, label=None, n_runs=None, pars=None, priors=False, inplace=True, **kwargs):

        # The sims: one, a list of them (or of MultiSims), a dict of them by label, or another MultiSim; or several, as ss.parallel() takes them, e.g. ss.MultiSim(s1, s2)
        sims = as_sims(*([] if sims is None else [sims]), *more)
        if not sims:
            errormsg = 'You must supply at least one sim to create a MultiSim'
            raise ValueError(errormsg)

        check_run_options(kwargs, self.run_options, call=(type(self), '__init__'))

        # Set properties
        self.sims = sims
        self.base_sim = sims[0] # The sim whose label and sim parameters the MultiSim shows
        self.label = self.base_sim.label if label is None else label
        self.run_args = sc.mergedicts(dict(n_runs=n_runs, pars=pars, priors=priors, inplace=inplace), kwargs)
        verbosities = {sim.pars.verbose for sim in sims if isinstance(sim, ss.Sim)}
        self.verbose = verbosities.pop() if len(verbosities) == 1 else None # The sims' verbose, if they share one (e.g. ss.parallel(ss.Sim(verbose=0), n_runs=10) prints nothing)
        self.results = None # Every result, with a run axis first
        self._same_times = True # Whether the sims have the same time points, so their results can be put together as runs (see collect())
        self.runs = None # One row per run: its scenario, the values of any parameters swept, and its seed
        self.ready = False # Whether the sim of each run has been made, by init_sims()
        self.timer = sc.timer()

        # Sims that have already run: their results across runs, without running them again
        if all(sim.results_ready for sim in sims):
            self.sims, self.runs = self._make_runs(sims)
            self.collect(self.sims)
        return

    def __len__(self):
        """ The number of runs (before it is run, the number of sims) """
        if self.runs is not None:
            return len(self.runs)
        return len(self.sims) if self.sims is not None else 0

    def __repr__(self):
        """ A one-line description of a multisim; see `msim.show()` and `msim.disp()` for longer ones """
        try:
            labelstr = f'"{self.label}"; ' if self.label else ''
            string   = f'MultiSim({labelstr}n_runs: {len(self)}; base: {self.base_sim})'
        except Exception as E:
            string = sc.objectid(self)
            string += f'Warning, multisim appears to be malformed:\n{str(E)}'
        return string

    def show(self, **kwargs):
        """
        A moderate length summary of the MultiSim: its runs, scenarios, and sims. See also `print(msim)` (one line)
        and `msim.disp()` (every attribute).

        Returns:
            text (`ss.internals.display.Text`): the summary, which shows itself at a prompt or in a notebook, as `describe()` does; it is a string (`print(text)`, `str(text)`)

        Examples:
            ```python
            msim = ss.MultiSim(ss.demo(run=False), label='Example multisim', n_runs=4)
            msim.run()
            msim.show() # Shows moderate length output
            text = msim.show() # And returns it, e.g. to save it
            ```
        """
        if kwargs:
            ss.internals.v3_deprecations.check(type(self), 'show', kwargs)
            errormsg = f'msim.show() takes no arguments, not {sc.strjoin(kwargs)}'
            raise TypeError(errormsg)
        labelstr = f' "{self.label}"' if self.label else ''
        string  = f'MultiSim{labelstr} summary:\n'
        string += f'  Number of runs: {len(self)}\n'
        if self.runs is not None:
            string += f'  Scenarios: {sc.strjoin(f"{k} ({v} runs)" for k,v in self.runs.scenario.value_counts(sort=False).items())}\n'
        string += f'  Base: {self.base_sim}\n'
        if self.sims:
            string += '  Sims:\n'
            for s,sim in enumerate(self.sims):
                string += f'    {s}: {sim}\n'
        return ss.internals.display.Text(string.rstrip())

    def disp(self):
        """ Print every attribute of the MultiSim """
        return sc.pr(self)

    @property
    def sims(self):
        """ The sim of each run, by position (`msim.sims[0]`) or by scenario (`msim.sims['Vaccine']`: its sim, or a list of them if it has several runs; and `msim.sims.items()`), each labeled by its scenario """
        sims = self.__dict__.get('_sims', self.__dict__.get('sims'))
        runs = self.__dict__.get('runs')
        if isinstance(sims, (Sims, RestartedSims)):
            sims.scenarios = list(runs['scenario']) if runs is not None and len(runs) == len(sims) else None
        return sims

    @sims.setter
    def sims(self, sims):
        self.__dict__['_sims'] = Sims(sims) if isinstance(sims, (list, tuple)) and not isinstance(sims, Sims) else sims
        return

    @property
    def branching(self):
        """ For the runs of a branching process (`ss.Sim(branching=True)`): what came of them together, as an `ss.run.Branching`; None if the runs are not branching processes (see `sim.branching` for one run) """
        sims = list(self.sims or [])
        runs = [sim.branching for sim in sims]
        if not runs or any(b is None for b in runs):
            return None
        if 'size' not in runs[0]: # Several declared modules: by module
            return sc.obj({name:Branching([b[name] for b in runs]) for name in runs[0].keys()})
        return Branching(runs)

    def _resolve_runs(self, n_runs=None, pars=None, priors=False):
        """ The sims to run, how many times to run each, the sets of values to run them with, and whether those are draws (runs of each scenario) rather than a sweep (scenarios of their own) """
        sims = list(getattr(self.sims, 'runners', self.sims)) # Sims restarted for their runs are run again from the sim of each scenario
        draws = priors is not None and priors is not False
        if n_runs is not None and n_runs == int(n_runs): # A whole number given as a float, e.g. 20 from R
            n_runs = int(n_runs)
        if len(sims) > 1: # Different sims are different scenarios
            for i,sim in enumerate(sims):
                if not sim.label:
                    sim.label = f'Sim {i}'
        many = n_runs is not None or pars is not None or draws
        sims = [sim.new(rand_seed=sim.pars.rand_seed, label=sim.label) if sim.results_ready or (many and sim.initialized) else sim for sim in sims] # A sim that has been run (e.g. fit.sim), or that would be run more than once after init(), is built again
        if draws:
            if pars is not None:
                errormsg = 'ss.parallel() takes pars= or priors=, not both; for draws at each value, make a sim for each, e.g. draws = ss.fitting.prior_draws(sim, 100); del draws["beta"]; ss.parallel(*[sim.new(pars=dict(beta=b)) for b in [0.3, 0.5]], priors=draws)'
                raise ValueError(errormsg)
            if priors is True:
                from .internals.fitting import prior_draws
                pars = prior_draws(sims[0], sc.ifelse(n_runs, 100), rand_seed=sims[0].pars.rand_seed)
            else:
                if n_runs is not None:
                    errormsg = 'With the draws given as priors=, each is run once; pass more draws rather than n_runs'
                    raise ValueError(errormsg)
                pars = priors.to_dict('records') if isinstance(priors, pd.DataFrame) else priors
            n_runs = 1
        if pars is not None:
            n_runs = sc.ifelse(n_runs, 1)
        return sims, n_runs, pars, draws

    def _make_runs(self, sims, n_runs=None, pars=None, draws=False, **opts):
        """ The sim of each run, each with its own seed (see `run_seed()`) and set of values (see `make_run()`), labeled by its scenario, and a dataframe of the runs; a set of values swept is a scenario of its own, and a draw (`draws=True`) or a seed swept is a run of its sim's scenario """
        sets = par_sets(pars)
        out = []
        rows = []
        for sim in sims:
            for j,p in enumerate(sets):
                for i in range(sc.ifelse(n_runs, 1)):
                    seed = run_seed(sim.pars.rand_seed, p, j, i, n_runs, draws)
                    row = run_row(sim, p, seed, draws)
                    run = sim if n_runs is None and p is None else self.make_run(sim, p, seed, **opts) # A sim run once as it is is run itself
                    if row['scenario'] and run.label != row['scenario']: # Labeled by its scenario, e.g. with the values swept
                        run.label = row['scenario']
                    out.append(run)
                    rows.append(row)
        return out, pd.DataFrame(rows)

    def make_run(self, sim, values, seed):
        """
        The sim of one run: a new one (see `sim.new()`), with a seed and values of module parameters

        A subclass can override this to change the sim of each run, e.g. to add noise to a parameter; the options it adds to
        `run_options` are passed to it as keywords.

        Args:
            sim (Sim): the sim of the scenario
            values (dict): the values of parameters for this run (from `pars=`), or None; `rand_seed` among them is the seed
            seed (int): the seed of this run
        """
        values = dict(values or {})
        seed = values.pop('rand_seed', seed)
        new = sim.new(pars=values or None, rand_seed=seed)
        new.label = sim.label
        return new

    def _subclass_options(self, kwargs):
        """ Take the options a subclass added to `run_options` out of kwargs, for its `make_run()` """
        return {key:kwargs.pop(key) for key in self.run_options if key not in run_options and key in kwargs}

    def __getattr__(self, attr):
        """ Called only if the attribute isn't found: what replaced Starsim v3's methods that reduced the sims """
        ss.internals.v3_deprecations.check_attr(type(self), attr)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")

    def init_sims(self, **kwargs):
        """ Make the sim of each run, and initialize them without running them

        Args:
            kwargs (dict): the same arguments as `msim.run()`
        """
        kwargs = sc.mergedicts(self.run_args, kwargs)
        sims, n_runs, pars, draws = self._resolve_runs(kwargs.get('n_runs'), kwargs.get('pars'), kwargs.get('priors'))
        self.sims, self.runs = self._make_runs(sims, n_runs, pars, draws, **self._subclass_options(kwargs))
        for sim in self.sims:
            if not sim.initialized:
                sim.init()
        self.ready = True
        return

    def run(self, **kwargs):
        """
        Run the sims, each `n_runs` times with its own seed and with each set of values of `pars`, and collect their results; see `ss.parallel()`

        Args:
            kwargs (dict): change the arguments the MultiSim was made with, e.g. `n_runs=10` or `workers=1`

        Returns:
            The MultiSim, with its results
        """
        check_run_options({k:v for k,v in kwargs.items() if k not in ['n_runs', 'pars', 'priors', 'inplace']}, self.run_options, call=(type(self), 'run'))
        kwargs = sc.mergedicts(self.run_args, kwargs)
        n_runs, pars, priors, allow_rebuild = [kwargs.pop(key, None) for key in ['n_runs', 'pars', 'priors', 'allow_rebuild']]
        inplace = kwargs.pop('inplace', True)
        until = kwargs.pop('until', None)
        if until is not None: # As sim.run() takes it, for each run
            kwargs['run_args'] = sc.mergedicts(kwargs.get('run_args'), dict(until=until))
        opts = self._subclass_options(kwargs)
        self.timer.start()
        verbose = sc.ifelse(kwargs.get('verbose'), getattr(self, 'verbose', None), ss.options.verbose)
        kwargs.setdefault('verbose', 0) # The runs say nothing, unless asked to; the MultiSim says what it runs
        if self.ready: # The sim of each run was made by init_sims()
            sims = self.sims
        else:
            base, n_runs, pars, draws = self._resolve_runs(n_runs, pars, priors)
            plain = not opts and type(self).make_run is MultiSim.make_run # No changes to the sim of each run
            if n_runs is not None and plain and set(kwargs) <= {'verbose', 'workers', 'shrink', 'die'} and kwargs.get('die') is not False: # Built once and restarted for each run, where the sims allow, which is many times faster (not with die=False, which runs each on its own so that one can fail)
                restarted = restart_runs(base, n_runs, pars=pars, draws=draws, allow_rebuild=allow_rebuild, workers=kwargs.get('workers'))
                if restarted is not None:
                    self.sims, self.results, self.runs = restarted
                    self.ready = False
                    self.timer.stop()
                    self._report(verbose)
                    return self
            sims, self.runs = self._make_runs(base, n_runs, pars, draws, **opts)

        progress = ss.internals.progress.RunsProgress(sims) if verbose and not kwargs['verbose'] else None # The runs' own progress, if they say nothing
        run_sims = run_each(sims, progress=progress, **kwargs) # This does all the work! Output sims are copies due to the pickling during parallelization
        ok = [i for i,sim in enumerate(run_sims) if not isinstance(sim, BaseException)] # With die=False, the runs that did not fail
        if len(ok) < len(run_sims):
            if not ok:
                errormsg = f'all {len(run_sims)} runs failed; the first: {run_sims[0]!r}'
                raise RuntimeError(errormsg) from run_sims[0]
            sims, run_sims = [sims[i] for i in ok], [run_sims[i] for i in ok]
            if self.runs is not None:
                self.runs = self.runs.iloc[ok].reset_index(drop=True)
        if inplace:
            for old,new in zip(sims, run_sims):
                if old is not new:
                    old.__dict__.update(new.__dict__) # Update the same object with the new results
        self.sims = run_sims
        self.collect(run_sims)
        self.ready = False
        self.timer.stop()
        self._report(verbose, progress)
        return self

    def _report(self, verbose, progress=None):
        """ Say what was run, and how long it took: in place of the runs' progress, if it was shown """
        if verbose:
            scenarios = list(dict.fromkeys(self.runs['scenario'])) if self.runs is not None else []
            n = len(self.runs) if self.runs is not None else len(self.sims)
            which = f' of {len(scenarios)} scenarios ({sc.strjoin(scenarios)})' if len(scenarios) > 1 else f' of "{scenarios[0]}"' if scenarios and scenarios[0] else ''
            text = f'MultiSim: {n} run{"s" if n != 1 else ""}{which}\n  Done in {ss.internals.progress.seconds_str(self.timer.elapsed)} s'
            if progress is not None:
                progress.finish(text)
            else:
                print(text)
            if self._identical_runs():
                ss.note('the repeated runs are identical, since an ODE has no chance in it for their seeds to change; for runs that differ by chance, use solver="binomial"', verbose=verbose)
        return

    def _identical_runs(self):
        """ Whether runs of the same sim with different seeds came out the same, as those of an ODE do """
        if self.runs is None or not isinstance(self.results, MultiResults) or not all(isinstance(sim.solver, ss.solvers.ode) for sim in getattr(self.sims, 'runners', self.sims)):
            return False
        repeats = np.flatnonzero(self.runs.drop(columns='rand_seed', errors='ignore').astype(str).duplicated(keep=False))
        if len(repeats) < 2:
            return False
        a, b = repeats[:2]
        return all(np.array_equal(res.values[a], res.values[b], equal_nan=True) for _,_,res in self.results.walk() if res.run_pos is None)

    def collect(self, sims):
        """
        Put the results of the sims together as runs (`msim.results`), if they have the same time points (`msim._same_times`)

        Sims with different time points (e.g. different steps) are kept as they are: each can be plotted on its own time
        axis (`msim.plot()`), but their results can't be put together, so what combines the runs raises an error.
        """
        self._same_times = same_times(sims)
        self.results = MultiResults.from_sims(sims, self.runs) if self._same_times else DifferentTimes(sims)
        return

    def _check_ran(self, what):
        """ Raise an error saying why `msim.<what>()` can't be done, if the MultiSim has not run or its runs' results can't be put together """
        if not self._same_times:
            self.results.error(f'msim.{what}()')
        if self.results is None:
            errormsg = f'msim.{what}() needs the results of the runs; run the MultiSim first (or use ss.parallel())'
            raise ValueError(errormsg)
        return

    def copy(self, die=True):
        """ A deep copy of the MultiSim, its sims included

        Args:
            die (bool): whether to raise an exception if the copy fails (else, make a shallow copy)
        """
        return sc.dcp(self, die=die)

    def shrink(self, **kwargs):
        """
        Shrink each sim, to save memory (e.g. before saving the MultiSim), keeping the results across runs; see `sim.shrink()`

        Args:
            kwargs (dict): passed to `sim.shrink()` for each sim
        """
        self.base_sim.shrink(**kwargs)
        sims = self.sims.made.values() if isinstance(self.sims, RestartedSims) else self.sims # Of sims restarted for their runs, only those that have been made
        for sim in sims:
            sim.shrink(**kwargs)
        return

    def combine(self):
        """
        Combine the sims into a single sim, whose results are those of one population made of all of them, e.g. to treat several smaller sims as one larger population

        Only the output is combined. Results that scale with population size (`res.scale=True`,
        e.g. counts) are summed; other results (e.g. prevalence) are averaged, weighted by
        each sim's `total_pop`. The population sizes (`n_agents` and `total_pop`) are summed,
        and `pop_scale` is updated to match. The people are not joined: the combined sim keeps
        the people (if any) of the first sim, so it is not a larger population of agents that
        interact, and cannot be run again as one. To keep the runs as runs, see `ss.MultiSim.merge()`.

        Returns:
            The combined sim

        Examples:
            ```python
            msim = ss.MultiSim(ss.Sim(n_agents=1e3, diseases='sis', networks='random'), n_runs=4)
            msim.run()
            sim = msim.combine() # Equivalent to a single sim with n_agents=4e3
            sim.plot()
            ```
        """
        # Combine the population sizes
        n_runs = len(self.sims)
        combined_sim = sc.dcp(self.sims[0])
        combined_sim.metadata = dict(parallelized=True, combined=True, n_runs=n_runs) # Store how this was parallelized
        pars = combined_sim.pars.freeze(False) # Its sim parameters say what it combines (it is not run again)
        pops = np.array([sim.pars.total_pop for sim in self.sims]) # Used to weight the non-count results
        pars.n_agents = sum(sim.pars.n_agents for sim in self.sims) if all(sim.pars.n_agents is not None for sim in self.sims) else None # None for compartmental runs, which have no agents
        pars.total_pop = pops.sum()
        pars.freeze()

        # Combine the results
        flats = [sim.results.flatten() for sim in self.sims]
        cflat = combined_sim.results.flatten()
        for key,res in cflat.items():
            vals = [flat[key].values for flat in flats]
            if any(len(v) != len(res) for v in vals):
                errormsg = f'Cannot combine sims with inconsistent lengths for result "{key}": {[len(v) for v in vals]}'
                raise ValueError(errormsg)
            raw = np.array(vals) # Shape (n_runs, npts), or (n_runs, npts, ncols) for 2D results
            res[:] = raw.sum(axis=0) if res.scale else np.average(raw, axis=0, weights=pops)
        return combined_sim

    def summarize(self, key=None, interval=0.95, how=None, baseline=None, each=False, t=None):
        """
        A table of each result over the whole of each run, across the runs: the median, an interval, the mean, and the standard deviation

        Each result is first summarized over each run by its `summarize_by` (see `sim.summarize()`): a flow (e.g. infections) by its
        total, a stock (e.g. the number recovered) by its final value, and a ratio (e.g. prevalence) by its mean. Results
        that are 0 throughout are kept, so the tables of different runs (and of `sim.summarize()`) line up row for row.

        Args:
            key (str): if given, only this result (e.g. `'sir.infection'`, or `'sir_infection'`), as `msim.summarize().loc['sir.infection']`: its row (or a row per scenario, if there are several)
            interval (float): the fraction of runs the interval holds (default 0.95: from the 2.5th to the 97.5th percentile), as `msim.plot()` shows
            how (str/dict): how to summarize each result over each run: 'mean', 'median', 'sum', 'last', 'max', 'min', or a function, or a dict of these by result key, as for `sim.summarize()`
            baseline (str): the label of a scenario to compare with: each other scenario's difference from it, run by run (the runs are paired by position, as in `msim.diff()`), so the interval is of the paired differences
            each (bool): if True, a column for each run (labeled by its scenario), with its own value of each result, rather than the statistics across the runs
            t (int/str/date): if given, each result's value at this time point (a timestep index, or a date, the nearest time point to it) rather than over the whole run

        Returns:
            A dataframe with a row for each result, by its module and name (e.g. `'sir.infection'`; and by scenario, if there are several), and the columns `median`, `low`, `high`, `mean`, and `std` (or `value`, if each scenario was run once; or a column for each run, with `each=True`); with `key`, the rows of that result

        Example:
            ```python
            msim = ss.parallel(sim, n_runs=20)
            msim.summarize()                     # Every result
            msim.summarize('sir.infection')      # The total infections
            msim.summarize().loc['sir.infection'] # The same, as rows of the table
            msim.summarize(how={'sir.I': 'max'}) # The peak number infectious in each run, over the runs
            msim.summarize(baseline='No intervention') # Each scenario's difference from the baseline, e.g. the infections averted (negative)
            msim.summarize(each=True)            # The scenarios side by side, a column for each run
            msim.summarize(each=True, t='2030-01-01') # The value of each result on that date, in each run
            ```
        """
        self._check_ran('summarize')
        if t is not None and how is not None:
            errormsg = 'msim.summarize() takes how= (how to summarize each run over time) or t= (the value at one time point), not both'
            raise ValueError(errormsg)
        how = ss.results.summary_funcs(how, self.results)
        low, high = (1 - interval)/2, 1 - (1 - interval)/2
        rows = {}
        n_scenarios = len(set(self.runs['scenario'])) if self.runs is not None else 1 # A result of only some of the runs (e.g. of an intervention one scenario has) has fewer
        if baseline is not None and (self.runs is None or baseline not in set(self.runs['scenario'])):
            errormsg = f'No runs are labeled "{baseline}"; the labels are {list(dict.fromkeys(self.runs["scenario"])) if self.runs is not None else []}'
            raise KeyError(errormsg)
        if each and baseline is not None:
            errormsg = 'msim.summarize(each=True) has a column for each run, so it takes no baseline= (the differences are of scenarios); see msim.diff(baseline)'
            raise ValueError(errormsg)
        one = key is not None
        year = ss.date(t).years if (t is not None and not sc.isnumber(t)) else None
        flat = self.results.flatten(sep='_', columns=True) if not one else ss.results.split_columns(ss.results.match_result_keys(self.results, key, show_skipped=True)) # Only the result asked for
        columns = {}
        for name,res in flat.items():
            func = how.get(name, how.get(''))
            if t is not None: # Its value at that time point in each run
                ti = t if sc.isnumber(t) else sc.findnearest(res._convert_timevec().years, year) # Nearest timestep to the date, using the result's own timevec since modules can have different dt
                arr = np.asarray(res.values, dtype=float)[:, ti]
            elif func is None and res.summarize_by is None: # Not summarized over time
                continue
            elif func is None:
                arr = np.asarray(res._summarize(), dtype=float) # One value per run
            else:
                arr = np.array([func(vals) for vals in np.asarray(res.values)], dtype=float)
            if each: # A value for each run; NaN in the runs a result of only some of them is not of
                pos = getattr(res, 'run_pos', None)
                columns[name] = arr if pos is None else np.array([arr[pos.index(i)] if i in pos else np.nan for i in range(len(self))])
                continue
            groups = res.scenarios() if res.runs is not None else {None:list(range(len(arr)))}
            if baseline is not None and baseline not in groups: # A result the baseline does not have (e.g. of an intervention)
                continue
            for scenario,inds in groups.items():
                vals = arr[inds]
                if baseline is not None: # The paired differences from the baseline, run by run
                    if scenario == baseline:
                        continue
                    base = arr[groups[baseline]]
                    if len(base) != len(vals):
                        errormsg = f'Cannot compare "{scenario}" with "{baseline}": they have {len(vals)} and {len(base)} runs'
                        raise ValueError(errormsg)
                    vals = vals - base
                stats = dict(median=np.median(vals), low=np.quantile(vals, low), high=np.quantile(vals, high), mean=vals.mean(), std=vals.std()) if len(vals) > 1 else dict(value=vals[0])
                rows[name if n_scenarios == 1 else (name, scenario)] = {k:float(v) for k,v in stats.items()}
        dotted = dict(zip(flat, ss.results.summary_names(self.results, flat))) # Each row by its module and name, e.g. 'sir.infection'
        if each:
            summary = ss.results.Summary({dotted[name]:col for name,col in columns.items()}, index=self._run_labels()).T
            summary.index.name = 'result'
            if one:
                if not len(summary):
                    errormsg = f'"{key}" has no summary: it is not summarized over time (give how= or t=)'
                    raise ValueError(errormsg)
                return summary.iloc[0] if len(summary) == 1 else summary
            return summary
        rows = {(dotted[row[0]], row[1]) if isinstance(row, tuple) else dotted[row]:val for row,val in rows.items()}
        several = any(isinstance(row, tuple) for row in rows)
        index = pd.MultiIndex.from_tuples(list(rows), names=['result', 'scenario']) if several else pd.Index(list(rows), name='result')
        summary = ss.results.Summary(list(rows.values()), index=index)
        if one:
            names = list(dict.fromkeys(summary.index.get_level_values(0))) if len(summary) else []
            if not names:
                errormsg = f'"{key}" has no summary: it is not summarized over time (give how= or t=), or the baseline does not have it'
                raise ValueError(errormsg)
            return summary.loc[names[0]] if len(names) == 1 else summary # A 2D result has rows for each column
        return summary

    def _run_labels(self):
        """ The label of each run, for a column of its own: its scenario, numbered if the scenario has several runs (e.g. 'Vaccine (3)'), or 'Run i' if it has none """
        scenarios = list(self.runs.scenario) if self.runs is not None else [None]*len(self)
        labels = []
        for i,scenario in enumerate(scenarios):
            if not scenario:
                labels.append(f'Run {i}')
                continue
            labels.append(f'{scenario} ({i})' if scenario in labels or scenarios.count(scenario) > 1 else scenario) # Avoid duplicates
        return labels

    def diff(self, baseline):
        """
        The difference of each scenario from a baseline, for every result they share, run by run

        For sims run with `ss.parallel({'baseline': sim1, 'vaccine': sim2}, n_runs=...)`. Returns a dict by
        scenario, then module, then result; each entry has one row per run.

        Args:
            baseline (str): the label of the baseline scenario

        Examples:
            ```python
            sims = ss.parallel({'baseline': base, 'vaccine': vx}, n_runs=10)
            averted = -sims.diff('baseline').vaccine.sir.infection.cum.median()[-1]
            ```
        """
        self._check_ran('diff')
        return self.results.diff(baseline)

    def to_df(self, **kwargs):
        """ Every result across the runs; see `ss.run.MultiResults.to_df()` for the arguments

        Args:
            kwargs (dict): passed to `ss.run.MultiResults.to_df()`, e.g. `quantiles=(0.025, 0.5, 0.975)`
        """
        self._check_ran('to_df')
        return self.results.to_df(**kwargs)

    def plot(self, key=None, fig=None, legend=True, lines=False, show_data=True, show_interventions=True, **kwargs):
        """
        Plot the results across the runs: the median and a 95% interval of each scenario, or every run if `lines=True`

        Args:
            key (str/list): the result (e.g. `'sir.I'`) or results to plot; by default, those that `sim.plot()` shows
            fig (Figure): if provided, plot results into an existing figure
            legend (bool): whether to label the scenarios, if there is more than one
            lines (bool): plot every run instead of the median and interval
            show_data (bool): plot the data of the first sim that has any, as `sim.plot()` does (a flow with data at a longer period than the step is shown as its totals over the data's periods)
            show_interventions (bool/str): mark when interventions act, as `sim.plot()` does (`'fill'` to shade the span they're active): in gray those of every scenario, and in a scenario's color those of that scenario alone
            **kwargs (dict): known arguments (e.g. figsize, font) split between the plotting dicts; see `ss.plot_args()` for all valid options
        """
        if not self._same_times and (lines or self.runs['scenario'].is_unique): # Each run on its own time axis, which needs no combining of the runs
            return self.plot_each(key=key, fig=fig, legend=legend, show_data=show_data, **kwargs)
        self._check_ran('plot')
        sims = list(getattr(self.sims, 'runners', self.sims) or []) # Of sims restarted for their runs, the sim of each scenario, which was run
        withdata = next((sim for sim in sims if getattr(sim, 'data', None) is not None and sim.results_ready), None) if show_data else None
        data = ss.results.plot_data(withdata) if withdata is not None else None
        marks = self.marks(sims, fill=(show_interventions == 'fill')) if show_interventions else None
        return self.results.plot(key=key, fig=fig, legend=legend, lines=lines, data=data, marks=marks, **kwargs)

    def marks(self, sims, fill=False):
        """ When the interventions of each scenario act, for marking on plots (see `plot()`): those of every scenario by None, the others by their scenario; spans as their starts unless `fill=True` """
        scenarios = list(dict.fromkeys(self.runs['scenario'])) if hasattr(self.sims, 'runners') else list(self.runs['scenario'])
        by_scenario = {}
        for sim,scenario in zip(sims, scenarios):
            if sim.results_ready and isinstance(getattr(sim, 'interventions', None), dict):
                found = by_scenario.setdefault(scenario, [])
                found += [mark for mark in ss.results.intervention_marks(sim, fill=fill) if mark not in found]
        if not by_scenario:
            return None
        lists = list(by_scenario.values())
        common = [mark for mark in lists[0] if all(mark in other for other in lists[1:])] if len(lists) == len(dict.fromkeys(scenarios)) else []
        out = {None:common}
        out.update({scenario:[mark for mark in found if mark not in common] for scenario,found in by_scenario.items()})
        return out

    def plot_each(self, key=None, fig=None, legend=True, show_data=True, log=False, **kwargs):
        """ Plot each run on its own time axis, for sims with different time points (see `plot()`): each scenario in a color of its own

        Args:
            key (str/list): the result or results to plot (default: as for `plot()`)
            fig (Figure): the figure to plot on
            legend (bool): whether to show a legend
            show_data (bool): whether to show the sim's data, if any
            log (bool): whether to use a log scale for the y-axis
            kwargs (dict): passed to `ss.plot_args()`
        """
        sims = list(self.sims)
        scenarios = list(self.runs['scenario'])
        def get(sim, res, origin=sims[0]): # The same result of another sim, or of its one disease if the origin's was named differently (see own_disease())
            mod = dict.get(sim.results, res.module) # By its name only: another sim's module with this as its default name is another module
            if not isinstance(mod, ss.Results) and res.module is not None and res.module == own_disease(origin):
                mod = dict.get(sim.results, own_disease(sim))
            found = mod.find(res.name, die=False) if isinstance(mod, ss.Results) else None
            return found if found is not None else dict.get(sim.results, res.name)
        keys = list(ss.results.match_result_keys(sims[0].results, key, show_skipped=bool(key)).values())
        if key is None: # Also the results that only later sims have, e.g. of an intervention only some scenarios have
            for sim in sims[1:]:
                seen = {(k.module, k.name) for k in keys}
                keys += [res for res in ss.results.match_result_keys(sim.results, None).values() if get(sims[0], res, sim) is None and (res.module, res.name) not in seen]
        kw = ss.results.grid_args(len(keys), kwargs)
        given = fig is not None
        withdata = next((sim for sim in sims if getattr(sim, 'data', None) is not None), None) if show_data else None
        data = ss.results.plot_data(withdata) if withdata is not None else {}
        several = not self.runs['scenario'].is_unique # Several runs of a scenario, drawn faintly, as with lines=True
        with ss.style(**kw.style):
            fig, axs = ss.results.grid_axes(len(keys), fig, kw)
            colors = ss.results.cycle_colors(dict.fromkeys(scenarios))
            for ax,first in zip(axs, keys):
                entry = data.get((first.module, first.name))
                if entry is not None:
                    ax.scatter(entry[0], entry[1], **kw.data)
                labeled = set()
                for sim,scenario in zip(sims, scenarios):
                    res = get(sim, first)
                    if res is None: # E.g. of an intervention only some scenarios have
                        continue
                    plot_kw = sc.mergedicts(dict(color=colors[scenario]), kw.plot, dict(alpha=0.3, lw=1) if several else {}, dict(label=None if scenario in labeled else scenario))
                    labeled.add(scenario)
                    ax.plot(res.timevec, res.values, **plot_kw)
                if log:
                    ss.results.log_scale(ax)
                else:
                    first._floor(ax)
                ss.results.format_axes(ax, first)
            if legend and len(colors) > 1:
                axs[0].legend(**kw.legend)
        sc.figlayout(fig=fig)
        return ss.return_fig(fig, given=given, **kw.return_fig)

    @classmethod
    def merge(cls, *args):
        """
        Merge several MultiSims into one, with the runs of each, one after the other; `msim.split()` separates them again.

        Unlike `msim.combine()`, which adds up the sims as one population, the runs stay separate runs.

        Args:
            args (MultiSim): the MultiSims to merge (either a list, or separate arguments)

        Returns:
            A new MultiSim

        Examples:
            ```python
            m1 = ss.MultiSim(ss.Sim(diseases='sis', networks='random', label='SIS'), n_runs=3).run()
            m2 = ss.MultiSim(ss.Sim(diseases='sis', networks='random', label='SIS 2'), n_runs=3).run()
            msim = ss.MultiSim.merge(m1, m2) # 6 runs
            ```
        """
        if len(args) == 1 and isinstance(args[0], list):
            args = args[0] # A single list of MultiSims has been provided
        msim = sc.dcp(args[0])
        parts = [sc.dcp(ms.sims) for ms in args]
        if any(isinstance(part, RestartedSims) for part in parts): # Sims made only when asked for stay so, rather than being made now
            msim.sims = RestartedSims([run for part in parts for run in (part.runs if isinstance(part, RestartedSims) else part)])
        else:
            msim.sims = [sim for part in parts for sim in part]
        msim.results = MultiResults.concat([ms.results for ms in args])
        msim.runs = pd.concat([ms.runs for ms in args], ignore_index=True)
        starts = np.cumsum([0] + [len(ms) for ms in args])
        msim.chunks = [list(range(a, b)) for a,b in zip(starts[:-1], starts[1:])] # Used to enable automatic splitting later
        msim.chunk_labels = [ms.label for ms in args] # So each part of the split has its own label again
        return msim

    def split(self, inds=None, chunks=None):
        """
        Split one MultiSim into several, each with some of its runs; the reverse of `ss.MultiSim.merge()`.

        Specify either the positions of the runs for each new MultiSim (`inds`), or
        consecutive chunks (`chunks`). For a merged MultiSim, neither is needed.

        Args:
            inds (list): a list of lists of positions, with each list turned into a MultiSim
            chunks (int/list): if an int, split the MultiSim into that many equal chunks; if a list, the number of runs in each chunk

        Returns:
            A list of MultiSims

        Examples:
            ```python
            msim = ss.MultiSim(ss.Sim(diseases='sis', networks='random'), n_runs=6).run()
            m1, m2 = msim.split(inds=[[0,2,4], [1,3,5]])
            m1, m2 = msim.split(chunks=[2,4]) # Equivalent to inds=[[0,1], [2,3,4,5]]
            m1, m2 = msim.split(chunks=2) # Equivalent to inds=[[0,1,2], [3,4,5]]
            m1, m2 = ss.MultiSim.merge(m1, m2).split() # Use the chunks from the merge
            ```
        """
        self._check_ran('split')
        if inds is None:
            if chunks is not None:
                run_inds = np.arange(len(self))
                split = np.cumsum(chunks)[:-1] if sc.isiterable(chunks) else chunks # e.g. chunks=[2,4] or chunks=2
                inds = np.split(run_inds, split) # Raises an exception if the chunks don't divide the runs evenly
            elif hasattr(self, 'chunks'): # Created from a merged MultiSim
                inds = self.chunks
            else:
                errormsg = 'If a MultiSim has not been created via merge(), you must supply either inds or chunks to split it'
                raise ValueError(errormsg)
        out = []
        labels = getattr(self, 'chunk_labels', None) if inds is getattr(self, 'chunks', None) else None
        for i,indlist in enumerate(inds):
            indlist = list(indlist)
            msim = sc.dcp(self)
            if labels is not None:
                msim.label = labels[i]
                del msim.chunk_labels
            msim.results = self.results.take(indlist)
            msim.runs = self.runs.iloc[indlist].reset_index(drop=True)
            if len(self.sims) == len(self): # One sim per run
                msim.sims = msim.sims.take(indlist) if isinstance(msim.sims, RestartedSims) else [msim.sims[i] for i in indlist] # Of sims made only when asked for, those of these runs, still made only when asked for
            if hasattr(msim, 'chunks'):
                del msim.chunks
            out.append(msim)
        return out


class Branching(sc.prettyobj):
    """
    What came of the runs of a branching process together (`msim.branching`): see `sim.branching` for one run

    Attributes:
        sizes (array): the people infected in each run, the seeds included
        outcomes (array): each run's outcome: `'extinct'`, `'stopped'` (by `until=`), or `'ongoing'`
        p_extinct (float): the fraction of the runs that went extinct, and `p_extinct_ci` its 95% interval (Wilson's)
        lengths (array): as agents, the most generations of each run's chain
        offspring (array): as agents, the number each person infected, of everyone infected long enough before the end that their offspring are all counted (see `sim.branching`); only if no run was stopped by `until=`, since where a run stops depends on its offspring
        R, k (float): as agents, the mean of the offspring and their dispersion, as a negative binomial fitted by maximum likelihood (k is infinite for offspring no more variable than a Poisson's); None if a run was stopped by `until=`, so to estimate them, run for a fixed `dur` instead

    Example:
        ```python
        sir = ss.SIR(beta=ss.perday(0.3), dur_inf=ss.days(10), init_n=dict(I=1))
        sim = ss.Sim(diseases=sir, total_pop=1e6, branching=True, solver='gillespie', unit='day', dur=ss.days(365))
        msim = ss.parallel(sim, n_runs=200, until=sir.I.n + sir.R.n >= 200)
        msim.branching.p_extinct # About 1/R0 = 1/3
        msim.branching.plot()
        ```
    """
    def __init__(self, runs):
        self.sizes = np.array([b.size for b in runs], dtype=float)
        self.outcomes = np.array([b.outcome for b in runs], dtype=object)
        n = len(runs)
        x = int(np.sum(self.outcomes == 'extinct'))
        self.p_extinct = x/n if n else np.nan
        z = 1.96
        mid = (x + z**2/2)/(n + z**2) if n else np.nan
        half = z*np.sqrt(x*(n - x)/n + z**2/4)/(n + z**2) if n else np.nan
        self.p_extinct_ci = (max(mid - half, 0.0), min(mid + half, 1.0))
        agents = all('offspring' in b for b in runs)
        self.lengths = np.array([b.length for b in runs]) if agents else None
        fixed = not any(b.outcome == 'stopped' for b in runs) # A run stopped by until= stops when its chain is large, so the people infected before then had more offspring than most: R and k would be biased
        self.offspring = np.concatenate([b.offspring[b.complete] for b in runs]) if agents and fixed else None
        self.R, self.k = self.fit_offspring(self.offspring) if self.offspring is not None and len(self.offspring) else (None, None)
        return

    @staticmethod
    def fit_offspring(counts):
        """ The mean of some offspring counts, and the dispersion k of a negative binomial with that mean fitted to them by maximum likelihood (infinite if they are no more variable than a Poisson's)

        Args:
            counts (array): the number of offspring of each case
        """
        import scipy.optimize as spo
        import scipy.special as sps
        counts = np.asarray(counts, dtype=float)
        R = counts.mean()
        if R == 0 or counts.var() <= R:
            return float(R), np.inf
        def nll(logk):
            k = np.exp(logk)
            return -np.sum(sps.gammaln(counts + k) - sps.gammaln(k) - sps.gammaln(counts + 1) + k*np.log(k/(k + R)) + counts*np.log(R/(k + R)))
        res = spo.minimize_scalar(nll, bounds=(-10, 10), method='bounded')
        return float(R), float(np.exp(res.x))

    def plot(self, **kwargs):
        """ The distribution of the chains' sizes (and, as agents, of their lengths in generations)

        Args:
            kwargs (dict): passed to `ss.plot_args()`
        """
        agents = self.lengths is not None
        kw = ss.plot_args(kwargs)
        with ss.style(**kw.style):
            fig,axs = sc.getrowscols(2 if agents else 1, make=True, **kw.fig)
            axs = sc.toarray(axs).flatten()
            ax = axs[0]
            sizes = self.sizes[self.sizes > 0]
            bins = np.unique(np.round(np.logspace(0, np.log10(max(sizes.max(), 2)), 30))) if len(sizes) else 10
            ax.hist(sizes, bins=bins)
            ax.set_xscale('log')
            ax.set_xlabel('People infected')
            ax.set_ylabel('Runs')
            ax.set_title(f'Chain sizes (extinct in {self.p_extinct:.0%} of {len(self.sizes)} runs)')
            if agents:
                ax = axs[1]
                ax.hist(self.lengths, bins=np.arange(self.lengths.max() + 2) - 0.5)
                ax.set_xlabel('Generations')
                ax.set_ylabel('Runs')
                ax.set_title(f'Chain lengths (R = {self.R:.2f}, k = {self.k:.2g})' if self.R is not None else 'Chain lengths')
        return ss.return_fig(fig, **kw.return_fig)


def single_run(sim, ind=0, shrink=True, run_args=None, verbose=None, copy_sim=False, track=False, globaldict=None, show=None, options=None):
    """
    Run one sim, as `run_each()` does: labeled by its position if it has no label, and shrunk afterwards if `shrink`

    Args:
        sim (Sim): the sim to run
        ind (int): its position among the sims
        shrink (bool): whether to shrink the sim after it has run
        run_args (dict): arguments passed to `sim.run()`
        verbose (int): detail to print
        copy_sim (bool): whether to run a copy of the sim (as pickling gives when running in parallel)
        track (bool): whether to put how far the run has got in `globaldict`, by `ind` (see `ss.internals.progress.RunsProgress`)
        globaldict (dict): a dict shared with the other runs (given by `sc.parallelize()`, or by `run_each()` when run in a loop)
        show (func): what shows the progress, when run in this process
        options (dict): the options of Starsim to run with (`ss.options`), e.g. those set in the process that started this worker
    """
    if copy_sim:
        sim = sim.copy()
    if not sim.label:
        sim.label = f'Sim {ind}'
    if track:
        sim.progress = ss.internals.progress.Frac(sim, globaldict, ind, show)
    with ss.options.context(**(options or {})):
        sim.run(**sc.mergedicts({'verbose': verbose}, run_args))
    if track:
        globaldict[ind] = 1.0
        if show is not None:
            show()
    if shrink:
        sim.shrink(die=False)
    return sim


def set_options():
    """ The options of Starsim set in this process, which a worker started afresh would not have (e.g. `ss.options.crn = False`), for the workers of `run_each()` and `run_sets()` """
    return {key:val for key,val in ss.options.items() if not ss.utils.same_value(val, ss.options.orig_options.get(key))}


def run_each(sims, workers=None, par_args=None, shrink=None, verbose=None, run_args=None, progress=None, die=True):
    """
    Run each of a list of sims: in parallel, with a worker process per CPU (or `workers` of them), or with `workers=1`, one after another in this process

    With `progress` (an `ss.internals.progress.RunsProgress`), each run puts how far it has got in a dict shared with
    this process (Sciris' `globaldict`), from which the progress is drawn ten times a second.

    Args:
        sims (list): the sims to run
        workers (int): the number of worker processes to use (default: one per CPU); 1 runs the sims one after another in this process
        par_args (dict): passed to `sc.parallelize()`
        shrink (bool): whether to shrink each sim after it runs
        verbose (float): how much to print
        run_args (dict): passed to `sim.run()`
        progress (`ss.internals.progress.RunsProgress`): the progress to draw
        die (bool): if False, a run that fails gives its exception in place of its sim, with a warning, and the others go on (as `sc.parallelize()` does)

    Returns the list of run sims (copies, as they are pickled to run in parallel).
    """
    kwargs = dict(verbose=verbose, shrink=shrink, run_args=run_args, track=progress is not None)
    if workers != 1:
        kwargs['options'] = set_options()
        par_args = sc.mergedicts({'ncpus': workers, 'start_method': ss.solvers.backends.workers.start_method(), 'parallelizer': 'multiprocess-async', 'globaldict': {}, 'die': die}, par_args)
        with ss.solvers.backends.workers.starting_workers(par_args['start_method']):
            P = sc.Parallel(ss.solvers.backends.workers.worker(single_run), iterkwargs=dict(sim=sims, ind=np.arange(len(sims))), kwargs=kwargs, **par_args) # The runs share the cores, so each takes one thread
            try:
                P.run_async()
                if progress is not None:
                    progress.store = P.globaldict
                    while P.running:
                        progress.update()
                        time.sleep(0.05)
                P.finalize()
            except BaseException as E:
                P.close() # Without leaving the workers running, as sc.parallelize() does
                ss.solvers.backends.workers.workers_failed(E, par_args['start_method']) # A clear error if they ran the main script again
                raise
        return P.results
    show = None if progress is None else progress.update
    store = {} if progress is None else progress.store
    out = []
    for i,sim in enumerate(sims):
        try:
            out.append(single_run(sim, ind=i, copy_sim=True, globaldict=store, show=show, **kwargs)) # A fresh sim, as pickling gives when running in parallel
        except Exception as E:
            if die:
                raise
            ss.warn(f'run {i} failed, but die=False so continuing: {type(E).__name__}: {E}')
            out.append(E)
    return out


def same_times(sims):
    """ Whether the sims have the same time points, so that their results can be put together as runs """
    times = [sim.t.tvec for sim in sims]
    return all(len(t) == len(times[0]) and np.all(t == times[0]) for t in times[1:])


class DifferentTimes:
    """ In place of `msim.results`, for sims with different time points (e.g. different steps): any use of it raises an error saying why, and what to do instead """
    def __init__(self, sims):
        self.steps = sc.strjoin(dict.fromkeys(f'"{sim.label}": {len(sim.t.tvec)} steps of {sim.t.dt}' for sim in sims)) # Once for each scenario

    def error(self, what='msim.results'):
        errormsg = f'{what} needs the results of the runs put together, but the sims have different time vectors ({self.steps}). Plot each on its own time axis with msim.plot(lines=True), or use each sim\'s results (msim.sims[0].results); or give the sims the same start, stop, and dt.'
        raise ValueError(errormsg)

    def __getattr__(self, attr):
        if attr.startswith('__'):
            raise AttributeError(attr)
        self.error()

    def __getitem__(self, key):
        self.error()

    def __repr__(self):
        return f'<No results across runs: the sims have different time vectors ({self.steps})>'


class MultiResults(ss.Results):
    """
    The results of the runs of a MultiSim: the results of a sim, each with a run axis first

    Each result is an `ss.Result` (see there for what one across runs does), e.g. `msim.results.sir.I.quantiles()`.
    """
    def to_df(self, quantiles=None, **kwargs):
        """ Every result across the runs, as a long dataframe with columns for the module and result: one row per run and time (see `ss.Result.to_df()`), or with `quantiles=`, per scenario, quantile, and time

        Args:
            quantiles (tuple): the quantiles to compute, from 0 to 1 (default: one row per run)
            kwargs (dict): passed to `ss.Result.to_df()`
        """
        dfs = []
        for modname,key,res in self.walk():
            df = res.to_df(quantiles=quantiles, **kwargs)
            df.insert(0, 'module', modname or 'sim')
            df.insert(1, 'result', key if res.columns is None else key + '_' + df.pop('column').astype(str))
            dfs.append(df)
        out = sc.dataframe(pd.concat(dfs, ignore_index=True))
        if units := {key if modname is None else f'{modname}_{key}':res.unit for modname,key,res in self.walk() if res.unit is not None}: # The unit of time each rate is per, as for a sim
            out.attrs['units'] = units
        return out

    def diff(self, baseline):
        """ The difference of every result from the baseline scenario: a dict by scenario, then module, then result

        Args:
            baseline (str): the name of the baseline scenario
        """
        out = sc.obj()
        for modname,key,res in self.walk():
            if baseline in res.scenarios():
                for label,diff in res.diff(baseline).items():
                    entry = out.setdefault(label, sc.obj())
                    if modname is None:
                        entry[key] = diff
                    else:
                        entry.setdefault(modname, sc.obj())[key] = diff
        return out

    @classmethod
    def build(cls, arrays, runs, timevec=None, order=None):
        """
        The results of many runs, each with a run axis first: the one constructor that every way of running many sims ends in

        Args:
            arrays (dict): for each result, by (module, key), with the module None for the sim's own results: the result of one run it is like (`like`, for its name, kind, label, time points, and dimensions), its `values` (runs by time points), and if it is kept by group, `strata` and `denom` (runs by rows by groups) and `group_ti` (see `ss.solvers.group_rows()`)
            runs (dataframe): one row per run: its scenario, and the values of any parameters swept
            timevec (array): the sim's time points
            order (Results): the results of a sim, whose order the results keep (e.g. the modules' results before the sim's own, as in `sim.summarize()`); results it doesn't have go last
        """
        out = cls('MultiSim')
        if order is not None:
            rank = {(modname, key):i for i,(modname,key,_) in enumerate(order.walk())}
            arrays = dict(sorted(arrays.items(), key=lambda item: rank.get(item[0], len(rank)))) # Stable, so the others keep their order
        for (modname,key),arr in arrays.items():
            like = arr['like']
            values = np.asarray(arr['values'])
            res = like.asnew(values=values, _shape=values.shape, runs=arr['runs'] if 'runs' in arr else runs, low=None, high=None, dests=None, by_edge=arr.get('by_edge'), _by_delivery=arr.get('_by_delivery'), parts=arr.get('parts')) # The destinations are linked again as they are added
            res.run_pos = arr.get('run_pos') # For a result of only some of the runs, their positions among all the runs
            if getattr(like, 'strata', None) is not None or arr.get('strata') is not None:
                res.strata, res._den_strata = arr.get('strata'), arr.get('denominator')
                res.group_ti = arr.get('group_ti', getattr(like, 'group_ti', None))
                if res.strata is None:
                    res._no_groups = 'it was not kept by group in every run'
            if modname is None:
                out[key] = res
            else:
                if modname not in out:
                    out[modname] = ss.Results(modname)
                out[modname][key] = res
        if timevec is not None:
            out['timevec'] = timevec
        if order is not None: # The modules and the sim's own results in the sim's order
            keys = [k for k in order.keys() if k in out] + [k for k in out.keys() if k not in order]
            ordered = cls('MultiSim')
            for k in keys:
                ordered[k] = out[k]
            out = ordered
        return out

    @classmethod
    def from_sims(cls, sims, runs):
        """ Every result that every sim has (with the same shape), across the sims: one run per sim """
        def get(sim, modname, key): # By name only: another sim's module with this as its default name is another module
            res = sim.results if modname is None else dict.get(sim.results, modname)
            return dict.get(res, key) if isinstance(res, dict) else None

        def stack(found):
            """ The same result of each run that has it, as one array across those runs """
            pos = [i for i,r in enumerate(found) if isinstance(r, ss.Result) and r.values is not None]
            if not pos:
                return None
            found = [found[i] for i in pos]
            values = [np.asarray(r.values) for r in found]
            if len({v.shape for v in values}) != 1:
                return None
            arr = dict(like=found[0], values=np.stack(values))
            if len(pos) < len(sims): # A result of only some of the runs is across those runs
                arr['run_pos'] = pos
                arr['runs'] = runs.iloc[pos].reset_index(drop=True) if runs is not None else None
            strata = [getattr(r, 'strata', None) for r in found]
            denom = [getattr(r, '_den_strata', None) for r in found]
            if all(x is not None for x in strata) and len({x.shape for x in strata}) == 1:
                arr['strata'] = np.stack(strata)
                arr['denominator'] = np.stack(denom) if all(x is not None for x in denom) and len({x.shape for x in denom}) == 1 else None # A ratio's denominator by group, so that selecting groups adds up each part before dividing
            stacked = lambda parts: {key:parts[0][key].asnew(values=np.stack([part[key].values for part in parts]), runs=arr.get('runs', runs), strata=None, _den_strata=None, group_ti=None, parts=None, by_edge=None, _by_delivery=None) for key in parts[0]} # Without the parts of one run's own (as below)
            if found[0].by_edge:
                arr['by_edge'] = stacked([r.by_edge for r in found])
            if all(r._by_delivery and r._by_delivery.keys() == found[0]._by_delivery.keys() for r in found): # Each dimension a delivery adds, on its own, if every run has the same
                arr['_by_delivery'] = stacked([r._by_delivery for r in found])
            if all(r.parts is not None for r in found): # A ratio's numerator and denominator (see ss.RatioResult)
                arr['parts'] = tuple(stacked([dict(enumerate(r.parts)) for r in found]).values())
            return arr

        first = sims[0] # Sims at different times are DifferentTimes instead (see MultiSim.collect())
        entries = {}
        for sim in sims: # Every result of any run, e.g. of an intervention only one scenario has
            entries |= {(None, key):res for key,res in sim.results.items() if isinstance(res, ss.Result) and (None, key) not in entries}
            entries |= {(modname, key):res for modname,modres in sim.results.items() if isinstance(modres, ss.Results) for key,res in modres.items() if isinstance(res, ss.Result) and (modname, key) not in entries}
        arrays = {(modname, key):arr for modname,key in entries if (arr := stack([get(sim, modname, key) for sim in sims])) is not None}
        out = cls.build(arrays, runs, timevec=first.results.get('timevec'), order=first.results)

        # The results of each sim's one disease are also at the top, e.g. msim.results.I, as sim.results.I is for a sim's (see ss.Results.find())
        names = [own_disease(sim) for sim in sims]
        if None not in names and len(set(names)) == 1: # The same disease in each, e.g. msim.results.sir.I
            out.setattribute('_implicit', names[0])
        elif None not in names: # Diseases named differently, e.g. sir and seir: their results put together
            keys = dict.fromkeys(key for sim,name in zip(sims, names) for key,res in sim.results[name].items() if isinstance(res, ss.Result))
            own = {(None, key):arr for key in keys if (arr := stack([get(sim, name, key) for sim,name in zip(sims, names)])) is not None}
            label = '/'.join(dict.fromkeys(names))
            own = cls.build(own, runs, timevec=first.results.get('timevec'))
            for res in own.values():
                if isinstance(res, ss.Result):
                    res.module = label # E.g. "sir/seir: I"
            out.setattribute('_implicit', own)
        return out

    def take(self, inds):
        """ The results of some of the runs, by position

        Args:
            inds (array): the positions of the runs
        """
        arrays = {}
        runs = None
        inds = list(sc.toarray(inds))
        for modname,key,res in self.walk():
            pos = getattr(res, 'run_pos', None)
            keep = None if pos is None else [(j, inds.index(p)) for j,p in enumerate(pos) if p in inds] # For a result of only some of the runs, those of them taken
            if keep == []:
                continue
            sub = res.take(inds if keep is None else [j for j,_ in keep])
            arrays[modname, key] = dict(like=sub, values=sub.values, strata=getattr(sub, 'strata', None), denominator=getattr(sub, '_den_strata', None), by_edge=sub.by_edge, _by_delivery=sub._by_delivery, parts=sub.parts)
            if keep is None:
                runs = sub.runs if runs is None else runs
            else:
                arrays[modname, key].update(runs=sub.runs, run_pos=[i for _,i in keep])
        out = MultiResults.build(arrays, runs, timevec=self.get('timevec'))
        implicit = self._implicit # The results of each sim's one disease (see from_sims())
        if implicit is not None:
            out.setattribute('_implicit', implicit if isinstance(implicit, str) else implicit.take(inds))
        return out

    @classmethod
    def concat(cls, results):
        """ The results of several sets of runs, one after the other (each result that all of them have) """
        arrays = {}
        first = results[0]
        others = [{(m, k):r for m,k,r in res.walk()} for res in results]
        runs = pd.concat([next(r for r in o.values() if getattr(r, 'run_pos', None) is None).runs for o in others], ignore_index=True)
        for modname,key,res in first.walk():
            found = [o.get((modname, key)) for o in others]
            if any(r is None or getattr(r, 'run_pos', None) is not None for r in found): # Only results of every run
                continue
            join = lambda attr, found=found: None if any(getattr(r, attr, None) is None for r in found) else np.concatenate([getattr(r, attr) for r in found])
            parts = None if any(r.parts is None for r in found) else tuple(part.asnew(values=join('values', [r.parts[i] for r in found]), runs=runs) for i,part in enumerate(res.parts))
            arrays[modname, key] = dict(like=res, values=join('values'), strata=join('strata'), denominator=join('_den_strata'), parts=parts)
        return cls.build(arrays, runs, timevec=first.get('timevec'))


def own_disease(sim):
    """ The name of a sim's one disease: the one it made or named, else its only disease (see `ss.Sim.init_results()`); None if it has several, or none """
    return sim.results._implicit


def run_row(sim, p, seed, draws=False):
    """ The row of a run in `msim.runs`: its scenario, its values (a rate or a duration as its number, in its own unit), and its seed; a set of swept values is a scenario of its own, and a draw or a seed swept is a run of its sim's scenario """
    num = lambda v: v.value if isinstance(v, ss.TimePar) else v # A rate or a duration by its number, in the parameter's unit
    tag = '' if draws else ', '.join(f'{k}={num(v):n}' if sc.isnumber(num(v)) else f'{k}={num(v)}' for k,v in (p or {}).items() if k != 'rand_seed')
    return dict(scenario=f'{sim.label}: {tag}' if sim.label and tag else (sim.label or tag), **{k:num(v) for k,v in (p or {}).items()}) | dict(rand_seed=seed) # Plain numbers, so the column has a mean


def run_seed(seed, p, j, i, n_runs, draws=False):
    """
    The seed of run `i` of set of values `j` (`p`) of a sim with this seed: the seed given in the set (plus `i`), if it has one; otherwise
    `seed + i`, the same for every set swept (so they are compared with the same chance events), or for draws, a seed of each draw's own,
    since the draws of a posterior are runs of a scenario, and so differ by chance as well as by their values
    """
    if p is not None and 'rand_seed' in p:
        return p['rand_seed'] + i
    return seed + (j*sc.ifelse(n_runs, 1) if draws else 0) + i


def par_sets(pars):
    """ A list of sets of parameter values, from a list of dicts or a dict of lists (one value per set) """
    if pars is None:
        return [None]
    if isinstance(pars, dict):
        pars = {key:list(vals) if isinstance(vals, (np.ndarray, tuple, range)) else sc.tolist(vals) for key,vals in pars.items()} # E.g. np.linspace()
        lens = {len(vals) for vals in pars.values()}
        if len(lens) != 1:
            errormsg = f'Each parameter in pars= needs the same number of values, not {sc.strjoin(sorted(lens))}'
            raise ValueError(errormsg)
        n = lens.pop()
        return [{key:vals[i] for key,vals in pars.items()} for i in range(n)]
    return [dict(p) for p in pars]


def by_scenario(sims, key):
    """ For `msim.sims['Vaccine']`: the sim of the scenario, or a list of them if it has several runs """
    scenarios = getattr(sims, 'scenarios', None) or []
    inds = [i for i,label in enumerate(scenarios) if label == key]
    if not inds:
        errormsg = f'msim.sims has no scenario "{key}"; the scenarios are {sc.strjoin(dict.fromkeys(scenarios))}, or give the number of a run'
        raise KeyError(errormsg)
    out = [sims[i] for i in inds]
    return out[0] if len(out) == 1 else out


class ByScenario:
    """ For the sims of a MultiSim: `keys()` and `items()` by scenario, as a dict of them would have (each scenario's sim, or a list of them if it has several runs) """
    def keys(self):
        """ The scenarios, in order """
        return list(dict.fromkeys(getattr(self, 'scenarios', None) or []))

    def items(self):
        """ Each scenario, and its sim (or a list of them, if it has several runs) """
        return [(key, by_scenario(self, key)) for key in self.keys()]


class Sims(ByScenario, list):
    """ The sims of the runs of a MultiSim: a list, which can also be indexed by scenario (`msim.sims['Vaccine']`, `msim.sims.items()`; see `MultiSim.sims`) """
    scenarios = None # The scenario of each run, set by the MultiSim

    def __getitem__(self, ind):
        if isinstance(ind, str):
            return by_scenario(self, ind)
        return super().__getitem__(ind)


class RestartedSims(ByScenario, cabc.Sequence):
    """
    The sim of each run of sims that were restarted for their runs (see `restart_runs()`), made when it is first asked for

    The runs are kept as results, so the sim of a run is made again only when it is
    asked for: a copy of its scenario's sim, restarted with the run's seed and values
    and run. Each run keeps what makes it, so some of the runs (`take()`), or the
    runs of several MultiSims (`ss.MultiSim.merge()`), are still made only when asked for.

    Args:
        runs (list): for each run, its sim, or how to make it: (the sim restarted for it, its values, its seed); or None if it cannot be made (runs continued from starts given to `restart_runs()`)
    """
    def __init__(self, runs):
        self.runs = runs
        return

    def __len__(self):
        return len(self.runs)

    def __getitem__(self, ind):
        if isinstance(ind, str):
            return by_scenario(self, ind)
        if isinstance(ind, slice):
            return [self[i] for i in range(*ind.indices(len(self)))]
        ind = range(len(self))[ind] # Raises an IndexError if out of range, and handles negative indices
        run = self.runs[ind]
        if run is None:
            errormsg = 'These runs continued from runs drawn with a posterior (see fit.project()), which a sim cannot start from, so only their results are kept (msim.results); for the sims, project with fit.project(..., restart=True)'
            raise ValueError(errormsg)
        if isinstance(run, tuple):
            runner, p, seed = run
            sim = sc.dcp(runner)
            if getattr(self, 'scenarios', None): # Labeled by its scenario, e.g. with the values swept
                sim.label = self.scenarios[ind] or sim.label
            self.runs[ind] = sim.restart(pars=p, rand_seed=seed).run()
        return self.runs[ind]

    def __add__(self, other):
        return list(self) + list(other)

    def __radd__(self, other):
        return list(other) + list(self)

    def __repr__(self):
        return f'<{len(self)} sims, one per run, made when asked for>'

    @property
    def made(self):
        """ The sims that have been made, by position """
        return {i:run for i,run in enumerate(self.runs) if isinstance(run, ss.Sim)}

    @property
    def runners(self):
        """ The sims (one per scenario) restarted for the runs not yet made, and the sims of the others, e.g. for their solver (see `MultiSim._identical_runs()`) """
        sims = [run[0] if isinstance(run, tuple) else run for run in self.runs if run is not None]
        return list({id(sim):sim for sim in sims}.values())

    def take(self, inds):
        """ The sims of some of the runs, by position, still made only when asked for (see `MultiSim.split()`)

        Args:
            inds (list): the positions of the runs
        """
        return RestartedSims([self.runs[i] for i in inds])


def base_values(sim, keys):
    """ The values of the parameters named in `keys` that the sim was built with, which each set of values of `restart_runs()` starts from (a name the sim doesn't have is left to `sim.restart()` to refuse) """
    found = ss.internals.gradients.declared_pars(sim, lambda mod, name, p: name in keys or f'{mod.name}.{name}' in keys)
    return {key:sc.dcp(p.raw) for key,p in found.items()}


min_steps = 50_000 # The steps that a worker of run_sets() takes at least (runs times time points), so that its runs repay starting it (about 0.1 s): 250 runs of a 200-day model, 14 of a 10-year one by day


def run_sets(sim, sets, seeds, n_runs, starts=None, allow_rebuild=None, workers=1):
    """
    The runs of a sim with each set of values, `n_runs` runs of each, as `restart_runs()` takes them: a restart for each set, and all its runs (with these seeds) in one call to the kernels for each module

    With `workers` other than 1 (None for one per CPU), and enough runs to repay starting them (see `min_steps`), the sets are shared
    between worker processes, each with a copy of the sim, in the same order and with the same results. Returns the output of each module's
    `run_many()` for each set, in order, or None if a set of values needs the sim built again (see `ss.Sim.restart()`)
    """
    n_sets = len(sets)
    npts = sim.t.npts
    workers = sc.ifelse(workers, sc.cpu_count())
    workers = max(1, int(workers*sc.cpu_count())) if 0 < workers < 1 else workers # A fraction of the CPUs, as sc.parallelize() takes it
    n_workers = min(workers, n_sets*n_runs*npts//min_steps) # Each taking at least min_steps
    if n_workers > 1 and n_sets > 1:
        chunks = np.array_split(np.arange(n_sets), min(n_workers, n_sets)) # Consecutive sets, so the outputs are in order
        method = ss.solvers.backends.workers.start_method()
        iterkwargs = dict(sets=[[sets[j] for j in c] for c in chunks], seeds=[seeds[c[0]*n_runs:(c[-1] + 1)*n_runs] for c in chunks], starts=[None if starts is None else [starts[j] for j in c] for c in chunks])
        with ss.solvers.backends.workers.starting_workers(method), tempfile.TemporaryDirectory() as folder: # The sim goes to the workers, and their outputs come back, as files: a pool would pickle the sim with dill for each worker, which takes a second for a sim of a few thousand time points, and sends large outputs back slowly
            simfile = sc.save(os.path.join(folder, 'sim.obj'), sim)
            paths = [os.path.join(folder, f'{i}.pkl') for i in range(len(chunks))]
            try:
                notes = sc.parallelize(ss.solvers.backends.workers.worker(run_sets_apart), iterkwargs=iterkwargs | dict(path=paths), kwargs=dict(simfile=simfile, n_runs=n_runs, options=set_options()), ncpus=len(chunks), start_method=method, parallelizer='multiprocess-async')
            except BaseException as E:
                ss.solvers.backends.workers.workers_failed(E, method) # A clear error if they ran the main script again
                raise
            if all(part is not None for part in notes): # Otherwise a set needs the sim built again: the sets are run here, which says so as allow_rebuild= asks
                outs = []
                for path,part in zip(paths, notes):
                    with open(path, 'rb') as f:
                        outs += pickle.load(f)
                    for msg in part: # The notes the runs made, kept by the sim as if it had made them here
                        ss.note(msg, sim=sim, verbose=0)
                return outs
    outs = []
    for j,p in enumerate(sets): # All the runs of each module with each set of values are one call to the kernels
        if p is not None:
            sim.restart(pars=p, allow_rebuild=allow_rebuild) # Which says if it must be built again
            if not sim.initialized: # Built again (see Sim.restart()), e.g. for a value that varies in time where the one before did not
                return None
        run_seeds = np.array(seeds[j*n_runs:(j+1)*n_runs])
        for mod in sim.declared:
            joint = mod.engine.joint
            start = starts[j].get(mod.name) if starts is not None else None
            if start is not None: # The same for each run of the set
                start = sc.mergedicts(start, dict(y=np.repeat(np.asarray(start['y'])[None], n_runs, axis=0),
                    stocks={key:np.repeat(np.asarray(v)[None], n_runs, axis=0) for key,v in start['stocks'].items()}, flows={key:np.repeat(np.asarray(v)[None], n_runs, axis=0) for key,v in start['flows'].items()}))
            if joint is None:
                outs.append((mod.name, mod.engine.run_many(run_seeds, start=start)))
            elif mod.name == joint.names[0]: # Diseases tracked jointly are run together
                outs += joint.run_many(run_seeds, start=start)
    return outs


def run_sets_apart(simfile, sets, seeds, n_runs, path, starts=None, options=None):
    """
    `run_sets()` in a worker, on its own copy of the sim (loaded from `simfile`), with the main process's `ss.options`: the outputs are saved
    to `path`, and the notes the runs made, which the sim in the main process keeps, are returned; or None if a set needs the sim built again
    """
    sim = sc.load(simfile)
    n_notes = len(sim.notes)
    with ss.options.context(**(options or {})):
        outs = run_sets(sim, sets, seeds, n_runs, starts=starts, allow_rebuild=True)
    if outs is None:
        return None
    with open(path, 'wb') as f:
        pickle.dump(outs, f)
    return sim.notes[n_notes:]


def restart_runs(sims, n_runs, pars=None, draws=False, starts=None, allow_rebuild=None, workers=1):
    """
    Run each sim a number of times, each with its own seed, by building it once and restarting it

    Only for sims that are nothing but compartments (see `ss.Sim.restart()`), where this
    is many times faster than running copies. Returns None if any of the sims is not.
    Otherwise returns the sim of each run (`RestartedSims`, which makes each one when it is
    asked for), the results of every run (`ss.run.MultiResults`), and a dataframe of the runs.

    With `pars=` (see `ss.parallel()`), each set of values is run `n_runs` times (as runs of their sim's scenario if they are `draws`). An ODE
    with `ss.options.backend = 'jax'` (and JAX installed) takes them all in one call to JAX (see `ss.internals.gradients`), which is faster than
    the compiled backend for tens of thousands of runs, once JAX has started.

    With `starts`, one for each set of values: where its runs start, by the name of the module that runs the compartments (each a `start`
    of `ss.solvers.Compartmental.run_many()`), for the runs to continue from (e.g. from the runs drawn with a posterior: see `ss.fitting.Fit.project()`);
    a module without one starts at the start. The sims of the runs are then not available, only their results.

    With `allow_rebuild` (see `ss.parallel()`): for sims that run whole, whether a set of values that turns out to need each run built (one that varies in time
    where the sim did not, or the reverse) says nothing (True), warns (None), or raises an error (False). With `ss.options.backend='jax'` that JAX
    can't take, it warns, and the compiled backend runs them.

    With `workers` (see `ss.parallel()`; default 1, one after another here), the sets of values of each sim are shared between workers when there are enough runs to repay starting them (see `run_sets()`).
    """
    has_graph = lambda sim: any(getattr(mod, 'graph', None) is not None for mod in ss.internals.simpars.given_modules(sim.pars)) # Only a sim with a declared module can be run whole
    if not all(has_graph(sim) for sim in sims):
        return None
    sets = par_sets(pars)
    runners = []
    for sim in sims:
        runner = sim.new(rand_seed=sim.pars.rand_seed, verbose=0).init() # The seed as it is now, which may have been set since the sim was made; the MultiSim says what it runs
        runner.label = sim.label
        if runner._compiled_reason() is not None or not same_times([runners[0] if runners else runner, runner]): # Runs at different times can't be put together as results across runs
            return None
        if any(runner._structural(p) for p in sets if p is not None): # E.g. a distribution among the values, which needs the sim built again
            return None
        keys = {key for p in sets if p is not None for key in p}
        for net in getattr(runner, 'mixed', []): # A network's parameter sets the contact rates when the sim is built, so each run with a value for one is built
            if any(key.split('.')[-1] in net.pars and ('.' not in key or key.split('.')[0] == net.name) for key in keys):
                return None
        runners.append(runner)
    runs = pd.DataFrame([run_row(sim, p, run_seed(sim.pars.rand_seed, p, j, i, n_runs, draws), draws) for sim in runners for j,p in enumerate(sets) for i in range(n_runs)])
    seeds = list(runs['rand_seed'])
    sets = [None if p is None else {k:v for k,v in p.items() if k != 'rand_seed'} or None for p in sets] # A seed given is the seed of its runs, not a parameter
    keys = sorted({key for p in sets if p is not None for key in p})
    bases = [base_values(sim, keys) for sim in runners] # Each set starts from the values the sim was built with, not from the set before
    sets = [[sc.mergedicts(base, p) or None for p in sets] for base in bases]
    values = sc.ddict(list)
    groups = sc.ddict(list) # By the model's own groups (see ss.results.fold_deliveries())
    denoms = sc.ddict(list)
    crossed = sc.ddict(list) # Both crossed with the dimensions deliveries add, for the results by each of these
    parts = sc.ddict(list) # The numerator and denominator of each ratio (see ss.RatioResult)
    group_ti = dict()
    for r,sim in enumerate(runners):
        first = r*len(sets[r])*n_runs # The position of the sim's first run
        jax = pars is not None and None not in sets[r] and starts is None and ss.options.backend == 'jax' and isinstance(sim.solver, ss.solvers.ode) # JAX runs only the ODE (see ss.solvers.choose_backend())
        no_jax = ss.solvers.why_not(sim, 'jax') if jax else None
        if no_jax is not None:
            ss.warn(f'ss.options.backend="jax", but JAX cannot run these sets of values, since {no_jax}, so the compiled backend runs them; set ss.options.backend="auto" to use it without this warning')
        if jax and no_jax is None: # Every run in one call to JAX (an ODE run does not depend on the seed)
            outs = list(ss.internals.gradients.run_sets(sim, [p for p in sets[r] for i in range(n_runs)]).items())
        else:
            outs = run_sets(sim, sets[r], seeds[first:first + len(sets[r])*n_runs], n_runs, starts=starts, allow_rebuild=allow_rebuild, workers=workers)
            if outs is None: # Built again for a set of values: each run is a sim of its own
                return None
        for modname,out in list(outs):
            outs += list(out.pop('deliveries', {}).items()) # The results of the deliveries the kernels took, as those of modules of their own
        folding = ss.results.delivery_fold(sim) # By the model's own groups, as each sim keeps them (see ss.results.fold_deliveries())
        fold = (lambda arr: arr) if folding is None else folding[0]
        for modname,out in outs:
            group_ti[modname] = out.pop('group_ti', None) # The time point of each row of the values by group, if they are kept every few steps
            for key,vals in out.pop('denoms', {}).items():
                denoms[modname, key].append(fold(vals))
                crossed[modname, key, 'den'].append(vals)
            for key,vals in out.pop('groups').items():
                groups[modname, key].append(fold(vals))
                crossed[modname, key].append(vals)
            for key,vals in out.pop('parts', {}).items():
                parts[modname, key].append(vals)
            for key,vals in out.items():
                values[modname, key].append(vals)
        sim.restart(pars=sets[r][-1], rand_seed=seeds[first + len(sets[r])*n_runs - 1]).run() # The sim itself is left as its last run
    arrays = {}
    join = lambda arrs: arrs[0] if len(arrs) == 1 else np.concatenate(arrs) if len({np.shape(a)[1:] for a in arrs}) == 1 else None # Without a copy for one sim, since by group they can be large; None if the sims have different groups (e.g. a delivery that adds a group), as in MultiResults.from_sims()
    held = {(mod.name, key) for mod in runners[0].declared for key in ss.solvers.population_flows(mod)} # Counted by the sim's own birth and death (see ss.solvers.hold_flows())
    for (modname,key),vals in values.items():
        if (modname, key) in held:
            continue
        mod_res = next(sim.results[modname] for sim in runners if modname in sim.results and key in sim.results[modname]) # A delivery, or a state (e.g. a new step of a cascade of care), may be in some of the sims only
        res = mod_res[key]
        vals = join(vals)
        if len(vals) == len(runs): # A result that every sim has
            strata, denom = [join(d[modname, key]) if (modname, key) in d else None for d in [groups, denoms]]
            strata = strata if strata is not None and len(strata) == len(runs) else None
            arrays[modname, key] = arr = dict(like=res, values=vals, strata=strata, denominator=denom if strata is not None else None, group_ti=group_ti.get(modname))
            if res.parts is not None: # A ratio's numerator and denominator: worked out with it, or results of its module (e.g. a delivery's coverage, of those reached and eligible)
                own = {id(r):k for k,r in mod_res.items()}
                arrs = [join([p[i] for p in parts[modname, key]]) for i in range(2)] if (modname, key) in parts else [join(values[modname, own[id(p)]]) if id(p) in own else None for p in res.parts]
                if all(a is not None and len(a) == len(runs) for a in arrs):
                    arr['parts'] = tuple(p.asnew(values=a, runs=runs, strata=None, _den_strata=None, group_ti=None, parts=None, _by_delivery=None) for p,a in zip(res.parts, arrs))
            if res._by_delivery and strata is not None and (full := join(crossed[modname, key])) is not None: # By each dimension a delivery adds (see ss.results.fold_deliveries())
                whole = res.asnew(values=vals, _shape=vals.shape, runs=runs, strata=full, _den_strata=join(crossed[modname, key, 'den']) if denom is not None else None, strats=res._unfold[0], dims=res._unfold[1], parts=arr.get('parts'), _by_delivery=None)
                arr['_by_delivery'] = {name:whole.by(name) for name in res._by_delivery}
                for col in arr['_by_delivery'].values():
                    col.split = None
    sim = runners[0]
    if 'alive' in sim.results: # The sim's own results (alive, birth, death, emigration), as one run gives them
        def get(mod, key):
            vals = join(values[mod.name, key]) if (mod.name, key) in values else None
            if vals is None or len(vals) != len(runs): # A result some runs don't have
                raise KeyError(key)
            return np.asarray(vals, dtype=float)
        try:
            counts = ss.solvers.people_counts(sim, get)
        except KeyError:
            counts = None
        for key,vals in (counts or {}).items():
            if key not in sim.results: # A flow that nothing in the sim makes (see Sim.drop_unused_flows())
                continue
            arrays[None, key] = dict(like=sim.results[key], values=vals, strata=None, denominator=None)
    timevec = sim.results.get('timevec')
    makers = [(sim, p) for sim,ps in zip(runners, sets) for p in ps for i in range(n_runs)] # The sim and values of each run, in order
    makers = [None if starts is not None else (sim, p, seed) for (sim,p),seed in zip(makers, seeds)] # A sim cannot start from the starts given
    return RestartedSims(makers), MultiResults.build(arrays, runs, timevec=timevec, order=sim.results), runs


def parallel(*args, n_runs=None, pars=None, priors=False, **kwargs):
    """
    Run many sims: different sims, each sim many times with its own seed, or with sets of values of its parameters

    This is the one way to run many sims (`sim.run()` runs one, and returns it). Every way of running ends in the
    same results: each result with a run axis first.

    Args:
        args (list): the sims to run, or a dict of them by label (e.g. `{'No intervention': s1, 'Vaccine': s2}`)
        n_runs (int): if provided, run each sim this many times, each with its own seed (the sim's seed, plus 1, 2, ...)
        pars (dict/list): sets of values of parameters to run each sim with, to compare them (a sweep): a dict with a list of values for each parameter (`dict(beta=[0.2, 0.3])`), or a list of dicts; see below
        priors (bool/dict): True to draw `n_runs` sets of values from the priors of the parameters, to carry the uncertainty in them into a projection; or the draws themselves (e.g. from a posterior); see below
        kwargs (dict): how to run them: `workers` (the number of worker processes: by default one per CPU; 1 runs them one after another in this process, e.g. to debug a run), `until` and `verbose` (as for `sim.run()`), `shrink` (whether to shrink each sim after it runs, keeping its results but not its people, which saves memory and the time to send each back from its worker; default False), `par_args` (passed to `sc.Parallel()`), `run_args` (passed to each `sim.run()`), `die` (passed to `sc.parallelize()`: if False, a run that fails is left out, with a warning, and the others go on; default True, which raises), and `allow_rebuild` (for runs of a sim that runs whole, which are restarted rather than built: whether values that need each run built after all, e.g. one that varies in time where the sim's did not, say nothing (True), warn (None, the default), or raise an error (False))

    With `pars=`, each set of values is run `n_runs` times (default 1), with the same seeds for every set, and each set is a
    scenario of its own. The values are in `msim.runs` (and can be selected, e.g. `res.select(beta=0.2)`), with each run's
    `rand_seed`. Seeds can be given too, e.g. `pars=dict(rand_seed=[1, 5, 9])`, as runs of the scenario rather than scenarios.

    With `priors=True`, `n_runs` sets of values are drawn from the priors of the parameters (`ss.par(prior=...)`, or uniform
    over its bounds), on a Latin hypercube, and each is run once; draws can also be given, as for `pars=` (as `fit.project()`
    passes those of a posterior). Unlike a sweep with `pars=`, the draws are runs of their sim's scenario, each with a seed of
    its own (the sim's seed, plus 1, 2, ...), so quantiles over a scenario's runs include both the draws and chance.

    Returns:
        A run MultiSim. Each result is available across the runs, with the label of each sim as its scenario, e.g. `msim.results.sir.I.quantiles([0.025, 0.5, 0.975])`.

    Examples:
        ```python
        s1 = ss.Sim(n_agents=1000, label='Small', diseases='sis', networks='random')
        s2 = ss.Sim(n_agents=2000, label='Large', diseases='sis', networks='random')
        ss.parallel(s1, s2).plot()
        msim = ss.parallel([s1, s2], shrink=True) # Keep the results of each sim, not its people
        msim = ss.parallel(s1, n_runs=10) # Ten runs of one sim
        msim = ss.parallel(s1, n_runs=10, workers=1) # The same, one after another in this process
        msim = ss.parallel({'Baseline': s1, 'With vaccine': s2}, n_runs=10) # Two scenarios; see msim.diff('Baseline')
        msim = ss.parallel(sim, pars=dict(beta=np.linspace(0.1, 0.5, 100))) # One run with each value of beta
        ```
    """
    check_run_options(kwargs, run_options + ['label', 'inplace'])
    return MultiSim(*args, n_runs=n_runs, pars=pars, priors=priors, **kwargs).run() # A dict is sims by their labels, e.g. {'No intervention': s1, 'Vaccine': s2}
