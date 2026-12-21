"""
Results: the values a sim records at each time point (`ss.Result`), the containers that hold them (`ss.Results`), and how they are compared with data (`ss.SimData`)

These exist so that a result knows its own time points, scale, and how to resample and plot itself, whichever solver wrote it.

Used with: agents and compartments; declared and coded modules
"""
import os
import functools
import warnings
import datetime as dt
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib as mpl

__all__ = ['Result', 'FlowResult', 'StockResult', 'RatioResult', 'Results', 'SimData'] # The public names, shown in the API reference; the rest are helpers
plt = sc.lazyimport('matplotlib.pyplot') # Imported when first used, since most runs never plot


def get_ax(fig, ax, kw):
    """ The axes to plot a result into: those given, else the figure's current axes (made if it has none), else those of a new figure """
    if ax is not None:
        return ax
    return fig.gca() if fig is not None else plt.figure(**kw.fig).add_subplot(111)


def log_scale(ax, decades=6):
    """ A log scale for the y axis, down to at most `decades` powers of 10 below its top, since a model's values can fall to 1e-20 (e.g. the number infectious in an ODE between epidemics) """
    top = max([np.nanmax(np.asarray(line.get_ydata(), dtype=float), initial=0) for line in ax.get_lines()], default=0) # The data's, since Matplotlib's margin grows with the decades shown
    if top <= 0: # Nothing to show on a log scale (e.g. deaths in a model without them)
        return
    ax.set_yscale('log')
    if ax.get_ylim()[0] < top/10**decades:
        ax.set_ylim(top/10**decades, top*1.5)
    return


def people_scale(sim):
    """
    What a declared result is multiplied by when written: the people each agent stands for, or 1

    As agents, the results of declared modules and deliveries are scaled when written, so they are
    people when read during a run, and capacities and counts given to deliveries are people.
    """
    return sim.current_scale if sim.solver.agents else 1.0


def agent_weights(sim):
    """ Each agent's weight (`people.scale`), by UID, if agents' weights differ; else None. A module written as code counts each agent by its weight when they differ, as `alive` does """
    scale = sim.people.scale
    return scale.raw if scale.weighted else None


def add_count(res, ti, uids, sim):
    """ Add the number of agents `uids` to result `res` at time index `ti`, each by their weight if agents' weights differ (see `agent_weights()`), as a module written as code counts e.g. its new infections """
    weights = agent_weights(sim)
    res[ti] += len(uids) if weights is None else weights[uids].sum()
    return


def in_people(*results):
    """ Mark results as written in people, so they are not scaled again at the end """
    for res in results:
        if res.scale:
            res.in_people = True
    return


class Result(ss.internals.arrays.BaseArr):
    """
    Array-like container for holding sim results.

    Args:
        module (str): the name or label of the parent module, e.g. 'SIR'
        name (str): the name of this result, e.g. 'infection'
        shape (int/tuple): the shape of the result array (usually `module.npts`)
        scale (bool): whether the result scales with the population (by `pop_scale`, the people each agent stands for): by default ('auto'), a ratio (e.g. prevalence) does not, and any other number (e.g. infections) does
        auto_plot (bool): whether `sim.plot()` shows it by default; False keeps a result that is rarely wanted (e.g. a cumulative total) out of the default plots
        label (str): a human-readable label for the result
        values (array): prepopulate the Result with these values
        timevec (array): an array of time points
        low (array): values for the lower bound
        high (array): values for the upper bound
        kind (str): what the result is, which decides how it behaves over time; usually given by its class instead: `ss.FlowResult` (a number of events in each step, e.g. new infections: summed over a period, with a cumulative total, `res.cum`), `ss.StockResult` (a quantity at each time point, e.g. the number infected: its value at the start of a period), or `ss.RatioResult` (one quantity over another, e.g. prevalence: over a period, the numerator aggregated by its kind over the denominator aggregated by its kind). A plain `ss.Result` takes its kind from `kind=` ('flow', 'stock', 'ratio', or None), or else ('auto') from its name (`new_...` is a flow; `n_...`, `cum_...`, and `cumulative` are stocks; `...prevalence` is a ratio), or else has none: it works as any other, except that it can't be summarized or resampled. The kind also sets the default `scale`. The results of a declared module are made with their kind
        summarize_by (str): an override of how the result is summarized over time (and resampled), which doesn't change its kind: by default ('auto'), by its kind; or another way, e.g. 'mean' to average a flow over time, or any other key of `ss.Result.summarizers`
        unit (str): for a rate (e.g. a crude birth rate per year, or an entomological inoculation rate per day), the unit of time it is per, whatever the sim's unit
        columns (list): if provided, make a 2D result of shape `(npts, len(columns))`, with these names for the columns, e.g. `['wild', 'alpha']`
        runs (dataframe): for a result across the runs of a MultiSim: one row per run, with its `scenario` (and the values of any parameters swept); the values then have a run axis first, of shape `(n_runs, npts)`
        groups (bool): for a module written as code in a stratified sim: keep the values by group too, so they can be selected (`res.select(sex='female')`, `res.by('age')`) as a declared module's are; set them with `set_groups()`

    In most cases, [`ss.Result`](`starsim.results.Result`) behaves exactly like `np.array()`, except with
    the additional fields listed above. To see everything in a result, use `result.disp()`.

    For a 2D result, `res.alpha`, `res['alpha']`, or `res.select(column='alpha')` returns a 1D result for
    that column (which shares data with the 2D result), and `res[ti]` returns the row for that timestep. The
    columns of a result split by a dimension (`res.by('age')`) are selected by it, e.g. `res.by('age').select(age=0)`.

    Examples:
        ```python
        res = ss.FlowResult('infection', columns=['wild', 'alpha'], shape=10)
        res[3] = [20, 5] # Set the values for timestep 3
        res['alpha'][4] = 8 # Set one value for timestep 4
        res['alpha'].label # Returns 'infection (alpha)'
        ```

    A result across the runs of a MultiSim (`msim.results.sir.I`) is the same result with a
    run axis first: `select()` also takes `run=` (a position), `scenario=`, and the parameters
    swept; `quantiles()`, `median()`, and `mean()` summarize over the runs of each scenario; and
    `plot()` draws the median and a 95% interval of each scenario (`lines=True` draws every run).

        ```python
        msim = ss.parallel(sim, n_runs=10)
        I = msim.results.sir.I # Runs by time points
        I.select(run=3) # One run, as a result of one sim
        low, mid, high = I.quantiles([0.025, 0.5, 0.975])
        I.median().plot()
        ```
    """
    runs = None # For a result across the runs of a MultiSim: one row per run (see above)
    _part_dims = ['disease', 'edge'] # The dimensions of the keys of by_edge
    by_edge = dests = _by_delivery = None # What selects from it besides runs and groups, kept as results: see axes() and _parts_after()
    strats = dims = strata = _den_strata = denom_dims = group_ti = _no_groups = None # The values by group: see _init_groups()
    _no_parts = None # Why a ratio has lost its parts, so cannot be summarized or resampled by them (see _has_parts())
    _rows = None # For one selected from a result kept by group every few steps, whose time points are the starts of its rows: the time points and group_ti of that result (see resample())
    split = parts = None # The result it was split from (see by()), and for a ratio, its numerator and denominator (see ss.RatioResult)
    _per = 1 # What a ratio's numerator over its denominator is multiplied by, e.g. 100,000 for 1e5*res
    unit = None # For a rate, the unit of time it is per (see above)
    _kind = 'auto' # The kind of every result of a subclass (see ss.FlowResult, ss.StockResult, ss.RatioResult)
    _unfold = None # Before fold_deliveries(): what to make the values by group crossed with every dimension again from
    in_people, use_years = False, False # Written in people already (see people_scale()), and labeled by years (see resample())
    _write_scale = 1.0 # What the values by group are multiplied by when written: see people_scale()
    def __getattr__(self, attr):
        """ The flow to one destination of a transition with several (`res.cin.X`); otherwise, as `ss.internals.arrays.BaseArr` """
        dests = self.dests
        if dests and attr in dests:
            return dests[attr]
        return super().__getattr__(attr)

    def __init__(self, name=None, label=None, dtype=float, shape=None, scale='auto', auto_plot=True,
                 module=None, values=None, timevec=None, low=None, high=None, kind='auto', summarize_by='auto', unit=None, columns=None, runs=None, groups=False, **kwargs):
        # Copy inputs
        self.name = name
        self.label = label
        self.module = module
        self.auto_plot = auto_plot
        self.timevec = timevec
        self.low = low
        self.high = high
        self.dtype = dtype
        self._shape = shape
        self.values = values
        if kwargs:
            errormsg = f'ss.Result() got unexpected arguments: {sc.strjoin(kwargs.keys())}'
            raise TypeError(errormsg)
        self._set_kind(self._get_kind(name, kind), summarize_by)
        self.unit = unit
        self.scale = self.kind != 'ratio' and dtype is not None and np.issubdtype(dtype, np.number) if scale == 'auto' else scale # A count scales with the population (as does a number with no kind, as in Starsim v3), a ratio does not
        if self.scale and dtype is not None and np.issubdtype(dtype, np.integer): # A count that scales holds floats, since scaled, or summed over agents of different weights, it need not be whole
            self.dtype = float
        self.columns = columns
        self.runs = runs
        self.groups = groups
        self.validate_columns()
        self._init_values()
        return

    @staticmethod
    @functools.cache
    def reserved():
        """ The attributes of every result, which a destination's flow (`res.cin.X`) cannot be named like """
        return frozenset(dir(Result)) | frozenset(Result('x', kind=None).__dict__)

    def __repr__(self):
        """ The values in full: as an array, or for a result split into groups, as a table with a column for each """
        cls_name = self.__class__.__name__
        if self.columns is not None and self.runs is None and np.ndim(self.values) == 2 and np.shape(self.values)[1] == len(self.columns): # A column for each group, e.g. from res.by('sex'), labeled
            index = self.timevec if self.timevec is not None and len(self.timevec) == len(self.values) else None
            return f'{cls_name}({self.key}), by {", ".join(map(str, self.columns))}:\n{pd.DataFrame(self.values, columns=self.columns, index=index)}'
        arrstr = super().__repr__().removeprefix(cls_name)
        return f'{cls_name}({self.key}):\narray{arrstr}'

    def __str__(self, label=True):
        """ One line: the key, and the smallest, mean, and largest value """
        try:
            valstr = f'min={self.values.min():n}, mean={self.values.mean():n}, max={self.values.max():n}'
        except (AttributeError, TypeError, ValueError): # No values yet, values that are not numbers, or none
            valstr = f'{self.values}'
        labelstr = f'{self.key}: ' if label else ''
        runstr = f'{self.n_runs} runs, ' if self.runs is not None and not self.is_quantiles else ''
        return f'{self.__class__.__name__}({labelstr}{runstr}{valstr})'

    def to_str(self, label=True):
        """ The result as one line of text (see `__str__()`)

        Args:
            label (bool): whether to include the label
        """
        return self.__str__(label=label)

    def disp(self):
        """ Print every attribute of the result """
        return sc.pr(self)

    def __getitem__(self, key):
        """ Allow e.g. result['low'], or result['alpha'] for a column of a 2D result """
        if isinstance(key, str):
            if self.columns is not None and key in self.columns:
                return self._column(key)
            return getattr(self, key)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        """ Allow e.g. result['low'] = 2 """
        if isinstance(key, str):
            return setattr(self, key, value)
        return super().__setitem__(key, value)

    @property
    def initialized(self):
        """ True if values have been set """
        return self.values is not None

    @property
    def has_dates(self):
        """ Whether the time points are dates (rather than numbers) """
        tv = self.timevec
        return tv is not None and len(tv) > 0 and not sc.isnumber(tv[0])

    def _init_values(self, values=None, dtype=None, shape=None, force=False):
        """ Make the array of values, if there is none yet (or if `force`): from the values given, else zeros of the shape given (with a column axis for a 2D result), else None """
        if not self.initialized or force:
            values = sc.ifelse(values, self.values)
            dtype = sc.ifelse(dtype, self.dtype)
            shape = sc.ifelse(shape, self._shape)
            if values is not None: # Create if values already supplied
                self.values = np.array(values, dtype=dtype)
                dtype = self.values.dtype
                shape = self.values.shape
            elif shape is not None: # Or if a shape is provided, initialize
                if self.columns is not None and sc.isnumber(shape): # For 2D results, add the columns axis
                    shape = (shape, len(self.columns))
                self.values = np.zeros(shape=shape, dtype=dtype)
            else:
                self.values = None
            self.dtype = dtype
            self._shape = shape
            if self.columns is not None and self.values is not None and self.values.shape[-1] != len(self.columns):
                errormsg = f'Result "{self.name}" has {len(self.columns)} columns, but values of shape {self.values.shape}'
                raise ValueError(errormsg)
        return self.values

    def select(self, run=None, **dims):
        """
        Select groups of a stratified result by name: keeps the given levels of each dimension, and sums over the rest

        A list of levels gives one result, their total (e.g. coarser age groups). For strains carried together
        (`ss.Strains(max_strains=2)`), the levels are the sets of strains carried (`'A'`, `'B'`, `'A+B'`; ordered by when each
        was acquired, e.g. `'B+A'` as well, if there are more strains than can be carried at once), so each person is counted
        once; `by()` has a column for each strain instead, counting a person who carries several in each.

        The values by group are kept at every time point, or, if that would take too much memory, every few steps
        (see `ss.solvers.group_rows()` and the sim parameter `group_results`); then the result has a value at the start of each
        of these periods, which for a flow is its total over the period. With dates, the periods are calendar months, quarters, or years,
        so it can be resampled to them (`resample('year')`); resampling to a period that is not whole rows raises an error.

        For a result across the runs of a MultiSim, also select runs: by position (`run=3`, a result of one
        run), by scenario (`scenario='vaccine'`), or by the value of a parameter swept (`beta=0.3`).

        Args:
            run (int/list): for a result across runs, the position of a run (or a list of them)
            dims (dict): the dimension and the level (or list of levels) to keep, by label (`risk='high'`), or by number: a level's lower edge where the levels are numbers (`age=15`), else its position; or a scenario or parameter value, for a result across runs

        Examples:
            ```python
            res = sim.results.sir
            res.I.select(age=0) # The youngest age group
            res.I.select(age=[0, 10]) # Those from 0 and from 10, added up (under 15, with stratify(age=[0, 10, 15]))
            res.I.select(strain=['A', 'A+B']) # Those who carry strain A, with ss.Strains(['A', 'B'], max_strains=2), each counted once
            res.I.select(sex='female', risk='high')
            msim.results.sir.I.select(beta=0.3).quantiles() # The runs with beta = 0.3
            res.cin.select(to='X') # The flow to one destination of a transition with several, as res.cin.X is
            res.syndromic.cured.select(disease='ct') # A treatment's results for one disease (or edge=) of several
            ```
        """
        if self.split is not None and dims and run is None and self.split[2] is self.values: # A result split by one dimension (see by()): select from the result it came from, then split it again, so the two can come in either order; not if it was changed since, e.g. resampled
            source, dim, _ = self.split
            dims = dict(dims)
            level = dims.pop(dim, None) # A level of the dimension it is split by is one of its columns
            out = source.select(**dims).by(dim) if dims else self
            return out if level is None else out._pick_columns(sc.tolist(level))
        if run is not None and self.runs is None:
            errormsg = f'The result "{self.name}" is of one run, so it has no runs to select'
            raise ValueError(errormsg)
        axes = self.axes()
        for dim in dims:
            if dim not in axes:
                self._axis(dim) # Raises, saying what there is
        crossed = [dim for dim in dims if dim in (self._by_delivery or {})]
        if crossed and len(dims) > 1:
            errormsg = f'"{self.name}" is kept by {sc.strjoin(crossed)} (a dimension a delivery adds) on its own, not crossed with the other groups; select it alone, or run with ss.Sim(cross_deliveries=True) to keep every combination'
            raise ValueError(errormsg)
        out = self
        for dim in axes: # In this order, since e.g. the flow to a destination is stratified, but a group of a result has no destinations
            if dim in dims:
                out = out._axis(dim)[1](sc.tolist(dims[dim]))
        if run is not None:
            out = out.take(run)
        labeled = {k:v for k,v in dims.items() if k not in self._run_cols().values()}
        if labeled:
            out.label = f'{self.label} ({", ".join(f"{k}={v}" for k,v in labeled.items())})'
        return out

    def axes(self):
        """
        The dimensions of this result, whichever way they are kept, for `select()` and `by()`: for each, its levels, and a function that gives the result for a list of them

        A result has the destinations of a transition with several (`to`), the parts of a treatment of several diseases or
        transitions (`disease`, `edge`), the scenarios and parameters of a
        result across runs, the groups of a stratified result, and the columns of a 2D result (by the dimension it was split
        by with `by()`, else `column`). The values themselves have only the axes of `t_axis` and `columns`.
        """
        out = {}
        if self.dests:
            out['to'] = (list(self.dests), self._pick_dests)
        if self.by_edge:
            for i,dim in enumerate(self._part_dims):
                out[dim] = ([*dict.fromkeys(key[i] for key in self.by_edge if key[i] is not None)], functools.partial(self._pick_parts, dim))
        for col,short in self._run_cols().items():
            out[short] = (distinct(self.runs[col]), functools.partial(self._pick_runs, col))
        if self.strata is not None:
            for strat in self.strats:
                if strat.name in (self.dims or [strat.name]): # A state has only the dimensions it was stratified by
                    out[strat.name] = (strat.labels, functools.partial(self._pick_groups, strat))
        for name,res in (self._by_delivery or {}).items(): # A dimension a delivery adds, on its own (see fold_deliveries())
            out[name] = (list(res.columns), lambda levels, res=res: res._pick_columns([str(level) for level in levels]))
        if self.columns is not None:
            out[self.column_dim] = (list(self.columns), self._pick_columns)
        return out

    @property
    def column_dim(self):
        """ The dimension of the columns of a 2D result, for `select()`: the one it was split by (see `by()`), else `column` """
        return self.split[1] if self.split is not None else 'column'

    def _pick_columns(self, levels):
        """ One column of a 2D result, as a 1D result """
        if len(levels) != 1:
            errormsg = f'Select one column of "{self.name}" at a time, e.g. res.select({self.column_dim}={levels[0]!r}), not {levels}'
            raise ValueError(errormsg)
        return self._column(levels[0])

    def _axis(self, dim):
        """ The levels of a dimension, and how to pick them (see `axes()`), or an error saying what there is """
        axes = self.axes()
        if dim in axes:
            return axes[dim]
        if self.strata is None:
            errormsg = f'The result "{self.name}" has no dimension "{dim}": it is not stratified, so there is nothing to select'
            errormsg += f' ({self._no_groups})' if self._no_groups else ''
            raise ValueError(errormsg)
        errormsg = f'The result "{self.name}" has no dimension "{dim}"; its dimensions are {list(axes)}'
        raise KeyError(errormsg)

    def _run_cols(self):
        """ The columns of `runs` that can be selected, each by the name it is selected by: a parameter swept by its full name ('sir.beta') can be selected by its own (beta=0.3) """
        return {} if self.runs is None else {col:str(col).rpartition('.')[2] for col in self.runs.columns}

    def _pick_dests(self, levels):
        """ The flow to some of the destinations of a transition with several """
        unknown = [name for name in levels if name not in self.dests]
        if unknown:
            errormsg = f'"{self.name}" has no destination {sc.strjoin(unknown)}; its destinations are {sc.strjoin(self.dests.keys())}'
            raise KeyError(errormsg)
        return sum((self.dests[name] for name in levels[1:]), self.dests[levels[0]]).asnew()

    def _pick_parts(self, dim, levels):
        """ The sum of the parts of a treatment for some diseases or transitions """
        i = self._part_dims.index(dim)
        keep = {key:res for key,res in self.by_edge.items() if key[i] in levels}
        if not keep:
            errormsg = f'The result "{self.name}" has no part with {dim}={levels}; its parts are {sc.strjoin(".".join(k for k in key if k) for key in self.by_edge)}'
            raise KeyError(errormsg)
        out = self._like(np.sum([res.values for res in keep.values()], axis=0), runs=self.runs, by_edge=keep)
        if self.strata is not None and all(res.strata is not None for res in keep.values()):
            out.__dict__.update(strata=np.sum([res.strata for res in keep.values()], axis=0), strats=self.strats, dims=self.dims, group_ti=self.group_ti)
        return out

    def _pick_runs(self, col, levels):
        """ The runs with some of the values of a column of `runs` """
        return self.take(self._match_runs({col:levels}))

    def _pick_groups(self, strat, levels):
        """ The groups with some levels of a dimension, as a result that can be selected from or split again: the groups left out are zero """
        keep, keep_den = self._keep(strat, levels)
        denom = None if self._den_strata is None else self._den_strata*keep_den
        out = self._like(self._total(keep, keep_den), runs=self.runs, timevec=self.group_timevec, strata=self.strata*keep, _den_strata=denom, denom_dims=self.denom_dims, strats=self.strats, dims=self.dims, _rows=self._row_times())
        out.parts = self._group_parts(out, keep, keep_den)
        return out

    def _keep(self, strat, levels):
        """ Which groups have these levels of a dimension, and which of the denominator of a ratio, where a dimension it does not have is added up over """
        d = [other.name for other in self.strats].index(strat.name)
        codes = self.strats[0].sim_coords[:, d]
        keep = codes == strat.index(levels[0]) if len(levels) == 1 else np.isin(codes, [strat.index(level) for level in levels]) # One level, as by() takes each, is much quicker without isin()
        return keep, keep if self.denom_dims is None or strat.name in self.denom_dims else np.ones_like(keep)

    def _total(self, keep, keep_den):
        """ The value of some of the groups: for a ratio, the numerator and denominator are each added up over the groups, then divided """
        values = group_sum(self.strata, keep)
        if self._den_strata is None:
            return values
        denom = group_sum(self._den_strata, keep_den)
        return np.divide(values, denom, out=np.zeros(values.shape), where=denom!=0)

    def _group_parts(self, out, keep, keep_den, columns=None):
        """ For a ratio with its parts, those of some of its groups (`keep` and `keep_den`, or a list of these for each column of `columns`), of the same kinds as its own, so it is aggregated over time as the whole is """
        if self.parts is None or self._den_strata is None:
            return None
        pairs = [(keep, keep_den)] if columns is None else list(zip(keep, keep_den))
        sums = [np.stack([group_sum(arr, k) for k in ks], axis=-1) for arr,ks in [(self.strata, [p[0] for p in pairs]), (self._den_strata, [p[1] for p in pairs])]]
        return tuple(part._like(vals if columns is not None else vals[..., 0], columns=columns, runs=self.runs, timevec=out.timevec) for part,vals in zip(self.parts, sums))

    def _parts_after(self, func):
        """ The results kept beside the values (the destinations and parts of `axes()`), each with the operation `func` done to it, for a result that had the same one done to its values """
        each = lambda d: d and {k:func(res) for k,res in d.items()}
        return dict(dests=self.dests and sc.obj(each(self.dests)), by_edge=each(self.by_edge), _by_delivery=each(self._by_delivery))

    def _like(self, values, columns=None, runs=None, **kwargs):
        """ A new result of this name and kind, with other values, in people already

        Args:
            values (array): its values
            columns (list): its columns
            runs (dataframe): its runs
            kwargs (dict): other attributes to set, e.g. `timevec`
        """
        out = Result(name=self.name, label=self.label, module=self.module, scale=False, timevec=self.timevec, values=values, kind=self.kind, summarize_by=self.summarize_by, unit=self.unit, columns=columns, runs=runs)
        out.__dict__.update(kwargs)
        return out

    @property
    def n_runs(self):
        """ The number of runs, for a result across the runs of a MultiSim; None for a result of one run """
        return None if self.runs is None else len(self.runs)

    @property
    def t_axis(self):
        """ The axis of the time points: 0, or 1 for a result across runs """
        return 0 if self.runs is None else 1

    @property
    def is_quantiles(self):
        """ Whether this is quantiles over runs (see `quantiles()`), rather than the runs themselves or one run """
        return self.runs is not None and 'quantile' in self.runs

    def _check_runs(self, what):
        """ Raise an error saying why `what` can't be done, unless this is a result across runs (and not their quantiles) """
        if self.runs is None:
            errormsg = f'{what} is for a result across the runs of a MultiSim; "{self.name}" is the result of one run'
            raise ValueError(errormsg)
        elif self.is_quantiles:
            errormsg = f'{what} is for a result across runs, not for quantiles of one'
            raise ValueError(errormsg)
        return

    def scenarios(self):
        """ The positions of the runs of each scenario, in order """
        out = {}
        for i,scenario in enumerate(self.runs['scenario']):
            out.setdefault(scenario, []).append(i)
        return out

    def take(self, inds):
        """ Some of the runs of a result across runs: a result of one run for a position, or across runs for a list of them

        Args:
            inds (int/list): the position or positions of the runs
        """
        one = np.ndim(inds) == 0
        pick = lambda arr: None if arr is None else np.asarray(arr)[inds]
        values = pick(self.values)
        return self.asnew(values=values, _shape=values.shape, runs=None if one else self.runs.iloc[sc.toarray(inds)].reset_index(drop=True), strata=pick(self.strata), _den_strata=pick(self._den_strata), parts=self.parts and tuple(part.take(inds) for part in self.parts), **self._parts_after(lambda res: res.take(inds)))

    def _match_runs(self, coords):
        """ The positions of the runs with the given scenario or values of the parameters swept, e.g. `dict(beta=0.3)` """
        keep = np.ones(self.n_runs, dtype=bool)
        for key,levels in coords.items():
            col = self.runs[key]
            levels = [level.value if isinstance(level, ss.TimePar) else level for level in sc.tolist(levels)] # A rate or a duration by its number, as runs has it
            if pd.api.types.is_numeric_dtype(col) and all(sc.isnumber(level) for level in levels): # Values from e.g. np.linspace
                keep &= np.any([np.isclose(col.to_numpy(dtype=float), level) for level in levels], axis=0)
            else:
                keep &= np.array([any(value == level for level in levels) for value in col]) # Not col.isin(), since a rate (ss.peryear) cannot be hashed
        if not keep.any():
            values = {key:distinct(self.runs[key]) for key in coords}
            errormsg = f'No runs of "{self.name}" have {", ".join(f"{k}={v}" for k,v in coords.items())}; the values are {values}'
            raise KeyError(errormsg)
        return np.flatnonzero(keep)

    def _over_runs(self, func, linear=False, _whole=True):
        """ Each scenario's runs reduced to one, by a function of an array whose first axis is the runs: a result of one run if there is one scenario (unless not `_whole`, for its parts, which the whole takes) """
        groups = self.scenarios()
        part = lambda arr: None if arr is None else np.stack([func(np.asarray(arr)[inds]) for inds in groups.values()])
        values = part(self.values)
        out = self.asnew(values=values, _shape=values.shape, runs=pd.DataFrame(dict(scenario=list(groups))), strata=part(self.strata) if linear else None, _den_strata=part(self._den_strata) if linear else None,
                         parts=self.parts and linear and tuple(p._over_runs(func, linear, False) for p in self.parts) or None, **self._parts_after(lambda res: res._over_runs(func, linear, False))) # A mean keeps the values by group (and a ratio its parts); other summaries do not
        if self.strata is not None and not linear:
            out._no_groups = 'a summary over runs is not kept by group; select the groups first, e.g. res.select(age=0).median()'
        if self.parts is not None and not linear:
            out._no_parts = 'a summary over runs of a ratio has no numerator and denominator to aggregate over a period; summarize or resample first, then take the summary over runs, e.g. res.resample("year").median()'
        return out.take(0) if len(groups) == 1 and _whole else out

    def quantiles(self, q=(0.025, 0.5, 0.975)):
        """
        Quantiles over the runs of each scenario, for a result across the runs of a MultiSim

        Args:
            q (list): the quantiles

        Returns a result with one row per quantile, e.g. `low, mid, high = res.quantiles()`. With several scenarios, there is
        a row for each quantile and scenario, the quantile first, so the same unpacking gives a result for each quantile
        with a row per scenario (`low.select(scenario='vaccine')`).
        """
        self._check_runs('quantiles()')
        q = np.atleast_1d(q).astype(float).tolist()
        groups = self.scenarios()
        values = np.stack([np.quantile(self.values[inds], q, axis=0) for inds in groups.values()], axis=1) # Quantile, scenario, time
        values = values.reshape((-1,) + values.shape[2:])
        rows = [dict(scenario=scenario, quantile=x) for x in q for scenario in groups]
        out = self.asnew(values=values, _shape=values.shape, runs=pd.DataFrame(rows), strata=None, _den_strata=None, parts=None, **self._parts_after(lambda res: res.quantiles(q)))
        if self.parts is not None:
            out._no_parts = 'quantiles of a ratio have no numerator and denominator to aggregate over a period; summarize or resample first, then take the quantiles, e.g. res.resample("year").quantiles()'
        if self.strata is not None:
            out._no_groups = 'quantiles are not kept by group; select the groups first, e.g. res.select(age=0).quantiles()'
        return out

    def __iter__(self):
        """ The values row by row; for the quantiles of several scenarios, a result for each quantile, with a row per scenario (so `low, mid, high = res.quantiles()` works with scenarios too) """
        runs = self.runs
        if runs is not None and 'quantile' in runs and runs['quantile'].nunique() > 1 and runs['scenario'].nunique() > 1:
            return iter([self.take(list(inds)) for inds in runs.groupby('quantile', sort=False).indices.values()])
        return super().__iter__()

    def median(self, *args, **kwargs):
        """ For a result across runs, the median over the runs of each scenario (as a result of one run, if there is one scenario); otherwise the median of the values

        Args:
            args (list): passed to `np.median()`, for a result not across runs
            kwargs (dict): passed to `np.median()`, for a result not across runs
        """
        if self.runs is None or args or kwargs:
            return np.median(self.values, *args, **kwargs)
        self._check_runs('median()')
        return self._over_runs(lambda arr: np.median(arr, axis=0))

    def mean(self, *args, **kwargs):
        """ For a result across runs, the mean over the runs of each scenario (as a result of one run, if there is one scenario); otherwise the mean of the values

        Args:
            args (list): passed to the mean of the values, for a result not across runs
            kwargs (dict): passed to the mean of the values, for a result not across runs
        """
        if self.runs is None or args or kwargs:
            return self.values.mean(*args, **kwargs)
        self._check_runs('mean()')
        return self._over_runs(lambda arr: arr.mean(axis=0), linear=True)

    def diff(self, baseline):
        """
        The difference of each other scenario from the baseline, run by run (the runs are paired by position), for a result across runs

        Args:
            baseline (str): the label of the baseline scenario

        Returns a dict of results across runs, one per scenario other than the baseline.
        """
        self._check_runs('diff()')
        groups = self.scenarios()
        if baseline not in groups:
            errormsg = f'No runs are labeled "{baseline}"; the labels are {list(groups)}'
            raise KeyError(errormsg)
        base = self.take(groups[baseline])
        out = sc.obj()
        for label,inds in groups.items():
            if label != baseline:
                if len(inds) != len(base.values):
                    errormsg = f'Cannot compare "{label}" with "{baseline}": they have {len(inds)} and {len(base.values)} runs'
                    raise ValueError(errormsg)
                other = self.take(inds)
                diff = other.asnew(values=other.values - base.values, label=f'{self.label}: difference from {baseline}', dests=None, by_edge=None, parts=None)
                if other.strata is not None: # A difference of ratios has no parts
                    diff.strata, diff._den_strata = (None, None) if other._den_strata is not None else (other.strata - base.strata, None)
                out[label] = diff
        return out

    def by(self, dim):
        """
        Split a stratified result by one dimension, summing over the rest; returns a 2D result with one column per level

        Args:
            dim (str): the dimension, e.g. 'age'; or, for the results of a treatment of several diseases or transitions, 'disease' or 'edge'

        For a result across runs, the columns come after the runs and time points, so `res.by('age').young` is a result across runs.
        For strains carried together (`ss.Strains(max_strains=2)`), the columns are the strains, and a person who carries several is in each,
        so the columns add up to more than the total; `select()` takes the sets of strains carried (e.g. `select(strain='A+B')`), each person once.
        """
        if dim in (self._by_delivery or {}): # Kept on its own (see fold_deliveries())
            return self._by_delivery[dim]
        levels, pick = self._axis(dim)
        if dim in self._run_cols().values():
            errormsg = f'Runs are not split by "{dim}": select them instead, e.g. res.select({dim}=...)'
            raise ValueError(errormsg)
        strat = next((strat for strat in self.strats or [] if strat.name == dim), None)
        if strat is None:
            values = np.stack([pick([level]).values for level in levels], axis=-1)
        else: # Adding up each level on its own, since picking it would keep every group, and there can be many levels
            keeps = [self._keep(strat, [level]) for level in levels]
            values = np.stack([self._total(*keep) for keep in keeps], axis=-1)
        columns = [str(level) for level in levels]
        carries = getattr(strat, 'carries', None)
        if carries is not None and self._den_strata is None: # Strains carried together: each strain's own, counting a person who carries several in each (a set is select(strain='A+B'))
            values = values @ carries[:, strat.base].astype(float)
            columns = [columns[j] for j in strat.base]
        if any(col in self.__dict__ or hasattr(type(self), col) or hasattr(np.ndarray, col) for col in columns): # A level named like an attribute of a result (e.g. "low") is qualified by its dimension
            columns = [f'{dim}_{col}' for col in columns]
        if strat is None:
            return self._like(values, columns=columns, runs=self.runs)
        out = self._like(values, columns=columns, runs=self.runs, timevec=self.group_timevec, _rows=self._row_times())
        out.split = (self, dim, out.values) # So it can still select groups of the other dimensions (see select()), while its values are these
        if carries is None:
            out.parts = self._group_parts(out, *zip(*keeps), columns=columns)
        return out

    def _init_groups(self, strats, dims, shape, group_ti=None, ratio=False):
        """
        Keep the values of each group as well as the total, for a result of a stratified model (see `select()` and `by()`)

        Args:
            strats (list): the stratifications of the sim
            dims (list): the names of those this result has
            shape (tuple): the number of rows (one per time point, or one every few steps: see `ss.solvers.group_rows()`) and of groups
            group_ti (array): the time point of each row, if there is not one per time point
            ratio (bool): whether the result is a ratio, which keeps its denominator by group too, so that selecting groups adds up each before dividing
        """
        self.strats = strats
        self.dims = dims
        self.strata = np.zeros(shape)
        self.group_ti = group_ti
        if ratio:
            self._den_strata = np.zeros(shape)
        return

    def _store_group(self, ti, vals, rows=None, flow=False):
        """ Keep the values by group at time point ti, if this result keeps them: in its row, where a flow is added up over the steps of the row, and anything else is as it is at its first time point (`rows` gives the row of each time point; see `ss.solvers.group_rows()`) """
        strata = self.strata
        if strata is None:
            return
        vals = vals*self._write_scale # In people, as agents: see people_scale()
        if rows is None:
            strata[ti] = vals
        elif flow:
            strata[rows[ti]] += vals
        elif ti == 0 or rows[ti] != rows[ti-1]:
            strata[rows[ti]] = vals
        return

    def set_groups(self, ti, vals, denominator=None):
        """
        Set the value at time point ti from values by group (one for each of `sim.groups`, e.g. from `sim.groups.count()`), and keep them, for a result made with `groups=True`

        The value is their total; or, given the denominator of each group, a ratio: the total of the values over the total of the
        denominators (e.g. the prevalence among everyone), with both kept, so that selecting groups adds up each before dividing.

        Args:
            ti (int): the time point
            vals (array): the value of each group (for a ratio, its numerator)
            denominator (array): for a ratio, the denominator of each group

        Examples:
            ```python
            # In a module written as code, in a sim stratified by sex and age
            def init_results(self):
                super().init_results()
                self.define_results(ss.Result('n_infected', groups=True), ss.Result('prevalence', scale=False, groups=True))

            def record_states(self):
                super().record_states()
                alive, infected = self.sim.groups.count(), self.sim.groups.count(self.infected)
                self.results.n_infected.set_groups(self.ti, infected)
                self.results.prevalence.set_groups(self.ti, infected, alive)

            sim.results.sis.prevalence.select(sex='female', age='15-24') # Women aged 15-24 infected, over all women aged 15-24
            ```
        """
        if self.strata is None:
            errormsg = f'The result "{self.name}" does not keep values by group: make it with ss.Result(..., groups=True), in a module of a sim'
            raise ValueError(errormsg)
        vals = np.asarray(vals, dtype=float)
        self.strata[ti] = vals
        if denominator is None:
            self[ti] = vals.sum()
        else:
            if self._den_strata is None:
                self._den_strata = np.zeros(self.strata.shape)
            denominator = np.asarray(denominator, dtype=float)
            self._den_strata[ti] = denominator
            total = denominator.sum()
            self[ti] = vals.sum()/total if total else 0.0
        return

    def _row_times(self):
        """ The time points and the start of each row of a result kept by group every few steps, for the results selected from it (see resample()) """
        return self._rows if self.group_ti is None else (self.timevec, self.group_ti)

    @property
    def group_timevec(self):
        """ The time points of the values by group: every one, or the end of every few steps (see `select()`) """
        return self.timevec if self.group_ti is None or self.timevec is None else self.timevec[self.group_ti]

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """ Arithmetic on results; the values by group are kept only where they can be: for a sum or difference of stratified results, or one scaled by a number """
        out = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if isinstance(out, Result) and out.strata is not None:
            stratified = [x for x in inputs if isinstance(x, Result) and x.strata is not None]
            numbers = [x for x in inputs if np.ndim(x) == 0]
            same = all(x.strata.shape == stratified[0].strata.shape for x in stratified)
            scaled = len(stratified) == 1 and len(numbers) == len(inputs) - 1 and (ufunc in [np.multiply, np.negative] or (ufunc in [np.divide, np.true_divide] and inputs[0] is stratified[0]))
            linear = scaled or (ufunc in [np.add, np.subtract] and len(stratified) == len(inputs))
            denoms = [x._den_strata for x in stratified if x._den_strata is not None]
            keep = method == '__call__' and not kwargs and same and linear and (scaled or not denoms) # Otherwise (e.g. a ratio of two results) the value of the whole is not the sum of the values by group, and a ratio keeps its denominator only when scaled by a number
            out.strata = getattr(ufunc, method)(*[x.strata if isinstance(x, Result) else x for x in inputs]) if keep else None
            if denoms:
                out._den_strata = denoms[0] if keep else None
        if isinstance(out, Result):
            self._derive_kind(out, ufunc, method, inputs, kwargs)
        return out

    @staticmethod
    def _derive_kind(out, ufunc, method, inputs, kwargs):
        """
        The kind of a result of arithmetic on results: one result over another is a ratio of the two (its parts: see `ss.RatioResult`), a result
        times or over a number keeps its kind and parts, and anything else keeps the kind of the first result, without parts (e.g. `1 - prevalence`,
        a ratio averaged over a period). A unit (of a rate) is kept only by adding or subtracting results of the same unit, or multiplying or dividing by 1
        """
        results = [x for x in inputs if isinstance(x, Result)]
        number = lambda x: not isinstance(x, Result) and np.ndim(x) == 0
        others = [x for x in inputs if not isinstance(x, Result)]
        call = method == '__call__' and not kwargs
        divide = ufunc in [np.divide, np.true_divide]
        src = results[0]
        kind, parts, per = src.kind, None, 1
        if call and divide and len(results) == 2:
            kind, parts = 'ratio', tuple(inputs)
            out._no_parts = None
        elif call and len(results) == 1 and all(number(x) for x in others) and (ufunc in [np.multiply, np.negative, np.positive] or (divide and inputs[0] is src)):
            parts = src.parts
            if parts is not None: # A ratio's factor, e.g. 1e5 for 1e5*res
                per = src._per*(-1 if ufunc is np.negative else 1/others[0] if divide else others[0] if others else 1)
        out._set_kind(kind)
        out.parts, out._per = parts, per
        same = ufunc in [np.add, np.subtract, np.negative, np.positive] or (len(results) == 1 and others and all(number(x) and x == 1 for x in others))
        out.unit = results[0].unit if same and len({x.unit for x in results}) == 1 else None
        return

    def convert(self, obj):
        """ As for any array, but always a plain result, whose kind is set by the arithmetic that made it (see `_derive_kind()`) """
        return self.asnew(self._arr(obj), cls=Result) if isinstance(obj, (np.ndarray, ss.internals.arrays.BaseArr)) else obj

    def _column(self, col):
        """ A 1D result for one column of a 2D result (`res.select(column='alpha')`, or `res['alpha']`); its values are a view, so modifying them modifies the 2D result

        Args:
            col (str/int): the column, by name or position
        """
        i = self._col_index(col)
        col = self.columns[i]
        label = sc.ifelse(self.label, self.name)
        res = Result(name=f'{self.name}_{col}', label=f'{label} ({col})', dtype=self.dtype, scale=self.scale,
                     auto_plot=self.auto_plot, module=self.module, timevec=self.timevec, kind=self.kind, summarize_by=self.summarize_by, unit=self.unit)
        res.values = self.values[..., i] # Set after creation, since _init_values() would copy
        res.low = self.low[..., i] if self.low is not None else None
        res.high = self.high[..., i] if self.high is not None else None
        res.runs = self.runs
        if self.parts is not None and all(part.columns == self.columns for part in self.parts): # A ratio split by group (see by()), whose parts are too
            res.parts = tuple(part._column(col) for part in self.parts)
        return res

    def _columns(self):
        """ A dict of 1D results, one per column, for a 2D result """
        return sc.obj({col:self._column(col) for col in self.columns})

    def _apply_scale(self, scale):
        """ Multiply the values by the population scale: a number, or an array with one entry per timestep

        Args:
            scale (float/array): the population scale
        """
        if self.in_people: # Written in people already: see people_scale()
            return self
        scale = np.asarray(scale)
        if self.strata is not None: # The values by group too
            self.strata = (self.strata.T*scale).T
        if scale.ndim == 1 and self.values.ndim == 2: # Scale each row of a 2D result
            scale = scale[:, None]
        self.values = self.values*scale
        return self

    def update(self, **kwargs):
        """ Set attributes of the result, and make its values if it has none yet

        Args:
            kwargs (dict): the attributes to update, by name (e.g. `res.update(label='New infections')`)
        """
        if 'shape' in kwargs: # Stored as _shape
            kwargs['_shape'] = kwargs.pop('shape')
        super().update(**kwargs)
        self._init_values()
        return self

    @property
    def key(self):
        """ The unique key of the result: <module>.<name>, e.g. "hiv.infection" """
        modulestr = f'{self.module}.' if self.module is not None else ''
        return modulestr + sc.ifelse(self.name, 'unnamed')

    @property
    def full_label(self):
        """ The full label of the result: <Module>: <label>, e.g. "HIV: New infections" """
        module = 'Sim' if self.module == 'sim' else self.module
        return f'{module}: {sc.ifelse(self.label, self.name)}'

    @staticmethod
    def _periods_sum(arr, starts, ends):
        """ The total of each period (along the first axis; the periods start at `starts` and end at `ends`, inclusive) """
        return np.add.reduceat(arr, starts, axis=0)

    @staticmethod
    def _periods_last(arr, starts, ends):
        """ The last value of each period """
        return arr[ends]

    @staticmethod
    def _periods_first(arr, starts, ends):
        """ The first value of each period: for a stock, the state at its start (see `resample()`) """
        return arr[starts]

    @staticmethod
    def _periods_mean(arr, starts, ends):
        """ The mean of each period, of the time points that have a value (a NaN is a time point with none, e.g. a mean birth weight on a step with no births); NaN if none do """
        arr = np.asarray(arr, dtype=float)
        has = ~np.isnan(arr)
        sums, counts = np.add.reduceat(np.where(has, arr, 0), starts, axis=0), np.add.reduceat(has, starts, axis=0)
        return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts>0)

    # How a result is summarized over time (and over each period, when resampled), by its summarize_by: a function of
    # the values (time first), and the first and last time point of each period, giving one row per period. A ratio
    # with a numerator and denominator (e.g. prevalence by group) is summarized by 'mean' as each part summed over the
    # period, then divided, rather than with this function. Others can be added, e.g. `ss.Result.summarizers['max'] = fn`.
    summarizers = dict(sum=_periods_sum, last=_periods_last, mean=_periods_mean, first=_periods_first)
    kinds = dict(flow='sum', stock='last', ratio='mean') # Each kind of result, and how it is summarized over time unless told otherwise

    @classmethod
    def _get_kind(cls, name, kind='auto'):
        """ The kind of a result: its class's (e.g. `ss.FlowResult`), else as given (None for none), else ('auto') from its name (`new_...` is a flow; `n_...`, `cum_...`, and `cumulative` are stocks; `prevalence` is a ratio), else None """
        if cls._kind != 'auto':
            if kind not in ['auto', cls._kind]:
                errormsg = f'{cls.__name__} "{name}" is a {cls._kind}, so it cannot be given kind={kind!r}; use ss.{str(kind).capitalize() if kind in cls.kinds else ""}Result() instead'
                raise ValueError(errormsg)
            return cls._kind
        if kind == 'auto':
            name = str(name)
            if 'new_' in name: # Not using startswith because msim results are prefixed with the module name
                kind = 'flow'
            elif name.startswith('n_') or '_n_' in name or cumulative(name):
                kind = 'stock'
            elif name.endswith('prevalence'):
                kind = 'ratio'
            else:
                kind = None
        if kind is not None and kind not in cls.kinds:
            errormsg = f'The kind of the result "{name}" must be "flow", "stock", "ratio", or None, not "{kind}"'
            raise ValueError(errormsg)
        return kind

    def _set_kind(self, kind, summarize_by='auto'):
        """ Set the kind, and with it how it is summarized """
        self.kind = kind
        self.summarize_by = self._get_summarize_by(self.name, summarize_by, kind)
        return self

    @classmethod
    def _get_summarize_by(cls, name, summarize_by='auto', kind=None):
        """ How a result is summarized over time: as given (None for not at all), or else ('auto') by its kind """
        if summarize_by == 'auto':
            summarize_by = cls.kinds.get(kind)
        if summarize_by is not None and summarize_by not in cls.summarizers:
            errormsg = f'Unrecognized summarize_by="{summarize_by}" for the result "{name}"; use {sc.strjoin([repr(k) for k in cls.summarizers], sep=", ")}, or None; for another, add it first, e.g. ss.Result.summarizers["max"] = lambda arr, starts, ends: np.maximum.reduceat(arr, starts, axis=0)'
            raise ValueError(errormsg)
        return summarize_by

    def summarize(self):
        """
        The result over the whole run, by its `summarize_by`: the total of a flow ('sum'), the final value of a stock ('last'),
        and for a ratio, its numerator aggregated by its kind over its denominator aggregated by its kind (a flow summed, anything
        else averaged over the run: so `infection/N` is the infections per person over the run); one for each run, for a result
        across runs (and with several scenarios, a dict of these by scenario, as `diff()` gives); and for a result by group
        (`res.by('age')`), a pandas Series labeled by group. A ratio without its parts (see `ss.RatioResult`) is the mean of its value at each step.
        """
        out = self._summarize()
        if self.columns is not None and self.runs is None and np.ndim(out) == 1 and len(out) == len(self.columns):
            out = pd.Series(out, index=self.columns, name=self.name)
        elif self.runs is not None and self.runs['scenario'].nunique() > 1:
            out = sc.obj({scenario:out[inds] for scenario,inds in self.scenarios().items()})
        return out

    def _has_parts(self):
        """ Whether it is a ratio with its parts (see `ss.RatioResult`), which `summarize()` and `resample()` aggregate each by its kind, then divide; raises for a ratio that lost them, rather than averaging it """
        if self.summarize_by != 'mean' or self.kind != 'ratio':
            return False
        if self._no_parts or (self.parts is not None and any(np.shape(part.values) != np.shape(self.values) for part in self.parts)):
            errormsg = f'"{self.name}" cannot be summarized or resampled over time: {self._no_parts or "its numerator and denominator do not match its values"}; or give summarize_by= to say how'
            raise ValueError(errormsg)
        return self.parts is not None

    def _ratio(self, agg):
        """ A ratio from its parts, each aggregated over each period by its kind (as `agg(values, how)` gives): a flow summed, anything else (e.g. a stock as a denominator) averaged """
        num, den = [agg(np.asarray(part.values, dtype=float), 'sum' if part.kind == 'flow' else 'mean') for part in self.parts]
        return self._per*np.divide(num, den, out=np.zeros(np.shape(num)), where=den!=0)

    def _summarize(self):
        """ The summary of `summarize()`, unlabeled """
        if self.summarize_by is None:
            errormsg = f'"{self.name}" is not summarized over time: it has no kind (make it with ss.FlowResult, ss.StockResult, or ss.RatioResult), or summarize_by=None'
            raise ValueError(errormsg)
        t = self.t_axis
        n = np.shape(self.values)[t]
        whole = lambda arr, how: self.summarizers[how](np.moveaxis(arr, t, 0), np.array([0]), np.array([n-1]))[0] # Over the whole run
        if self._has_parts():
            return self._ratio(whole)[()]
        return whole(np.asarray(self.values), self.summarize_by)

    @property
    def cum(self):
        """ The cumulative total of a flow over time, e.g. `sim.results.sir.infection.cum` (a stock; computed when asked for) """
        if self.kind != 'flow':
            errormsg = f'Only a flow has a cumulative total, and "{self.name}" is of kind {self.kind!r}'
            raise ValueError(errormsg)
        t = self.t_axis
        values = np.cumsum(self.values, axis=t)
        label = sc.ifelse(self.label, self.name)
        out = self.asnew(values=values, _shape=values.shape, name=f'{self.name}.cum', label=f'Cumulative {label}', low=None, high=None, auto_plot=False, cls=Result, **self._parts_after(lambda res: res.cum))._set_kind('stock')
        if self.strata is not None: # Over the rows of the values by group, which for a flow are totals over each row
            out.strata = np.cumsum(self.strata, axis=t)
        return out

    def periods(self, new_unit, _timevec=None):
        """
        Which period of a longer time unit each time point is in; see `resample()`

        Returns the period of each time point (a non-decreasing array of integers from 0); for calendar
        months and years, the date each period starts (the first day of its month or year; else None);
        and whether each period is whole, i.e. its steps cover it (to within half a step).

        Args:
            new_unit (str/dur): the new unit; see `resample()`
            _timevec (array): the time points, if not the result's own
        """
        tv = sc.ifelse(_timevec, self.timevec)
        if tv is None:
            raise ValueError(f'Cannot resample "{self.name}": it has no time vector')
        dated = len(tv) > 0 and not sc.isnumber(tv[0])
        if isinstance(new_unit, str) and new_unit in ['month', 'year'] and dated: # Calendar months and years
            idx = pd.DatetimeIndex(tv) # A time point is in the period that its step starts in, so 1 January is in its own year, as for data
            key = np.asarray(idx.year*12 + idx.month - 1 if new_unit == 'month' else idx.year)
            keys, bins = np.unique(key, return_inverse=True)
            calendar = lambda k: pd.to_datetime(dict(year=k//12, month=k%12 + 1, day=1) if new_unit == 'month' else dict(year=k, month=1, day=1))
            starts = calendar(keys)
            widths = np.asarray((calendar(keys + 1) - starts)/pd.Timedelta(days=1), dtype=float) # The days in each month or year
            step = np.median(np.diff(idx)/pd.Timedelta(days=1)) if len(idx) > 1 else widths[0]
            return bins, starts, np.bincount(bins)*step > widths - 0.5*step
        if isinstance(new_unit, str) and new_unit in ['day', 'week', 'month', 'year']:
            new_unit = getattr(ss, new_unit + 's')(1)
        if not isinstance(new_unit, ss.Duration):
            errormsg = f'Cannot resample to {new_unit!r}; use "day", "week", "month", "year", or a duration, e.g. ss.weeks(2)'
            raise (ValueError if isinstance(new_unit, str) else TypeError)(errormsg)
        if dated and new_unit.base in ['days', 'weeks']: # Periods of a fixed number of days from the start
            idx = pd.DatetimeIndex(tv)
            t = np.asarray((idx - idx[0])/pd.Timedelta(days=1), dtype=float)
            width = new_unit.days
        else: # In years, which for dates follow the calendar (e.g. a leap year)
            t = np.asarray(tv.years, dtype=float) if hasattr(tv, 'years') else np.asarray(tv, dtype=float)
            t = t - t[0]
            width = new_unit.years if hasattr(tv, 'years') else float(new_unit)
        step = np.median(np.diff(t)) if len(t) > 1 else width
        eps = 0.5*min(step, width)/width # Times that are the same up to rounding (e.g. 83.9999999 days from 12 weeks) are the same time point
        bins = np.floor(t/width + eps).astype(int) # A period includes its start and not its end, as for data: a flow at a time point is over the step that starts there
        return bins, None, np.bincount(bins)*step > width - 0.5*step

    def resample(self, new_unit=None, summarize_by=None, use_years=False):
        """
        Resample the result to a longer time unit, by its `summarize_by` (which by default follows its kind)

        A flow is summed over each period, a stock takes its value at the start of each
        period (a cumulative total, e.g. `res.infection.cum`, its value at the end), and a ratio is its numerator
        aggregated by its kind over its denominator aggregated by its kind, as over the groups (a flow summed, anything else
        averaged over the period: so `1e5*infection/N` resampled to years is infections per 100,000 people per year, whatever the step).
        A ratio without its parts (see `ss.RatioResult`) is averaged over each period. Periods start at the sim's start and include their
        start, as for data, as each time point holds the step that starts there; calendar months and years
        are used instead for a sim with dates. Each period is labeled by its start: for calendar months and years,
        the first day of the month or year (so a year of weekly steps is labeled 1 January, not the first week
        of the year), or the start of the run if later; otherwise its first time point.
        Only whole periods are kept: a monthly run from 2000 to 2020 has 20 years, as its last step (from 2020)
        is one month of 2020, while a yearly one has 21 (unless no period is whole, when all are kept).
        The values by group (`select()` and `by()`) are resampled too, except those of a ratio without its parts,
        whose mean over a period is not a ratio of its groups' means: select its groups first (`res.select(age=0).resample('year')`).

        Args:
            new_unit (str/dur): the new unit: 'day', 'week', 'month', 'year', or a duration, e.g. `ss.weeks(2)`
            summarize_by (str): resample this way instead of by the result's kind, e.g. 'mean' to average a stock over each period
            use_years (bool): label the periods by their year (as integers)

        Returns:
            Result: a new Result with resampled values

        Examples:
            ```python
            res = sim.results.sir
            res.infection.resample('week') # Weekly totals
            res.I.resample('week') # The number infected at the start of each week
            ```
        """
        if new_unit is None:
            raise ValueError('new_unit must be specified, e.g. "week", "month", "year", or ss.weeks(2)')

        how = self._get_summarize_by(self.name, sc.ifelse(summarize_by, self.summarize_by), self.kind)
        if how is None:
            errormsg = f'Cannot resample "{self.name}": it has no kind (make it with ss.FlowResult, ss.StockResult, or ss.RatioResult), or summarize_by=None; or give summarize_by=, e.g. "mean"'
            raise ValueError(errormsg)
        if how == 'last' and self.kind == 'stock' and not cumulative(self.name): # The state at the start of each period, as at each time point
            how = 'first'
        t = self.t_axis
        rows = self._rows
        bins, period_starts, whole = self.periods(new_unit, _timevec=None if rows is None else rows[0])
        starts = np.flatnonzero(np.diff(bins, prepend=-1)) # The first time point of each period
        ends = np.append(starts[1:], len(bins)) - 1 # And the last
        keep = slice(None)
        if whole.any(): # Only whole periods, leaving out a part at either end, e.g. 20 years for a monthly run from 2000 to 2020, whose last step (from 2020) is one month of 2020
            whole_inds = np.flatnonzero(whole)
            keep = slice(whole_inds[0], whole_inds[-1] + 1)
            starts, ends = starts[keep], ends[keep]
            if period_starts is not None:
                period_starts = period_starts[keep]
        group_ti = self.group_ti if rows is None else rows[1]
        whole_rows = group_ti is None or np.isin(np.append(starts, ends[-1] + 1), np.append(group_ti, len(bins))).all() # Whether each period kept is whole rows of the values by group
        if rows is not None: # Its time points are the starts of the rows
            if not whole_rows:
                errormsg = (f'Cannot resample "{self.name}" to {new_unit!r}: it was selected from values by group kept every few steps (see sim.notes), whose rows are not whole periods; '
                            f'resample the total instead, or keep the result by group more often, e.g. with group_results=[{self.name!r}]')
                raise ValueError(errormsg)
            starts, ends = np.searchsorted(group_ti, starts), np.searchsorted(group_ti, ends + 1) - 1

        def agg(arr, how, starts=starts, ends=ends):
            """ An array with time on axis t, over each period; a run axis or columns come along """
            return None if arr is None else np.moveaxis(self.summarizers[how](np.moveaxis(np.asarray(arr), t, 0)[:ends[-1]+1], starts, ends), 0, t)

        strata, denom, group_ti = self.strata, self._den_strata, self.group_ti
        agg_g = agg # For the values by group
        _no_groups = None
        if strata is not None and group_ti is not None: # The values by group are kept every few steps: each row goes into the period its first time point is in
            g_bins = bins[group_ti]
            g_starts = np.flatnonzero(np.diff(g_bins, prepend=-1))
            g_ends = np.append(g_starts[1:], len(g_bins)) - 1
            g_keep = np.isin(g_bins[g_starts], np.arange(len(whole))[keep])
            g_starts, g_ends = g_starts[g_keep], g_ends[g_keep]
            agg_g = lambda arr, how: agg(arr, how, g_starts, g_ends)
            if not whole_rows:
                _no_groups = f'it is kept by group every few steps (see sim.notes), whose rows are not whole periods of {new_unit!r}'
                strata = denom = None
        parts = None
        if summarize_by is None and self._has_parts(): # A ratio, from its parts aggregated each by its kind
            values = self._ratio(agg)
            low = high = None
            hows = ['sum' if part.kind == 'flow' else 'mean' for part in self.parts]
            new_strata, new_denom = agg_g(strata, hows[0]), agg_g(denom, hows[1])
            parts = [(part, agg(part.values, h)) for part,h in zip(self.parts, hows)]
        else: # Anything else by its own way
            values, low, high = agg(self.values, how), agg(self.low, how), agg(self.high, how)
            new_strata, new_denom = agg_g(strata, how), None
            if how == 'mean' and denom is not None: # The mean of a ratio is not a ratio of the groups' means, so its groups are selected before resampling
                _no_groups = 'it is a ratio without its numerator and denominator, whose mean over each period is not a ratio of the means of its groups; select the groups first, e.g. res.select(age=0).resample("year")'
                strata = None
        timevec = self.timevec[starts]
        if period_starts is not None: # The calendar start of each period, or the start of the run
            first = pd.Timestamp(self.timevec[0])
            timevec = ss.DateArray([ss.date(max(start, first)) for start in period_starts])
        if use_years: # Labeled by the calendar year each period covers
            years = np.asarray(timevec.years if hasattr(timevec, 'years') else timevec, dtype=float)
            timevec = np.floor(years + 1e-9).astype(int)
        out = self.asnew(values=values, low=low, high=high, timevec=timevec, summarize_by=self.summarize_by, _shape=values.shape, **self._parts_after(lambda res: res.resample(new_unit, summarize_by, use_years)))
        out.group_ti = out._rows = None # Its values by group, if any, are at its own time points
        out.parts = parts and tuple(part._like(vals, timevec=timevec) for part,vals in parts)
        out.use_years = use_years # Its times are years, which to_df() keeps (see _convert_timevec())
        if strata is not None:
            out.strata, out._den_strata = new_strata, new_denom
        elif _no_groups:
            out.strata = out._den_strata = None
            out._no_groups = _no_groups
        return out

    def to_series(self, set_name=False, resample=None, sep='_', **kwargs):
        """
        The result as a pandas Series, with the time points as the index

        Args:
            set_name (bool): whether to name the series after the result
            resample (str): if provided, resample the data to this unit first (see `resample()`), e.g. 'year'
            sep (str): the separator between the name and column in each column of a 2D result
            kwargs (dict): passed to `resample()`

        For a 2D result, return a dataframe with one column per result column, e.g. `infection_alpha`.
        """
        res = self.resample(new_unit=resample, **kwargs) if resample is not None else self
        timevec = res._convert_timevec()
        if res.columns is not None:
            return pd.DataFrame(res.values, index=timevec, columns=[f'{res.name}{sep}{col}' for col in res.columns])
        return pd.Series(res.values, index=timevec, name=res.name if set_name else None)

    def _convert_timevec(self, force=False):
        """ The time points as a table shows them: dates for a sim with a calendar (including numbers that are calendar years), numbers for elapsed time or for periods labeled by year (`use_years`); `force` makes them dates whatever they are """
        if self.timevec is None:
            return None
        if self.use_years and not force: # Resampled with use_years=True: the periods are labeled by their year
            return np.asarray(self.timevec)
        if not self.has_dates or force:
            if not force and len(self.timevec) and sc.isnumber(self.timevec[0]) and not ss.internals.time.assume_cal_year(self.timevec[0]): # Elapsed time (e.g. from year 0), not calendar years, so there are no dates to give
                return np.asarray(self.timevec)
            return ss.DateArray([ss.date(t) for t in self.timevec])
        return self.timevec

    def to_df(self, sep='_', col_names='vlh', bounds=True, resample=None, set_date_index=False, quantiles=None, **kwargs):
        """
        The result as a dataframe, with columns for the time, value, and (if it has them) low and high bounds

        For a result across runs, a long dataframe instead: one row per run and time point (columns `run`,
        `scenario`, any parameters swept, `time`, and `value`), or with `quantiles=`, one row per scenario,
        quantile, and time point (columns `scenario`, `time`, `quantile`, and `value`).

        Args:
            sep (str): separator for the column names
            col_names (str or None): the names of the columns: 'vlh' (default) for `value`, `low`, and `high`; None for the name of the result (e.g. `infection` and `infection_low`); or another name to use instead
            bounds (bool): include the low and high bounds, if the result has them
            resample (str): if provided, resample the data to this unit first (see `resample()`), e.g. 'year'
            set_date_index (bool): if True, use the times as the index
            quantiles (list): for a result across runs, the quantiles over the runs of each scenario
            kwargs (dict): passed to `resample()`, if `resample` is given

        For a 2D result, there is one set of dataframe columns per result column, e.g. `alpha` and `alpha_low`
        (or `infection_alpha` and `infection_alpha_low` if `col_names='infection'`).
        """
        res = self.resample(new_unit=resample, **kwargs) if resample is not None else self
        if res.runs is not None and quantiles is not None:
            res = res.quantiles(quantiles)
        parts = res._columns() if res.columns is not None else {None:res}

        # Across runs: one row per run (or quantile) and time point
        if res.runs is not None:
            rows = []
            for col,part in parts.items():
                head = part.runs.copy()
                quantiles = head.pop('quantile') if 'quantile' in head else None
                if quantiles is None:
                    head.insert(0, 'run', np.arange(len(head)))
                n, npts = np.shape(part.values)
                df = head.iloc[np.repeat(np.arange(n), npts)].reset_index(drop=True)
                if col is not None:
                    df['column'] = col
                df['time'] = np.tile(np.asarray(part.timevec), n)
                if quantiles is not None:
                    df['quantile'] = np.repeat(quantiles.values, npts)
                df['value'] = np.ravel(part.values)
                rows.append(df)
            return sc.dataframe(pd.concat(rows, ignore_index=True))

        if res.timevec is None and set_date_index:
            raise ValueError('Cannot convert to dataframe with date index: timevec is not set')
        timevec = res._convert_timevec()
        data = {} if set_date_index else dict(time=timevec)
        stem = sc.ifelse(col_names, res.name)
        for col,part in parts.items():
            name = stem if col is None else col if stem == 'vlh' else f'{stem}{sep}{col}'
            valcol, prefix = ('value', '') if name == 'vlh' else (name, name + sep)
            data[valcol] = part.values
            if bounds:
                data |= {f'{prefix}{key}':part[key] for key in ['low', 'high'] if part[key] is not None}
        df = sc.dataframe(data, index=timevec) if set_date_index else sc.dataframe(data)
        if res.unit is not None: # The unit of time a rate is per (see ss.Result)
            df.attrs['unit'] = res.unit
        return df

    def plot(self, fig=None, ax=None, label=None, lines=False, log=False, **kwargs):
        """
        Plot the result, with one line per column for a 2D result

        For a result across runs, plot the median and a 95% interval of each scenario, or every run if `lines=True`;
        for quantiles, the middle one and the interval between the outer ones.

        Args:
            fig (Figure): if provided, plot into this figure's current axes (made if it has none)
            ax (Axes): if provided, plot into these axes
            label (str): the label of the line (shown in a legend, if given)
            lines (bool): for a result across runs, plot every run instead of the median and interval
            log (bool): if True, use a log scale for the y axis
            kwargs (dict): known arguments (e.g. figsize, color, lw, font, plot_kw, do_show, or filename) split between the plotting dicts; see `ss.plot_args()`

        Returns the figure, unless it is shown in Jupyter (see `ss.return_fig()`). A figure or axes given are the caller's,
        so the figure is not shown (unless `do_show=True`), and other results can be plotted into it.

        Examples:
            ```python
            sim = ss.Sim(diseases='sis', networks='random').run()
            sim.results.sis.prevalence.plot(color='k')

            # Two results on the same axes, saved to a file
            fig = sim.results.sis.I.plot(label='Infectious', do_show=False)
            sim.results.sis.S.plot(fig=fig, label='Susceptible', log=True, filename='sis.png')
            ```
        """
        kw = ss.plot_args(kwargs, alpha=0.8)
        given = fig is not None or ax is not None
        with ss.style(**kw.style):
            ax = get_ax(fig, ax, kw)
            if self._draw(ax, kw, label=label, lines=lines, floor=False) or label:
                ax.legend(**kw.legend)
            log_scale(ax) if log else self._floor(ax) # Otherwise, not negative if the result isn't
            ax.set_title(self.full_label)
            ax.set_xlabel('Time')
        return ss.return_fig(ax.figure, given=given, **kw.return_fig)

    def map(self, t=None, animate=False, shapes=None, names=None, cmap='Reds', vmin=0, vmax=None, n=None, fps=8, ax=None, **kwargs):
        """
        Draw the result on a map of its places: its summary over the run (as `summarize()` gives it), at given times, at several, or as an animation

        The result needs to be stratified by place, with a geography (`sir.stratify(patch=ss.geo.geography(...))`).
        Each place is drawn as its shape, if the geography has one, or else as a point sized by its population, and colored
        by the result there. Since places differ in size, a fraction (e.g. `prevalence`) usually shows the spread better than a count.

        Args:
            t (date/list): the time (or times) to draw, e.g. `'2025-03-01'`; by default, one map of the summary of each place over the run (the total of a flow, the mean of a ratio, the final value of a stock)
            animate (bool): draw an animation instead; in a notebook it is shown with controls to play it, and otherwise returned (a Matplotlib `FuncAnimation`)
            shapes (bool): whether to draw shapes (see `ss.geo.geography.plot()`)
            names (bool): whether to label the places by name (by default, on a single map with 15 places or fewer)
            cmap (str): the colormap
            vmin (float): the value at the bottom of the color scale
            vmax (float): the value at the top of the color scale (by default, the largest value drawn)
            n (int): the number of times to draw, evenly across the period when anything happens, instead of the summary (e.g. `n=6`); for an animation, 60 frames by default
            fps (int): for an animation, the frames per second
            ax (Axes): for a single map or an animation, draw into these axes
            kwargs (dict): passed to `ss.plot_args()`, e.g. `figsize`, or `filename` to save it (for an animation, e.g. 'spread.gif' or 'spread.mp4', which needs ffmpeg)

        Examples:
            ```python
            towns = ss.geo.geography(names=['a', 'b', 'c'], populations=[50_000, 30_000, 20_000], x=[0, 0, 40], y=[0, 30, 0])
            S, I, R = ss.states(3)
            sir = ss.Disease(S >> I @ 0.3*I, I >> R @ ss.days(10), init_n=dict(I=ss.by(patch=[10, 0, 0])))
            sir.stratify(patch=ss.levels(towns, mobility=ss.geo.gravity(away=0.01)))
            sim = ss.Sim(sir, start='2025-01-01', stop='2025-07-01').run()
            sim.results.sir.prevalence.map() # The mean prevalence in each town over the run
            sim.results.sir.prevalence.map(n=6) # Six maps, from the start of the outbreak to its end
            sim.results.sir.prevalence.map(animate=True, filename='spread.gif') # As an animation, saved to a file
            ```
        """
        return ss.geo.draw_map(self, t=t, animate=animate, shapes=shapes, names=names, cmap=cmap, vmin=vmin, vmax=vmax, n=n, fps=fps, ax=ax, **kwargs)

    def _draw(self, ax, kw, label=None, lines=False, floor=True, colors=None):
        """
        Draw the result into axes, for `plot()` and `ss.Results.plot()`, with the arguments from `ss.plot_args()`; returns whether it drew several lines that need a legend

        For a result across runs, `colors` gives the color of each scenario, so that each has the same color in every axes, even those of a
        result that only some of them have (see `ss.Results.plot()`); otherwise each scenario takes the next color of the axes.
        """
        if self.timevec is None:
            errormsg = f'Cannot figure out how to plot {self}: no time data associated with it'
            raise ValueError(errormsg)
        sc.commaticks(ax)
        if self.columns is not None: # One line (or interval) per column
            for col,res in self._columns().items():
                res._draw(ax, kw, label=f'{col} ({label})' if label else col, lines=lines, floor=False)
            self._floor(ax)
            return True
        if self.runs is None: # One run, with its bounds if it has them
            if self.low is not None and self.high is not None:
                ax.fill_between(self.timevec, self.low, self.high, **sc.mergedicts(dict(alpha=0.1), kw.fill))
            ax.plot(self.timevec, self.values, **sc.mergedicts(kw.plot, dict(label=label)))
            groups = {}
        else: # Across runs
            res = self if lines or self.is_quantiles else self.quantiles()
            groups = res.scenarios()
        named = len(groups) > 1 or len(colors or {}) > 1 # Scenarios among several are labeled by their names
        for scenario,inds in groups.items():
            plot_kw = sc.mergedicts(kw.plot, dict(label=scenario if named else label))
            if colors and scenario in colors and not {'color', 'c'} & set(plot_kw):
                plot_kw['color'] = colors[scenario]
            if res.is_quantiles: # The middle quantile, and the interval between the outer ones
                q = res.runs['quantile'].to_numpy()[inds]
                vals = res.values[inds]
                line, = ax.plot(res.timevec, vals[np.argmin(np.abs(q - 0.5))], **plot_kw)
                if len(inds) > 1:
                    ax.fill_between(res.timevec, vals[np.argmin(q)], vals[np.argmax(q)], **sc.mergedicts(dict(alpha=0.3), kw.fill, dict(color=line.get_color())))
            else: # Every run, in one color for each scenario: the first run's, which takes one color of the axes, however many runs there are
                vals = res.values[inds]
                first, = ax.plot(res.timevec, vals[0], **sc.mergedicts(plot_kw, dict(alpha=0.3, lw=1)))
                if len(vals) > 1:
                    rest = {k:v for k,v in plot_kw.items() if k != 'c'}
                    ax.plot(res.timevec, vals[1:].T, **sc.mergedicts(rest, dict(alpha=0.3, lw=1, label=None, color=first.get_color())))
        if floor:
            self._floor(ax)
        return named

    def _floor(self, ax):
        """ Don't let the axis go negative if the results don't; only once all lines are drawn, since setting a limit stops the axis growing to fit later lines """
        if (self.values.min() >= 0) and (ax.get_ylim()[0] < 0):
            ax.set_ylim(bottom=0)
        return


class FlowResult(Result):
    """
    A flow: a number of events in each step, e.g. new infections or doses given

    Over a period (`resample()`, `summarize()`) it is summed; it has a cumulative total, `res.cum`. It is scaled by the
    people each agent stands for. Takes the arguments of `ss.Result`.

    Example:
        ```python
        self.define_results(ss.FlowResult('doses', label='Doses given'))
        ```
    """
    _kind = 'flow'


class StockResult(Result):
    """
    A stock: a quantity at each time point, e.g. the number infected or on treatment

    Over a period, it is its value at the start of the period (`resample()`), and over the run, its last value (`summarize()`). It is
    scaled by the people each agent stands for. Takes the arguments of `ss.Result`.

    Example:
        ```python
        self.define_results(ss.StockResult('on_art', label='Number on ART'))
        ```
    """
    _kind = 'stock'


class RatioResult(Result):
    """
    A ratio: one quantity over another, e.g. prevalence, incidence per 100,000, or a delivery's coverage

    With its parts, the numerator and denominator, it is the same over a period as at each step: over a period (`resample()`,
    `summarize()`), and over groups (`select()`, `by()`), each part is aggregated by its kind (a flow summed, anything else, e.g. a
    stock, averaged over the period), then one is divided by the other, so infections over the number alive resampled to years is
    infections per person per year, whatever the step. Without them it is averaged over each period, which is right for a rate (give
    `unit=`) or a mean (e.g. the mean number of partners). It is not scaled by the people each agent stands for. `1e5*res` is per 100,000.
    `ss.Result(kind='ratio')` is the same, without parts.

    Args:
        numerator (Result): a result, e.g. a flow of infections
        denominator (Result): likewise, e.g. a stock of people
        args (list): passed to `ss.Result`
        kwargs (dict): passed to `ss.Result`

    Example:
        ```python
        res = self.results
        self.define_results(ss.RatioResult('preterm_rate', numerator=res.preterm, denominator=res.birth, label='Preterm birth rate'))
        ```
    """
    _kind = 'ratio'

    def __init__(self, *args, numerator=None, denominator=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (numerator is None) != (denominator is None):
            errormsg = f'ss.RatioResult "{self.name}" needs both numerator= and denominator=, or neither'
            raise ValueError(errormsg)
        if numerator is not None and not (isinstance(numerator, Result) and isinstance(denominator, Result)):
            errormsg = f'numerator= and denominator= of ss.RatioResult "{self.name}" are results, each with its kind (e.g. a flow of infections over a stock of people), so that over a period each is aggregated by its kind; not {type(numerator).__name__} and {type(denominator).__name__}'
            raise TypeError(errormsg)
        self.parts = None if numerator is None else (numerator, denominator)
        return


def group_sum(arr, keep):
    """ The sum over some groups (the last axis of `arr`, those `keep` is True for), as a product with the mask rather than by taking them out first, which copies them """
    arr = np.asarray(arr)
    if arr.dtype.kind != 'f': # Whole numbers stay whole
        return arr[..., keep].sum(axis=-1)
    return arr @ np.asarray(keep, dtype=arr.dtype)


def fold_deliveries(sim):
    """
    Once the run is done, the results by group over the model's own groups, plus each dimension a delivery adds (`has_`, `offered_`, `ever_`)
    on its own (e.g. infections by `has_vaccine`), rather than crossed with every group, unless `ss.Sim(cross_deliveries=True)`; undone by `unfold_deliveries()`
    """
    folding = delivery_fold(sim)
    if folding is None:
        return
    fold, new, names = folding
    strats = sim.groups.strats
    for res in [r for r in sim.results.flatten().values() if isinstance(r, Result) and r.strata is not None and r.strats is strats]:
        res._unfold = (res.strats, res.dims, res.strata.shape, res._den_strata is not None)
        res._by_delivery = {name:res.by(name) for name in names if name in (res.dims or names)} or None
        for col in (res._by_delivery or {}).values():
            col.split = None # Not kept with every group
        res.strata, res._den_strata = fold(res.strata), fold(res._den_strata)
        res.strats, res.dims = new, res.dims and [n for n in res.dims if n not in names]
    return


def delivery_fold(sim):
    """ For `fold_deliveries()`: a function that adds up values by group (along the last axis) over the dimensions deliveries add, the model's own stratifications, and the names of those added; None if there are none, or they are kept crossed """
    strats = sim.groups.strats
    deliv = [d for d,s in enumerate(strats) if s.owner is not None and getattr(s, 'stages_of', None) is None]
    if not deliv or sim.pars.cross_deliveries:
        return None
    own = [d for d in range(len(strats)) if d not in deliv]
    coords, index = np.unique(np.asarray(strats[0].sim_coords)[:, own], axis=0, return_inverse=True) # The model's own groups, in the order of the grid
    order = np.argsort(index, kind='stable')
    starts = np.searchsorted(index[order], np.arange(len(coords)))
    new = [sc.cp(strats[d]) for d in own]
    for s in new:
        s.sim_coords = coords
    fold = lambda arr: arr if arr is None or np.shape(arr)[-1] != len(index) else np.add.reduceat(np.asarray(arr)[..., order], starts, axis=-1) # Not those by a derived stratification, which has groups of its own
    return fold, new, [strats[d].name for d in deliv]


def unfold_deliveries(sim):
    """ For a restart: the results by group crossed with every dimension again, empty, for the run to fill (see `fold_deliveries()`) """
    for res in sim.results.flatten().values():
        if isinstance(res, Result) and res._unfold is not None:
            res.strats, res.dims, shape, ratio = res._unfold
            res.strata, res._den_strata = np.zeros(shape), np.zeros(shape) if ratio else None
            res._unfold = res._by_delivery = None
    return


def cumulative(name):
    """ Whether a stock is a cumulative total (`res.infection.cum`, or named `cum_...` or `cumulative`), which counts the steps up to and including its own, so is resampled by its value at the end of each period """
    name = str(name)
    return name.endswith('.cum') or 'cum_' in name or 'cumulative' in name


def period_totals(times):
    """ What the totals of a flow over the periods of its data are, for the titles of plots: e.g. 'weekly totals, as in the data' """
    days = np.median(np.diff([float(t) for t in times]))*365.25 if isinstance(times[0], ss.date) else None # Dates are in years
    names = {1:'daily', 7:'weekly', 14:'fortnightly', 30.4:'monthly', 365.25:'yearly'}
    name = next((name for length,name in names.items() if days is not None and abs(days/length - 1) < 0.1), None)
    return f'{name} totals, as in the data' if name else 'totals over each period of the data'


def resamplable(res, kwargs=None):
    """ Whether a result can be resampled as part of all the results: not if it is not summarized over time and no `summarize_by=` is given """
    return not (isinstance(res, Result) and res.summarize_by is None and (kwargs or {}).get('summarize_by') is None)


class Results(ss.ndict):
    """ The results of a module (or of the sim, whose results also hold each module's), by name; a result can be found however it is spelled (see `find()`)

    Args:
        module (Module/str): the module the results belong to, or its name
        args (list): passed to `ss.ndict`
        kwargs (dict): passed to `ss.ndict`
    """
    __slots__ = ('_module', '_implicit', '_given_to', '_default', '_origin')

    def __new__(cls, *args, **kwargs):
        """
        Set attributes here, not in __init__(), so that __getattr__() can always read them, even during a copy
        """
        self = super().__new__(cls, *args, **kwargs)
        self.setattribute('_module', None)   # The name of the module the results belong to
        self.setattribute('_implicit', None) # The sim's one disease: see matches()
        self.setattribute('_given_to', None) # The sim's name for a module given to it: see _given_msg()
        self.setattribute('_default', None)  # The default name of the module (e.g. 'sir'), by which the sim's results also find them: see by_default()
        self.setattribute('_origin', None)   # Where the module's name came from, for messages (see ss.Module.name_origin())
        return self

    def __init__(self, module=None, *args, **kwargs):
        if module is not None and not isinstance(module, str):
            module = sc.ifelse(getattr(module, 'label', None), getattr(module, 'name', None), module.__class__.__name__)
        self.setattribute('_module', module)
        super().__init__(type=Result, *args, **kwargs)
        return

    def __repr__(self, indent=4, head_col=None, key_col=None, **kwargs): # kwargs are not used, but are needed for disp() to work
        """ Each result on a line of its own, numbered; `head_col` and `key_col` color the heading and the keys """
        color = lambda col, text: sc.colorize(col, text, output=True) if col else text
        format_key = lambda k: color(key_col, k)
        string = color(head_col, f'Results({self._module})') + '\n'
        for i,key,res in self.enumitems():
            if key == 'timevec':
                entry = f'array(start={res[0]}, stop={res[-1]})'
            elif isinstance(res, Result):
                entry = res.to_str(label=False)
            else:
                entry = f'{res}'

            if '\n' in entry: # Check if the string is multi-line
                lines = entry.splitlines()
                entry = f'{i}. {format_key(key)}: {lines[0]}\n'
                entry += '\n'.join(' '*indent + f'{i}.' + line for line in lines[1:])
                string += entry + '\n'
            else:
                string += f'{i}. {format_key(key)}: {entry}\n'
        return string.rstrip()

    def __str__(self, indent=4, head_col='cyan', key_col='green'):
        return self.__repr__(indent=indent, head_col=head_col, key_col=key_col)

    def disp(self, *args, **kwargs):
        """ Print the results in full

        Args:
            args (list): passed to `str()` of the `ss.ndict`
            kwargs (dict): passed to `str()` of the `ss.ndict`
        """
        print(super().__str__(*args, **kwargs))
        return

    def matches(self, name):
        """
        The results a name could be, by their names in `to_df()`: those that have this name in full (`seir.I`, `seir_I`, or a column, `sis_infection_alpha`), else those of the sim's one disease, else those of any module; see `find()`

        Across the runs of a MultiSim, the sim's one disease is each sim's, even if their names differ (see `ss.run.MultiResults.from_sims()`).

        Args:
            name (str): the name, in any case
        """
        spelled = name.replace('.', '_')
        def same(entries, field):
            """ The entries whose name (field 'full' or 'short') is the name given: exactly, else in any case """
            names = [(getattr(e, field).replace('.', '_'), e) for e in entries]
            return {e.full:e.result for n,e in names if n == spelled} or {e.full:e.result for n,e in names if n.lower() == spelled.lower()}

        entries = list(spellings(self))
        implicit = self._implicit
        found = same(entries, 'full')
        if not found and isinstance(implicit, dict): # Results of their own
            found = implicit.matches(name)
        found = found or same([e for e in entries if e.module == implicit], 'short') or same(entries, 'short')
        if not found and spelled.lower().endswith('_cum'): # A flow's cumulative total, e.g. 'sis.infection.cum'
            found = {f'{key}_cum':res.cum for key,res in self.matches(name[:-4]).items() if isinstance(res, Result) and res.kind == 'flow'}
        if not found and (real := self._aliased(name)) is not None: # With the module by its default name, e.g. 'sir.I' for 'measles.I'
            found = self.matches(real)
        return found

    def _modules(self):
        """ The results of each module here, by its name """
        return {key:val for key,val in self.items() if isinstance(val, Results) and val._default is not None}

    def by_default(self, name):
        """ The results of the only module here whose default name is `name`, e.g. `sim.results.sir` for an `ss.SIR` called `measles` (see `ss.utils.find_module()`); else None """
        found = [res for res in self._modules().values() if res._default == name]
        return found[0] if len(found) == 1 else None

    def _aliased(self, name):
        """ A name that starts with a module's default name (`sir.I`), with the module's own name in its place (`measles.I`), if exactly one module has that default name and none is called it; not the default name alone, which is the module (see `by_default()`), not a result (`sim.results.measles` of a module called `m` is not its state `M`) """
        mods = self._modules()
        for default in {res._default for res in mods.values()} - set(mods):
            keys = [key for key,res in mods.items() if res._default == default]
            if len(keys) == 1 and name.startswith((default + '.', default + '_')):
                return keys[0] + name[len(default):]
        return None

    def _modules_msg(self, key):
        """ For a name that is not a result here, but could be meant as a module: which modules have it as their default name, or else the names of all of them, and where each came from; as (whether it is several modules' default name, the message) """
        mods = self._modules()
        if not mods or not isinstance(key, str):
            return None
        origins = lambda keys: ', '.join(f'`{k}` ({mods[k]._origin})' for k in keys)
        head = key.replace('.', '_').split('_')[0]
        same = [k for k,res in mods.items() if res._default in (key, head)]
        if len(same) > 1:
            what = f'"{key}" is' if head == key else f'"{key}" starts with "{head}", which is'
            return True, f'{what} the default name of {len(same)} modules, {origins(same)}, so it does not say which: use one of their names'
        return False, f'the modules are: {origins(mods)}'

    def find(self, name, die=True):
        """
        A result, however it is spelled: by its name (`'I'`), with its module (`'seir.I'`), or as a column of `to_df()` (`'seir_I'`, or `'sis_infection_alpha'` for a column of a 2D result), in any case; a flow's name followed by `.cum` (`'sis.infection.cum'`) is its cumulative total

        The name without its module is enough if it names one result, or one of the sim's one disease (the one it made or named, else its only one;
        see `ss.Sim.init_results()`). This is what `sim.results[name]`, `sim.plot(name)`, `sim.summarize(name)`, and a column of data all go through.

        Args:
            name (str): the name of the result
            die (bool): whether to raise an error if the name is not of exactly one result, saying which it could be; otherwise, None
        """
        found = self.matches(name) if isinstance(name, str) and not name.startswith('_') else {}
        if len(found) == 1:
            return next(iter(found.values()))
        if die:
            raise sc.KeyNotFoundError(self._given_msg(name) or self._unknown_msg(name) or f'"{name}" is not a result')
        return None

    def _given_msg(self, key):
        """ For the results of a module that was given to a sim, which ran its own copy: where the results are """
        name = self._given_to
        if name is not None and isinstance(key, str) and not key.startswith('_') and key not in self:
            return f'"{key}" is not here: this module was given to a sim, which runs its own copy (unless it is made with copy=False), so its results are in the sim, e.g. sim.results.{name}.{key}'
        return None

    def _unknown_msg(self, key):
        """ For a name that is not a result here: the closest names that are, and all of them """
        if isinstance(key, str) and not key.startswith('_') and len(self) and key not in self:
            found = self.matches(key)
            if len(found) > 1:
                return f'"{key}" could be any of {sc.strjoin(found)}: name one of them'
            keys = [e.full for e in spellings(self) if not e.full.endswith('timevec')]
            near = [k for k in keys if key.replace('.', '_').lower() in k.lower()] # A part of a name is only a suggestion
            owner = f'"{self._module}"' if self._module else 'the sim'
            several, mods = self._modules_msg(key) or (False, None)
            if several:
                return mods
            mods = f'; {mods}' if mods else ''
            return f'"{key}" is not a result of {owner}{f"; did you mean {sc.strjoin(near[:3])}?" if near else ss.internals.expressions.did_you_mean(key, keys)} The results are {sc.strjoin(keys)}{mods}'
        return None

    def _lookup(self, key, error):
        """ For `__getitem__()` and `__getattr__()`, a key that is not here: a result however it is spelled, else a module's results by its default name (e.g. `sim.results.sir`); else raises `error` saying what there is, or returns None """
        if (res := self.find(key, die=False)) is not None:
            return res
        if isinstance(key, str) and (res := self.by_default(key)) is not None:
            return res
        if msg := self._given_msg(key) or self._unknown_msg(key):
            raise error(msg)
        return None

    def __getitem__(self, key):
        if isinstance(key, str) and dict.__contains__(self, key): # The usual case, as fast as a dict; the rest only for a key that is not here
            return dict.__getitem__(self, key)
        res = self._lookup(key, sc.KeyNotFoundError)
        return res if res is not None else super().__getitem__(key)

    def __missing__(self, key):
        """ As for any `sc.obj` (by index), not by a module's default name, which `__getitem__()` has looked for """
        return sc.obj.__missing__(self, key)

    def __getattr__(self, attr):
        if dict.__contains__(self, attr): # As in __getitem__()
            return dict.__getitem__(self, attr)
        if attr.startswith('_'):
            raise AttributeError(attr)
        res = self._lookup(attr, AttributeError)
        if res is None:
            raise AttributeError(f'"{attr}" is not a result')
        return res

    def __setitem__(self, key, value):
        """ Also link the flow to each destination of a transition with several to its total, so `res.cin.X` is `res['cin.X']` """
        super().__setitem__(key, value)
        if isinstance(value, Result) and isinstance(key, str):
            total = key.rpartition('.')[0]
            if '.' in key and isinstance(self.get(total), Result):
                self[total].dests = sc.obj({**(self[total].dests or {}), key.rpartition('.')[2]:value}) # A new dict, since a copy of a result (asnew) shares it
            elif '.' not in key and (value.dests or any('.' in str(k) for k in self.keys())):
                dests = {k.rpartition('.')[2]:v for k,v in self.items() if isinstance(k, str) and k.startswith(f'{key}.') and isinstance(v, Result)}
                value.dests = sc.obj(dests) if dests else None
        return

    def append(self, arg, key=None):
        """ This is activated by adding as well, e.g. results += result

        Args:
            arg (Result/list/tuple): the result, or the arguments to make one
            key (str): the key to add it under (default: its name)
        """
        if isinstance(arg, (list, tuple)):
            result = ss.Result(*arg, module=self._module)
        elif isinstance(arg, dict):
            result = ss.Result(module=self._module, **arg)
        else:
            result = arg

        if not isinstance(result, Result):
            warnmsg = f'You are adding a result of type {type(result)} to Results, which is inadvisable; if you intended to add it, use results[key] = value instead'
            ss.warn(warnmsg)

        super().append(result, key=key)
        return

    @property
    def all_results(self):
        """ Iterator over all results, skipping any nested values """
        return iter(res for res in self.values() if isinstance(res, Result))

    def flatten(self, sep='_', only_results=True, only_auto=False, columns=False, resample=None, **kwargs):
        """
        Turn from a nested dictionary into a flat dictionary, keeping only results by default; keys keep their case, as in `to_df()` (e.g. `sis_I`)

        If `columns=True`, split each 2D result into one 1D result per column, e.g. `sis_infection_alpha`.

        Args:
            sep (str): the separator between the parts of each key
            only_results (bool): whether to keep only results
            only_auto (bool): whether to keep only results that are plotted by default
            columns (bool): whether to split each 2D result into one per column
            resample (str/dur): the time unit to resample each result to (e.g. 'year'), if any
            kwargs (dict): passed to `ss.Result.resample()`
        """
        out = sc.flattendict(self, sep=sep)
        if columns:
            out = split_columns(out, sep=sep)
        if resample is not None:
            if dropped := [k for k,v in out.items() if not resamplable(v, kwargs)]:
                ss.warn(f'Left out {sc.strjoin(dropped)} when resampling, since they have no kind: make them with ss.FlowResult, ss.StockResult, or ss.RatioResult, or give summarize_by=, e.g. "mean"')
            out = {k:(v.resample(new_unit=resample, **kwargs) if isinstance(v, Result) else v) for k,v in out.items() if resamplable(v, kwargs)}
        if only_results:
            out = sc.obj({k:v for k,v in out.items() if isinstance(v, Result)})
            if only_auto:
                out = sc.obj({k:v for k,v in out.items() if v.auto_plot})
        return out

    def resample(self, new_unit, **kwargs):
        """ Resample all the results to a longer time unit (e.g. 'year'), each by its `summarize_by`, returning a new Results object; see `ss.Result.resample()`; results not summarized over time (`summarize_by=None`) are left out, as in `sim.summarize()`

        Args:
            new_unit (str/dur): the new unit; see `ss.Result.resample()`
            kwargs (dict): passed to `ss.Result.resample()`
        """
        new = Results(self._module)
        timevec = None
        for key, res in self.items():
            if not resamplable(res, kwargs):
                continue
            if isinstance(res, (Results, Result)):
                new[key] = res.resample(new_unit, **kwargs)
                if isinstance(res, Result) and timevec is None:
                    timevec = new[key].timevec # Store the resampled timevec
            else:
                new[key] = res
        if timevec is not None and 'timevec' in self:
            new.timevec = timevec # Replace the original timevec with the resampled one
        return new

    def to_df(self, sep='_', set_date_index=False, resample=None, **kwargs):
        """
        All the results, as one dataframe with a column for each: e.g. `alive` for the sim's own, `sir_prevalence` for a module's,
        and `bysex_n_infected_male` for each column of a 2D result

        If the modules have different time points (e.g. different time steps), a dict of dataframes instead, one for the sim's own results and one for each module;
        resampled, one dataframe of the periods they all have (e.g. 50 whole years for a monthly module in a yearly sim from 2000 to 2050, as its year from 2050 is one month).

        Args:
            sep (str): separator for the column names
            set_date_index (bool): if True, use the times as the index rather than as the column `time`
            resample (str/dur): the time unit to resample each result to (e.g. 'year'), if any; results with no kind are left out, with a warning (see `ss.Result`)
            kwargs (dict): passed to `ss.Result.resample()`
        """
        flat = self.flatten(sep=sep, columns=True, resample=resample, **kwargs)
        if not flat:
            return None
        ragged = len({len(res) for res in flat.values()}) > 1
        if ragged and resample is not None: # Resampled to the same periods, apart from a whole period at the end that some have (see resample()): those they all have
            times = {key:np.asarray(res._convert_timevec()) for key,res in flat.items()}
            common = functools.reduce(np.intersect1d, times.values())
            if len(common):
                data = {key:res.values[np.isin(times[key], common)] for key,res in flat.items()}
                return time_frame(data, flat[0]._convert_timevec()[np.isin(times[flat.keys()[0]], common)], set_date_index)
        if ragged: # Different time points: one dataframe for the sim's own results and one for each module
            own = Results(self._module)
            for key,val in self.items():
                if isinstance(val, Result):
                    own[key] = val
            parts = sc.obj(sim=own.to_df(sep=sep, set_date_index=set_date_index, resample=resample, **kwargs))
            parts.update({key:val.to_df(sep=sep, set_date_index=set_date_index, resample=resample, **kwargs) for key,val in self.items() if isinstance(val, Results)})
            return sc.obj({key:df for key,df in parts.items() if df is not None})
        df = time_frame({key:res.values for key,res in flat.items()}, flat[0]._convert_timevec(), set_date_index)
        if units := {key:res.unit for key,res in flat.items() if res.unit is not None}: # The unit of time each rate is per (see ss.Result)
            df.attrs['units'] = units
        return df

    def walk(self):
        """ Each result, as (module name, key, result), with the module None for the sim's own results """
        for key,val in self.items():
            if isinstance(val, Results):
                for k,res in val.items():
                    if isinstance(res, Result):
                        yield key, k, res
            elif isinstance(val, Result):
                yield None, key, val

    def plot(self, key=None, fig=None, data=None, label=None, title=None, lines=False, legend=True, show_skipped=False, annualize=False, log=False, marks=None, **kwargs):
        """
        Plot the results, each in its own axes; see `sim.plot()` and `msim.plot()`

        A result across runs is plotted as the median and a 95% interval of each scenario, or every run if `lines=True`.

        Args:
            key (str/list): the result (e.g. `'sir.I'`) or results to plot (by default, those plotted automatically); a module's name plots its results; if a list, plot exactly those, with the results in a list within it in the same axes (e.g. `[['sir.S', 'sir.I'], 'sir.infection']`)
            fig (Figure): if provided, plot into an existing figure
            data (dict): data to plot with the results: the times and values for each result, by the result's module and name (see `sim.plot()`)
            label (str): the label of the lines of a result of one run (e.g. the sim's)
            title (str): the title of the figure
            lines (bool): for a result across runs, plot every run instead of the median and interval
            legend (bool): whether to label the scenarios, if there is more than one
            show_skipped (bool): show even results that are not plotted by default
            annualize (bool): if True, resample the results to annual values first (each by its `summarize_by`; see `ss.Result.resample()`)
            log (bool): if True, use a log scale for the y axes
            marks (dict): times to mark on each axes, by scenario (None for those of every scenario, in gray): a time as a dashed line, a (start, stop) pair as a shaded span (see `intervention_marks()`)
            kwargs (dict): known arguments (e.g. figsize, font, do_show, or filename) split between the plotting dicts; see `ss.plot_args()`

        Returns the figure, unless it is shown in Jupyter (see `ss.return_fig()`); a figure given is not shown, unless `do_show=True`.
        """
        if isinstance(key, (list, tuple)) and any(isinstance(k, (list, tuple)) for k in key): # Several results in some axes
            groups = [list(match_result_keys(self, sc.tolist(k), show_skipped=True).values()) for k in key]
        else:
            groups = [[res] for res in match_result_keys(self, key, show_skipped=(show_skipped or key)).values()] # Always show skipped with a custom key
        if not groups:
            errormsg = 'There are no results to plot'
            raise ValueError(errormsg)
        if annualize:
            groups = [[res.resample('year') if isinstance(res, Result) and resamplable(res) else res for res in group] for group in groups]
        kw = grid_args(len(groups), kwargs)
        data = data or {}
        given = fig is not None
        with ss.style(**kw.style):
            colors = self.scenario_colors()
            fig, axs = grid_axes(len(groups), fig, kw)
            many = False
            for ax,group in zip(axs, groups):
                summed = None # The times of the periods that a flow with data at a longer period is summed over
                for i,res in enumerate(group):
                    entry = data.get((res.module, res.name))
                    if entry is not None: # Plot the data
                        ax.scatter(entry[0], entry[1], **kw.data)
                        if len(entry) == 4 and res.columns is None and entry[3].shape[1] == len(res.timevec): # A flow with data at a longer period: its totals over each period of the run, as the fit compares them with the data (see plot_data())
                            vals = sum_steps(entry[3], res.values)
                            res = group[i] = res.asnew(values=vals, _shape=vals.shape, timevec=entry[2], low=None, high=None, strata=None)
                            summed = entry[2]
                    several = res._draw(ax, kw, label=sc.ifelse(res.label, res.name) if len(group) > 1 else label, lines=lines, floor=False, colors=colors)
                    many = many or (several and res.columns is None) # Several scenarios, labeled once
                if log:
                    log_scale(ax)
                elif all(res.values.min() >= 0 for res in group):
                    group[0]._floor(ax)
                if len(group) > 1 or group[0].columns is not None: # One line per result, or per column
                    ax.legend(**kw.legend)
                if marks and not annualize and group[0].timevec is not None:
                    draw_marks(ax, marks, colors)
                format_axes(ax, group[0])
                if summed is not None:
                    ax.set_title(ax.get_title() + f'\n({period_totals(summed)})')
                if len(group) > 1: # Titled by what the results have in common
                    ax.set_title(group[0].module if len({res.module for res in group}) == 1 else '')
            if legend and many: # Every scenario, even if the first axes have only some of them
                handles = [mpl.lines.Line2D([], [], color=color, label=scenario) for scenario,color in colors.items()] if colors and not {'color', 'c'} & set(kw.plot) else None
                axs[0].legend(handles=handles, **kw.legend)
        if title:
            fig.suptitle(title, weight='bold')
        sc.figlayout(fig=fig)
        return ss.return_fig(fig, given=given, **kw.return_fig)

    def scenario_colors(self):
        """ For results across the runs of several scenarios, the color of each scenario, from the colors of the current style, so that each has the same color in every axes; else None """
        scenarios = [list(dict.fromkeys(res.runs['scenario'])) for _,_,res in self.walk() if res.runs is not None]
        scenarios = max(scenarios, key=len, default=[])
        return cycle_colors(scenarios) if len(scenarios) > 1 else None


def cycle_colors(labels):
    """ A color for each label, in order, from the colors of the current style """
    cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['k'])
    return {label:cycle[i % len(cycle)] for i,label in enumerate(labels)}


def grid_args(n, kwargs):
    """ The plotting arguments (see `ss.plot_args()`) for a grid of `n` axes, one per result, with the default figure size scaled with the number of columns """
    n_cols,_ = sc.getrowscols(n)
    figsize = np.array([8, 6])*np.clip((n_cols-3)/6+1, 1, 1.5)
    return ss.plot_args(kwargs, figsize=figsize, alpha=0.8, data_alpha=0.3, data_color='k')


def grid_axes(n, fig, kw):
    """ A new figure with a grid of `n` axes, or the axes of the figure given; returns the figure and a list of its axes """
    if fig is None:
        fig, axs = sc.getrowscols(n, make=True, **kw.fig)
    else:
        axs = fig.axes
    axs = axs.flatten() if isinstance(axs, np.ndarray) else axs
    return fig, (axs if sc.isiterable(axs) else [axs])


def time_frame(data, timevec, set_date_index=False):
    """ A dataframe of columns of values, with the times as its index, or as its first column, `time` """
    return sc.dataframe(data, index=timevec) if set_date_index else sc.dataframe(dict(time=timevec) | data)


def intervention_marks(sim, fill=False):
    """ When the interventions and modifiers of a sim act, for marking on plots: those with fixed times (see `ss.Event.marks()` and `ss.modify.marks()`; an intervention written as code can define its own `marks()`); a (start, stop) span as its start time, unless `fill=True` """
    mods = list(sim.interventions.values()) + [m for mods in sim.modifiers.values() for m in mods if isinstance(m, ss.modify)]
    out = []
    for mod in {id(m):m for m in mods}.values():
        marks = getattr(mod, 'marks', None)
        for mark in (marks() if callable(marks) else []):
            if isinstance(mark, tuple) and not fill: # Many interventions never stop, so mark when they start
                mark = mark[0]
            if mark not in out:
                out.append(mark)
    return out


def draw_marks(ax, marks, colors=None):
    """ Mark times on axes: a time as a dashed line, a (start, stop) pair as a shaded span, in each scenario's color (gray for those of every scenario; see `Results.plot()`) """
    for scenario,items in marks.items():
        color = (colors or {}).get(scenario, 'k')
        for mark in items:
            if isinstance(mark, tuple):
                ax.axvspan(*mark, color=color, alpha=0.08, lw=0, zorder=0) # Light, so that overlapping spans darken as they add up
            else:
                ax.axvline(mark, color=color, ls='--', lw=1.2, alpha=0.8 if scenario is not None else 0.5, zorder=1.5) # Above the bands of scenarios, below their lines
    return


def format_value(v):
    """ A number as a summary shows it: a whole number of people, or one of 100 or more, to the nearest whole number with commas (e.g. 19,536); a smaller one to 3 significant figures (e.g. 0.136) """
    if not sc.isnumber(v) or not np.isfinite(v):
        return str(v)
    if abs(v) >= 100 or v == round(v):
        return f'{v:,.0f}'
    return f'{v:.3g}'


class SummaryRows:
    """ What a `Summary` and its rows and columns share: numbers shown rounded (see `format_value()`), and rows read as attributes """
    def __getattr__(self, attr):
        """ A row (or a value of a column) by its result's dotted name, e.g. `summary.sir.infection` or `summary.value.sir.infection` for `summary.loc['sir.infection']`: `summary.sir` is that module's rows; only for an attribute pandas does not have """
        try:
            return super().__getattr__(attr)
        except AttributeError:
            if not attr.startswith('_'):
                index = object.__getattribute__(self, 'index')
                labels = index.get_level_values(0) if isinstance(index, pd.MultiIndex) else index
                labels = [label for label in dict.fromkeys(labels) if isinstance(label, str)]
                if attr in labels:
                    return self.loc[attr]
                if rows := [label for label in labels if label.startswith(attr + '.')]:
                    return self.loc[rows].rename(index=lambda label: label.removeprefix(attr + '.'), level=0 if isinstance(index, pd.MultiIndex) else None)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'") from None

    def __repr__(self):
        with pd.option_context('display.float_format', format_value):
            return super().__repr__()


class SummarySeries(SummaryRows, pd.Series):
    """ A row or column of a `Summary`, shown the same way """
    @property
    def _constructor(self):
        return SummarySeries

    @property
    def _constructor_expanddim(self):
        return Summary


class Summary(SummaryRows, sc.dataframe):
    """
    The table of `sim.summarize()` and `msim.summarize()`: a dataframe, shown with its numbers rounded to sensible units (see `format_value()`); its values are not rounded

    Each row is a result, by its module and name, e.g. `summary.loc['sir.infection']`. A row (or a value of a column) can
    also be read as attributes, e.g. `summary.sir.infection` or `summary.value.sir.infection`, and `summary.sir` is a module's rows.
    """
    @property
    def _constructor_sliced(self):
        return SummarySeries

    def _repr_html_(self):
        with pd.option_context('display.float_format', format_value):
            return super()._repr_html_()

    def to_string(self, *args, **kwargs):
        kwargs.setdefault('float_format', format_value)
        return super().to_string(*args, **kwargs)


def summary_funcs(how, results):
    """
    The functions of `how=` in `sim.summarize()` and `msim.summarize()`, by the key of each result in `results.flatten(sep='_', columns=True)`
    ('' for every result): each is given by name ('mean', 'median', 'sum', 'last', 'max', or 'min') or as a function of a run's values. A result
    is named as for `key=` (e.g. 'sir_I' or 'sir.I'), and a 2D result's functions are those of each of its columns; a name that matches no result raises.
    """
    funcs = dict(mean=np.mean, median=np.median, sum=np.sum, last=lambda vals: vals[-1], max=np.max, min=np.min)
    how = {} if how is None else how if isinstance(how, dict) else {'':how} # '' matches every key
    out = {}
    for key,func in how.items():
        if not callable(func) and func not in funcs:
            errormsg = f'Unknown how={func!r}{f" for {key}" if key else ""}; use {sc.strjoin([repr(k) for k in funcs])}, or a function'
            raise ValueError(errormsg)
        func = func if callable(func) else funcs[func]
        if key == '':
            out[key] = func
            continue
        res = results.find(key)
        name = next(iter(results.matches(key)))
        out.update({k:func for k in split_columns({name:res}, sep='_')})
    return out


def summary_names(results, names):
    """
    The name of each result in the index of `sim.summarize()` and `msim.summarize()`, by module and name with `.` (e.g. 'sir.infection', or 'sis.infection.alpha' for a column of a 2D result), from its name in `to_df()` (e.g. 'sir_infection')

    Args:
        results (Results): the results the names are of
        names (list): their names in `to_df()`, as `results.flatten(sep='_', columns=True)` and `results.matches()` give them
    """
    flat = lambda sep: results.flatten(sep=sep, only_results=False, columns=True).keys()
    dotted = dict(zip(flat('_'), flat('.'))) # The same results in the same order, so their names pair up
    out = []
    for name in names:
        if name not in dotted and name.endswith('_cum') and name[:-4] in dotted: # A flow's cumulative total (see Results.matches())
            out.append(f'{dotted[name[:-4]]}.cum')
        else:
            out.append(dotted.get(name, name))
    return out


def distinct(column):
    """ The different values of a column of `runs`, in order; told apart by how they print, since a rate (ss.peryear) cannot be hashed """
    return list({repr(value):value for value in column}.values())


def spellings(results, prefix='', top=None):
    """ Each result, however deep (and each column of a 2D result), as an `sc.obj`: `full` (its name in `to_df()`), `short` (that name without its module), `module` (its module), and `result` """
    for key,val in results.items():
        full = f'{prefix}{key}'
        if isinstance(val, dict):
            yield from spellings(val, f'{full}_', top or key)
            continue
        cols = val._columns() if isinstance(val, Result) and val.columns is not None and val.values is not None else {}
        for name,res in {full:val, **{f'{full}_{col}':res for col,res in cols.items()}}.items():
            yield sc.obj(full=name, short=name.removeprefix(f'{top}_'), module=top, result=res)


def split_columns(flat, sep='_'):
    """ Results by name, with each 2D result split into one 1D result per column, e.g. `sis_infection_alpha` """
    out = {}
    for key,res in flat.items():
        if isinstance(res, Result) and res.columns is not None:
            out.update({f'{key}{sep}{col}':part for col,part in res._columns().items()})
        else:
            out[key] = res
    return out


def match_result_keys(results, key, show_skipped=False):
    """ The results named by a key or list of keys (see `ss.Results.find()`), or all of a module's, or with no key, every one that is plotted by default, leaving out those that are zero throughout (or every one, with `show_skipped`), by their names in `to_df()` """
    mod = (dict.get(results, key) if dict.__contains__(results, key) else results.by_default(key)) if isinstance(key, str) else None
    if isinstance(mod, dict): # All of a module's, e.g. sim.plot('sis'), also by its default name
        return mod.flatten()
    if key is None:
        zero = lambda res: res.values is not None and np.size(res.values) and not np.any(res.values) # e.g. the deaths of a disease that nobody dies of
        return sc.obj({k:res for k,res in results.flatten().items() if show_skipped or (res.auto_plot and not zero(res))})
    out = {}
    for k in sc.tolist(key):
        results.find(k)
        out.update(results.matches(k))
    return out


def format_axes(ax, res):
    """ Standard formatting for axis results: commas on the y axis, and the result as the title, with its module if the label is short; not for the user """
    sc.commaticks(ax)
    label = res.full_label if len(res.full_label) <= 26 else sc.ifelse(res.label, res.name)
    ax.set_title(label)
    return


#%% Data, and how the results are lined up with it

class SimData:
    """
    Data to compare with a sim's results, matched by name: each column is named like the result it corresponds to

    Args:
        source (str/df): a file name or a dataframe, with a time column (`date`, `year`, `t`, or `time`) and one column per data series; a row of a flow (e.g. weekly cases) is labeled by the start of the period it covers, up to the next row; an integer `year` column is calendar years, each row compared with the whole year it names
        aliases (dict): for headers that do not match: the result (or time-column) name, and the column that holds it
        ignore_extra (bool): if True, drop columns that match no result (otherwise they are noted, and an error when a fit compares them with the results)

    Examples:
        ```python
        data = ss.SimData('kenya_2020.csv', aliases=dict(cases='Reported Cases (weekly)', date='Week starting'), ignore_extra=True)
        sim = ss.Sim(sir, data=data, start='2020-01-01', stop='2020-12-31')
        ```
    """
    def __init__(self, source, aliases=None, ignore_extra=False):
        self.source = source
        self.aliases = aliases or {}
        self.ignore_extra = ignore_extra
        return

    def __repr__(self):
        source = repr(self.source) if isinstance(self.source, (str, os.PathLike)) else f'a {type(self.source).__name__} of {len(self.source)} rows'
        aliases = f', aliases={self.aliases}' if self.aliases else ''
        return f'ss.SimData({source}{aliases}); data.load() gives the dataframe'

    def load(self, sim=None):
        """ The data as a dataframe: read from the file (or copied from the dataframe given), with the columns of `aliases` renamed, and with `ignore_extra`, the columns that match no result of the sim left out

        Args:
            sim (Sim): the sim the data is for (needed to leave out columns with `ignore_extra`)
        """
        if isinstance(self.source, (str, os.PathLike)): # Separated by commas, tabs, or semicolons, whichever the file uses
            df = sc.dataframe(pd.read_csv(self.source, sep=None, engine='python'))
        else:
            df = sc.dataframe(self.source)
        for name,col in self.aliases.items():
            if col not in df.columns:
                errormsg = f'The alias {name}="{col}" names a column the data does not have; its columns are {list(df.columns)}'
                raise KeyError(errormsg)
            df = df.rename(columns={col:name})
        if sim is not None and self.ignore_extra:
            df = self.drop_extra(sim, df)
        return df

    def drop_extra(self, sim, df):
        """ Drop the columns that match no result of the sim """
        dims = [strat.name for strat in getattr(getattr(sim, 'groups', None), 'strats', [])] # Columns that say which stratum a row is for
        keep = [col for col in df.columns if col in self.time_cols or col in dims or match_column(sim, col) is not None]
        return df[keep]

    time_cols = ['t', 'timevec', 'tvec', 'time', 'day', 'date', 'year']


def validate_sim_data(data=None):
    """
    Data to compare with the sim's results (e.g. for calibration), as a dataframe with its time column as the index, and times written as dates (e.g. '2020-01-08') as `ss.date`s, so they can be plotted against the sim's; None for no data

    Args:
        data (df/dict): a dataframe (or dict) of data, with a time column (see `ss.SimData`) plus one column per result, e.g. "cases" or "hiv.infection"
    """
    if data is None:
        return data
    try:
        data = sc.dataframe(data)
        timecols = [col for col in ss.SimData.time_cols if col in data.cols]
        if len(timecols) > 1:
            errormsg = f'Multiple time columns found: please ensure only one of {ss.SimData.time_cols} is present; you supplied {data.cols}.'
            raise ValueError(errormsg)
        if not timecols and isinstance(data.index, pd.RangeIndex): # No time column by name (e.g. "Week ending"): a column that is all dates is the only one that can be
            dated = [col for col in data.cols if is_dates(data[col])]
            timecols = dated if len(dated) == 1 else []
        if timecols:
            data = data.set_index(timecols[0])
    except Exception as E: # Whatever went wrong, said as what was expected
        errormsg = f'Failed to add data "{data}": expecting a dataframe-compatible object. Error:\n{E}'
        raise ValueError(errormsg) from E
    dates = isinstance(data.index, pd.DatetimeIndex) or all(isinstance(v, (str, dt.date, np.datetime64)) for v in data.index) # Dates written as text (e.g. '2020-01-08'), or as dates in pandas (as from sim.to_synthetic_data())
    if len(data.index) and dates:
        data.index = pd.Index([ss.date(v) for v in read_dates(data.index)], dtype=object, name=data.index.name)
    if len(data.index) > 1 and not data.index.is_monotonic_increasing: # Each row of a flow is compared with the model up to the next row's time, so rows out of order would be compared over the wrong periods
        data = data.sort_index(kind='stable') # Stable, so data in long form (a row per group) keeps its order within each time
        once('the rows of the data were not in time order, so they have been sorted by time', fn=ss.note)
    return data


def is_dates(values):
    """ Whether every value of a column is a date written as text (e.g. "05/01/2025" or "2025-01-05") """
    if not len(values) or not all(isinstance(v, str) for v in values):
        return False
    try:
        with warnings.catch_warnings(): # pandas warns about the order of day and month, which read_dates() settles
            warnings.simplefilter('ignore', UserWarning)
            pd.to_datetime(pd.Series(list(values)), format='mixed')
        return True
    except (ValueError, TypeError):
        return False


def read_dates(values):
    """
    Dates written as text, read as one column, so that every row is read the same way: those that start with the year
    (e.g. "2020-01-08") as they are; others (e.g. "08/01/2020") as day-first or month-first, whichever reads every row, and an
    error if both do but differ (e.g. "01/02/2020" alone), or if neither does (formats mixed)
    """
    texts = [v for v in values if isinstance(v, str)]
    if not texts or all(text.strip()[:4].isdigit() for text in texts): # Not text, or year first, which is never day-first
        return values
    readings = []
    for dayfirst in [False, True]:
        try:
            with warnings.catch_warnings(): # pandas warns when a reading does not fit the order asked for, which is how the other is found
                warnings.simplefilter('ignore', UserWarning)
                readings.append(pd.to_datetime(pd.Series(list(values)), dayfirst=dayfirst))
        except (ValueError, TypeError):
            pass
    if not readings:
        errormsg = f'the dates in the data are not all in one format (e.g. "{texts[0]}"); write them all the same way, as yyyy-mm-dd (e.g. "2020-01-08")'
        raise ValueError(errormsg)
    if len(readings) == 2 and not readings[0].equals(readings[1]):
        errormsg = (f'the dates in the data (e.g. "{texts[0]}") could be read day-first or month-first, giving different dates; write them as yyyy-mm-dd, '
                    f'e.g. with df["date"] = pd.to_datetime(df["date"], dayfirst=True) for day-first dates')
        raise ValueError(errormsg)
    return readings[0]


def widen_data(sim, df):
    """
    Data in long form, with columns that say which stratum each row is for (named after dimensions of the sim, e.g. `age`), as one column for each result and stratum, e.g. `cases[age=0-15]`

    A level is given by its label (or its position).
    """
    dims = [strat.name for strat in getattr(getattr(sim, 'groups', None), 'strats', []) if strat.name in df.columns]
    if not dims:
        return df
    parts = []
    for key,group in df.groupby(dims, sort=False):
        levels = dict(zip(dims, key if isinstance(key, tuple) else [key]))
        tag = ', '.join(f'{dim}={levels[dim]}' for dim in dims)
        parts.append(group.drop(columns=dims).rename(columns=lambda col: f'{col}[{tag}]'))
    if not all(part.index.equals(parts[0].index) for part in parts): # Strata can have different times: on every time of any of them (not left to pd.concat(), which matches none of an index of ss.date)
        index = functools.reduce(lambda a, b: a.union(b), [part.index for part in parts])
        parts = [part.reindex(index) for part in parts]
    return sc.dataframe(pd.concat(parts, axis=1))


def parse_column(col):
    """ A column's result and stratum: "cases[age=0-15]" gives "cases" and {'age': '0-15'} """
    name, _, rest = col.partition('[')
    dims = {}
    for item in rest.rstrip(']').split(', ') if rest else []:
        dim, _, level = item.partition('=')
        dims[dim] = level
    return name, dims


def column_levels(sim, dims):
    """ The levels of a stratum as `ss.Result.select()` takes them: by label, or as a number if no label matches """
    out = {}
    for dim,level in dims.items():
        strat = sim.groups.strats[sim.groups.dim_index(dim)]
        labels = [str(label) for label in strat.labels]
        out[dim] = strat.labels[labels.index(level)] if level in labels else float(level)
    return out


def match_column(sim, col):
    """ Find the result that a data column corresponds to: "cases", or "sir.cases" if the name is used by more than one module, or the sum over some groups, "cases[age=0-15]" """
    col, dims = parse_column(col)
    res = match_name(sim, col)
    if res is not None and dims:
        if res.strata is None:
            return None
        res = res.select(**column_levels(sim, dims))
    return res


def match_name(sim, col):
    """ The result a column corresponds to, by name; see `match_column()` and `ss.Results.find()` """
    res = sim.results.find(col, die=False)
    return res if isinstance(res, ss.Result) else None


warned_data = set() # The warnings about data already given (see check_data())


def check_data(sim, df, die=False):
    """
    Check that every data column matches a result, and that the data overlaps the simulated period

    A column that matches no result gives a warning (data on a sim can be just for plotting, or read by a fit's own `loss=`); with
    `die=True`, as when a fit compares every column with its result, it is an error, as is data on a flow spaced more closely than the sim's step.

    Args:
        sim (Sim): the sim
        df (dataframe): the data
        die (bool): whether a column that matches no result, data on a flow closer than a step, or data further apart than a step on a result with no kind, is an error
    """
    matched = {col:match_column(sim, col) for col in df.columns} # Each column's result, or None
    check_columns(sim, df, matched, die)
    check_times(sim, df, matched, die)
    return


def check_columns(sim, df, matched, die=False):
    """ Check that each data column (other than a time column) matches a result, and that its stratum is one the result is kept by (see `check_data()`) """
    for col in df.columns:
        if col in ss.SimData.time_cols and matched[col] is None: # A time column kept beside the index (e.g. Covasim's "date"), not a result
            continue
        name, dims = parse_column(col)
        base = match_name(sim, name)
        if dims and base is not None:
            for dim,level in dims.items():
                strat = sim.groups.strats[sim.groups.dim_index(dim)]
                try:
                    strat.index(column_levels(sim, {dim:level})[dim])
                except (ValueError, IndexError):
                    raise sc.KeyNotFoundError(f'the data for {name} has {dim}={level}, which is not a level of "{dim}"; its levels are {sc.strjoin(strat.labels)}.')
            if base.strata is None:
                raise sc.KeyNotFoundError(f'the data for {name} is by {sc.strjoin(dims.keys())}, but the result {name} is not kept by group, so it cannot be split by them; keep it by group, e.g. ss.Sim(..., group_results=["{base.module + "." if base.module else ""}{base.name}"])')
            elif base.group_ti is not None:
                raise sc.KeyNotFoundError(f'the data for {name} is by {sc.strjoin(dims.keys())}, but the result {name} is kept by group only every few steps, to save memory. '
                                           f'Give the data to the sim when it is made (ss.Sim(..., data=...)), or name fewer results to keep by group with group_results=[...].')
        if matched[col] is None:
            msg = unmatched_msg(sim, col, name)
            values = [c for c in df.columns if c != col and c not in ss.SimData.time_cols and pd.api.types.is_numeric_dtype(df[c])]
            if not pd.api.types.is_numeric_dtype(df[col]) and len(values) == 1: # Data with a row per series and time (long form), e.g. columns time, series, value
                msg += f' Data with a row per series is made one column per series first: df.pivot(index="time", columns="{col}", values="{values[0]}").reset_index()'
            if die:
                raise sc.KeyNotFoundError(msg)
            once(f'{msg} It is not compared with the results.')
    return


def unmatched_msg(sim, col, name):
    """ What to say about a data column that matches no result: which modules' results it could be, or the closest results """
    several = [mod.name for mod in sim.modules if name in mod.results and isinstance(mod.results[name], ss.Result)]
    if len(several) > 1: # The name of a result of more than one module
        return f'the data column "{col}" could be the result {name} of any of {sc.strjoin(several)}; name the column after one of them, e.g. "{several[0]}.{name}", or rename it with ss.SimData(..., aliases=dict(...)).'
    options = [f'{mod.name}.{key}' for mod in sim.modules for key,res in mod.results.items() if isinstance(res, ss.Result)]
    short = [o.split('.')[-1] for o in options]
    names = [s if short.count(s) == 1 else o for o,s in zip(options, short)] # A result of one module by its name, as a column can be named; of several, by module and name
    matches = sc.suggest(col, names, n=3) or []
    found = f'The closest results are {sc.strjoin(matches)}' if matches else f'No result is close; the results are {sc.strjoin(names)}'
    key = matches[0] if matches else 'result'
    alias = f"dict({key}='{col}')" if key.isidentifier() else f"{{'{key}': '{col}'}}" # A result named by module and name (sir.infection) is not a keyword
    route = f'rename it with ss.SimData(..., aliases={alias})' if matches else f"make it a result named {col} (in an analyzer, ss.StockResult('{col}')), or drop it with ss.SimData(..., ignore_extra=True)"
    return f'the data column "{col}" matches no result. {found}; {route}.'


def check_times(sim, df, matched, die=False):
    """ Refuse in a fit (else warn about) data partly outside the run, and data spaced more widely than a step on a result with no kind; and warn about data on a flow that looks labeled by the end of each period, or spaced oddly (see `check_data()`) """
    sim_t, data_t = data_times(sim, df)
    if len(sim_t) < 2 or not len(data_t): # Data entirely outside is an error when it is compared; partly outside, the rest is left out of the comparison
        return
    step, eps = step_eps(sim_t)
    outside = (data_t < sim_t.min() - eps) | (data_t > sim_t.max() + eps)
    if outside.any() and not outside.all():
        msg = (f'{outside.sum()} of the {len(data_t)} times in the data are outside the simulated period ({sim.t.start} to {sim.t.stop}), so are not compared with the results; run the sim over the whole data, or leave those rows out of it')
        if die: # A likelihood over fewer points looks better than it is
            raise ValueError(msg)
        once(msg)

    # Data rows further apart than a step, on a result with no kind: whether a row is a sum over its period (a flow) or a value at its time (a stock) changes the comparison, so it must be said
    spacing = np.median(np.diff(data_t)) if len(data_t) > 1 else 0
    plain = [col for col in df.columns if matched[col] is not None and matched[col].kind is None]
    if plain and spacing > step + eps/10: # More than a step apart, up to rounding
        msg = (f'the data on {sc.strjoin(plain)} has a row every {spacing/step:.3g} steps, but the result has no kind, so each row would be compared with the model at its time only. '
               f'Make it an ss.FlowResult (each row compared with the sum over its period, e.g. weekly cases) or an ss.StockResult (with the value at its time, e.g. the number infected).')
        if die:
            raise ValueError(msg)
        once(msg)

    # Data on a flow by period whose first row is less than a period after the start, or whose last period ends after the run: signs of data labeled by the end of each period (e.g. weeks ending on a date)
    flows = [col for col in df.columns if matched[col] is not None and matched[col].kind == 'flow']
    if flows and not by_year(df) and spacing > 3*eps:
        start, stop, first, last = sim_t.min(), sim_t.max(), data_t[0], data_t[-1]
        begun = [col for col in flows if np.isfinite(np.asarray(df[col], dtype=float)[0])] # With a value in the first row
        ended = [col for col in flows if np.isfinite(np.asarray(df[col], dtype=float)[-1])] # With a value in the last row
        signs, fixes = [], []
        if begun and start + eps < first < start + spacing - eps:
            signs.append(f'the first row of the data on {sc.strjoin(begun)} ({df.index[0]}) is less than one period after the start of the run, so the model before it is not compared with the data')
            fixes.append('start the sim at the first row (or a period or more before it)')
        if ended and start - eps <= last <= stop + eps and last + spacing > stop + 3*eps:
            signs.append(f'the last row of the data on {sc.strjoin(ended)} ({df.index[-1]}) starts a period that ends after the run, so it is not compared with the results')
            fixes.append('run the sim to the end of the last period')
        if signs:
            msg = (f'{"; and ".join(signs)}. Starsim labels each row of data on a flow by the start of the period it covers; if these data are labeled by its end (e.g. weeks ending on a date), '
                   f'subtract one period from their times; if not, {" and ".join(fixes)}.')
            once(msg)
    if flows and not by_year(df):
        check_spacing(df, flows, sim_t, data_t, die=die)
    return


def once(msg, fn=None):
    """ Warn about the data (or note something about it, with `fn=ss.note`) once, not again for each sim of a fit """
    if msg not in warned_data:
        warned_data.add(msg)
        (fn or ss.warn)(msg)
    return


def check_spacing(df, flows, sim_t, data_t, die=False):
    """
    Check the spacing of data on a flow, each row of which is compared with the model summed up to the next row: rows closer
    together than the sim's step, most of which would be compared with no step (an error in a fit, `die=True`); and on a regular
    grid, a gap of a whole number of its spacing, which is likely a period left out, so the row before it is compared with both (see `check_data()`)
    """
    step, eps = step_eps(sim_t)
    gaps = np.diff(data_t)
    hi = np.append(data_t[1:], data_t[-1] + (np.median(gaps) if len(gaps) else step)) # Each row's period, as in time_weights()
    inside = (data_t >= sim_t.min() - eps) & (hi <= sim_t.max() + step + eps)
    n_steps = np.searchsorted(sim_t, hi - eps) - np.searchsorted(sim_t, data_t - eps) # The steps that start in each row's period
    given = np.isfinite(df[flows].to_numpy(dtype=float)).any(axis=1) # A row with no value is not compared, so its having no step does not matter
    later = np.append(gaps > 0, True) # A row at the same time as the next is an error when compared (see lineup())
    empty = np.flatnonzero(inside & given & later & (n_steps == 0))
    if len(empty):
        msg = (f'{len(empty)} of the {inside.sum()} rows of the data on {sc.strjoin(flows)} (e.g. {df.index[empty[0]]}) start no step of the sim, since they are closer together than a step, so are compared with zero. '
               f'Use a step no longer than the data\'s spacing (e.g. dt=ss.days(1)), or sum the data over periods of at least a step (e.g. weeks).')
        if die:
            raise ValueError(msg)
        once(msg)
    if len(gaps) > 2:
        spacing = np.median(gaps)
        tol = max(eps, 0.1*spacing)
        regular = np.mean(np.abs(gaps - spacing) <= tol) >= 0.75 # E.g. weeks or months, most of them present
        long = np.flatnonzero((gaps > 1.5*spacing) & (np.abs(gaps - spacing*np.round(gaps/spacing)) <= tol)) # Whole periods missing; another length (e.g. weekly, then monthly) is on purpose
        if regular and len(long):
            msg = (f'the rows of the data on {sc.strjoin(flows)} are mostly evenly spaced, but {len(long)} {"are" if len(long) > 1 else "is"} followed by a longer gap (e.g. {df.index[long[0]]}, '
                   f'{gaps[long[0]]/spacing:.0f} times the usual spacing); each row is compared with the model up to the next row, so such a row is compared with the whole gap. '
                   f'If periods are missing from the data, keep them as rows with no value (NaN).')
            once(msg)
    return


@functools.lru_cache(maxsize=64)
def date_years(dates):
    """ Dates as years, kept for the next call with the same dates (each evaluation of a fit compares with the same data) """
    return np.array([ss.date(t).years for t in dates])


def by_year(df):
    """ Whether the data is by calendar year: an integer `year` column, so each row is the year it names, not 1 January of it """
    return df.index.name == 'year' and pd.api.types.is_integer_dtype(df.index)


def data_times(sim, df, res=None):
    """ The times of the data, on the sim's own time axis (the result timevec as numbers), or on the timeline of a result whose module has a timestep of its own """
    timevec = sim.t.timevec
    index = df.index
    dated = isinstance(index, pd.DatetimeIndex) or (len(index) and isinstance(index[0], ss.date))
    years = sim.t.is_absolute or (dated and len(timevec) and isinstance(timevec[0], ss.date)) # A sim that starts in a year has dates, although its time is not absolute
    sim_t = np.asarray(sim.t.yearvec if years else timevec, dtype=float)
    if res is not None and res.timevec is not None and len(res.timevec) != len(sim_t): # A module with a timestep of its own
        own = res.timevec
        sim_t = np.asarray(own.years if hasattr(own, 'years') else own, dtype=float)
    if years and not dated and sim.t.is_absolute: # Numbers in a sim with dates, read as any time is: a calendar year, since the sim has a calendar (see ss.connectors.to_time())
        if isinstance(index, pd.RangeIndex) and index.name is None: # Rows numbered 0, 1, 2, ..., which are not years
            errormsg = (f'the data has no time column: name it date, year, t, or time (the columns are {sc.strjoin(df.columns)}), '
                        f'e.g. with ss.SimData(..., aliases=dict(date="Week starting"))')
            raise ValueError(errormsg)
        data_t = np.array([ss.connectors.to_time(sim, float(v)).years for v in index], dtype=float)
    else:
        data_t = date_years(tuple(index)).copy() if years else np.asarray(index, dtype=float)
    return sim_t, data_t


def step_eps(sim_t):
    """ The step of a timeline (0 for one time point), and half of it: times within that of each other are the same time point up to rounding (e.g. 84.00000015 days from 12 weeks) """
    step = np.median(np.diff(sim_t)) if len(sim_t) > 1 else 0.0
    return step, (step/2 if len(sim_t) > 1 else 1e-9)


def time_weights(sim_t, data_t, flow, annual=False):
    """
    The weights of the steps for each data time (see `lineup()`), and which data times are inside the simulated period

    A value of a flow at a time point is what happened over the step that starts there, as data at a time is
    the count over the period it starts (e.g. the cases of a week, dated by its first day). Data at a time is compared with: for a flow, the sum
    over the interval up to the next data time; for a stock or ratio, the value interpolated at that time. Data by calendar
    year (`annual`; see `by_year()`) is compared with the year it names: a flow summed over it, and a stock or ratio averaged over it.
    """
    step, eps = step_eps(sim_t)
    end = sim_t.max() + step # The end of the last step, which starts at the last time point
    if annual:
        lo, hi = data_t, data_t + 1
        inside = (lo >= sim_t.min() - eps) & (hi <= end + eps) # Only whole years, the last step included
    else:
        spacing = np.median(np.diff(data_t)) if len(data_t) > 1 else step
        lo, hi = data_t, np.append(data_t[1:], data_t[-1] + spacing) if len(data_t) else data_t
        inside = (data_t >= sim_t.min() - eps) & ((hi <= end + eps) if flow else (data_t <= sim_t.max() + eps))
    if flow or annual: # The steps that start in [lo, hi): for a flow, their sum; for a stock or ratio by year, the mean of their values
        W = ((sim_t[None,:] >= lo[:,None] - eps) & (sim_t[None,:] < hi[:,None] - eps)).astype(float)
        if not flow:
            W /= np.maximum(W.sum(axis=1, keepdims=True), 1)
    else: # As np.interp(): the first or last value outside the steps
        W = np.zeros((len(data_t), len(sim_t)))
        j = np.clip(np.searchsorted(sim_t, data_t, side='right') - 1, 0, max(len(sim_t) - 2, 0))
        f = np.clip((data_t - sim_t[j])/(sim_t[j+1] - sim_t[j]), 0, 1) if len(sim_t) > 1 else np.zeros(len(data_t))
        W[np.arange(len(data_t)), j] = 1 - f
        W[np.arange(len(data_t)), np.minimum(j+1, len(sim_t)-1)] += f
    return W, inside


def given_data(sim, data=None):
    """ The sim's data, or data given to compare with it, with its time column (e.g. `year`) as the index, as the sim's own data has """
    if data is None:
        return sim.data
    df = data
    if not any(col in ss.SimData.time_cols for col in df.columns):
        return df
    df = validate_sim_data(df)
    note_by_year(sim, df)
    return df


def note_by_year(sim, df):
    """ Say how data by calendar year (see `by_year()`) is compared with the results """
    if by_year(df):
        ss.note('the data has whole years (an integer year column), so each row is compared with the year it names: a flow summed over the year, a stock or ratio averaged over it', sim=sim)
    return


def flow_matching(sim):
    """ How each row of the data on a flow is compared with the model, said with the first row (for `fit.summarize()`), since data labeled by the end of each period is compared one period late """
    df = sim.data
    times = df.index.unique() if df is not None else []
    flows = [col for col in df.columns if (res := match_column(sim, col)) is not None and res.kind == 'flow'] if len(times) > 1 and not by_year(df) else []
    if not flows:
        return None
    return (f'Data on {sc.strjoin(flows)}: each row is compared with the model from its time to the next row\'s (the first, with {times[0]} to {times[1]}); '
            f'data labeled by the end of each period (e.g. weeks ending on a date) should have one period subtracted from its times')


def compare(sim, data=None):
    """
    Line up a sim's results with its data

    A flow (new infections, reported cases) is summed over the interval starting at each data time; a stock or ratio (a count,
    a prevalence) is interpolated at the data's time. Data by calendar year (an integer `year` column) is compared with the
    year each row names: a flow summed over the year, a stock or ratio averaged over it. A column that matches no result is
    left out (see `check_data()`).

    Returns a dict of `{column: (data values, model values)}`.

    Args:
        sim (Sim): the sim
        data (dataframe): the data (default: the sim's)
    """
    sim._check_results_ready('The sim has no results to compare with the data: run it first (after sim.restart(), call sim.run() again, since restart() only resets it)')
    df = given_data(sim, data)
    kept = sim.__dict__.get('_lined') # The data cannot change between the runs of a sim, so they are lined up with its time points once
    if kept is None or kept.df is not df or kept.t is not sim.t:
        sim_t, data_t = data_times(sim, df)
        if data_t.max() < sim_t.min() or data_t.min() > sim_t.max():
            raise ValueError(f'the data ({df.index[0]} to {df.index[-1]}) lies entirely outside the simulated period ({sim.t.start} to {sim.t.stop}).')
        kept = sim._lined = sc.objdict(df=df, t=sim.t, lined=lineup(sim, df))
    out = sc.obj()
    for col,(W,expected,_) in kept.lined.items():
        values = np.asarray(match_column(sim, col).values, dtype=float)
        out[col] = (expected, np.where(W != 0, W*values, 0).sum(axis=1)) # Only the steps used, so a value missing elsewhere (e.g. the prevalence among no one) is not read
    return out


def flow_at_data(sim, col, res=None, weights=False):
    """
    For a flow with data at a longer period than the sim's step (e.g. weekly cases from a daily model): the rows of
    the data it is compared at, and the model's totals over the same periods, as `compare()` lines them up, so a plot
    shows the model as the fit compares it (rather than per step, which looks seven times too low against weekly data).
    None for any other result, or data at the step. With `weights=True`, the matrix that sums the steps (see `sum_steps()`)
    instead of the totals.
    """
    df = given_data(sim)
    res = res if res is not None else match_column(sim, col)
    if df is None or res is None or res.kind != 'flow' or col not in df.columns:
        return None
    lined = lineup(sim, df[[col]]).get(col)
    if lined is None or not len(lined[2]) or lined[0].sum(axis=1).max() <= 1: # Each data time is one step
        return None
    W, _, rows = lined
    return rows, (W if weights else sum_steps(W, res.values))


def sum_steps(W, values):
    """ The values of a result (by time, or by run and time) summed with the weights of `lineup()`: only the steps used, so a value missing elsewhere is not read """
    values = np.asarray(values, dtype=float)
    return np.where(W != 0, W*values[..., None, :], 0).sum(axis=-1)


def flow_periods(sim, col, res, x):
    """
    For plotting a flow with data at a longer period than the step (see `flow_at_data()`): the times of each period of the run at the
    data's period (those of the data inside the run, and as many whole periods before and after them as the run has, e.g. a projection),
    and the matrix that sums the steps of each (see `sum_steps()`). `x` is the data's times as they are plotted. None for any other result.
    """
    summed = flow_at_data(sim, col, res, weights=True)
    if summed is None:
        return None
    df = given_data(sim)
    annual = by_year(df)
    sim_t, data_t = data_times(sim, df, res)
    if len(data_t) < 2: # No period to repeat
        return x[summed[0]], summed[1]
    step = 1.0 if annual else np.median(np.diff(data_t))
    sim_step, eps = step_eps(sim_t)
    first, last = data_t[0], data_t[-1] + step # Where the data's periods start and end
    n_before = max(0, int(np.floor((first - sim_t.min() + eps)/step)))
    n_after = max(0, int(np.floor((sim_t.max() + sim_step + eps - last)/step))) # To the end of the last step
    before = data_t[0] - step*np.arange(n_before, 0, -1)
    after = data_t[-1] + step*np.arange(1, n_after + 1)
    times = np.concatenate([before, data_t, after])
    W, inside = time_weights(sim_t, times, flow=True, annual=annual)
    as_x = (lambda t: int(round(t))) if annual else (lambda t: t) if not len(x) or sc.isnumber(x[0]) else ss.date # The new times, as the data's are plotted
    times = [as_x(t) for t in before] + list(x) + [as_x(t) for t in after]
    times = ss.DateArray(times) if times and isinstance(times[0], ss.date) else np.array(times)
    return times[inside], W[inside]


def plot_data(sim):
    """
    The data of a sim, by the result each column matches, for `ss.Results.plot()`: its times and values, and for a flow with
    data at a longer period than the step, the times of each period of the run and the weights that sum the model over them
    (see `flow_periods()`), so the model is shown as the fit compares it with the data, over the whole run
    """
    data = {}
    if getattr(sim, 'data', None) is None or not getattr(sim, 'results_ready', True):
        return data
    x = sim.data.index.values
    x = ss.DateArray(x) if len(x) and isinstance(x[0], ss.date) else x # As the results' time vector is, so they share an axis
    for col in sim.data.columns:
        res = match_name(sim, col)
        if res is not None:
            summed = flow_periods(sim, col, res, x)
            data[(res.module, res.name)] = (x, sim.data[col].values) + (summed or ())
    return data


def lineup(sim, data=None):
    """
    The matrix that lines up each result that has data with its data, which `compare()` uses

    For a flow, it sums the steps of the interval that starts at each data time (up to the next); for a stock or ratio,
    it interpolates linearly between the steps either side of each data time (see `time_weights()`).
    A result of a module with a timestep of its own is lined up on that module's timeline.

    Returns a dict of `{column: (W, data values, rows)}`, where the model's values at the data
    (those that are inside the simulated period and not missing, which are at these rows of the
    data) are W @ the result. A column that matches no result is left out.
    """
    df = given_data(sim, data)
    annual = by_year(df)
    weights = {} # By timeline and whether summed, since most results share them
    out = sc.obj()
    for col in df.columns:
        res = match_column(sim, col)
        if res is None:
            continue
        sim_t, data_t = data_times(sim, df, res)
        same = np.flatnonzero(np.diff(data_t) == 0)
        if res.kind == 'flow' and not annual and len(same): # A row of a flow is compared up to the next row's time, so a second row at the same time would be compared with nothing
            errormsg = f'the data on {col} has more than one row at {df.index[same[0]]}; give one row a time (e.g. the sum of the rows), or one column per group'
            raise ValueError(errormsg)
        key = (len(sim_t), res.kind == 'flow')
        if key not in weights:
            weights[key] = time_weights(sim_t, data_t, res.kind == 'flow', annual)
        W, inside = weights[key]
        expected = np.asarray(df[col], dtype=float)
        ok = inside & np.isfinite(expected)
        out[col] = (W[ok], expected[ok], np.flatnonzero(ok))
    return out
