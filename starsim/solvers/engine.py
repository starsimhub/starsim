"""
Not for the user: the base of the engines that run a declared model (`Engine`), and what they share

It exists so that the solvers read one model the same way. What it gives modules that act on a disease (`Effects`) applies to diseases written as code too, through `ss.solvers.Undeclared`.

Used with: agents and compartments; declared and coded modules
"""
import zlib
import inspect
import re
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from types import SimpleNamespace as Bunch # A plain object with attributes; much faster to read than an objdict, which matters inside the ODE's right-hand side

__all__ = ['Effects', 'Engine', 'CountState', 'StockCtx', 'convert', 'add_rows', 'at_starts', 'by_level', 'no_tables', 'kept_by_group', 'group_rows', 'init_people', 'record_people', 'people_counts', 'people_t', 'people_flows', 'crude_rates', 'p_female_birth', 'population_flows', 'hold_flows']


from .numba.compartmental import no_tables # For a step whose program holds for the whole step: see ss.solvers.numba.compartmental.step()

dwell_by_group = 'give the parameter by group instead, e.g. mean=ss.by(age=[ss.days(5), ss.days(10)]), with the disease stratified by age' # For messages: a dwell time whose parameter is a function, as compartments


def convert(val, unit, cache=None):
    """ Convert a typed quantity to a plain number in a unit: a duration to units, a rate to per unit; with a `cache` (a dict), each is converted once, unless its number is changed """
    jax_value = isinstance(val, ss.TimePar) and ss.solvers.backends.jax.is_jax(val.value) # While the model is traced (see Engine.xp)
    if cache is not None and isinstance(val, ss.TimePar) and not isinstance(val.value, np.ndarray) and not jax_value: # An array is as quick to convert as to compare, and a new one each step (a rate of a function) must not be kept
        known = cache.get(id(val))
        if known is None or known[0] is not val or changed(known[1], val.value):
            if len(cache) > 10_000: # Values made as the sim runs (e.g. by a time series) are kept with the others, so are let go of now and then
                cache.clear()
            number = np.copy(val.value) if isinstance(val.value, np.ndarray) else val.value
            known = cache[id(val)] = (val, number, convert(val, unit))
        return known[2]
    if isinstance(val, ss.TimePar):
        if isinstance(val, ss.prob): # A probability per period becomes the hazard that gives it
            period = 1.0 if val.unit is None else val.unit.to(unit).value # With no unit, the probability is per unit of the sim's time
            if jax_value:
                return -ss.solvers.backends.jax.jax().numpy.log1p(-val.value)/period
            with np.errstate(divide='ignore'): # A probability of 1 is an infinite hazard: certain within the step
                return -np.log1p(-np.asarray(val.value, dtype=float))[()]/period
        if isinstance(val, ss.Rate) and type(val.unit) is ss.internals.time.get_dur_class(unit) and val.unit.value == 1: # Already per unit (e.g. ss.perday() in a sim in days), as val.to(unit).value gives it, without making the objects (a function of the sim gives a new one each step)
            return val.rate*1.0
        return val.to(unit).value
    return val


def unconvert(val, number, unit):
    """ The reverse of `convert()`: a number, or an array, in a unit as a typed quantity like `val` """
    if not isinstance(val, ss.TimePar):
        return number
    if isinstance(val, ss.prob):
        period = 1.0 if val.unit is None else val.unit.to(unit).value
        out = sc.dcp(val)
        out.value = -np.expm1(-number*period)
        return out
    out = val.to(unit)
    out.value = number
    return out


def ratio_parts(expr):
    """ A result's numerator and denominator, if it is a ratio (scaled by a number, e.g. infection/N*1e5, is a numerator scaled by it); else the whole: so a ratio by group adds up each part before dividing (see `Engine.init_results()`) """
    BinOp, number = ss.internals.expressions.BinOp, lambda e: isinstance(e, ss.par) and e.literal and sc.isnumber(e.raw)
    if isinstance(expr, BinOp) and expr.op == '/':
        return [expr.a, expr.b]
    elif isinstance(expr, BinOp) and expr.op == '*' and number(expr.b) and isinstance(expr.a, BinOp) and expr.a.op == '/':
        return [BinOp('*', expr.a.a, expr.b), expr.a.b]
    elif isinstance(expr, BinOp) and expr.op == '*' and number(expr.a) and isinstance(expr.b, BinOp) and expr.b.op == '/':
        return [BinOp('*', expr.a, expr.b.a), expr.b.b]
    return [expr]


def expr_kind(expr):
    """ The kind of a result given as an expression that is not a ratio: a flow if it is made of flows (and numbers), else a stock """
    leaves = expr.leaves
    return 'flow' if any(isinstance(leaf, ss.internals.expressions.Flow) for leaf in leaves) and all(isinstance(leaf, (ss.internals.expressions.Flow, ss.par)) for leaf in leaves) else 'stock'


def changed(old, new):
    """ Whether the number inside a typed quantity differs from the one it was converted from, which can be changed in place: so `convert()` and `Engine.value()` convert it again """
    if isinstance(new, np.ndarray):
        return not np.array_equal(old, new)
    return old != new


def times(x, *factors):
    """ An array times each of the factors, leaving out those that are a number equal to 1 that would not change its dtype, so the values are the same, bit for bit, in fewer passes (but may be `x` itself, not a copy) """
    for f in factors:
        if not (np.ndim(f) == 0 and f == 1 and np.result_type(x, f) == x.dtype):
            x = x*f
    return x


def add_rows(out, rows, tis, vals):
    """ Add values at consecutive time points `tis` (along the first axis of `vals`) into the rows of `out` they belong to: see `ss.solvers.group_rows()` """
    r = rows[tis]
    if r[-1] - r[0] == len(r) - 1: # Each in a row of its own
        out[r[0]:r[-1]+1] += vals
        return
    firsts = np.flatnonzero(np.diff(r, prepend=-1)) # Where each row starts
    out[r[firsts]] += np.add.reduceat(vals, firsts, axis=0)
    return


def at_starts(out, rows, starts, tis, vals):
    """ Put the values at the time points among `tis` that start a row into that row of `out` """
    if len(starts) == len(rows): # Each starts a row of its own
        out[rows[tis[0]]:rows[tis[-1]]+1] = vals
        return
    first = np.isin(tis, starts)
    out[rows[tis[first]]] = vals[first]
    return


def kept_by_group(sim, mod, key):
    """ Whether a result of a module is kept by group: every one, unless the sim parameter `group_results` names the ones to keep (by name, or as "module.name") """
    names = sim.pars.group_results
    return names is None or key in sc.tolist(names) or f'{mod.name}.{key}' in sc.tolist(names)


def group_rows(sim, npts, row_bytes, budget, name=None):
    """
    The time points at which results are kept by group: each one, or the start of every few steps if each one would take more than `budget` bytes

    The time between them is the shortest of a calendar month, quarter, half-year, year, 2 years, 5 years, or 10 years
    (so that resampling to months or years takes whole rows; for a sim with no dates, 1, 2, 4, 13, 26, or 52 weeks; for one
    with no unit, or a step longer than a day, 2, 5, 10, 20, ... steps) that keeps them within the budget. A row of values
    by group then holds a flow added up over its steps, and anything else as it is at the start of them (so a ratio of
    states is the ratio then). See `ss.Result.select()`.

    Args:
        npts (int): the number of time points
        row_bytes (float): the memory the results take at each time point
        budget (float): the most memory they may take
        name (str): the module whose results they are, to say so in a note

    Returns the row of each time point and the time point each row starts at, or (None, None) for every time point.
    """
    columns = [] if sim.data is None else sim.data.columns
    if npts*row_bytes <= budget or npts <= 2 or getattr(sim.solver, 'rescale', False): # With rescaling, the scale differs at each step, and is applied to each one
        return None, None
    elif any('[' in str(col) for col in columns): # Data by group, which are compared with the results at each step
        return None, None
    most = max(int(budget//row_bytes), 2) # The most rows that fit
    need = int(np.ceil((npts - 1)/(most - 1))) # The fewest steps per row
    days = float(sim.t.dt.days) if sim.unit is not None else None
    if days is not None and days <= 1 and sim.t.calendar is not None and len(sim.t.timevec) == npts: # Calendar months, quarters, half-years, and years, so that resampling to them (see ss.Result.resample()) takes whole rows
        idx = pd.DatetimeIndex(sim.t.timevec)
        month = np.asarray(idx.year*12 + idx.month - 1)
        ladder = [(label, np.unique(month//m, return_inverse=True)[1]) for m,label in [(1, 'month'), (3, 'quarter'), (6, 'half-year'), (12, 'year'), (24, '2 years'), (60, '5 years'), (120, '10 years')]]
    else:
        if days is not None and days <= 1:
            steps = [max(int(round(d/days)), 1) for d in [7, 14, 28, 91, 182, 364]]
        else:
            steps = [m*10**e for e in range(8) for m in [1, 2, 5]]
        unit = sim.unit or 'step'
        ladder = [(f'{k} {unit}s' if days is None else f'{k*days:g} days', np.arange(npts)//k) for k in steps if k >= need]
    span, rows = next(((span, rows) for span,rows in ladder if rows[-1] < most), (f'{need} steps', np.arange(npts)//need)) # Each `span`, from the start
    starts = np.flatnonzero(np.diff(rows, prepend=-1))
    step = 'step' if days is None else f'step ({days:g} day{"s" if days != 1 else ""})'
    ss.note(f'the results of "{name}" are kept by group every {span} (a flow added up over them), since every {step} would take {npts*row_bytes/1e6:,.0f} MB; '
            f'name the results to keep by group with group_results=[...] to keep them more often', sim=sim)
    return rows, starts


def is_step_function(raw):
    """ Whether a value that varies in time (or an `ss.by` of them) is a step function, so is held for each step """
    items = raw.items if isinstance(raw, ss.by) else [raw]
    return all(not isinstance(v, ss.internals.parameters.TimeValue) or (isinstance(v, ss.timeseries) and v.interpolation == 'step') for v in items)


def runs_compartments(sim):
    """ Whether the sim runs as compartments: its solver is chosen (as it is once the sim is initialized), and is not agents """
    return sim.solver is not None and not sim.solver.agents


def people_mods(sim):
    """ The declared modules whose states hold people """
    return [mod for mod in sim.declared if mod.graph.people_states]


def people_flow(tr):
    """ The flow of people a transition makes: 'death' (people who die, not a count leaving, such as bacteria in water decaying), 'emigration' (people leaving alive: ss.emigration()), 'birth' (ss.birth(), or ss.unborn >> S), or None """
    if tr._deaths is not None and tr.people:
        return 'death'
    elif tr._outflow and tr.migration:
        return 'emigration'
    elif tr._inflow and tr.people and not tr.migration:
        return 'birth'
    return None


def init_people(sim):
    """ In a compartmental run, the results that agents give the sim (alive, birth, death, emigration), made with the other results, so they can be read during the run, as with agents; filled in as the declared modules record theirs (see `record_people()`) """
    mods = people_mods(sim)
    if not runs_compartments(sim) or 'alive' in sim.results or not mods:
        return
    t = mods[0].t # On the timeline of the first disease, whose states hold everyone (see people_counts())
    kw = dict(module='People', timevec=t.timevec, scale=False)
    sim.results += [
        ss.StockResult('alive', label='Number alive', values=np.zeros(t.npts), **kw),
        ss.FlowResult('birth', label='Births', values=np.zeros(t.npts), **kw),
        ss.FlowResult('death', label='Deaths', values=np.zeros(t.npts), **kw),
        ss.FlowResult('emigration', label='Emigrants', values=np.zeros(t.npts), **kw),
    ]
    return


def record_people(sim, ti=None, keys=None):
    """ In a compartmental run, the results that agents give the sim (alive, birth, death, emigration), from the declared states and flows: at every time point, or at `ti` (only `keys`, if given) """
    if not runs_compartments(sim) or 'alive' not in sim.results:
        return
    if ti is None:
        counts = people_counts(sim, lambda mod, key: np.asarray(mod.results[key].values, dtype=float))
    elif len({mod.t.npts for mod in sim.declared}) > 1: # Modules on different timelines: worked out once the run is done
        return
    else: # One step: from the results they add up, found once
        plan = people_plan(sim)
        for key in keys or ['alive', 'birth', 'death', 'emigration']:
            if key in sim.results:
                sim.results[key][ti] = sum(r.values[ti] for r in plan[key]) # Not as Python floats, which sum() adds up more exactly than the whole run does
        return
    for key in keys or ['alive', 'birth', 'death', 'emigration']:
        if key not in sim.results: # A flow that nothing in the sim makes, dropped when the sim was finalized (see Sim.drop_unused_flows())
            continue
        if ti is None:
            sim.results[key][:] = counts[key]
        else:
            sim.results[key][ti] = counts[key]
    return


def people_plan(sim):
    """ The results that the sim's results about people add up, as `people_counts()` finds them: those of the states that hold everyone, and of each flow of people; found once (and again if a declared module is added) """
    engine = sim.declared[-1].engine
    if engine.people_plan is None:
        mods = people_mods(sim)
        plan = sc.obj(alive=[mods[0].results[state.name] for state in mods[0].graph.people_states], birth=[], death=[], emigration=[])
        for mod in mods:
            for tr in mod.graph.transitions.values():
                flow = people_flow(tr)
                key = tr._deaths if flow == 'death' else tr.name
                if flow is not None and key in mod.results:
                    plan[flow].append(mod.results[key])
        engine.people_plan = plan
    return engine.people_plan


def people_counts(sim, get):
    """ The number alive, the births, the deaths, and the emigrants of a compartmental sim, from the results of its declared modules, as `get(mod, key)` gives them (of one run, or of many with a run axis first); or None if it has no people """
    mods = people_mods(sim)
    if not mods:
        return None
    first = mods[0] # Each disease's states hold everyone
    alive = sum(get(first, state.name) for state in first.graph.people_states)
    gone = dict(birth=0, death=0, emigration=0)
    has = lambda mod, key: key in mod.results or key in getattr(mod.engine, 'held_flows', {}) # Including the births and deaths of everyone, once the run is done (see hold_flows())
    for mod in mods:
        for tr in mod.graph.transitions.values():
            flow = people_flow(tr)
            key = tr._deaths if flow == 'death' else tr.name # The result of the deaths, or of the transition
            if flow is not None and has(mod, key):
                gone[flow] += get(mod, key)
    return sc.obj(alive=alive, **{key:np.broadcast_to(val, alive.shape).copy() for key,val in gone.items()})


def people_flows(sim):
    """
    The sim's flows of people that its modules can make, whatever their rates: 'birth', 'death', and 'emigration', from the transitions of
    the declared modules (`ss.death(rate=0)` has deaths, which are all zero; a sim with no deaths at all has no `death`), and from `ss.Births`
    and `ss.Deaths`; a module written as code adds its own as it asks for them (see `People.request_death()`)
    """
    out = {people_flow(tr) for mod in sim.declared for tr in mod.graph.transitions.values()} - {None}
    for mod in sim.modules:
        if isinstance(mod, ss.Births):
            out.add('birth')
        elif isinstance(mod, ss.Deaths):
            out.add('death')
    return out


def people_t(sim):
    """ The timeline of the sim's results about people: as agents, the sim's; in a compartmental run, that of the first declared module whose states hold everyone (see `init_people()`) """
    mods = people_mods(sim)
    return mods[0].t if runs_compartments(sim) and mods else sim.t


def crude_rates(birth, death, alive, dt_year):
    """ The crude birth and mortality rates (`cbr`, `cmr`), per 1,000 people per year: the births and deaths of each step over the people alive at its start, the same way whatever made them """
    per = lambda x: np.divide(x, alive, out=np.zeros(np.shape(alive)), where=np.asarray(alive)>0)*1000/dt_year
    return per(birth), per(death)


def p_female_birth(sim, tr):
    """
    The chance a child born by an inflow is female: the birth's own (`ss.birth(p_female=)`, `ss.Pregnancy(p_female=)`), or else
    the people's fraction at birth (at age 0) if their fraction female is by age, as a named population's is (see `ss.People`);
    None for an inflow that is not a birth, or for a birth whose children are female as anyone added is (agents: see `ss.People`)
    or by the split of a sex dimension (compartments)

    Args:
        sim (Sim): the sim
        tr (Transition): the inflow
    """
    if not (getattr(tr, 'per_capita', False) or getattr(tr, 'birth_on', None) is not None) or getattr(tr, 'migration', False):
        return None
    if tr.p_female is not None:
        return tr.p_female
    people = sim.people
    if people is not None and people.female_by_age is not None:
        return people.p_female
    named = ss.data.metadata_of(sim) # A compartmental run takes the population's split, not its people
    if named is not None and getattr(named, 'female', None) is not None and named.counts[0] > 0:
        return float(named.female[0]/named.counts[0])
    return None


def female_fraction(p, tr):
    """ The fraction of children born female, from `p_female_birth()` (a number or a Bernoulli), for a compartmental run """
    if isinstance(p, ss.bernoulli):
        p = p.pars.p
    if not sc.isnumber(p) or not 0 <= p <= 1:
        errormsg = f'p_female of "{tr.name}" must be a fraction from 0 to 1 (or ss.bernoulli(p)) in a compartmental run, not {p!r}; for one that differs between people, run with solver="abm"'
        raise ValueError(errormsg)
    return float(p)


def population_flows(mod):
    """
    The results of the births and deaths of everyone that a declared module holds (`ss.Sim(demographics=[ss.birth(...), ss.death(...)])`: see
    `ss.solvers.init_flows()`), which it keeps only during the run: once it is finalized, the sim's own (`birth`, `death`) are the
    results to read, the same whatever form gave them; the transitions stay (e.g. `ss.modify(sir.births, ...)`)
    """
    graph = getattr(mod, 'graph', None)
    trs = [] if graph is None else [tr for tr in graph.transitions.values() if tr.of_population and not tr.migration and (tr._inflow or tr.dies or tr.may_die)]
    return [key for tr in trs for key in [tr.name] + [f'{tr.name}.{end}' for end in tr._ends]]


def hold_flows(sim, restore=False):
    """ Take the results of the births and deaths of everyone out of the declared modules once the sim is finalized (see `population_flows()`), kept by their engines; or (`restore=True`) put them back, for a restart """
    for mod in sim.declared:
        engine = mod.engine
        if restore:
            for key,res in getattr(engine, 'held_flows', {}).items():
                mod.results[key] = res
            engine.held_flows = {}
        else:
            engine.held_flows = {key:mod.results.pop(key) for key in population_flows(mod) if key in mod.results}
    return


def by_level(levels, n):
    """ The positions of the entries at each of n levels, as where each level's start and end, and the positions in order (`np.flatnonzero(levels == i)` for each level, by one sort) """
    order = np.argsort(levels, kind='stable')
    return np.searchsorted(levels[order], np.arange(n + 1)), order


def no_set_count(mod, name):
    """ Setting the number of agents in a state (`sir.I.n = 0`), which does not say which agents: they are set by their UIDs instead """
    raise ss.CapabilityError(f'{mod}.{name}.n is the number of agents in {name}, which does not say which of them to change.\n'
                             f'     Set the agents themselves, e.g. {mod}.{name}[uids] = False and {mod}.<the state they go to>[uids] = True, or move them with ss.move({mod}.{name}, <the state they go to>, n=...).')


class CountState:
    """
    A state as it is at run time when it holds a count rather than agents

    It exists so that code reading a state, such as `dis.I`, also works in a compartmental run.

    Args:
        engine (Engine): the engine that holds the values
        state (`ss.State`): the declared state
    """
    def __init__(self, engine, state):
        self.engine = engine
        self.state = state
        self.name = state.name
        return

    def __repr__(self):
        return f'CountState({self.name}, n={self.n:n})'

    @property
    def n(self):
        """ The number in this state """
        return self.engine.count([self.state])

    @n.setter
    def n(self, value):
        """ Set the number in this state, keeping its split between groups: a manual override, which for a state of people warns, since it adds or removes them (to move them, use `ss.move()`) """
        if self.state.people:
            name = f'{self.engine.mod.name}.{self.name}'
            ss.warn(f'Setting {name}.n adds or removes people, unless another state is changed to match. To move people between states, use ss.move({name}, <the state they go to>), with n= or p= for some of them; to change the numbers without this warning, edit {self.engine.mod.name}.y.')
        self.engine.set_count(self.state, value)
        return

    @property
    def frac(self):
        """ The number in this state as a fraction of the module's people """
        return self.engine.frac([self.state])

    def sum(self, *args, **kwargs):
        """ The number of agents in this state, which a compartmental run does not have (as `people.alive.sum()`); the number of people in it is `.n` under every solver """
        self.no_agents('.sum()')

    def __getattr__(self, attr):
        ss.internals.v3_deprecations.check_attr(type(self), attr) # One of Starsim v3's, e.g. count()
        raise AttributeError(f'{type(self).__name__!r} object has no attribute {attr!r}')

    def __or__(self, other):   return ss.internals.conditions.as_cond(self) | ss.internals.conditions.as_cond(other) # As a condition, as agents' states are, e.g. (sir.I | sir.R).n
    def __ror__(self, other):  return ss.internals.conditions.as_cond(other) | ss.internals.conditions.as_cond(self)
    def __and__(self, other):  return ss.internals.conditions.as_cond(self) & ss.internals.conditions.as_cond(other)
    def __rand__(self, other): return ss.internals.conditions.as_cond(other) & ss.internals.conditions.as_cond(self)
    def __invert__(self):      return ~ss.internals.conditions.as_cond(self)

    @property
    def rows(self):
        """ Its rows in the disease's compartments (`dis.y`): one, or one for each stage, e.g. `sir.y[sir.I.rows].sum(0)` is the number in I in each group """
        return list(self.engine.state_comps[self.name])

    def no_agents(self, what):
        """ A read of agents, which a compartmental run does not have (e.g. a module that reads each person's state, run beside the compartments) """
        raise ss.CapabilityError(f'{self.engine.mod.name}.{self.name}{what} was asked for, but a compartmental run has the number in each state ({self.engine.mod.name}.{self.name}.n), not agents.\n'
                                 f'     Run with solver="abm", e.g. ss.Sim(..., solver="abm") or sim.new(solver="abm").run(); a module written as code that reads agents can say so with compartmental = False, so that solver="auto" runs them.')

    @property
    def uids(self):
        """ Agents, which a compartmental run does not have """
        self.no_agents('.uids')

    @property
    def raw(self):
        """ Each agent's value, which a compartmental run does not have """
        self.no_agents('.raw')

    def __getitem__(self, key):
        self.no_agents('[...]')


class Evaluating:
    """
    What an engine is evaluating for, set for a block of code and restored after it, whatever happens in it (see `Engine.evaluating()`)

    The flags are the engine's attributes of the same names with a leading underscore: `by_group` (rates for each group rather than
    for each agent), `uids` and `for_uids` (the agents, and whether each value is for them), `strain`, `route` and `routes`, `rtr`,
    `src`, `leaving` and `drawing`; what each means is said where the engine reads it.
    """
    __slots__ = ['engine', 'flags', 'saved']

    def __init__(self, engine, flags):
        self.engine = engine
        self.flags = flags
        return

    def __enter__(self):
        engine = self.engine
        self.saved = [(key, getattr(engine, key, None)) for key in self.flags]
        for key,val in self.flags.items():
            setattr(engine, key, val)
        return engine

    def __exit__(self, *args):
        for key,val in self.saved:
            setattr(self.engine, key, val)
        return False


class Effects(sc.prettyobj):
    """
    What the engine of every disease gives the modules that act on it, whether the disease is declared or written as code: the modifiers
    and products active on its quantities (`mult_raw()`, `contact_mult()`), for the people their conditions select (`selector`), in the sim's unit

    Args:
        module (`ss.Module`): the module
        sim (`ss.Sim`): the sim
    """
    agents = False # Whether it runs the disease's states as agents
    compartmental = False # Whether it runs them as compartments; a disease written as code does neither
    joint = None # In a compartmental run, the diseases whose states are tracked jointly with this one's, if any: see ss.solvers.JointStates
    _dt = None # The timestep it was last worked out for, and its value: see dt
    _uids = _src = _rtr = _leaving = None # What a block is evaluated for, set by evaluating() (see Evaluating) and read where it matters
    _for_uids = _unmodified = _drawing = _own_rates = False
    _ti = None # The time point people are back-dated to, while they are: see ti, and Agents.backfill()
    _selector = _net_mods = _met = None # Made when first needed: see selector, net_mods(), and met_counts()
    _warned_short = False # Whether people left short of a step have been warned about: see check_short()
    rel_adjust = None # Multipliers on infectiousness and susceptibility by dimension, once worked out: see init_adjust()
    derived_res = flow_derived = None # The results kept by a stratification of their own, once the results are made: see init_results()
    stocks_start = None # The counts by group at the start of the step, kept for the results by group worked out with its flows: see record_states()
    res_found = res_scale = None # The results found, and how they are scaled, as they are kept: see find_results() and write_scale()
    people_plan = None # Of the last declared module, the results that the sim's results about people add up: see people_plan()

    def __init__(self, module, sim):
        self.mod = module
        self.sim = sim
        self.cache = dict() # Values for the current step
        self.converted = dict() # Typed values converted to the sim's unit: see convert()
        return

    @property
    def dt(self):
        """ The module's timestep, in the sim's unit (worked out again only if the timestep is replaced) """
        dt = self.mod.t.dt
        cached = self._dt
        if cached is None or cached[0] is not dt:
            cached = self._dt = (dt, dt.to(self.sim.unit_base).value)
        return cached[1]

    def convert(self, val):
        """ Convert a typed quantity to a plain number in the sim's unit: a duration to units, a rate to per unit; each is converted once, unless its number is changed """
        return convert(val, self.sim.unit_base, self.converted)

    @property
    def selector(self):
        """ Evaluates conditions for this module: see `ss.internals.conditions.Selector` """
        if self._selector is None:
            self._selector = ss.internals.conditions.Selector(self.sim, self.mod)
        return self._selector

    def contact_mult(self, name):
        """ The multiplier on the contacts of a network from the modifiers of its `n_contacts` (e.g. `ss.modify('school.pars.n_contacts', multiply=0.2)`): 1 if it has none """
        mods = self.sim.modifiers.get((name, 'par', 'n_contacts')) if name is not None else None
        if not mods:
            return 1.0
        key = ('contacts', name, None)
        if key not in self.cache:
            self.cache[key] = ss.connectors.contact_mult(self, name, mods)
        return self.cache[key]

    def clip(self, value, path):
        """ A modified rate, duration, or multiplier that has gone below 0 (e.g. by add=) is 0; the first time, a warning says so, and sim.what_modifies() reports it """
        if isinstance(value, dict): # A value for each route, e.g. beta=dict(random=..., sexualnet=[...])
            return {k:[self.clip(x, path) for x in v] if isinstance(v, (list, tuple)) else self.clip(v, path) for k,v in value.items()}
        if ss.solvers.backends.jax.is_jax(value): # While the model is traced (see Engine.xp): clipped without the note
            return ss.solvers.backends.jax.jax().numpy.maximum(value, 0)
        if np.any(np.asarray(value) < 0):
            if path not in self.sim.clipped:
                self.sim.clipped.add(path)
                ss.warn(f'the modifiers of {path} made it negative, so it was set to 0 where it was')
            value = np.maximum(value, 0)
        return value

    def reduce(self, value, state=None, what=None):
        """ A modified value as the engine uses it; see the subclasses """
        return value

    def current_par(self, name, uids=None):
        """ A parameter with the modifiers active on it, in its own type: one value, or, if they differ between people, one for each of `uids` (see `ss.Disease.current_value()`) """
        raw = self.mod.pars[name]
        raw = raw.raw if isinstance(raw, ss.par) else raw
        mods = self.sim.modifiers.get((self.mod.name, 'par', name))
        value = self.convert(raw)
        if mods:
            value = self.clip(self.reduce(ss.connectors.combine(mods, value, self), what=name), f'{self.mod.name}.pars.{name}')
        if np.ndim(value) and uids is not None:
            value = np.asarray(value)[uids]
        return unconvert(raw, value, self.sim.unit_base)

    def init_pars(self):
        """ For a module written as code: the parameters its code reads from `self.pars`, with their base values, which have modifiers (see `write_pars()`) """
        reads = getattr(self.mod, 'allow_modifiers', ())
        self.base_pars = {name:self.mod.pars[name] for (modname, kind, name) in getattr(self.sim, 'modifiers', ()) if modname == self.mod.name and kind == 'par' and name not in reads}
        return

    def write_pars(self):
        """ Put the modified value of each of these parameters in `self.pars`, which is what the module's code reads """
        for name in self.base_pars:
            self.mod.pars[name] = self.base_pars[name] # current_par() reads the base value
            value = self.current_par(name)
            vals = np.ravel(getattr(value, 'value', value))
            if np.ptp(vals):
                raise ss.CapabilityError(f'the modifiers of {self.mod.name}.pars.{name} give it a value for each person, but "{self.mod.name}" is written as code and reads one value, self.pars.{name}. '
                                         f'Read self.current_value(\'{name}\', uids) in its code, and say so in its class: allow_modifiers = (\'{name}\',).')
            if np.ndim(getattr(value, 'value', value)): # The same for everyone, e.g. by a condition on the population
                value = type(value)(vals[0]) if isinstance(value, ss.TimePar) else vals[0]
            self.mod.pars[name] = value
        return

    def reset_pars(self):
        """ Parameters are back to their base values after the run """
        self.mod.pars.update(self.base_pars)
        return

    def unapplied_par(self, name, mods):
        """ Why a module written as code would not apply the modifiers (`mods`) on a parameter, or None if it would """
        mod = self.mod
        value = mod.pars[name]
        value = value.raw if isinstance(value, ss.par) else value
        if not (sc.isnumber(value) or isinstance(value, ss.TimePar)):
            return f'"{name}" of "{mod.name}" is a {type(value).__name__}, and a module written as code reads a number, a rate, a probability, or a duration from a parameter a modifier changes. Modify its rel_sus or rel_trans, or declare the disease (see ss.Disease).'
        if name not in getattr(mod, 'allow_modifiers', ()) and any(ss.internals.conditions.on_people(getattr(m, '_who_now', None)) for m in mods):
            return (f'"{mod.name}" is written as code, so it reads one value of "{name}", self.pars.{name}, which cannot differ between people. '
                    f'Read self.current_value(\'{name}\', uids) in its code, and say so in its class: allow_modifiers = (\'{name}\',).')
        return None

    def mult_raw(self, kind, name=None, state=None):
        """ The multiplier on a quantity that is not a parameter (`rel_sus`, `rel_trans`, or a transition's rate) from the modifiers active on it, at least 0 (1 if there are none) """
        mods = self.sim.modifiers.get((self.mod.name, kind, name))
        if not mods:
            return 1.0
        return self.clip(self.reduce(ss.connectors.combine(mods, 1.0, self), state=state, what=name or kind), f'{self.mod.name}.{name or kind}')


class Engine(Effects):
    """
    Base class for the engines that run a graph

    It exists to keep what does not depend on the solver in one place.

    Each engine (`ss.solvers.Compartmental`, and `ss.solvers.Agents` with its variant `Events`) defines the rest, in its
    own terms (as agents, uids; in compartments, fractions of each state and group):

    - `define()`: put the run-time form of the declared states on the module, and make its distributions
    - `init_pre()`: lay out what the run needs, before the people are initialized
    - `init_post()`: set the starting values, once the people are initialized
    - `step_state()`: the part of a step before the interventions: what changes with no contact with others
    - `step()`: the part of a step after the interventions, including transmission
    - `arrive()`: add the people who arrive in a step
    - `force()`: move people to a state now, by a delivery; returns how many moved
    - `move_states()`: move people out of some states into another
    - `move_some()`: a one-off move from code (`ss.move()`)
    - `whole_steps()`: a time as a number of whole steps
    - `backfill_burnin()`: place the people part way through at the start (see `ss.Pregnancy`'s `burnin=`)
    - `n_people()`: the number of people, in all or by group
    - `count()`: the number of people in some states, in all or by group
    - `set_count()`: set the number of people in a state
    - `stock()`: the number in a state, as an expression reads it
    - `exposure()`: exposure to the people in a state
    - `prop()`: the value of a property of people, as an expression reads it
    - `attr()`: the value of an attribute, as an expression reads it
    - `clock()`: the value of a clock (`X.time_in`), as an expression reads it
    - `held_frac()`: the fraction holding a product, as an expression reads it
    - `mother()`: the value of an expression for each person's mother (`ss.mother()`)
    - `call_uids()`: call a function that takes uids
    - `note_counter()`: note a counter whose levels are not one apart, if it matters to this engine

    Args:
        module (`ss.Module`): the module whose graph is run
        sim (`ss.Sim`): the sim
        solver (str): the solver it is laid out for, if not the sim's (the ODE, when it is laid out to choose the solver: see `ss.solvers.choose.lay_out()`)
        graph (`ss.internals.graph.Graph`): the part of the module's graph it runs, if not all of it (the counts of an agent run: see `Compartmental._for_counts()`)
    """
    xp = np # The array namespace the values are worked out in: NumPy, or JAX's while the model is traced as a function of its parameters (see ss.fitting.gradients.traced())
    max_map_bytes = 2e9 # The most memory a map between groups may take in a compartmental run (see dim_map())
    group_bytes = 100e6 # The most memory that a module's results may take by group in one run; above it, they are kept every few steps (see ss.solvers.group_rows())

    def __init__(self, module, sim, solver=None, graph=None):
        super().__init__(module, sim)
        self.solver = solver or sim.solver
        self.graph = module.graph if graph is None else graph
        self.fixed = dict() # Converted values of plain parameters, which hold for the whole run
        self.arities = dict() # Whether each user function takes uids: see takes_uids()
        self.held_series = dict() # Values that vary in time, at the start of each step of the sim: see held_value()
        self._seed_seqs = dict() # The seed sequence of each stream of random numbers, by seed: see make_rng()
        self.rng = self.make_rng() # For draws that are not per agent
        self.dwells = sc.obj() # Dwell-time information for each transition that has one
        self.flowcounts = {name:0.0 for name in list(self.graph.transitions) + self.graph.destinations()} # Events in the current step, and those of each destination of a transition with several ('cin.X')
        self.stocks = dict() # The number in each state at the start of the step
        self._by_group = False # Whether rates are being worked out for groups rather than for agents (in an agent-based run, e.g. the amount of an inflow)
        self.strain = None # The position of the module's strain dimension, if it has one
        self.move_levels = dict() # For each transition with move=: see moves()
        self._strain = None # The strain whose force of infection is being worked out
        self._routes = None # For a transmission with a beta for each route, the beta of each term of the mixing: see Compartmental.route_betas()
        self._route = None # As agents, the route (its name and itself) a transmission's beta is being worked out for: see Agents.route_beta()
        self.routed = set() # In a compartmental run, the ids of the betas applied to the exposure through each route instead: see Compartmental.route_betas()
        self.register = None # The movement register, as arrays for the kernels
        self._smooth = None # Whether any value varies smoothly in time, once worked out: see smooth
        self.year = None # The year that values that vary smoothly in time are taken at, the middle of the step (None for its start, sim.now)
        self.immune_states = [] # Protection between strains: the states whose people can be infected again, and the protection by level in a state (see init_immunity())
        self.protect = {}
        self.kernel_rng = None # The random numbers of a run stepped by the kernels: see init_program()
        return

    #%% What the engines share

    def step_funcs(self):
        """ Call the module's custom per-step functions, after its transitions """
        for func in self.graph.funcs.values():
            ss.utils.call_fn(func, self=self.mod, sim=self.sim)
        return

    def shrink(self):
        """ Drop the sim and the arrays the run worked in, for saving; the results are kept on the module """
        def big(val, depth=0): # Whether it is or holds a large array, e.g. the values of each agent kept for the run (lifelong, as agents), or who moved in the last step (events and batches)
            if isinstance(val, np.ndarray):
                return val.nbytes > 1000
            if depth < 3 and isinstance(val, (dict, list, tuple, Bunch)):
                vals = vars(val).values() if isinstance(val, Bunch) else val.values() if isinstance(val, dict) else val
                return any(big(v, depth+1) for v in vals)
            return False
        arrays = [key for key,val in vars(self).items() if key not in ['mod', 'graph', 'dists', 'dwells'] and big(val)] # Not the structure of the model, or its distributions, which are shrunk with the sim's
        ss.utils.shrink(self, ['sim', '_selector', 'cache', 'series', 'deliveries', 'program', 'register', 'shifts', 'jax_run', 'held_series', 'in_people', 'res_values'] + arrays + ['compiled']*isinstance(getattr(self, 'compiled', None), dict)) # The selector holds the sim, the cache the values per agent, compiled (as agents) the functions of its expressions, the series the tables of a compartmental run, held_series the values in time of each step, and in_people and res_values the module's results
        return

    def own_dists(self):
        """ The engine's distributions, by their paths in it, for the sim to seed (see `ss.internals.dists.sim_dists()`): those it draws from (`dists`, as agents) and its delays' """
        out = {('dists', key):dist for key,dist in (getattr(self, 'dists', None) or {}).items() if isinstance(dist, ss.Dist)}
        for name,dw in self.dwells.items():
            out.update({('dwells', name, key):getattr(dw, key) for key in ['dist', 'raw'] if isinstance(getattr(dw, key, None), ss.Dist)})
        return out

    def make_rng(self, stream=0, seed=None):
        """
        The random numbers of the engine: stream 0 for draws made in Python, 1 for the kernels, 2 for the events of a register at the start; from the sim's seed (or the one given) and the name that seeds the module (see `ss.internals.dists.seed_names()`), so no two modules share them

        Once the sim is initialized, the seed sequences are kept, since a rerun (`sim.restart()`) makes several and working each out again is a large part of a small run
        """
        seed = int((self.sim.pars.rand_seed if seed is None else seed) or 0)
        key = (seed, stream)
        seqs = self._seed_seqs
        seq = seqs.get(key)
        if seq is None:
            name = ss.internals.dists.seed_names(self.sim).get(self.mod.name, self.mod.name)
            seq = np.random.SeedSequence([seed, zlib.crc32(name.encode()), stream])
            if getattr(self.sim, 'initialized', False): # The modules, and so their names, are settled (not for a stand-in sim, e.g. for describe())
                if len(seqs) > 100: # E.g. a fit with a new seed for each run
                    seqs.clear()
                seqs[key] = seq
        return np.random.Generator(np.random.PCG64(seq))

    #%% Dimensions

    def init_dims(self):
        """
        Work out which dimensions each state has

        A state that a dimension does not apply to (a count, or a state left out of
        `states=`) is kept at the first level of that dimension.
        """
        sim = self.sim
        graph = self.graph
        coords = sim.groups.group_coords
        own = {strat.name:strat for strat in graph.strats}
        for tr in graph.inflows: # A birth rate per person for each level of a property of people: births from the people at each level
            if getattr(tr, 'per_capita', False) and self.by_dims(tr.per_person, space=False):
                tr.rate, tr.by_level = self.per_level(tr.per_person)
        self.applies = sc.obj() # For each state: whether each dimension applies to it
        self.state_split = sc.obj() # The fraction of a state's initial people (or count) in each group
        self.inflow_splits = sc.obj() # Where an inflow into each state arrives
        self.inflow_factors = sc.obj() # The same, as a factor for each dimension
        self.inflow_local = sc.obj() # The same, for an inflow whose rate is worked out for each place, so is already the inflow there
        self.collapse = sc.obj() # The group that each group's members are counted in
        self.maps = dict()
        for state in graph.states.values():
            flags = []
            split = np.ones(sim.groups.n_groups)
            inflow = np.ones(sim.groups.n_groups)
            local = np.ones(sim.groups.n_groups)
            collapse = np.arange(sim.groups.n_groups)
            factors = []
            for d,strat in enumerate(sim.groups.strats):
                names = own[strat.name].states if strat.name in own else ([] if strat.states is not None else None)
                if getattr(strat, 'stages_of', None) is not None: # The stages of a transfer: for its own module's states only
                    names = (strat.states or [s.name for s in graph.people_states]) if strat.stages_of[0] == self.mod.name else []
                flag = bool(state.people or strat.kind == 'space') if names is None else state.name in names # A place applies to everything; other properties of people, to people
                if strat.kind == 'disease': # The compartments of another disease, tracked jointly with this one: see ss.solvers.JointStates
                    flag = bool(state.people) and self.mod.name in strat.holders
                levels = coords[:, d]
                first = levels == 0
                if flag:
                    split = split*strat.fracs(coords)
                    frac = first if strat.kind == 'age' else strat.fracs(coords) if state.people else np.full(len(levels), 1/strat.n) # People are born into the youngest group, and a count's inflow is a total shared evenly between its levels
                    inflow = inflow*frac
                    factors.append(frac)
                    local = local*(1.0 if strat.kind == 'space' else frac)
                else:
                    split = split*first
                    inflow = inflow*first
                    factors.append(first.astype(float))
                    local = local*first
                    collapse = collapse - levels*int(sim.groups.group_mults[d])
                flags.append(flag)
            if sim.groups.joint is not None and all(flags[d] for d in sim.groups.joint[0]): # A split over several dimensions at once replaces the product of their own splits
                ds, grid = sim.groups.joint
                product = np.prod([sim.groups.strats[d].fractions[coords[:, d]] for d in ds], axis=0)
                split = split*np.divide(grid[tuple(coords[:, d] for d in ds)], product, out=np.zeros(sim.groups.n_groups), where=product>0)
            if sim.groups.joint is not None and not sim.groups.joint_from_people and all(flags[d] for d in sim.groups.joint[0]): # Newborns too, as agents draw them (see Groups.draw_given())
                ds, grid = sim.groups.joint
                ages = tuple(k for k,d in enumerate(ds) if sim.groups.strats[d].kind == 'age')
                cond = grid/np.maximum(grid.sum(axis=tuple(k for k in range(len(ds)) if k not in ages), keepdims=True), 1e-300) # Newborns: the others given their age group (or the joint split itself, with no age)
                product = np.prod([sim.groups.strats[d].fractions[coords[:, d]] for k,d in enumerate(ds) if k not in ages], axis=0)
                inflow = inflow*np.divide(cond[tuple(coords[:, d] for d in ds)], product, out=np.zeros(sim.groups.n_groups), where=product>0)
            self.applies[state.name] = np.array(flags, dtype=bool)
            self.state_split[state.name] = sim.groups.fold(split) # People in a group with no level of a dimension (outside its who=) are counted at its first level
            self.inflow_splits[state.name] = sim.groups.fold(inflow)
            self.inflow_factors[state.name] = factors
            self.inflow_local[state.name] = sim.groups.fold(local)
            self.collapse[state.name] = sim.groups.folded(collapse)
        strains = [d for d,strat in enumerate(sim.groups.strats) if strat.kind == 'strain' and strat.name in own]
        if len(strains) > 1:
            errormsg = f'"{self.mod.name}" has more than one strain dimension ({sc.strjoin(sim.groups.strats[d].name for d in strains)}); a person carries one strain of a disease at a time, so combine them into one'
            raise ValueError(errormsg)
        self.strain = strains[0] if strains else None
        self.foreign = set() # In joint states: the dimensions that only another disease's states have, whose level this one's people keep
        if self.joint is not None:
            people = [state.name for state in graph.people_states]
            self.foreign = {d for d,strat in enumerate(sim.groups.strats) if strat.kind != 'disease' and not any(self.applies[name][d] for name in people)}
        return

    def by_dims(self, expr, space=True):
        """ The dimensions of the sim that the values by level (`ss.by`) in an expression are given for, as indices; with space=False, not the places """
        groups = self.sim.groups
        names = [strat.name for strat in groups.strats]
        dims = {names.index(dim) for leaf in expr.leaves if isinstance(leaf, ss.par) and isinstance(leaf.raw, (ss.by, ss.internals.parameters.by_func)) for dim in leaf.raw.dims if dim in names}
        return sorted(d for d in dims if space or groups.strats[d].kind != 'space')

    def per_level(self, rate):
        """
        A birth rate per person given for each level of some dimensions (`ss.birth(S, rate=ss.by(species=mu))`), as the inflow it is: the
        number of people counted by the rate at their level (a weighted count, see `ss.internals.expressions.Count`), born at that level; a newborn is
        in the youngest age group and of either sex, so those are the sum over their levels (counts are already in the same place).
        Returns the rate, and the dimensions whose levels the births are at (for `describe()`).
        """
        groups = self.sim.groups
        people = sum(self.graph.people_states[1:], self.graph.people_states[0])
        kept = [d for d in self.by_dims(rate, space=False) if groups.strats[d].kind != 'age' and groups.strats[d].female is None]
        dims = [groups.strats[d].name for d in kept]
        if not kept:
            return (rate*people).n, dims
        shape = [groups.strats[d].n for d in kept]
        terms = []
        for level in np.ndindex(*shape):
            onehot = np.zeros(shape)
            onehot[level] = 1
            at = ss.par.inline(ss.by(onehot, dims=dims), name=f'level {sc.strjoin(level)} of {sc.strjoin(dims)}')
            terms.append(at*(rate*at*people).n)
        return sum(terms[1:], terms[0]), dims

    def moves(self, tr):
        """ The change of level of a transition with `move=` or `increment=`, as ((dimension, level), ...), where the level of a counter is ('+', amount); empty for one with neither """
        if tr.move is None and getattr(tr, 'increment', None) is None:
            return ()
        if tr.name not in self.move_levels:
            out = []
            for dim,level in list((tr.move or {}).items()) + [(dim, ('+', k)) for dim,k in (tr.increment or {}).items()]:
                if dim not in [strat.name for strat in self.sim.groups.strats]:
                    example = f'stratify({dim}=list(range(8)))' if isinstance(level, tuple) else 'stratify(...)'
                    raise sc.KeyNotFoundError(f'the transition "{tr.name}" of "{self.mod.name}" moves people in "{dim}", which is not a dimension of the sim. Stratify the disease or the sim by it, e.g. sim.{example}.')
                d = self.sim.groups.dim_index(dim)
                for state in tr.dest:
                    if not self.applies[state.name][d] and not (isinstance(level, tuple) and level[0] == 'matrix'): # A change of strains for each strain carried, for those left with one (see ss.strains.prepare())
                        raise sc.KeyNotFoundError(f'the transition "{tr.name}" of "{self.mod.name}" moves people in "{dim}", but the state they go to ("{state.name}") has no level of it.')
                strat = self.sim.groups.strats[d]
                if isinstance(level, tuple) and level[0] == '+':
                    self.note_counter(strat, f'the transition "{tr.name}" of "{self.mod.name}"')
                out.append((d, level if isinstance(level, tuple) else strat.move_level(level)))
            self.move_levels[tr.name] = tuple(out)
        return self.move_levels[tr.name]

    def dim_map(self, src, dst, strain=None, record=False, move=None):
        """
        Where the people who leave one state land in another, when the two do not have the same dimensions

        Returns None if they stay in their own group, or else a matrix of groups by groups:
        a dimension the destination lacks is dropped, one that only the destination has is
        entered in proportion to its split, and a new infection takes the strain of its source.

        Args:
            src (str): the state they leave (None for an inflow)
            dst (str): the state they enter
            strain (int): for a new infection, the strain of the people it came from
            record (bool): if True, give the groups the flow is recorded in (the source's, with the strain acquired)
            move (tuple): for a transition with `move=`, the level of each dimension people move to: see `moves()`
        """
        key = (src, dst, strain, record, move)
        if key not in self.maps:
            a = self.applies[sc.ifelse(src, dst)]
            b = self.applies[dst]
            moved = dict(move or ())
            out = None
            if strain is not None or moved or not np.array_equal(a, b):
                ng = self.sim.groups.n_groups
                if not self.solver.agents and 8*ng**2 > self.max_map_bytes: # A dense matrix of groups by groups
                    raise ss.CapabilityError(f'"{self.mod.name}" cannot run with solver="{self.solver}": people moving from {src or "outside"} to {dst} change group, and the map between its {ng:,} groups would take {8*ng**2/1e9:.3g} GB (a dense matrix of groups by groups).\n'
                                             f'     Run with solver="abm", or with fewer groups (fewer dimensions, or fewer diseases tracked jointly).')
                out = np.ones((1, 1))
                for d,strat in enumerate(self.sim.groups.strats):
                    n = strat.n
                    factor = np.zeros((n, n))
                    if d in moved and isinstance(moved[d], tuple) and moved[d][0] == 'matrix' and b[d]: # A fraction of each level to each (see ss.strains.prepare())
                        factor = np.array(moved[d][1])
                    elif d in moved and isinstance(moved[d], tuple) and moved[d][0] != 'matrix': # A counter (each level to the one k up), or a change of strains
                        factor[np.arange(n), strat.target(moved[d])] = 1
                    elif d in moved and not isinstance(moved[d], tuple):
                        factor[:, moved[d]] = 1
                    elif d == self.strain and strain is not None and (b[d] or record):
                        if a[d] and not record and strat.carries is not None and (strat.carried is None or src in strat.carried): # Someone infected with other strains carries this one as well
                            factor[np.arange(n), strat.adds[:, strain]] = 1
                        else:
                            factor[:, strain] = 1
                    elif d in self.foreign:
                        factor = np.eye(n)
                    elif not b[d]:
                        factor[:, 0] = 1
                    elif a[d]:
                        factor = np.eye(n)
                    else:
                        factor[:] = strat.fractions
                    out = np.kron(out, factor)
                coords = self.sim.groups.group_coords
                for d,strat in enumerate(self.sim.groups.strats): # Entering a dimension whose split depends on the levels of others: by the row for the group people come from
                    if strat.cond is not None and b[d] and not a[d]:
                        ng = len(coords)
                        pairs = np.repeat(coords[:, None, :], ng, axis=1) # From each group (rows) to each group (columns), with the level of this dimension from the column
                        pairs[:, :, d] = coords[None, :, d]
                        cond = strat.fracs(pairs.reshape(ng*ng, -1)).reshape(ng, ng)
                        split = np.broadcast_to(strat.fractions[coords[:, d]], (ng, ng))
                        out = out*np.divide(cond, split, out=np.zeros((ng, ng)), where=split>0) # The kron above entered each level in proportion to the split overall
                out = self.sim.groups.fold_matrix(out)
            self.maps[key] = out
        return self.maps[key]

    def inflow_split(self, tr):
        """ Where an inflow arrives: people are born into the youngest group, and a count into the groups of its own dimensions """
        name = tr.dest[0].name
        if tr.rate is None: # Driven by a flow (ss.birth(when=)), whose children are placed by their parents' groups (see Compartmental.birth_map())
            return self.inflow_splits[name]
        dims = self.inflow_dims(tr)
        factors = self.inflow_factors[name]
        sexed = any(self.sexes_births(tr, d) for d in range(len(factors)))
        if not (dims or sexed) or not factors:
            return self.inflow_splits[name]
        key = ('inflow', tr.name, tuple(dims))
        if key not in self.maps:
            self.maps[key] = self.sim.groups.fold(np.prod([np.ones(len(factor)) if d in dims else self.inflow_factor(tr, d) for d,factor in enumerate(factors)], axis=0))
        return self.maps[key]

    def sexes_births(self, tr, d):
        """ Whether dimension d is a sex dimension that the children of the inflow `tr` are split along by the chance a child is female (see `ss.solvers.p_female_birth()`), rather than by its own split """
        strat = self.sim.groups.strats[d]
        return not self.solver.agents and strat.female is not None and bool(self.applies[tr.dest[0].name][d]) and p_female_birth(self.sim, tr) is not None # As agents, each child's sex is drawn (see add_people())

    def inflow_factor(self, tr, d):
        """ The factor of dimension d for where the inflow `tr` arrives (see `inflow_factors`); for the children of a birth along a sex dimension, the chance a child is female (see `ss.solvers.p_female_birth()`) """
        factor = self.inflow_factors[tr.dest[0].name][d]
        if not self.sexes_births(tr, d):
            return factor
        p = female_fraction(p_female_birth(self.sim, tr), tr)
        strat = self.sim.groups.strats[d]
        return np.where(self.sim.groups.group_coords[:, d] == strat.female, p, 1 - p)

    def inflow_dims(self, tr):
        """ The dimensions an inflow with a rate is given at, so arrives at the same level (see `inflow_split()`): those of its values by level, or of the amounts its modifiers add or set (see `added_dims()`), and if it uses a count, the places (or for an inflow into a count, all of its levels, where the count is read) """
        name = tr.dest[0].name
        dims = set(self.by_dims(tr.rate)) | self.added_dims(tr)
        if any(isinstance(leaf, ss.internals.expressions.Count) for leaf in tr.rate.leaves):
            dims |= {d for d,strat in enumerate(self.sim.groups.strats) if strat.kind == 'space' or not tr.dest[0].people}
        return sorted(d for d in dims if self.applies[name][d])

    def added_dims(self, tr):
        """ The dimensions of the amounts the modifiers of an inflow add or set by level (ss.modify(..., add=ss.by(patch=[...])) adds that much in each place); a multiplier scales the inflow where it would arrive anyway """
        keys = [(self.mod.name, 'transition', tr.name)] + [(self.mod.name, 'par', leaf.name) for leaf in tr.rate.leaves if isinstance(leaf, ss.par)] # Of the inflow, or of a parameter in its rate (an amount added to it: see ss.solvers.build.add_inflow_pars())
        mods = [m for key in keys for m in self.sim.modifiers.get(key) or []]
        return {d for m in mods if m.op != 'multiply' and isinstance(m.amount, (ss.by, ss.par, ss.internals.expressions.Expr)) for d in self.by_dims(ss.internals.expressions.as_expr(m.amount))}

    def init_immunity(self):
        """
        The protection between the strains of a disease with shared states (`ss.Strains(immunity=...)`, see `ss.immunity`)

        The people in a state given by `due_to=R` are protected by the strains they carry in it, against each
        strain: a multiplier for each level of the strain dimension and strain, in `protect`. A state people
        are not infected in (R) can be infected again, moving on as from the first state (`immune_states`);
        one they are infected in (L) can carry another strain as well (see `ss.strains.add_superinfection()`).
        """
        self.immune_states = []
        self.protect = {}
        strat = None if self.strain is None else self.sim.groups.strats[self.strain]
        strains = getattr(strat, 'strains', None)
        if strains is None or not strains.immunity:
            return
        graph = self.graph
        reason = strains.needs_agents(graph)
        if reason and not self.solver.agents:
            raise ss.CapabilityError(f'the strains of "{self.mod.name}" need agents: {reason}. Run with solver="abm" (or "auto").')
        sources = {id(src) for tr in graph.transmissions for src in tr.source}
        infected = {id(s) for s in graph.people_states if s.name in (strat.carried or [])} # Carrying strains as an infection (see ss.Strains._carriers())
        for imm in strains.immunity:
            for name in imm.names:
                state = graph.states[name]
                self.protect[name] = self.protect.get(name, 1.0)*(1 - strains.level_protection(imm)) # On every transmission out of the state (e.g. a reinfection R >> I of its own)
                if id(state) not in infected and id(state) not in sources and state not in self.immune_states:
                    self.immune_states.append(state)
        return

    def protection(self, state, levels, strain):
        """ The fraction of the force of infection of a strain that reaches people in a state at some levels of the strain dimension, by the strains they carry there (see `init_immunity()`) """
        table = self.protect.get(state.name)
        return 1.0 if table is None else table[levels, strain]

    def strain_effect(self, strain, state=None):
        """ The multiplier on the force of infection of one strain from the products that protect against acquiring it (`ss.by(strain=...)`): for each agent, or for each group of a state """
        out = 1.0
        for effect in self.sim.modifiers.get((self.mod.name, 'strain_sus', None)) or []:
            val = effect.for_strain(strain).apply(1.0, self)
            out = out*(val if state is None else self.reduce(val, state=state, what='strain_sus'))
        return out

    def enters(self, tr, src):
        """ Whether a transition with one destination takes people into a dimension that the state they leave does not have, so is recorded at the destination's level """
        if src is None or tr.dest is None or len(tr.dest) != 1:
            return False
        return bool(np.any(self.applies[tr.dest[0].name] & ~self.applies[src.name]))

    def strain_levels(self):
        """ The strains of the module's strain dimension, if it has one: each has a force of infection of its own """
        if self.strain is None:
            return [None]
        strat = self.sim.groups.strats[self.strain]
        return list(range(strat.n)) if strat.carries is None else [int(j) for j in strat.base]

    @property
    def carriage(self):
        """ The strain dimension, if its levels include people who carry several strains at once (see `ss.internals.dimensions.Strat.init_carriage()`) """
        strat = None if self.strain is None else self.sim.groups.strats[self.strain]
        return strat if strat is not None and strat.carries is not None else None

    def init_strain_weights(self):
        """
        The fraction of the infectiousness of the people at each level of the strain dimension that goes to each strain (levels by strains)

        Someone who carries one strain passes it on; someone who carries several passes on
        each in proportion to its infectiousness (its `rel_trans`); their own infectiousness is that of their level.
        """
        self.strain_weights = None
        if self.strain is None:
            return
        strat = self.sim.groups.strats[self.strain]
        if strat.carries is None:
            self.strain_weights = np.eye(strat.n)
            return
        rel = np.ones(strat.n)
        for d,vals in self.rel_adjust['rel_trans']:
            if d == self.strain:
                rel = rel*vals
        w = strat.carries*rel[None, :]
        self.strain_weights = np.divide(w, w.sum(axis=1, keepdims=True), out=np.zeros_like(w), where=w.sum(axis=1, keepdims=True)>0)
        return

    def can_take(self, levels, strain):
        """ Whether people at some levels of a strain dimension whose levels carry several strains are changed by infection with a strain: if they do not carry it, and there is a level for carrying it as well """
        return self.carriage.adds[levels, strain] != levels

    @staticmethod
    def superinfects(tr, state):
        """ Whether a transmission leaves people in the state they are in (so only changes the strains they carry) """
        return len(tr.dest) == 1 and tr.dest[0] is state

    @property
    def ti(self):
        """
        The time point the engine takes people's state at: the start of the step being taken, the loop's `ti`.
        People who move at the start of a step (as all but infections do) are timed from then, and infections from its end
        (`ti + 1`); either way their time of entering (`ti_X`) reads as the step's index (see `ss.solvers.Agents.index_of()`).
        """
        ti = self._ti # Set while people are back-dated: see Agents.backfill()
        return self.mod.t.ti if ti is None else ti

    @property
    def total_pop(self):
        return self.sim.pars.total_pop

    #%% Values

    @property
    def checking(self):
        """ Whether the values are known now, so can be checked (and notes about them given): not while the model is traced (see `xp`), when they were checked at the values it was built with """
        return self.xp is np

    def put(self, arr, idx, val, add=False):
        """ An array with a value put (or with `add=True`, added) at some index: in place for NumPy, or as a new JAX array while the model is traced (see `xp`) """
        if self.checking:
            if add:
                arr[idx] += val
            else:
                arr[idx] = val
            return arr
        arr = self.xp.asarray(arr)
        return arr.at[idx].add(val) if add else arr.at[idx].set(val)

    @staticmethod
    def traced(val):
        """ Whether a value is a JAX value being traced (see `xp`), whose size is not known now, so that it can't be checked or branched on """
        return ss.solvers.backends.jax.is_jax(val)

    def value(self, p):
        """ The value of a parameter, as a number in the sim's unit """
        if isinstance(p.raw, ss.internals.expressions.Expr): # E.g. a dwell time given as an expression of attributes: for whoever it is worked out for, so not cached
            return self.eval(p.raw)
        route = self._route is not None and (isinstance(p.raw, (dict, ss.peract)) or p.slot == 'rate') # A beta, worked out for one route
        key = (id(p), self._route[0]) if route else id(p)
        if key in self.cache:
            if route and getattr(self._route[1], 'has_acts', False):
                self._per_act = True
            return self.cache[key]
        raw = p.raw
        if route:
            out = self.route_value(p, raw)
        elif isinstance(raw, ss.internals.parameters.by_func): # A value for each level of a dimension, from a function of the sim
            out = self.by_levels(raw)
            out = self.by_group(out) if isinstance(out, ss.by) else out
        elif isinstance(raw, ss.Dist): # Not a dwell time (those are handled separately), so use the mean
            out = ss.internals.transitions.dwell_stats(raw, self.convert)[0]
        elif callable(raw):
            out = self.call(raw, p)
            if isinstance(out, ss.internals.expressions.Expr): # A function that uses the model's own states (I.n) gives an expression, which is worked out here
                self.cache.setdefault('held', []).append(out) # Values are cached by id, so the expression's parts are kept until the cache is cleared, so that no new object can take their id
                out = self.eval(out)
            elif p.slot in ['rate', 'dur'] and not isinstance(out, ss.TimePar) and not isinstance(raw, ss.internals.parameters.TimeValue) and self.inferred_unit: # An expression has the units of its own values
                self.bare_return(p, raw, out)
            return self.modified(p, self.convert(out)) # Not cached, since it can depend on the current state
        elif isinstance(raw, dict) and self._routes is None and not len(self.sim.networks): # A beta for each route, under homogeneous mixing: the value of the routes it does not name
            if 'default' not in raw:
                raise ValueError(f'beta for "{self.mod.name}" has a value for each of the routes {sc.strjoin(raw.keys())}, but there are none (homogeneous mixing); give default= for the routes it does not name, or give the sim its networks')
            out = self.plain_value(raw['default'])
        elif isinstance(raw, dict): # A beta for each route; in a compartmental run it is applied to the exposure through each instead (see Compartmental.route_betas())
            out = 1.0 if self._routes is not None else {k:self.convert_beta(v) for k,v in raw.items()}
        elif self._routes is not None and key in self.routed: # A beta applied to the exposure through each route (see Compartmental.route_betas())
            out = 1.0
        elif isinstance(raw, ss.by):
            out = self.by_group(raw)
        elif not self.checking: # Traced: not kept
            out = self.convert(raw)
        else:
            fixed = self.fixed.get(key) # A plain value is converted once, and reused for as long as the parameter holds the same object with the same number in it
            number = raw.value if isinstance(raw, ss.TimePar) else None # A typed quantity's number can be changed in place
            if fixed is None or fixed[0] is not raw or changed(fixed[1], number):
                fixed = self.fixed[key] = (raw, np.copy(number) if isinstance(number, np.ndarray) else number, self.convert(raw))
            out = fixed[2]
        out = self.modified(p, out)
        self.cache[key] = out
        return out

    def modified(self, p, value):
        """ Apply the modifiers that are active on a parameter: set, then multiply, then add """
        mods = self.sim.modifiers.get((self.mod.name, 'par', p.name)) if (p.name and not p.literal) else None
        if not mods or self._unmodified: # See note_steps()
            return value
        out = self.reduce(ss.connectors.combine(mods, value, self), what=p.name)
        return self.clip(out, f'{self.mod.name}.pars.{p.name}') if p.slot in ['rate', 'dur'] else out

    @property
    def net_mods(self):
        """ The modifiers of the contacts of networks """
        if self._net_mods is None:
            nets = self.sim.all_networks()
            self._net_mods = [m for (modname,kind,name),mods in self.sim.modifiers.items() if modname in nets and name == 'n_contacts' for m in mods]
        return self._net_mods

    def branch_mult(self, tr, uids=None):
        """ The multiplier on a branch's probability from its modifiers (for some agents, if `uids` are given), or None if it has none """
        return self.branch_mult_of(tr.name, uids) if tr is not None else None

    def where_mults(self, branches, state, mults, uids=None):
        """
        The branches' multipliers with their who=: a branch is closed to the people (or groups) it does not hold for, so the
        others share the rest; but if every branch is closed to someone, they are split as before and wait until one opens
        """
        ws = [self.where_frac(tr, state, uids) if tr is not None and getattr(tr, '_who_now', None) is not None else None for tr in branches]
        if all(w is None for w in ws):
            return mults
        n = len(uids) if uids is not None else self.n_groups
        open_any = np.logical_or.reduce([np.ones(n, dtype=bool) if w is None else np.asarray(w) > 0 for w in ws])
        out = list(mults)
        for i,w in enumerate(ws):
            if w is not None:
                w = np.where(open_any, w, 1.0)
                out[i] = w if out[i] is None else out[i]*w
        return out

    def where_frac(self, tr, state, uids=None):
        """ For a branch with who=: 1 for the people it is open to and 0 for the others (agents: for `uids`; compartments: for each group of `state`, if the condition is on states and strata), or None """
        sel = self.selector
        if sel.abm:
            mask = np.asarray(sel.select(tr._who_now))
            return (mask[uids] if uids is not None else mask).astype(float) # For the agents asked for only
        if not ss.internals.conditions.is_static(tr._who_now, self.sim):
            return None
        frac = np.broadcast_to(np.asarray(sel.select(tr._who_now), dtype=float), (len(sel.states), self.n_groups))
        return np.clip(frac[sel.states.index(getattr(state, 'name', state))], 0, 1)

    def branch_mult_of(self, name, uids=None):
        """ As `branch_mult()`, by name: a transition, or one destination of a transition with several (`'progression.C'`); with the multipliers by level of the stratifications (a strain's) on a branch """
        adjust = self.branch_adjust.get(name)
        if not self.sim.modifiers.get((self.mod.name, 'branch', name)):
            if adjust is None:
                return None
            out = 1.0
        else:
            out = self.mult_raw('branch', name)
            if uids is not None and np.ndim(out):
                out = out[uids]
        if adjust is not None: # By group, as an agent engine's modifiers are by agent
            out = out*(adjust if uids is None else adjust[self.sim.groups.group_raw()[uids]])
        return out

    def dest_fracs(self, tr, ps, uids=None, ev=None, ends=False):
        """
        The probability of each destination of a transition with several, with the modifiers of each (`'progression.C'`, `'outcome.dead'`), as `branch_fracs()` does for branches

        ss.dead and ss.stay are branches like the states: given a probability, they keep it (scaled with the others if a modifier makes them come to more than 1), and a modifier on one of them scales it.
        With no destination left to take the rest, it goes to ss.stay if it is one, and otherwise to ss.dead.

        Args:
            tr (Transition): the transition
            ps (list): the probability of each of its states, evaluated, or None for the one that takes the rest
            uids (array): the agents, for an agent engine
            ev (func): how to evaluate the probabilities of ss.dead and ss.stay (default: `self.eval`)
            ends (bool): whether to return the fractions of ss.dead and ss.stay too, after those of the states (in that order, those that are destinations)
        """
        ev = ev or self.eval
        names = [f'{tr.name}.{dst.name}' for dst in tr.dest] + [f'{tr.name}.dead']*tr.may_die + [f'{tr.name}.stay']*tr.stays
        given = [tr.p_die]*tr.may_die + [tr.p_stay]*tr.stays
        ps = list(ps) + [None if p is None else ev(p) for p in given]
        if all(p is not None for p in ps) and len(ps) > len(tr.dest): # Every destination given a value: what is left stays, or else dies
            ps[-1] = None
        mults = [self.branch_mult_of(name, uids) for name in names]
        fracs = self.branch_fracs(names, ps, mults)
        return fracs if ends else fracs[:len(tr.dest)]

    def branch_fracs(self, trs, ps, mults):
        """
        The probability of each branch out of a state, with their modifiers

        A modifier on a branch multiplies its probability, and the branches with none share
        what is left in proportion to their own; if every branch is modified (or the modified
        ones come to more than 1), they are scaled to sum to 1.

        Args:
            trs (list): the transitions (or their names)
            ps (list): the probability of each, or None for the one that takes the rest
            mults (list): the multiplier of each, or None for those with no modifiers
        """
        if len(ps) == 1 and ps[0] is None and mults[0] is None: # One way out, as for most states: everyone takes it
            return [1.0]
        xp = self.xp
        given = sum(p if m is None else xp.where(xp.asarray(m) == 0, 0.0, p) for p,m in zip(ps, mults) if p is not None) # A branch its modifiers rule out (e.g. one for another level of a move= arrow) does not count
        if self.checking and np.any(np.asarray(given) > 1 + 1e-9) or self.checking and any(np.any(np.asarray(p) < 0) for p in ps if p is not None): # Refused, rather than used as 1 (or as a negative remainder)
            names = sc.strjoin([getattr(tr, 'name', tr) for tr,p in zip(trs, ps) if p is not None])
            raise ValueError(f'the branch probabilities of {self.mod.name}.{names} come to as much as {np.max(given):n}, more than 1 (or one is negative); each must be between 0 and 1, and together at most 1')
        rest = 1.0 - given
        ps = [rest if p is None else p for p in ps]
        if all(m is None for m in mults):
            return ps
        new = [None if m is None else xp.maximum(p*m, 0) for p,m in zip(ps, mults)]
        taken = sum(p for p in new if p is not None)
        others = sum(p for p,m in zip(ps, mults) if m is None)
        if self.checking and np.any(np.asarray(taken) > 1 + 1e-12):
            path = f'{self.mod.name}.{sc.strjoin([getattr(tr, "name", tr) for tr,m in zip(trs, mults) if m is not None])}'
            if path not in self.sim.clipped:
                self.sim.clipped.add(path)
                ss.warn(f'the modifiers of {path} made the probabilities of the branches come to more than 1, so they were scaled to sum to 1')
        denom = xp.where(xp.asarray(others) > 0, xp.maximum(taken, 1.0), taken) # What the modified ones are divided by
        left = 1.0 - xp.minimum(taken, 1.0)
        div = lambda a, b: xp.where(xp.asarray(b) > 0, a/xp.where(xp.asarray(b) > 0, b, 1.0), 0.0)
        out = []
        for p,q in zip(ps, new):
            if q is None:
                out.append(div(p*left, others))
            else:
                out.append(div(q, denom))
        return out

    def mult_raw(self, kind, name=None, state=None):
        """ The multiplier on a quantity that is not a parameter (`rel_sus`, `rel_trans`, or a transition's rate) from its modifiers (once a step), and from the multipliers by level of the stratifications (a strain's) """
        out = 1.0
        if self.sim.modifiers.get((self.mod.name, kind, name)):
            key = (kind, name, state.name if state is not None else None)
            if key not in self.cache:
                with self.evaluating(for_uids=False): # For everyone, even when asked while a rate is evaluated for some agents
                    self.cache[key] = super().mult_raw(kind, name, state)
            out = self.cache[key]
        if self.rel_adjust and self.rel_adjust.get(kind):
            out = out*self.adjusted_rel(kind, state)
        return out

    def adjusted_rel(self, kind, state=None):
        """ The multiplier on rel_trans or rel_sus for each group in a state, from the multipliers by level of the stratifications (a strain's): see the subclasses """
        out = 1.0
        for d,vals in self.rel_adjust[kind]:
            if state is None or self.applies[state.name][d]:
                out = out*self.sim.groups.group_vals(d, vals)
        return out

    def by_levels(self, bf):
        """ The values of `ss.by(dim=fn)` (`ss.internals.parameters.by_func`) this step, as a number or an `ss.by`, once a step """
        key = ('by_func', id(bf))
        if key not in self.cache:
            self.cache[key] = bf.levels(self.sim, self.convert)
        return self.cache[key]

    def by_group(self, by):
        """ Expand a value for each level of one or more dimensions to a value for each group, once a step """
        key = ('by', id(by))
        if key not in self.cache:
            if not by.varies:
                self.cache[key] = by.per_group(self.sim, self.convert)
            else: # Worked out for every step at once: a step function at the start of the step, as in call()
                self.cache[key] = np.array(self.held_value(by, None if is_step_function(by) else self.year))
        return self.cache[key]

    def check_counted_strains(self):
        """
        With strains, an acquisition whose rate counts the disease's own states (`beta*I.frac`, `beta*I.n`) would give each new
        case a strain from the strain set's split, not from who infected them, since a count carries no strain: refused, with
        the transmission that says the same (`beta*I` is the same force under homogeneous mixing, weighted by infectiousness)
        """
        if self.strain is None:
            return
        for tr in self.graph.acquisitions:
            if tr.contact or not isinstance(tr.rate, ss.internals.expressions.Expr):
                continue
            for leaf in tr.rate.leaves:
                states = getattr(leaf, 'states', None) if isinstance(leaf, ss.internals.expressions.Count) else None
                own = [s for s in (states or []) if isinstance(s, ss.internals.transitions.State) and self.graph.states.get(s.name) is s]
                if own:
                    names = sc.strjoin(s.name for s in own)
                    if all(st.people for st in own):
                        route = 'write it as a transmission instead, which passes on the strain: beta*I for beta*I.frac (and for beta*I.n, beta times the population size, times I)'
                    else: # A count of something other than people (e.g. mosquitoes), which no transmission is from
                        route = 'make one disease for each strain instead, each with its own counts, as ssl.Dengue does (one ssl.DengueSerotype for each)'
                    errormsg = f'the rate of "{tr.name}" counts {names} of "{self.mod.name}" ({leaf}), which has strains, but a count carries no strain; {route}'
                    raise ValueError(errormsg)
        return

    def init_adjust(self):
        """ The multiplier on each transition in each group, from the multipliers by level of every stratification (a strain's) """
        sim = self.sim
        self.check_counted_strains()
        self.adjust = sc.obj({name:None for name in self.graph.transitions})
        self.branch_adjust = dict() # For a branch chosen with p=: a multiplier on its probability, as for a modifier on it
        self.adjust_dims = sc.obj({name:set() for name in self.graph.transitions}) # The dimensions each transition's multiplier is by
        self.strain_adjust = sc.obj({name:None for name in self.graph.transitions}) # For a transmission: a multiplier for each strain, which is the strain of the person it comes from
        self.rel_adjust = dict(rel_trans=[], rel_sus=[]) # Multipliers on infectiousness and susceptibility, as (dimension, value for each level), for the states the dimension applies to
        for strat in self.graph.strats + [s for s in sim.groups.sim_strats if s not in self.graph.strats]:
            d = sim.groups.dim_index(strat.name)
            for key,vals in strat.adjust.items():
                name = ss.internals.dimensions.adjusts(self.graph, key) # A sim's stratification can name a transition with its module, e.g. 'flu.infection'
                if name is None: # Another module's
                    continue
                if name in self.rel_adjust:
                    if name == 'rel_trans': # Those who infect others, and those counted by their infectiousness (A.n_infectious)
                        counted = [state for tr in self.graph.transitions.values() if isinstance(tr.rate, ss.internals.expressions.Expr) for leaf in tr.rate.leaves if isinstance(leaf, ss.internals.expressions.Count) and leaf.trans for state in leaf.states]
                        states = list({id(state):state for state in self.graph.infectious + counted if state.name in self.graph.states}.values())
                    else:
                        states = [src for tr in self.graph.acquisitions for src in tr.source]
                    if not states:
                        raise ValueError(f'the adjustment of {name} by "{strat.name}" cannot apply, since "{self.mod.name}" has no one it is for: ' + ('no state is a source of a transmission (beta*I) or counted by its infectiousness (I.n_infectious)' if name == 'rel_trans' else 'it has no transmission'))
                    if not any(self.applies[state.name][d] for state in states):
                        raise ValueError(f'the adjustment of {name} by "{strat.name}" cannot apply, since the people it is for ({sc.strjoin(s.name for s in states)}) have no level of "{strat.name}".')
                    self.rel_adjust[name].append((d, vals))
                elif name not in self.graph.transitions: # One destination of a transition with several, e.g. 'outcome.dead': a multiplier on its probability
                    tr = self.graph.destination(name)
                    if tr.source and not any(self.applies[src.name][d] for src in tr.source):
                        raise ValueError(f'the adjustment of "{name}" by "{strat.name}" cannot apply, since the people it moves ({sc.strjoin(src.name for src in tr.source)}) have no level of "{strat.name}".')
                    self.branch_adjust[name] = self.branch_adjust.get(name, 1.0)*sim.groups.group_vals(d, vals)
                else:
                    tr = self.graph.transitions[name]
                    if tr._trigger is not None:
                        raise sc.KeyNotFoundError(f'the adjustment of "{name}" by "{strat.name}" cannot apply, since "{name}" is triggered by {tr._trigger} and has no rate to scale; use who= on the transition, or a p= branch.')
                    if tr.source and not any(self.applies[src.name][d] for src in tr.source) and not (d == self.strain and tr.contact):
                        raise ValueError(f'the adjustment of "{name}" by "{strat.name}" cannot apply, since the people it moves ({sc.strjoin(src.name for src in tr.source)}) have no level of "{strat.name}". '
                                                   f'To make where they arrive depend on it, give "{strat.name}" a split instead.')
                    if not tr.source and tr.dest and not any(self.applies[dst.name][d] for dst in tr.dest): # An inflow into states with no level of it: all of it would arrive at the first level, at that level's multiplier
                        raise ValueError(f'the adjustment of "{name}" by "{strat.name}" cannot apply, since what it brings in ({sc.strjoin(dst.name for dst in tr.dest)}) has no level of "{strat.name}". '
                                                   f'Stratify {sc.strjoin(dst.name for dst in tr.dest)} by "{strat.name}" too (e.g. kind=\'space\' for a place), or leave the adjustment out.')
                    if d == self.strain and tr.contact:
                        self.strain_adjust[name] = vals
                    elif self.graph.modifier_kind(name) == 'branch':
                        self.branch_adjust[name] = self.branch_adjust.get(name, 1.0)*sim.groups.group_vals(d, vals)
                    else:
                        msg = self.graph.dwell_not_branch(name, f'the adjustment by "{strat.name}"', self.mod.name)
                        if msg:
                            ss.note(msg, sim=sim)
                        current = 1.0 if self.adjust[name] is None else self.adjust[name]
                        self.adjust[name] = current*sim.groups.group_vals(d, vals)
                        self.adjust_dims[name].add(d)
        for name,tr in self.graph.transitions.items(): # A value by level of a dimension that the states moved have no level of: there is no level to take
            ends = tr.source or tr.dest or []
            for expr in [tr.rate, tr.dur] + sc.tolist(tr.p):
                for leaf in (expr.leaves if isinstance(expr, ss.internals.expressions.Expr) else []):
                    raw = getattr(leaf, 'raw', None)
                    if isinstance(raw, ss.by) and not raw.on_people(sim) and not set(raw.dims) & {strat.name for strat in self.graph.derived}: # Not read from each person, or by a derived attribute's levels, which have no groups
                        for d in raw.check(sim)[0]:
                            if ends and d != self.strain and not any(self.applies[s.name][d] for s in ends):
                                dim = sim.groups.strats[d].name
                                raise sc.KeyNotFoundError(f'"{name}" uses a value by level of "{dim}" ({leaf.raw}), but {sc.strjoin(s.name for s in ends)} {"has" if len(ends) == 1 else "have"} no level of "{dim}", so there is no level to take it from.\n'
                                                          f'     Stratify {sc.strjoin(s.name for s in ends)} by "{dim}" too, or give the value without ss.by(); for a count with each person weighted by their level (e.g. how much each infectious person is bitten), weight the states inside the count: (ss.by({dim}=...)*I).n.')
        self.check_modifier_levels()
        self.init_strain_weights()
        self.note_function_reads()
        return

    def check_modifier_levels(self):
        """ A modifier whose amount is a value by level (`ss.modify(sir.recovery, multiply=ss.by(severity=[1, 2]))`) of a dimension that the people it is for have no level of: there is no level to take, so it is an error, as for a value by level in a rate """
        sim = self.sim
        for (modname, kind, name),mods in sim.modifiers.items():
            if modname != self.mod.name or kind not in ['transition', 'branch', 'rel_sus', 'rel_trans']:
                continue
            if kind == 'rel_sus':
                states = [src for tr in self.graph.acquisitions for src in tr.source]
            elif kind == 'rel_trans':
                states = list(self.graph.infectious)
            else:
                tr = self.graph.transitions.get(name) or (self.graph.destination(name) if name else None)
                states = (tr.source or []) if tr is not None else []
            states = [state for state in states if state.name in self.applies]
            for m in mods:
                amount = getattr(m, 'amount', None)
                for leaf in (amount.leaves if isinstance(amount, ss.internals.expressions.Expr) else [amount]):
                    raw = getattr(leaf, 'raw', leaf)
                    if not isinstance(raw, ss.by) or raw.on_people(sim):
                        continue
                    for d in raw.check(sim)[0]:
                        if states and d != self.strain and not any(self.applies[state.name][d] for state in states):
                            dim = sim.groups.strats[d].name
                            raise ValueError(f'the modifier "{m.name}" of {modname}.{name or kind} is a value by level of "{dim}" ({raw}), but the people it is for ({sc.strjoin(state.name for state in states)}) have no level of "{dim}", so there is no level to take it from')
        return

    def note_function_reads(self):
        """ Say when a parameter that a modifier changes is read inside a function, which sees its own value rather than the changed one """
        modified = [name for (modname, kind, name) in self.sim.modifiers if modname == self.mod.name and kind == 'par']
        if not modified:
            return
        funcs = {getattr(f, '__name__', 'a function'):f for f in self.graph.funcs.values()}
        funcs.update({getattr(p.raw, '__name__', 'a function'):p.raw for p in self.graph.all_pars() if callable(p.raw) and not isinstance(p.raw, (ss.Dist, ss.internals.parameters.TimeValue))})
        for fname,func in funcs.items():
            source = ss.internals.display.func_source(func) or ''
            read = [name for name in modified if re.search(rf'\bpars\.{name}\b|\[[\'"]{name}[\'"]\]', source)]
            if read:
                ss.warn(f'{sc.strjoin(read)} of "{self.mod.name}" {"is" if len(read) == 1 else "are"} changed by a modifier and read inside {fname}: arithmetic on the parameter there (e.g. 1 - {self.mod.name}.pars.{read[0]}) gives the changed value, but float(par), par.value, and par.raw give the value without the change')
        return

    def strain_rate(self, tr, rate, strain):
        """ The part of a transmission's rate that comes from one strain """
        if strain is None:
            return rate
        if tr.const is not None and strain > 0: # A part of the rate with no source of infection has no strain, so is counted once, with the first
            rate = rate - self.eval(tr.const)
        adjust = self.strain_adjust[tr.name]
        return rate if adjust is None else rate*adjust[strain]

    def convert_beta(self, val):
        if isinstance(val, (list, tuple)):
            return [self.convert(v) for v in val]
        return self.convert(val)

    def route_value(self, p, raw):
        """
        The value of a transmission's beta on the route it is being worked out for (`self._route`, as agents): a beta
        for each route gives its value for this one; on a network with acts, a probability per act (`ss.peract`, or a
        bare number) gives the hazard per act, −ln(1 − p), in each of the network's directions (see `act_hazards()`)
        """
        nkey, route = self._route
        if isinstance(raw, dict):
            val = ss.networks.route_beta(raw, nkey)
            if val is None:
                raise ValueError(f'beta for "{self.mod.name}" has keys {list(raw.keys())}, but there is a network called "{nkey}" with no value.')
            raw = val
        if getattr(route, 'has_acts', False):
            self._per_act = True
            return self.act_hazards(raw, route)
        elif isinstance(raw, ss.peract): # Checked when the sim is built: see ss.solvers.build.check_betas()
            raise ValueError(f'beta for "{self.mod.name}" on "{nkey}" is {raw}, a probability per act, but "{nkey}" has no acts')
        return self.plain_value(raw)

    def plain_value(self, val):
        """ A value written inside another (a direction of `ss.peract`, or a route of a beta dict) as a number, or a value for each group """
        if isinstance(val, ss.internals.expressions.Expr):
            return self.eval(val)
        elif isinstance(val, ss.by):
            return self.by_group(val)
        elif callable(val) and not isinstance(val, ss.Dist):
            return self.convert(self.call(val))
        return self.convert(val)

    def act_hazards(self, val, route):
        """ The hazard per act, −ln(1 − p), of a probability per act on a network, in each of its directions (one if it has no sides): an array of directions, or of directions by groups """
        vals = val.resolve(route) if isinstance(val, ss.peract) else [val]*max(len(route.directions), 1)
        ps = np.array(np.broadcast_arrays(*[np.asarray(self.plain_value(v), dtype=float) for v in vals]))
        if np.any(ps < 0) or np.any(ps > 1):
            raise ValueError(f'the probability per act of "{self.mod.name}" on "{route.name}" is {val}, which gives {ps.tolist()}, outside 0 to 1')
        return -np.log1p(-np.minimum(ps, 1 - 1e-15))

    def takes_uids(self, func):
        """ Whether a user function takes the agents (`uids`), worked out once for each function (see `ss.utils.fn_args()`) """
        known = self.arities.get(id(func))
        if known is None or known[0] is not func:
            known = self.arities[id(func)] = (func, ss.utils.takes_uids(func))
        return known[1]

    def call(self, func, p=None):
        """ Call a user function of the sim: once a step, if it takes only the sim """
        if isinstance(func, ss.internals.parameters.TimeValue): # Its values converted, then interpolated as numbers
            return self.held_value(func, None if is_step_function(func) else self.year) # A step function is held at its value at the start of the step, as in a whole run (see Compartmental.tables())
        if self.takes_uids(func):
            return self.call_uids(func, p)
        key = ('called', id(func))
        if key not in self.cache:
            self.cache[key] = ss.utils.call_fn(func, self=self.mod, sim=self.sim)
        return self.cache[key]

    def series_over(self, func, years, key):
        """ The values of something that varies in time at some years, kept under `key`, as (func, the values of any parameters inside it, which can change between runs, values) """
        inner = tuple(p.raw for p in getattr(func, 'pars', []))
        if any(self.traced(v) for v in inner): # Traced for a gradient: worked out afresh, since the values can't be compared (or kept past the trace)
            return (func, inner, func.series(years, self.sim, self.convert))
        kept = self.held_series.get((id(func), key))
        if kept is None or kept[0] is not func or kept[1] != inner:
            kept = self.held_series[(id(func), key)] = (func, inner, func.series(years, self.sim, self.convert))
        return kept

    @property
    def smooth(self):
        """ Whether any parameter varies smoothly in time (not as a step function), so is taken at the middle of each step (and by the ODE, within it: see `Compartmental.staged`) """
        if self._smooth is None:
            raws = [p.raw for p in self.graph.all_pars()]
            raws += [leaf.raw for raw in raws if isinstance(raw, ss.internals.expressions.Expr) for leaf in raw.leaves if isinstance(leaf, ss.par)] # In a parameter given as an expression
            self._smooth = any(isinstance(raw, (ss.internals.parameters.TimeValue, ss.by)) and not is_step_function(raw) for raw in raws)
        return self._smooth

    def at_points(self, func):
        """ The values of something that varies in time at each time point, as results read them: an array over the steps (and over the groups, for an `ss.by`) """
        vals = np.array(self.series_over(func, self.mod.t.yearvec, 'points')[2], dtype=float)
        return vals.reshape(len(vals), -1)[:, 0] if vals.size == len(vals) else vals

    def held_value(self, func, year=None):
        """ A value that varies in time (or an `ss.by` of them, for each group), at the start of the current step, or at a year within it (see `Compartmental.at_middle()`): worked out for every step at once, the first time it is needed (as in `Compartmental.tables()`), rather than at each call """
        key = ('held', id(func), year)
        if key in self.cache: # Already looked up this step
            return self.cache[key]
        t = self.sim.t
        years = t.yearvec if year is None else np.union1d(t.yearvec, (t.yearvec[:-1] + t.yearvec[1:])/2) # The steps' starts, or also their middles
        kept = self.series_over(func, years, year is None)
        ti = t.ti if year is None else int(np.searchsorted(years, year)) # The step's start
        if year is not None and (ti >= len(years) or years[ti] != year):
            out = func.series([year], self.sim, self.convert)[0]
        elif ti < len(kept[2]):
            out = kept[2][ti]
        else: # Before or after the run
            out = func.series([t.now('year')], self.sim, self.convert)[0]
        self.cache[key] = out
        return out

    @property
    def inferred_unit(self):
        """ Whether the sim's unit was worked out from the typed values in the model, rather than given with unit= (see `ss.solvers.build.init_unit()`) """
        return self.sim.pars.unit is None and self.sim.unit_source == 'the typed values in the model'

    def bare_return(self, p, func, out):
        """ A function for a rate or a duration that returns a bare number, when the unit is inferred from the typed values, raises rather than guess its unit (0 is 0 in any unit) """
        if np.any(np.asarray(out, dtype=float) != 0):
            name, unit = getattr(func, '__name__', 'function'), self.sim.unit
            example = f'ss.per{unit}(...)' if p.slot == 'rate' else f'ss.{unit}s(...)'
            errormsg = (f'the function "{name}" gives "{p.name}" of "{self.mod.name}", a {"rate" if p.slot == "rate" else "duration"}, as a bare number ({np.ravel(out)[0]:.4g}), so its unit is not known: '
                        f'the sim\'s unit ({unit}s) is only inferred from the typed values in the model.\n'
                        f'     Return a typed value, e.g. {example}, or give the sim a unit, e.g. ss.Sim(..., unit=\'{unit}\')')
            raise TypeError(errormsg)
        return

    def frac(self, states):
        with np.errstate(invalid='ignore', divide='ignore'): # A fraction of nobody (before there are people) is NaN, with no warning
            return self.count(states)/self.n_people()

    def local_count(self, states):
        """ The number in some states as it is used in a rate: in a model with places, the number in the same place """
        return self.count(states)

    def own_dims(self, state):
        """ The dimensions besides the places of a state that is not people (mosquitoes by village), at whose level each group reads it (see `Compartmental.local_count()`); none for people """
        return [] if state.people else [d for d in np.flatnonzero(self.applies[state.name]) if self.sim.groups.strats[d].kind != 'space']

    def local_frac(self, states):
        with np.errstate(invalid='ignore', divide='ignore'): # As frac()
            return self.local_count(states)/self.local_count(self.graph.people_states)

    def total_count(self, states):
        """ The number in some states in the whole population, wherever they are (`I.total`) """
        return self.count(states)

    def split_states(self, states):
        """ Some states split into this disease's own and other diseases' (e.g. `syph.I` in a rate of HIV), by the name of each other disease """
        own, others = [], {}
        for state in states:
            name = getattr(getattr(state, 'module', None), 'name', None)
            if name is None or name == self.mod.name:
                own.append(state)
            else:
                others.setdefault(name, []).append(state)
        return own, others

    def count_expr(self, expr):
        """ The value of a count in a rate (`I.n`, `I.total`, `I.frac`), with another disease's states counted by that disease """
        own, others = self.split_states(expr.states)
        if id(expr) in self.met_counts(): # Of this disease's states only (see ss.internals.graph.Graph.met_counts)
            n = self.met_count(own, expr)
            return n if expr.kind == 'n' else ss.internals.expressions.divide(n, self.local_count(self.graph.people_states))
        if expr.weighted: # Each person counted by a value of theirs
            out = self.count_weighted(own, expr) if own else 0.0
            for name,states in others.items():
                out = out + self.sim._declared_module(name).engine.count_weighted(states, expr)
            return out
        if expr.kind == 'group': # Of this disease's states, in each group itself (see Compartmental.at_levels())
            return self.count(own, total=False)
        method = dict(n='local_count', total='total_count', frac='local_frac')[expr.kind]
        out = getattr(self, method)(own) if own else 0.0
        for name,states in others.items():
            out = out + getattr(self.sim._declared_module(name).engine, method)(states)
        return out

    def count_weighted(self, states, expr):
        """ A weighted count (`(ss.by(biting=w)*I).n`, `A.n_infectious`: see `ss.internals.expressions.Count`), in the same place as whoever it is evaluated for; by the engines """
        raise NotImplementedError

    def met_counts(self):
        """ The ids of the counts in rates that the sim's contact matrices act on (see `ss.internals.graph.Graph.met_counts`): none if it has none """
        mixing = self.sim.contact_rates
        kept = self._met
        if kept is None or kept[0] is not mixing.terms or kept[1] is not mixing.pool_terms: # Once for each layout of the mixing (see ss.solvers.ContactRates.init())
            leaves = self.graph.met_counts
            self._met = (mixing.terms, mixing.pool_terms, {id(leaf) for leaf in leaves} if leaves and self.count_matrices() else set())
        return self._met[2]

    def count_matrices(self):
        """ The contact matrices that act on a count in a rate, as this engine has them (see `ss.solvers.ContactRates.count_terms()`); by the engines """
        return []

    def met_count(self, states, expr):
        """ The number of people in some states met through the sim's contact matrices (`Σ_j C_ij·I_j`, or `Σ_j C_ij·w_j·I_j` for a weighted count: see `ss.solvers.ContactRates.count_terms()`), for whoever it is evaluated for; by the engines """
        raise NotImplementedError

    def product_of(self, expr):
        """ The sim's copy of the product of a fraction holding it (`itn.held_frac`, see `ss.internals.expressions.HeldFrac`) """
        product = next((p for p in self.sim.products() if p.name == expr.product.name), None)
        if product is None or not product.holds:
            errormsg = f'{expr} is the fraction holding "{expr.product.name}", which is not a product that people hold delivered in the sim; deliver it, e.g. ss.vaccinate({expr.product.name}, ...)'
            raise ValueError(errormsg)
        return product

    #%% Dwell times

    def init_dwells(self):
        """ Work out the dwell-time distribution of every transition that has one """
        trans = ss.internals.transitions
        unit = self.sim.unit_base
        to_unit = lambda val: convert(val, unit) # As self.convert, but without holding the engine, since a function parameter of a dwell time keeps it
        for name,tr in self.graph.transitions.items():
            p = tr.dur if tr.dur is not None else tr.rate if (isinstance(tr.rate, trans.par) and not tr.contact) else None
            if p is None or tr._immediate: # dur=0 has no dwell: see Graph.resolve_exits()
                continue
            raw = trans.by_dist(p.raw) if tr.dur is not None else p.raw
            scaled = trans.scaled_dist(raw) if tr.dur is not None and isinstance(raw, trans.Expr) else None # A distribution times a factor: each draw is scaled, so it keeps its shape
            if scaled is not None:
                raw = trans.by_dist(scaled[0].raw)
            if tr.dur is not None and callable(raw) and not isinstance(raw, (ss.Dist, ss.TimePar, ss.by, trans.TimeValue)): # A function's value is the mean of an exponential, not each person's own time
                fname = getattr(raw, '__name__', 'the function')
                ss.warn(f'"{self.mod.name}.{name}" has dur={fname}, whose value is the mean of an exponential dwell time, so people leave at a constant rate; for each person to leave at the time it gives, write dur=ss.constant({fname})')
            dw = Bunch(par=p, raw=raw, dist=None, k=tr.stages or 1, exact=True, is_rate=tr.dur is None, family='exponential', std=None, fixed=False, kg=None, scale=None if scaled is None else scaled[1])
            if isinstance(raw, ss.Dist) and tr.dur is not None and any(isinstance(v, ss.by) for v in trans.varying_pars(raw).values()): # Parameters by group
                self.varying_dwell(name, tr, raw, dw, to_unit)
            elif isinstance(raw, ss.Dist) and tr.dur is not None:
                mean, std = trans.dwell_stats(raw, to_unit)
                dw.family = type(raw).__name__
                dw.mean, dw.std = mean, std
                dw.dist = trans.numeric_dist(raw, to_unit)
                if np.isnan(mean): # A parameter is a function of the agents
                    if not self.solver.agents:
                        raise ss.CapabilityError(f'"{name}" cannot run with solver="{self.solver}": its dwell time {raw} has a parameter that is a function, which compartments cannot lay out as stages; {dwell_by_group}')
                    typed_factor = scaled is not None and any(isinstance(getattr(leaf, 'raw', None), ss.TimePar) for leaf in trans.as_expr(scaled[1]).leaves) # e.g. dur=d*ss.days(1), whose numbers are days
                    if getattr(raw, 'unit', None) is None and not typed_factor and not any(isinstance(v, ss.TimePar) for v in raw.pars.values()): # What the function returns has no unit to say otherwise
                        funcs = sc.strjoin(getattr(v, '__name__', 'a function') if callable(v) else str(v) for v in raw.pars.values() if callable(v) or isinstance(v, (ss.internals.conditions.Cond, ss.internals.expressions.Expr)))
                        ss.note(f'the dwell time of "{name}" comes from {funcs}, whose numbers are read in {self.sim.unit_base}s, the sim\'s unit; if they are in another unit, give it on the distribution, e.g. unit="month"', sim=self.sim)
                elif dw.family == 'expon':
                    dw.family = 'exponential'
                elif dw.family == 'constant' and tr.stages is None: # A fixed delay: a conveyor in a compartmental run (see Compartmental.build_layout())
                    dw.fixed = True
                elif tr.stages is None:
                    dw.k = trans.exact_stages(raw)
                    if dw.k is None:
                        dw.k = trans.erlang_stages(mean, std)
                        dw.exact = False
                        self.note_stages(name, dw)
                dw.staged = True
            else:
                dw.staged = dw.k > 1
            tr.guessed.pop('dwell', None)
            if dw.family == 'exponential' and not isinstance(raw, ss.Dist) and tr.stages is None and tr.dur is not None:
                tr.guessed['dwell'] = 'scalar duration'
            self.dwells[name] = dw
        return

    def init_dwell_mods(self):
        """ The modifiers of each dwell time (see `dwell_mods()`), once every module has registered its modifiers (see `Sim._init_modules_pre()`): after the layout, which may be made before them, to choose the solver """
        for name,dw in self.dwells.items():
            self.dwell_mods(name, dw)
        return

    def dwell_mods(self, name, dw):
        """
        The modifiers of a dwell time's parameter when it is a distribution (e.g. `ss.modify('sir.pars.dur_inf', set=ss.constant(ss.years(5)))`), as agents:
        `dw.mods` are the modifiers, and `dw.sets` the distribution each set= draws from, by the modifier's index (not its id, which would be in the path its seed is made from) (a duration is the mean of an exponential, as for dur=), with its mean.
        People who enter the state while one is active draw from it; those already there have what is left of their dwell rescaled by the change in its mean (see `Agents.rescale_exits()`).
        """
        p, raw = dw.par, dw.raw
        mods = getattr(self.sim, 'modifiers', {}).get((self.mod.name, 'par', p.name)) if (p.name and not p.literal) else None
        if not mods:
            return
        unit = self.sim.unit_base
        to_unit = lambda val: convert(val, unit) # Without holding the engine, as in init_dwells()
        path = f'{self.mod.name}.pars.{p.name}'
        if dw.dist is None and not getattr(dw, 'varying', False): # A duration or rate, which value() modifies
            for m in mods:
                if m.op == 'set' and isinstance(m.amount, ss.Dist):
                    raise ValueError(f'the modifier "{m.name}" sets {path} to a distribution ({m.amount}), but {path} is a duration, the mean of an exponential dwell time for "{name}", so it can only be set to another duration.\n'
                                     f'     Give a duration (e.g. set=ss.years(5)), or make the parameter a distribution (e.g. ss.expon(ss.years(1))) so it can be set to another.')
            return
        if not self.solver.agents:
            raise ss.CapabilityError(f'the modifier "{mods[0].name}" changes {path}, the dwell time of "{name}", which is a distribution ({raw}); with solver="{self.solver}" it is laid out in compartments once, at the start, so it cannot change during the run.\n'
                                     f'     Run with solver="abm", or modify the transition instead (e.g. ss.modify("{self.mod.name}.{name}", multiply=0.5)), which scales its rate.')
        funcs = [key for key,val in ss.internals.transitions.varying_pars(raw).items() if not isinstance(val, ss.by)] if isinstance(raw, ss.Dist) else []
        if funcs or (dw.mean is not None and np.isnan(dw.mean)): # By group is fine, since each agent's mean is known (see Agents.agent_dwell_mean()); a function of the agents is not
            raise ss.CapabilityError(f'the modifier "{mods[0].name}" changes {path}, the dwell time of "{name}", whose distribution ({raw}) is a function of the agents, which a modifier cannot change yet; modify the transition instead (e.g. ss.modify("{self.mod.name}.{name}", multiply=0.5)).')
        dw.mods = mods
        dw.sets = {}
        for i,m in enumerate(mods):
            if m.op != 'set':
                continue
            if m._who_now is not None or m.holding:
                raise ss.CapabilityError(f'the modifier "{m.name}" sets {path}, the dwell time of "{name}", with who= or until=, which a distribution does not take; give the distribution a parameter that is a function of the agents instead, '
                                         f'e.g. {p.name}=ss.lognormal(mean=lambda sim, uids: np.where(sim.people.age[uids] > 50, 5, 10), std=2).')
            new = m.amount if isinstance(m.amount, ss.Dist) else ss.expon(mean=m.amount) if isinstance(m.amount, ss.TimePar) or sc.isnumber(m.amount) else None
            if new is None or ss.internals.transitions.varying_pars(new):
                raise ss.CapabilityError(f'the modifier "{m.name}" sets {path}, the dwell time of "{name}", to {m.amount}, but only to a duration or a distribution with fixed parameters; for one that differs between people, give the distribution the parameter itself, e.g. {p.name}=ss.lognormal(mean=lambda sim, uids: ..., std=2)')
            mean, std = ss.internals.transitions.dwell_stats(new, to_unit)
            dw.sets[i] = Bunch(key=f'dwell_{name}_{i}', dist=ss.internals.transitions.numeric_dist(new, to_unit), mean=mean)
        return

    def transfer_dist(self, tf, per_agent=None):
        """ The distribution of a transfer's dur= as numbers in the sim's unit, if it is not exponential (None if it is a rate, a scalar, or exponential): agents draw it for each person (see `Agents.step_transfers()`) """
        raw = ss.internals.transitions.by_dist(getattr(tf.dur, 'raw', None))
        if not isinstance(raw, ss.Dist) or isinstance(raw, ss.expon):
            return None
        unit = self.sim.unit_base
        return ss.internals.transitions.numeric_dist(raw, lambda val: convert(val, unit), per_agent=per_agent)

    def note_steps(self):
        """ In a run that takes whole steps, say which transitions are fast compared with the timestep: by the parameters' own values, without their modifiers, which may read what does not exist until the run (e.g. a property of people another module adds) """
        with self.evaluating(unmodified=True):
            self.note_fast_steps()
        self.cache.clear() # Values worked out without their modifiers
        return

    def note_fast_steps(self):
        """ See `note_steps()`: which notes apply to the solver """
        solver = self.sim.solver
        euler = isinstance(solver, ss.solvers.ode) and solver.integrator in ('euler', 'discrete') and solver.substeps is not None # Euler with steps of a given size, or the discrete-time model (whole steps); otherwise the ODE takes enough substeps
        self.note_density()
        self.note_smoothing()
        if solver.agents or euler:
            self.note_fast(euler)
        elif not isinstance(solver, ss.solvers.binomial): # Which takes enough substeps (see ss.solvers.Compartmental.substeps()), or those it was given (or the whole steps of a model written in discrete time)
            self.note_bare_rates()
        return

    def note_density(self):
        """ Say if an infection at a rate per person grows with a count of people (density-dependent), and is fast for that, which is often a count written for a fraction; or if it reads no state at all, which is often a transmission missing its `* I` """
        sim = self.sim
        E = ss.internals.expressions
        for tr in self.graph.acquisitions:
            reads = any(isinstance(leaf, (ss.internals.transitions.State, E.Count, E.Stock, E.Flow)) for leaf in getattr(tr.rate, 'leaves', []))
            if str(tr.guessed.get('acquisition', '')).startswith('out of') and not reads: # Taken as an acquisition only for leaving the first state, with no transmission in the module
                ss.note(f'{tr.name} ({sc.strjoin(st.name for st in tr.source)} >> {sc.strjoin(st.name for st in tr.dest)}) has a rate that reads no state, so it is not transmission: people are infected at that rate whoever is infectious. '
                        f'For transmission, multiply by the infectious state (e.g. beta * I); if it is meant (a force of infection from outside), give acquisition=True', sim=sim)
        for tr in self.graph.acquisitions: # An infection at a rate per person that grows with a count of people, which is often a count written for a fraction
            if tr.people and not tr._inflow and tr.rate is not None and ss.internals.expressions.count_power(tr.rate) > 0 and not self.plausible_density(tr):
                written = f'is the flow {ss.internals.expressions.format_expr(tr.flow_given)}' if tr.flow_given is not None else f'has a rate per person of {ss.internals.expressions.format_expr(tr.rate)}'
                fix = 'divide the whole flow by the population (e.g. beta * S * I / N)' if tr.flow_given is not None else 'write .frac (e.g. I.frac), or write the transmission with the bare state (e.g. beta * I)'
                ss.note(f'{tr.name} {written}, which grows with the number of people (density-dependent), and is fast for that: one infectious person would infect {self.density_rate(tr):,.3g} people a day, if everyone were susceptible. For a fraction of the population, {fix}', sim=sim)
        return

    def note_smoothing(self):
        """ Say that Gillespie's algorithm and tau-leaping hold values that vary in time at the middle of each step, since they are exact only for rates that are constant within one """
        sim = self.sim
        if isinstance(sim.solver, (ss.solvers.gillespie, ss.solvers.tau)) and self.smooth:
            what = 'solver="gillespie"' if isinstance(sim.solver, ss.solvers.gillespie) else 'Tau-leaping'
            ss.note(f'{what} holds values that vary in time for each step, at its middle; a shorter step follows them more closely, and solver="ode" follows them exactly', sim=sim, approx=True)
        return

    def note_bare_rates(self):
        """ For a solver that is right whatever the step, warn if a bare number for a rate has a mean dwell shorter than a step, which is usually meant as a duration (rate=10) """
        sim = self.sim
        if getattr(sim, 'imported', None) is not None: # Its rates were rates in the model it came from
            return
        unit = sim._unit_name
        inflows = [tr.name for tr in self.graph.inflows] # Their rate is a number of people per unit time, so nobody leaves
        for name,dw in self.dwells.items():
            if name not in inflows and dw.is_rate and sc.isnumber(dw.par.raw):
                mean = self.dwell_mean(name)
                if np.ndim(mean) == 0 and 0 < mean < self.dt:
                    ss.warn(f'{name} has a mean dwell of {mean:.2g} {unit}{"s" if mean != 1 else ""}, shorter than the step: a bare number after @ or in rate= is a rate; a duration is written dur=, or ss.days(10) (for a rate this fast, give its unit, e.g. ss.perday(10))')
        return

    def note_fast(self, euler):
        """ For agents, the ODE's discrete-time model, and Euler with steps of a given size, which take whole steps: say which transitions are fast compared with the step """
        sim = self.sim
        unit = sim._unit_name
        inflows = [tr.name for tr in self.graph.inflows] # Their rate is a number of people per unit time, so nobody leaves
        dt = self.dt/(sim.solver.substeps if euler else 1)
        step = 'step' if dt == self.dt else 'substep'
        plural = lambda n: f'{n:.2g} {unit}{"s" if n != 1 else ""}'
        fast = [] # What is fast compared with the step, as (rate × step, its name, what it is)
        for tr in self.graph.transitions.values(): # Transmission: someone infected in a step infects others only from the next, so a fast one is slowed down (as measles is at daily steps)
            if tr.contact and tr.people and not tr._inflow: # Its β for each infectious state, per contact (with a network) or per fraction infectious
                E = ss.internals.expressions
                leaves = [leaf for coef in tr.terms.values() for leaf in getattr(coef, 'leaves', [coef])]
                if any(isinstance(leaf, (ss.internals.transitions.State, E.Count, E.Clock, E.Flow, E.Stock)) for leaf in leaves):
                    continue # It reads states (e.g. another disease's prevalence), which have no values yet
                if any(callable(getattr(leaf, 'raw', leaf)) and not isinstance(getattr(leaf, 'raw', leaf), (ss.internals.parameters.TimeValue, ss.TimePar)) for leaf in leaves):
                    continue # A function, not called before the run
                try:
                    rate = max(float(np.max(np.asarray(self.eval(coef), dtype=float))) for coef in tr.terms.values())
                except (ValueError, TypeError, IndexError): # A value not known until the run (e.g. a function of time, which raises a ValueError such as ss.CapabilityError, or a TypeError; or a value by person, read before the people have them, an IndexError)
                    continue
                per = 'per infectious contact' if len(sim.networks) else 'with everyone infectious'
                fast.append((rate*dt, tr.name, f'{tr.name} transmits at up to {rate:.2g} per {unit} ({per}), {-np.expm1(-rate*dt):.0%} in a {step}'))
        for name,dw in self.dwells.items():
            tr = self.graph.transitions[name]
            if name in inflows or self.never_taken(tr):
                continue
            if dw.dist is None and not (sc.isnumber(dw.par.raw) or isinstance(dw.par.raw, ss.TimePar)): # Not known until the sim runs, or not one number (e.g. a function, ss.by, an expression, or a trigger given as rate=ss.on(...))
                continue
            mean = dw.mean if dw.dist is not None else self.dwell_mean(name)
            if sim.solver.agents and dw.dist is not None and dw.family != 'exponential' and mean is not None and getattr(dw, 'std', None) is not None and np.all(np.asarray(mean, dtype=float) - 2*np.asarray(dw.std, dtype=float) >= dt): # As agents, a dwell drawn from a distribution that seldom reaches below a step (e.g. a pregnancy of 32 to 42 weeks, at a monthly step) loses nobody to whole steps
                continue
            if mean is not None and np.ndim(mean) == 0 and mean > 0: # The chain-binomial solver moves people through the stages exactly (see ss.solvers.numba.compartmental.draw_chain()), and agents draw the whole dwell time, so it is the mean that matters
                x = dt/mean
                frac = min(x, 1) if euler else -np.expm1(-x)
                leave = 'almost everyone leaves' if frac > 0.99 else f'{frac:.0%} leave'
                src = sc.strjoin([state.name for state in tr.source or []], sep=' or ') or name # Named by the state left, which its exits (e.g. recovery and death) share
                fast.append((x, src, f'people leave {src} after {plural(mean)} on average, so {leave} in a {step}'))
        fast = sorted([f for f in fast if f[0] > 0.1], key=lambda f: -f[0]) # The fastest first, since it is what the step is too long for
        fastest = {}
        for f in fast: # Each state once, at its fastest
            fastest.setdefault(f[1], f)
        fast = list(fastest.values())
        if fast:
            x, _, what = fast[0]
            others = f' (and {sc.strjoin(f[1] for f in fast[1:])} {"is" if len(fast) == 2 else "are"} fast too)' if len(fast) > 1 else ''
            fixes = 'a shorter step (dt=) or more substeps (ss.solvers.ode(substeps=))' if euler else f'a shorter step (e.g. dt=ss.{unit}s({dt/4:.2g}))'
            msg = f'consider {fixes}: each {step} is {plural(dt)}, and {what}{others}'
            if euler:
                msg += ' (Euler scales outflows that would take more than everyone down together)' if x > 1 else ''
            else: # Whole steps are off the ODE by an amount of order rate × dt, which can be large: about 15% in the prevalence of a seasonal SIRS at 0.12
                msg += '. Taking whole steps, agents may differ from the ODE by an amount of that order'
            ss.note(f'{msg}; sim.check_dt() shows how much it matters', sim=sim)
        return

    def never_taken(self, tr):
        """ Whether a transition to one destination has a branch probability of 0 everywhere (e.g. death in `ss.SIR` with `p_death=0`) """
        if tr.p is None or len(tr.p) != 1 or tr.p[0] is None:
            return False
        try:
            return not np.any(np.asarray(self.eval(tr.p[0]), dtype=float))
        except (ValueError, TypeError, IndexError): # Not known until the run (see note_fast())
            return False

    def density_rate(self, tr):
        """
        For an acquisition at a rate on counts of people: how many people a day one infectious person would infect if everyone were
        susceptible (the rate with a count of everyone for a count of the state it leaves, e.g. S.n or N.n, and 1 for any other, times the population); None if it is not known until the run
        """
        n = self.sim.pars.total_pop
        src = {id(st) for st in tr.source}
        one = ss.internals.expressions.substitute(tr.rate, {id(leaf):((n if leaf.kind != 'frac' else 1.0) if any(id(st) in src for st in leaf.states) else (1.0 if leaf.kind != 'frac' else 1/n))
                                                  for leaf in tr.rate.leaves if isinstance(leaf, ss.internals.expressions.Count)})
        try:
            per_day = float(np.max(np.asarray(self.eval(one))))*float(self.convert(ss.days(1)))
        except (ValueError, TypeError, IndexError): # A value not known until the run (see note_fast())
            return None
        return per_day*n

    def plausible_density(self, tr):
        """
        Whether an acquisition at a rate on counts of people is density-dependent transmission as meant (`S >> I @ beta*I.n`), rather than a count
        written for a fraction: whether one infectious person would infect fewer than 10 people a day in a population with no immunity (measles
        infects about 2). A beta meant for a fraction (0.3 a day) gives 0.3 × N, which is far more in any population but a handful of people
        """
        rate = self.density_rate(tr)
        return rate is None or rate < 10

    def varying_dwell(self, name, tr, raw, dw, to_unit):
        """ A dwell time whose distribution has parameters with a value for each group (`ss.by`): see each engine's own """
        raise NotImplementedError

    def note_stages(self, name, dw):
        """ Say how a dwell time that is not exponential or Erlang is approximated; agents draw it as it is (see `Compartmental.note_stages()`) """
        return

    def dwell_mean(self, name):
        """ The current mean dwell time of a transition, in the sim's unit """
        dw = self.dwells[name]
        if dw.dist is not None or getattr(dw, 'varying', False):
            return dw.mean if getattr(dw, 'scale', None) is None else dw.mean*self.value(dw.scale) # A distribution times a factor
        val = self.value(dw.par)
        return np.divide(1, val, out=np.full(np.shape(val), np.inf), where=np.asarray(val)!=0)[()] if dw.is_rate else val # A rate of 0 is a dwell that never ends

    #%% Initial conditions

    def init_fractions(self):
        """ The fraction of people who start in each state, and the count in each state that is not people """
        graph = self.graph
        fracs = sc.obj({s.name:0.0 for s in graph.people_states})
        counts = sc.obj({s.name:0.0 for s in graph.count_states})
        by_count = {} # Starting values read from the numbers in other states, e.g. init=m*N: worked out from the others, once they are known
        exact = True # Whether fracs are the fractions people start in, rather than leaving out those chosen agent by agent (see describe_graph())
        per_agent = set() # The states whose fractions are read for each agent (see Agents.init_post())
        for state in graph.states.values():
            is_n = state.init_n is not None # init_n= is a number of people, and init= a fraction of them (or, for a state that is not people, its amount)
            init = state.init_n if is_n else state.init
            if init is None:
                continue
            if isinstance(init, ss.internals.expressions.par):
                init = init.raw
            if isinstance(init, ss.internals.expressions.Expr) and any(isinstance(leaf, (ss.internals.expressions.Count, ss.internals.expressions.Stock)) for leaf in init.leaves):
                if state.people:
                    raise ss.CapabilityError(f'init= of "{state.name}" in "{self.mod.name}" reads the number in another state, but a state of people starts with a fraction of them; give a fraction or a number, which only a state that is not people (ss.State(people=False)) can read')
                by_count[state.name] = init
                continue
            if isinstance(init, ss.internals.expressions.Expr) and ss.internals.expressions.per_person_in(init): # An expression of people's properties and parameters, e.g. 1 - (A - age)/(k*age + A)
                if state.people and not is_n and self.solver.agents: # Read for each person, as agents: see Agents.init_post()
                    exact = False
                    per_agent.add(state.name)
                    continue
                init = np.asarray(self.eval(init), dtype=float)[()] # For each group
            elif isinstance(init, ss.internals.expressions.Expr): # An expression of parameters, e.g. I0/2
                init = float(self.eval(init))
            if callable(init) and not isinstance(init, (ss.by, ss.Dist)): # A function of the sim, as for init_prev
                init = self.call(init)
            if isinstance(init, ss.by) and self.strain is not None and self.sim.groups.strats[self.strain].name in init.dims: # A fraction by strain would be of the people at a level of the strains, where nobody is before they are infected
                strat = self.sim.groups.strats[self.strain]
                errormsg = f'init= of "{state.name}" in "{self.mod.name}" is given by "{strat.name}", the strains people carry; give how many start infected in init= (e.g. init=dict({state.name}=0.1)), and the fraction of each strain, or set of strains carried together, in ss.Strains(fractions=...), e.g. fractions={{"{strat.labels[0]}": 0.5, "{strat.labels[-1]}": 0.5}}'
                raise ValueError(errormsg)
            if isinstance(init, ss.by) and state.people and not is_n and self.solver.agents and init.on_people(self.sim): # Read from each person's own properties, as agents: see Agents.init_post()
                exact = False
                per_agent.add(state.name)
                continue
            if isinstance(init, ss.by): # A value for each level of one or more dimensions: a number of people, or a fraction of the people at that level
                sim = self.sim
                ds, given = init.grid(sim)
                if state.people and not is_n:
                    given = self.check_frac(state, given, init.is_count())
                grid, index = sim.groups.grid_index(ds, given, count=is_n if state.people else init.is_count() or np.any(given > 1)) # A group with no level of a dimension gets the mean fraction, or no one of a number
                cells = np.ravel_multi_index(index, grid.shape) # The combination of levels each group is in
                split = np.bincount(cells, weights=sim.groups.group_split, minlength=grid.size)[cells] # The fraction of people at that combination
                if state.people:
                    split = np.bincount(cells, weights=self.state_split[state.name], minlength=grid.size)[cells] # ... of those this state is split between, which for a dimension of some states only is not everyone
                    vals = grid[index] # For each group
                    size = self.total_pop*split
                    fracs[state.name] = np.divide(vals, size, out=np.zeros(sim.groups.n_groups), where=size>0) if is_n else vals
                    lost = (vals > 0) & (size <= 0) if self.checking else None # Given where the split puts nobody (checked when the defaults were run, not when traced)
                    if lost is not None and np.any(lost):
                        strats = sim.groups.strats
                        cells = sorted({'(' + ', '.join(f'{strats[d].name}={strats[d].labels[ix[g]]}' for d,ix in zip(ds, index) if ix[g] < strats[d].n) + ')' for g in np.flatnonzero(lost)})
                        msg = f'init= of "{state.name}" in "{self.mod.name}" is given at {sc.strjoin(cells[:3])}{" and more" if len(cells) > 3 else ""}, where the split puts nobody'
                        if not np.any((vals > 0) & (size > 0)):
                            raise ValueError(f'{msg}, so nobody would start in {state.name}. Give fractions of the levels that put people there, or init= at levels that have people.')
                        ss.note(f'{msg}; nobody starts in {state.name} there', sim=sim)
                else:
                    frac = np.divide(self.state_split[state.name], split, out=np.zeros(sim.groups.n_groups), where=split>0) # Its split over the other dimensions
                    counts[state.name] = given.sum()
                    self.state_split[state.name] = frac*grid[index]/max(given.sum(), 1e-300)
                continue
            if not state.people:
                counts[state.name] = float(init)
            elif is_n:
                fracs[state.name] = init/self.total_pop
            else:
                fracs[state.name] = self.check_frac(state, init, isinstance(init, (int, np.integer))) # A fraction, or one for each group (from a function)

        # Initial prevalence is seeded through the transmission, so people start wherever a new infection starts
        init_prev = graph.init_prev
        if isinstance(init_prev, ss.internals.expressions.par): # A parameter (e.g. sir.pars.init_prev), whose value can be a value for each level (worked out for each group below, not for each agent)
            init_prev = init_prev.raw if isinstance(init_prev.raw, (ss.Dist, ss.by)) else self.value(init_prev)
        if isinstance(init_prev, ss.Dist):
            raise TypeError(f'init_prev of "{self.mod.name}" is {init_prev!r}: for a declared disease, give a fraction, or a function of the sim; or init_n= for a number of people')
        if init_prev is not None and self.seed_dist() is not None: # Drawn for each agent instead: see Agents.init_post()
            init_prev = None
            exact = False
        if isinstance(init_prev, (ss.internals.expressions.Expr, ss.internals.conditions.Cond)) and not isinstance(init_prev, ss.internals.expressions.par): # E.g. 0.05*(ss.person.age < 20), which is not worked out for a fraction
            route = 'a function, e.g. init_prev=lambda sim, uids: 0.05*(sim.people.age[uids] < 20)' if self.solver.agents else 'it by level, e.g. init_prev=ss.by(age={0: 0.05, 20: 0}), with the disease stratified by age'
            raise TypeError(f'init_prev of "{self.mod.name}" is {init_prev}, an expression, which init_prev does not take; for a fraction that differs between people, give {route}')
        if isinstance(init_prev, ss.by): # A fraction for each level of some dimensions (a property of each person that is not one raises here, unless run as agents: see seed_dist())
            init_prev = init_prev.per_group(self.sim, self.convert)
        elif callable(init_prev): # A function of the sim, giving a fraction (or one for each group)
            init_prev = self.call(init_prev)
        if init_prev is not None and (self.traced(init_prev) or np.any(init_prev)): # (A traced value may be above 0)
            if graph.seed_n: # A number of people (init_n=10), as a fraction of everyone
                if np.ndim(init_prev):
                    raise ValueError(f'init_n= of "{self.mod.name}" is one number of people, seeded through the transmission; for the number in each state, give init_n=dict(I=...)')
                init_prev = init_prev/self.total_pop
            else: # A fraction (1.0 is everyone), so more than 1 (beyond rounding, which is taken as 1) is a mistake
                if self.traced(init_prev):
                    pass
                elif np.ndim(init_prev) and np.any(np.asarray(init_prev) > 1 + 1e-12):
                    raise ValueError(f'init_prev of "{self.mod.name}" gives a fraction of more than 1 for some groups ({np.format_float_positional(np.max(init_prev), trim="-")}); a value for each group is a fraction of the people in it')
                elif np.ndim(init_prev) == 0 and init_prev > 1 + 1e-12:
                    raise ValueError(f'init_prev of "{self.mod.name}" is a fraction of people (1.0 is everyone), not {np.format_float_positional(init_prev, trim="-")}; for a number of people, use init_n={np.format_float_positional(init_prev, trim="-")}')
                init_prev = self.xp.minimum(init_prev, 1.0)[()]
            trs = self.seed_transmissions()
            if not trs:
                errormsg = f'"{self.mod.name}" has no transmission or acquisition to seed init_prev through; use init= on a state instead'
                raise ValueError(errormsg)
            dst = [state for tr in trs for state in tr.dest]
            declared = [s for s in graph.people_states if s.infected and all(s is not d for d in dst) and not s.init_from_module and np.any(fracs[s.name])] # e.g. I = ss.State(init=0.005) in a library disease
            if declared:
                s = declared[0]
                ss.note(f'init_prev seeds {sc.strjoin(dict.fromkeys(state.name for state in dst))} of "{self.mod.name}" in addition to the {np.max(fracs[s.name]):.3g} of people who start in {s.name}, as the disease declares; to seed only where you choose, use init=dict({s.name}=...) instead', sim=self.sim)
            elif graph.infectious and not any(state.infectious for state in dst) and not any(np.any(fracs.get(s.name, 0)) for s in graph.infectious): # e.g. E in an SEIR
                seeded = sc.strjoin(dict.fromkeys(state.name for state in dst))
                ss.note(f'init_prev seeds {seeded} of "{self.mod.name}", where a new infection starts, so nobody is infectious at the start; to seed infectious people, use init=dict({graph.infectious[0].name}=...) (a fraction) or init_n= (a number)', sim=self.sim)
            with self.evaluating(by_group=True): # The fraction of each destination in each group, before there are agents to evaluate it for
                reach = self.seed_reach(trs)
                for tr,w in zip(trs, reach):
                    for state,p in zip(tr.dest, self.branch_probs(tr)):
                        fracs[state.name] = fracs[state.name] + init_prev*w*self.xp.asarray(p, dtype=float)

        for name,val in list(fracs.items()) + list(counts.items()) if self.checking else []:
            if not np.all(np.isfinite(val)) or np.any(np.asarray(val) < 0):
                raise ValueError(f'the initial value of "{name}" in "{self.mod.name}" is {val}; an initial value must be finite and not negative.')

        # Whatever is left over goes to the first state, or, if that is given a value, to the one state that is not (see Graph.resolve_rest())
        total = sum(fracs.values())
        if self.checking and np.max(total) > 1 + 1e-9:
            if np.ndim(total) and any(isinstance(s.init_n, ss.by) for s in graph.people_states): # Numbers by group, which disagree with the split of the stratification
                groups, g = self.sim.groups, int(np.argmax(total))
                where = ', '.join(f'{strat.name}={strat.labels[lev]}' for strat,lev in zip(groups.strats, groups.group_levels[g]) if lev >= 0)
                room = self.total_pop*groups.group_split[g]
                errormsg = f'init_n= of "{self.mod.name}" puts {total[g]*room:,.6g} people at {where}, but the split of the stratification puts {room:,.6g} there (of total_pop={self.total_pop:,.6g}); give the stratification fractions that agree with init_n= (its levels as a dict, e.g. age={{0: 0.3, 15: 0.7}})'
            else:
                errormsg = f'The initial fractions of "{self.mod.name}" sum to {np.max(total):n}, which is more than 1: {dict(fracs)}. If some of these states are not people (e.g. mosquitoes), declare them with ss.State(people=False), whose init= is a count'
            raise ValueError(errormsg)
        if graph.people_states:
            rest = 1 - total
            left = self.checking and np.max(np.abs(rest)) > 1e-9
            if self.checking:
                self.rest_empty = not left # Where the rest start does not matter, since there are none (see describe_graph())
            if graph.rest is None and graph.default_state.name in per_agent: # The first state, read for each agent too, takes whoever the others leave (see Agents.init_post())
                fracs[graph.default_state.name] += rest
            elif graph.rest is None and left:
                first = graph.default_state.name
                unset = [s.name for s in graph.people_states if not s.given_init]
                where = f'Say where the rest start, e.g. {unset[-1]}={np.max(rest):.4g}' if unset else 'Give initial values that sum to 1'
                errormsg = (f'The initial values of "{self.mod.name}" sum to {np.min(total):n}, not 1, and it is not clear where the rest start: {first} is given a value, which is kept, '
                            f'and {"no other state is left without one" if not unset else f"{sc.strjoin(unset)} are not given one"}.\n'
                            f'     {where}.')
                raise ValueError(errormsg)
            if graph.rest is not None:
                fracs[graph.rest.name] += rest
            if left and exact and graph.rest is not graph.default_state:
                n_rest = self.total_pop*np.sum(np.broadcast_to(rest, (self.sim.groups.n_groups,))*self.sim.groups.group_split)
                ss.note(f'the initial value of {graph.default_state.name} in "{self.mod.name}" is kept, and the other {n_rest:,.0f} people start in {graph.rest.name}, the only state not given one', sim=self.sim)
        for name,init in by_count.items():
            counts[name] = self.start_count(name, init, fracs, counts, by_count)
        split = self.sim.groups.group_split
        if self.checking:
            self.start_fracs = {name:float(np.sum(np.broadcast_to(frac, split.shape)*split)) for name,frac in fracs.items()} if exact else None # Of everyone, for describe_graph()
        return fracs, counts

    def start_count(self, name, init, fracs, counts, later):
        """ The starting amount of a state that is not people, read from the numbers in other states (e.g. init=m*N): those in the states of people are their fractions of the population """
        def number(state):
            key = state.name
            if key in fracs:
                return self.total_pop*self.xp.sum(self.xp.broadcast_to(fracs[key], (self.sim.groups.n_groups,))*self.sim.groups.group_split)
            if key in counts and key not in later:
                return counts[key]
            raise ss.CapabilityError(f'init= of "{name}" in "{self.mod.name}" reads "{key}", {"which also starts from the numbers in other states" if key in later else "which is not one of its states"}; give it a number, or a function of the sim')
        values = {}
        for leaf in init.leaves:
            if isinstance(leaf, ss.internals.expressions.Count):
                weights = leaf.weights if leaf.weights is not None else [1.0]*len(leaf.states)
                values[id(leaf)] = sum(w*number(state) for w,state in zip(weights, leaf.states))
            elif isinstance(leaf, ss.internals.expressions.Stock):
                values[id(leaf)] = number(leaf.state)
        val = self.eval(ss.internals.expressions.substitute(init, values))
        if not self.checking: # Traced (see xp)
            return val
        val = float(val)
        if not np.isfinite(val) or val < 0:
            raise ValueError(f'the initial value of "{name}" in "{self.mod.name}" is {val}; an initial value must be finite and not negative.')
        return val

    def check_frac(self, state, vals, whole):
        """
        Check a fraction given with init=: more than 1 raises, and a whole number 1 is everyone, with a warning to write 1.0 (or init_n= for one person);
        a fraction above 1 by no more than rounding (e.g. 1 + 2e-16, from a state carried between runs) is taken as 1

        Returns:
            The fractions, with any rounding above 1 taken off
        """
        if not self.checking: # Traced (see xp): checked when the defaults were run
            return vals
        name, mod = state.name, self.mod.name
        vals = np.asarray(vals, dtype=float)[()]
        if np.any(vals > 1 + 1e-12):
            raise ValueError(ss.internals.graph.share_error(name, mod, vals))
        if whole and np.any(vals == 1):
            ss.warn(f'init= of "{name}" in "{mod}" is the whole number 1, which is read as a fraction: everyone starts in {name}. Write 1.0 for everyone, or init_n=dict({name}=1) for one person')
        return np.minimum(vals, 1.0)[()]

    def seed_dist(self):
        """ An init_prev that chooses who starts infected one by one, which only agents have (see `Agents.seed_dist()`) """
        return None

    def seed_transmissions(self):
        """ The transmissions that init_prev seeds through: those out of the first state (e.g. one for each sex), or the first transmission if none is, or if they all lead to the same states; with none, the first acquisition """
        trs = [tr for tr in self.graph.transmissions if not getattr(tr, 'generated', False)] or [tr for tr in self.graph.acquisitions if tr.dest] # With no transmission (a cohort), where an infection puts people
        own = [tr for tr in trs if any(src is self.graph.default_state for src in tr.source)]
        if len(own) > 1 and len({tuple(s.name for s in tr.dest) for tr in own}) > 1:
            return own
        return trs[:1]

    def seed_reach(self, trs, uids=None):
        """
        For seeding through several transmissions (see `seed_transmissions()`): the fraction of the seeds of each group (or of each agent, with `uids`)
        that each takes, equal among those that can infect them (a coefficient above 0 for them), e.g. a transmission to women only seeds women
        """
        if len(trs) == 1:
            return [1.0]
        n = self.sim.groups.n_groups if uids is None else len(uids)
        reach = [np.broadcast_to(self.can_infect(tr, uids), (n,)).astype(float) for tr in trs]
        total = np.sum(reach, axis=0)
        return [np.divide(r, total, out=np.full(n, 1.0 if i == 0 else 0.0), where=total>0) for i,r in enumerate(reach)] # Nobody it can infect: the first, as before

    def can_infect(self, tr, uids=None):
        """ Whether a transmission can infect the people of each group (with a coefficient above 0 for them); while traced (see `xp`), a coefficient that is traced is taken as above 0 """
        vals = [self.eval(coef) for coef in tr.terms.values()]
        return np.logical_or.reduce([True if self.traced(val) else np.asarray(val, dtype=float) > 0 for val in vals] or [True])

    def branch_probs(self, tr, ps=None):
        """ The probability of each destination of a transition (1 if there is only one), from its p= or the expressions given for them """
        if not tr._split:
            return [1.0]*len(tr.dest)
        ps = [None if p is None else self.eval(p) for p in (tr.p if ps is None else ps)]
        return self.dest_fracs(tr, ps) # With ss.stay or ss.dead, what the states leave over stays or dies

    def die_frac(self, tr, fracs, ev=None, uids=None):
        """ The probability of ss.dead in a split (0 if it is not one of the destinations), given the fractions of its states: what they leave over, less what ss.stay takes """
        if not tr.may_die:
            return 0.0
        if not tr.stays:
            return 1.0 - sum(fracs, 0.0)
        ev = ev or self.eval
        ps = [None if p is None else ev(p) for p in tr.p or [None]*len(tr.dest)]
        return self.dest_fracs(tr, ps, uids, ev=ev, ends=True)[len(tr.dest)]

    def eval(self, expr):
        return ss.internals.expressions.evaluate(expr, self)

    def evaluating(self, **flags):
        """ Evaluate a block with some of the engine's flags set (e.g. `with self.evaluating(by_group=True):`), restored after it: see `Evaluating` """
        return Evaluating(self, {f'_{key}':val for key,val in flags.items()})

    #%% Results

    def init_results(self):
        """ One count per state, one flow per transition (`res.infection.cum` is its cumulative total), and a result for each expression, outcome, and transfer """
        mod = self.mod
        graph = self.graph
        abm = self.solver.agents
        results = sc.autolist()
        for state in graph.states.values():
            key = state.name
            if key not in mod.results:
                results += ss.StockResult(key, dtype=float, scale=abm and state.people, label=state.label or state.name)
        for name,tr in graph.transitions.items():
            scale = abm and tr.people
            results += ss.FlowResult(name, dtype=float, scale=scale, label=tr.label or name)
            for end in tr._ends: # A flow for each destination, e.g. res.cin.X, whose sum is the total
                dst = graph.states.get(end)
                results += ss.FlowResult(f'{name}.{end}', dtype=float, scale=scale, label=f'{tr.label or name} to {"death" if dst is None else dst.label or dst.name}', auto_plot=False)
        for name in [name for name in graph.marked_results if name in mod.results]: # Its own takes the place of one worked out from the infected states
            graph.marked_results.discard(name)
            del graph.exprs[name]
        for name in [name for name,expr in graph.exprs.items() if any(isinstance(leaf, ss.par) and isinstance(leaf.raw, dict) for leaf in expr.leaves)]: # A helper with a beta for each route (e.g. foi = beta*I) is a rate on each route, not one number, so is not a result
            del graph.exprs[name]
        for name,expr in graph.exprs.items(): # A ratio, which keeps its parts (e.g. I/N*1e5, of I*1e5 and N); a sum of flows; or otherwise a stock
            parts = ratio_parts(expr)
            kind = 'ratio' if len(parts) == 2 else expr_kind(expr)
            units = {leaf.raw.unit for leaf in expr.leaves if isinstance(leaf, ss.par) and isinstance(leaf.raw, ss.internals.time.per)} # A rate in a result is in its own unit (see StockCtx.value())
            if len(units) > 1:
                ss.warn(f'the result "{name}" of "{mod.name}" has rates in different units ({sc.strjoin(sorted(map(str, units)))}), each in its own; give them in one unit for a result in it')
            res = ss.Result(name, kind=kind, dtype=float, scale=False, label=name, unit=str(units.pop()) if len(units) == 1 else None)
            if kind == 'ratio':
                res.parts = tuple(ss.Result(f'{name}.{end}', kind=expr_kind(part), dtype=float, scale=False, module=mod.name) for part,end in zip(parts, ['numerator', 'denominator']))
            results += res
        self.init_outcomes(results)
        for name,tf in graph.transfers.items():
            results += ss.FlowResult(name, dtype=float, scale=abm, label=tf.label or name)
            self.flowcounts[name] = 0.0
            stages = next((strat for strat in self.sim.groups.strats if getattr(strat, 'stages_of', None) == (mod.name, name)), None)
            if stages is not None and not stages.dwell.exact: # Erlang stages: see ss.internals.dimensions.transfer_stages()
                self.note_stages(name, stages.dwell)
        mod.define_results(*results)
        written = {r.name for r in results if isinstance(r, ss.Result)} | set(graph.states) | set(graph.transitions) # Those the engine writes, which are scaled when written (see record_states() and record_events()); not those of the disease's own code, which are counted in agents and scaled at the end
        ss.results.in_people(*[r for key,r in mod.results.items() if isinstance(r, ss.Result) and (key in written or key.partition('.')[0] in graph.transitions)])

        # Stratified results are one result with a dimension for each stratification: see res.select() and res.by()
        ng = self.sim.groups.n_groups
        self.stock_groups = sc.obj()
        self.flow_groups = sc.obj()
        self.keep_at = self.kept_y = None # A time point to keep the compartments at in a run the kernels take whole, and those compartments: see ss.fitting.run_kept()
        self.rows = self.group_ti = None # The row of each time point in the results by group, and the time point of each row, if they are kept every few steps: see ss.solvers.group_rows()
        self.row_flows = sc.obj() # Then, the flows by group so far in the current row
        self.windows = {} # Then too, the flows by group of the last few steps of each transition whose incidence a condition reads, and the people by group now: see ss.internals.conditions.Selector.incidence()
        if self.sim.groups.strats: # Even one group (a dimension with one level) is kept, so that res.by() works the same for any number of levels; its values are the totals (see fill_one_group())
            names = [strat.name for strat in self.sim.groups.strats]
            dims = sc.obj() # The dimensions of each result
            for state in graph.states.values():
                dims[state.name] = self.applies[state.name]
            for name,tr in graph.transitions.items():
                dims[name] = np.any([self.applies[state.name] for state in tr.source + tr.dest], axis=0)
                for end in tr._ends:
                    dims[f'{name}.{end}'] = dims[name]
            for name in graph.transfers:
                dims[name] = np.ones(len(names), dtype=bool)
            self.ratios = sc.obj() # The results that are a ratio of two sums of states, as (numerator, denominator)
            self.denom_dims = sc.obj() # For a ratio whose denominator has fewer dimensions than its numerator: the denominator's
            for name,expr in graph.exprs.items(): # A sum of states (or flows) that all have the same dimensions has them too; so does a ratio of two, which keeps both, so that selecting groups adds up each before dividing
                parts = ratio_parts(expr)
                plain = all(all(isinstance(leaf, (ss.internals.expressions.Stock, ss.par, ss.internals.expressions.Flow)) for leaf in part.leaves) and not any(op in ss.internals.expressions.format_expr(part) for op in ['/', '**']) for part in parts)
                if not plain: # E.g. a count (I.n), which is the total over every group, so the result is not by group
                    continue
                flags = [[self.applies[leaf.name] if isinstance(leaf, ss.internals.expressions.Stock) else dims[leaf.name] for leaf in part.leaves if not isinstance(leaf, ss.par)] for part in parts]
                same = all(len(f) for f in flags) and all(np.array_equal(x, flags[0][0]) for x in flags[0]) # Within the numerator (or the sum)
                if same and len(parts) == 1:
                    dims[name] = flags[0][0]
                elif same:
                    den = np.all(flags[1], axis=0) # The dimensions every part of the denominator has; it is added up over the others
                    if np.all(flags[0][0] >= den): # None that the numerator lacks
                        dims[name] = flags[0][0]
                        self.ratios[name] = parts
                        if not all(np.array_equal(x, flags[0][0]) for x in flags[1]): # E.g. infection/S with a strain, which susceptibles do not carry
                            self.denom_dims[name] = [n for n,flag in zip(names, den) if flag]
            for name,info in self.outcomes.items(): # An outcome has the dimensions of what it is counted from (in order, since outcomes can chain)
                dims[name] = np.any([dims[key] for key,weight in info.sources if key in dims], axis=0)
                if f'n_{name}' in mod.results:
                    dims[f'n_{name}'] = dims[name]
            grouped = [] # The results kept by group, and their dimensions
            for key,flags in dims.items():
                if np.any(flags) and kept_by_group(self.sim, mod, key):
                    grouped.append((mod.results[key], flags))
            n_arrays = sum(1 + (res.name in self.ratios) for res,flags in grouped) # The numerator by group, and the denominator alongside it
            self.rows, self.group_ti = group_rows(self.sim, mod.t.npts, n_arrays*ng*8, self.group_bytes, name=mod.name)
            n_rows = mod.t.npts if self.rows is None else len(self.group_ti)
            for res,flags in grouped:
                res._init_groups(self.sim.groups.strats, [name for name,flag in zip(names, flags) if flag], (n_rows, ng), self.group_ti, ratio=res.name in self.ratios)
                if res.name in self.denom_dims:
                    res.denom_dims = self.denom_dims[res.name]
            if self.rows is not None:
                for cond in ss.solvers.deliveries._conds_in(self.sim):
                    if cond.op == 'incidence' and ss.internals.conditions.modname(cond.args[0].module) == mod.name:
                        tr, over, by = cond.args
                        steps = 1 if over is None else ss.connectors.to_steps(self.sim, over)
                        self.windows[tr.name] = np.zeros((max(steps, len(self.windows.get(tr.name, []))), ng))
        self.init_derived_results()
        return

    def init_derived_results(self):
        """
        Results by a stratification of a derived attribute (e.g. `hiv.stratify(cd4=[0, 200, 500])`), which adds no
        groups: the number in each of its states, and each flow out of them, by the level of the attribute (at the
        source, for a flow), as well as by the sim's own groups
        """
        mod = self.mod
        sim = self.sim
        self.derived_res = sc.obj() # The stratification of each result kept by one
        self.stock_derived = sc.obj()
        self.flow_derived = sc.obj()
        self.derived_trs = sc.obj() # The stratification each transition is recorded by
        ng = sim.groups.n_groups
        names = [s.name for s in sim.groups.strats]
        for strat in self.graph.derived:
            L = strat.n
            ext = [sc.cp(s) for s in sim.groups.strats] + [sc.cp(strat)]
            coords = np.column_stack([np.repeat(np.asarray(sim.groups.group_levels).reshape(ng, -1), L, axis=0), np.tile(np.arange(L), ng)])
            for d,s in enumerate(ext):
                s.sim_coords = coords
                s.dim = d
            keys = list(strat.states)
            for name,tr in self.graph.transitions.items():
                if tr.source and all(s.name in strat.states for s in tr.source) and name not in self.derived_trs:
                    keys.append(name)
                    self.derived_trs[name] = strat
            for key in keys:
                if key in self.derived_res:
                    continue
                self.derived_res[key] = strat
                mod.results[key]._init_groups(ext, names + [strat.name], (mod.t.npts, ng*L))
        return

    def derived_groups(self, strat, groups, levels):
        """ The index of each (group, level) pair among the results by a derived stratification """
        return np.asarray(groups)*strat.n + np.asarray(levels)

    def init_outcomes(self, results):
        """ Work out the sources and delay of each outcome, and the order to compute them in """
        graph = self.graph
        trans = ss.internals.transitions
        abm = self.solver.agents
        dt = self.dt
        self.outcomes = sc.obj()
        todo = dict(graph.outcomes)
        while todo: # Outcomes can chain, so compute each one after its sources
            progress = False
            for name,oc in list(todo.items()):
                sources = []
                for base,weight in oc.flows:
                    key = ss.internals.transitions.flow_key(base)
                    if key not in graph.transitions and key not in graph.outcomes and graph.destination(key) is None:
                        options = list(graph.transitions.keys()) + list(graph.outcomes.keys()) + graph.destinations()
                        raise sc.KeyNotFoundError(f'the source of the outcome "{name}" is not a transition or outcome of "{self.mod.name}" ({key}){trans.did_you_mean(str(key), options)}')
                    sources.append((key, weight))
                if any(key in todo for key,weight in sources):
                    continue
                info = sc.obj(sources=sources, now=0.0, n=0.0)

                info.kernel = self.delay_kernel(oc.delay)
                info.pending = np.zeros((len(info.kernel) + 1, self.sim.groups.n_groups)) # The events still to be reported at each of the next steps (in turn, as a ring), by group, so an outcome can be selected by stratum
                info.p_leave = info.stay = None
                if isinstance(oc.dur, ss.Dist): # The fraction who stay each number of steps (at least one)
                    info.stay = self.steps_of(oc.dur, least=1)
                    info.leaving = np.zeros((len(info.stay) + 1, self.sim.groups.n_groups)) # Likewise, those leaving
                elif oc.dur is not None: # An exponential stay
                    info.p_leave = -np.expm1(-dt/self.convert(oc.dur))
                self.outcomes[name] = info
                results += ss.FlowResult(name, dtype=float, scale=abm, label=oc.label or name)
                if oc.dur is not None:
                    results += ss.StockResult(f'n_{name}', dtype=float, scale=abm, label=f'Number in {oc.label or name}')
                del todo[name]
                progress = True
            if not progress:
                raise ValueError(f'the outcomes {sc.strjoin(todo.keys())} of "{self.mod.name}" depend on each other in a loop.')
        return

    def delay_kernel(self, delay):
        """
        An outcome's delay as the fraction of its events reported after each number of steps (see `steps_of()`): a distribution, or a duration,
        which is exponential, as any duration is. A parameter's current value (e.g. as fitted) is used
        """
        if isinstance(delay, ss.par):
            delay = delay.raw
        if delay is None:
            return np.ones(1)
        return self.steps_of(delay if isinstance(delay, ss.Dist) else ss.expon(delay))

    def steps_of(self, dist, least=0, n=2000):
        """
        The share of a distribution of durations at each number of steps, for the delays and stays of outcomes. It is taken at evenly spaced quantiles,
        not drawn, so it is the same every time and smooth in the parameters; and each value is split between the steps either side of it, as for
        events spread evenly over a step, so a delay of 2.3 steps is 0.7 at 2 steps and 0.3 at 3, not all at 2
        """
        new = ss.internals.transitions.numeric_dist(dist, self.convert)
        new.strict = False
        new.init(force=True)
        steps = np.maximum(np.asarray(new.ppf((np.arange(n) + 0.5)/n), dtype=float)/self.dt, least)
        whole = np.floor(steps).astype(int)
        part = steps - whole
        out = (np.bincount(whole, weights=1 - part, minlength=whole.max() + 2) + np.bincount(whole + 1, weights=part, minlength=whole.max() + 2))/n
        return np.trim_zeros(out, 'b')

    def weighted_events(self, key, weight, integer):
        """ An outcome's amount by group from the people who went through a transition, each with their own weight; None if they are not known (see `Agents.weighted_events()`) """
        return None

    def step_outcomes(self):
        """ Work out this step's value of each outcome, in each group, from the flows it is counted from """
        res = self.mod.results
        ti = self.mod.ti
        ng = self.sim.groups.n_groups
        integer = self.solver.integer

        def flow_of(key):
            if key in self.outcomes:
                return self.outcomes[key].now
            elif ng == 1:
                return np.array([self.flowcounts[key]])
            return np.asarray(self.flow_groups.get(key, np.zeros(ng)), dtype=float) # A transition with no events this step has no entry

        def store(key, vals, flow):
            vals = np.broadcast_to(np.asarray(vals, dtype=float), (ng,)) # The number in an outcome is 0 until its first arrivals
            res[key][ti] = vals.sum()
            res[key]._store_group(ti, vals, self.rows, flow=flow)
            return

        for name,info in self.outcomes.items():
            amount = np.zeros(ng)
            for key,weight in info.sources:
                flow = flow_of(key)
                if isinstance(weight, ss.internals.expressions.Expr):
                    own = self.weighted_events(key, weight, integer)
                    if own is not None: # Each person's own weight
                        amount += own
                        continue
                    with self.evaluating(by_group=True): # One weight for each group, as the flows are
                        weight = self.eval(weight)
                amount += self.outcome_frac(flow, weight, integer)
            if info.stay is not None or info.p_leave is not None: # The number in it at the start of the step
                store(f'n_{name}', info.n, False)
            info.now = self.report_outcome(info, info, amount, ti, integer)
            store(name, info.now, True)
        return

    def outcome_frac(self, flow, weight, draw):
        """ The events of an outcome from those of one of its sources, times its weight: a fraction of whole events is a draw if `draw`, and the part of an event left over (from agents who stand for a fraction of a person) is kept as its mean """
        if np.ndim(weight) == 0 and weight == 1: # Every event counts: nothing to draw
            return np.asarray(flow, dtype=float)
        if draw and np.all((0 <= weight) & (weight <= 1)):
            whole = np.floor(flow)
            return self.rng.binomial(whole.astype(int), weight) + (flow - whole)*weight
        return flow*weight

    def split_events(self, n, p):
        """ `n` events over the slots with chances `p`: whole events are drawn, and the part of an event left over is kept as its mean, so that small amounts from fractional agents aren't rounded away """
        whole = int(n)
        return self.rng.multinomial(whole, p) + (n - whole)*p

    def report_outcome(self, info, buf, amount, ti, draw):
        """
        One step of an outcome: its events in the step (`amount`, for each group, or each run and group) are reported after
        its delay, and stay in it for its duration, each drawn for each event if `draw`. `buf` keeps the events still to be
        reported (`pending`) and to leave (`leaving`), each a ring over the next steps, and the number in the outcome (`n`).
        A step at a time for `step_outcomes()`, and over the steps of a whole run for `Compartmental.derived_outcomes()`,
        so the two draw the same. Returns the events reported in the step.
        """
        kernel = info.kernel
        if len(kernel) == 1 and kernel[0] == 1 and info.stay is None and info.p_leave is None and np.ndim(amount) == 1: # Reported in the step, as they happen (most outcomes, as agents): nothing is kept
            return np.array(amount, dtype=float)
        slots = (ti + np.arange(len(kernel))) % len(buf.pending) # This step and the next ones
        if amount.any():
            if draw and len(kernel) > 1:
                for g in np.flatnonzero(amount):
                    buf.pending[slots, g] += self.split_events(amount[g], kernel/kernel.sum())
            else:
                buf.pending[slots] += np.outer(kernel, amount)
        now = buf.pending[slots[0]].copy()
        buf.pending[slots[0]] = 0
        if info.stay is not None: # Each arrival leaves after a stay drawn for it
            slots = (ti + np.arange(len(info.stay))) % len(buf.leaving)
            if draw:
                for g in np.flatnonzero(now):
                    buf.leaving[slots, g] += self.split_events(now[g], info.stay)
            else:
                buf.leaving[slots] += np.outer(info.stay, now)
            buf.n = buf.n + now - buf.leaving[slots[0]]
            buf.leaving[slots[0]] = 0
        elif info.p_leave is not None:
            buf.n = buf.n + now - buf.n*info.p_leave
        return now

    def start_step(self):
        """ Start the step: values held for the last step are worked out again """
        self.cache.clear()
        return

    def pre_shifts(self):
        """ What a run taken a step at a time does at the start of the step, before the interventions: nothing, except in compartments (see `ss.solvers.Compartmental.pre_shifts()`) """
        return

    def clear_flows(self):
        """ Start counting flows afresh: at the end of each step, once its flows are recorded, and after the initialization (whose moves are part of the state at the start, not a flow); so anything moved between steps (e.g. by `disease.infect()` after `sim.run(until=...)`) is counted in the next step """
        for name in self.flowcounts:
            self.flowcounts[name] = 0.0
        if hasattr(self, 'flow_groups'):
            self.flow_groups.clear()
        if self.flow_derived:
            self.flow_derived.clear()
        return

    def count_stocks(self):
        """ Count the number in each state now: after the initialization, and at the end of each step, which the next step's `record_states()` records as the state at its start """
        for state in self.graph.states.values():
            self.stocks[state.name] = self.stock(state)
        return

    def with_unrepresented(self):
        """
        The number in each state (and by group), as the results count them: with dynamic rescaling (`ss.solvers.abm(rescale=True)`), including the people no agent stands for yet

        Each agent stands for `scale` people; the people no agent stands for (`sim.results.unrepresented`, see `ss.Sim.rescale()`) are
        like the agents, and are shared out as the agents alive are, in agents (as the other counts are, before they are scaled). For a
        disease, which rescaling makes naive again, they have never been infected, so their fraction is in its first state; for another
        module (e.g. `ss.Pregnancy`), each state has its fraction. The engine's own stocks (used in the dynamics) are untouched.
        """
        sim = self.sim
        if not sim.solver.agents or not sim.solver.rescale or 'unrepresented' not in sim.results:
            return self.stocks, self.stock_groups
        n_alive = sim.people._n_agents_alive()
        extra = sim.results.unrepresented[sim.ti]/self.scale/n_alive if n_alive else 0.0 # For each agent alive, in agents
        if not extra:
            return self.stocks, self.stock_groups
        people = [state.name for state in self.graph.people_states]
        stocks = sc.obj(self.stocks)
        stock_groups = sc.obj(self.stock_groups)
        first = self.graph.default_state
        if any(self.mod is mod for mod in sim.diseases()): # In its first state
            if first.people:
                stocks[first.name] = stocks[first.name] + extra*sum(stocks.get(name, 0.0) for name in people)
                if first.name in stock_groups:
                    stock_groups[first.name] = stock_groups[first.name] + extra*sum(stock_groups[name] for name in people if name in stock_groups)
        else: # In each state, as the agents are
            for counts in [stocks, stock_groups]:
                for name in people:
                    if name in counts:
                        counts[name] = counts[name]*(1 + extra)
        return stocks, stock_groups

    def find_results(self):
        """ What the results are written to, found once (results are not added during the run) """
        mod, graph, res = self.mod, self.graph, self.mod.results
        if self.res_found == len(res):
            return
        self.res_found = len(res)
        self.in_people = [r for r in res.values() if getattr(r, 'in_people', False)]
        self.coded = [state.name for state in mod.auto_state_list if state.name not in graph.states] + mod.derived_state_names
        if getattr(getattr(self.sim.people, 'scale', None), 'weighted', False): # Agents of different weights (people.scale) make fractions of people
            for key in list(self.stocks) + list(self.flowcounts):
                if res[key].values.dtype.kind in 'iu':
                    res[key]._init_values(dtype=float, force=True)
        self.res_values = {key:res[key].values for key in list(graph.states) + list(self.flowcounts)}
        self.exprs_by_group = [name for name in graph.exprs if getattr(res[name], 'strata', None) is not None] if self.sim.groups.n_groups > 1 else [] # With one group, they are the totals (see fill_one_group())
        stock_names = set(graph.states) | set(self.coded)
        self.stock_people = [r for r in self.in_people if r.name in stock_names]
        self.flow_people = [r for r in self.in_people if r.name not in stock_names]
        return

    def write_scale(self):
        """ The scale counts of people are written in, as agents (see `ss.results.people_scale()`), set on the results that keep values by group """
        scale = ss.results.people_scale(self.sim)
        if scale != self.res_scale: # The values by group, as they are kept
            self.res_scale = scale
            for r in self.in_people:
                r._write_scale = scale
        return scale

    def record_states(self):
        """
        Record the number in each state at the start of the step, at its index (so `R[ti]` has the people recovered by time
        point `ti`, before the step from it, whose recoveries are `recovery[ti]`); they are kept for the results worked out
        with the flows of the step (see `record_events()`)
        """
        mod = self.mod
        res = mod.results
        ti = mod.ti
        self.find_results()
        scale = self.write_scale()
        self.count_stocks() # Now, with the people in the groups they are in now (e.g. by age, once they have aged at the end of the last step)
        stocks, stock_groups = self.with_unrepresented()
        if self.exprs_by_group: # Kept for the results by group worked out with the flows of the step (a shallow copy: the engine replaces its counts in the step, rather than changing them in place)
            self.stocks_start = sc.obj(stock_groups)
        values = self.res_values
        for name,val in stocks.items():
            values[name][ti] = val
        derived = self.derived_res or {}
        for name,val in stock_groups.items():
            if name not in derived:
                res[name]._store_group(ti, val, self.rows)
        for key,strat in derived.items(): # By a derived stratification instead (whose results keep every time point)
            if key in self.graph.states:
                res[key]._store_group(ti, self.stock_derived.get(key, 0.0))
        if self.windows:
            self.people_now = sum(stock_groups[s.name] for s in self.graph.people_states if s.name in stock_groups)
        if scale != 1:
            for r in self.stock_people:
                r[ti] = r[ti]*scale
        if self.coded: # The module's own results of boolean states (`ss.BoolState`, and derived states), counted as for a module written as code
            ss.Module.record_states(mod, names=self.coded)
        if mod is self.sim.declared[-1]: # Once every declared module has its states for the step: the number alive, as agents record it at the start of the step
            record_people(self.sim, ti, keys=['alive'])
        return

    def record_events(self):
        """ Record the flows of the step, at its index, and the results worked out from them and the states at its start """
        mod = self.mod
        graph = self.graph
        res = mod.results
        ti = mod.ti
        self.find_results()
        scale = self.write_scale()
        values = self.res_values
        for name,val in self.flowcounts.items():
            values[name][ti] = val
        if self.outcomes:
            self.step_outcomes()
        derived = self.derived_res or {}
        for name,val in self.flow_groups.items():
            if name not in derived:
                res[name]._store_group(ti, val, self.rows, flow=True)
        for key,strat in derived.items(): # By a derived stratification instead (whose results keep every time point)
            if key not in self.graph.states:
                res[key]._store_group(ti, self.flow_derived.get(key, 0.0))
        for name,window in self.windows.items():
            window[ti % len(window)] = self.flow_groups.get(name, 0)
        if self.rows is not None: # The flows by group so far in this row, for the results worked out from them
            if ti == 0 or self.rows[ti] != self.rows[ti-1]:
                self.row_flows = sc.obj()
            for name,val in self.flow_groups.items():
                self.row_flows[name] = self.row_flows.get(name, 0) + val
        if self.exprs_by_group: # By group: in a row of several steps, from the states at its start and the flows over it (the totals are worked out once the run is done: see store_derived())
            stock_groups = self.stocks_start if self.stocks_start is not None else self.with_unrepresented()[1]
            ctx = StockCtx(self, stock_groups if self.rows is None else self.row_stocks(stock_groups, ti), self.flow_groups if self.rows is None else self.row_flows, ti=ti)
            for name in self.exprs_by_group:
                if name in self.ratios:
                    num, den = [ss.internals.expressions.evaluate(part, ctx) for part in self.ratios[name]]
                    row = ti if self.rows is None else self.rows[ti]
                    res[name].strata[row], res[name]._den_strata[row] = num, den
                else:
                    res[name]._store_group(ti, ss.internals.expressions.evaluate(graph.exprs[name], ctx), self.rows)
        if scale != 1:
            for r in self.flow_people: # The values written this step
                r[ti] = r[ti]*scale
        if mod is self.sim.declared[-1]: # Once every declared module has its flows for the step
            record_people(self.sim, ti, keys=['birth', 'death', 'emigration'])
        return

    def row_stocks(self, stock_groups, ti):
        """ The states by group at the start of the row of several steps that time point `ti` is in (see `ss.solvers.group_rows()`), for the results worked out over the row """
        if ti == 0 or self.rows[ti] != self.rows[ti-1]:
            self.row_start = stock_groups
        return self.row_start

    def register_sets(self):
        """
        For a movement register: the sets of states its events name, with the default (None) first,
        and for each, the states of this module that people are chosen from and that people are added to

        A state that the register names must belong to some module of the sim; one that is not in
        this module is left out, and a module with none of the states of a set uses its default.
        """
        sim = self.sim
        graph = self.graph
        d = sim.contact_rates.space
        placed = [s.name for s in graph.people_states if self.applies[s.name][d]] # States that people in a place can be in
        ev = sim.contact_rates.events()
        sets = [(None, None)]
        for key in ev.sets:
            if key[0] is not None and key not in sets:
                sets.append(key)
        known = {s.name for mod in sim.declared for s in mod.graph.people_states}
        out = []
        for states,to_states in sets:
            if states is not None:
                unknown = [name for name in states + (to_states or ()) if name not in known]
                if unknown:
                    errormsg = f'The movement register names the state{"s" if len(unknown) > 1 else ""} {sc.strjoin(unknown)}, which no disease has; the states are {sc.strjoin(sorted(known))}'
                    raise KeyError(errormsg)
            own = [name for name in (states or []) if name in placed]
            shift = {name:to for name,to in zip(states, to_states) if name in placed} if to_states is not None else {} # Where the people chosen from each state go
            out.append(sc.obj(states=states, to_states=to_states, chosen=own or placed, added=own or placed[:1], shift=shift))
        if np.any((ev.src < 0) & np.array([key[0] is None for key in ev.sets], dtype=bool)[ev.set_of]):
            ss.note(f'people added by the movement register go into {placed[0]}, the first state of "{self.mod.name}", since the register does not name states for them', sim=sim)
        return out

    def check_short(self, short):
        """ Warn, once, if events of a movement register asked for more people than there were """
        if short > 0 and not self._warned_short:
            self._warned_short = True
            ss.warn(f'Events of the movement register asked "{self.mod.name}" for {short:n} more people than there were in the places and states they named; they moved (or removed) everyone there was instead')
        return

    def note_chance(self):
        """ For a run with real numbers (ode): say where chance would matter, as a stochastic run would show """
        sim = self.sim
        if not isinstance(sim.solver, ss.solvers.ode): # Other solvers show chance themselves
            return
        infected = [s for s in self.graph.infected if s.people]
        if not infected or not self.graph.transmissions or ss.solvers.in_proportions(sim): # In proportions, there is no chance to speak of
            return
        res = self.mod.results
        n = sum(np.asarray(res[s.name].values, dtype=float) for s in infected)
        name = self.mod.name
        if 0 < self.n_start < 10 - 1e-6: # Allowing for rounding, e.g. 10 split over strata
            ss.note(f'"{name}" starts with {self.n_start:.3g} infected, so whether it takes off is a matter of chance, which solver="{sim.solver}" does not show; '
                    f'solver="gillespie" with ss.parallel(n_runs=...) does', sim=sim)
        low = np.flatnonzero((n > 0) & (n < 1))
        if len(low) and n[low[0]:].max() > 10:
            when = res[infected[0].name].timevec[low[0]]
            when = f'{sim._unit_name} {float(when):.4g}' if sc.isnumber(when) else when # e.g. day 125, not 124.99999984
            ss.note(f'the number infected in "{name}" falls to {n[low[0]]:.2g} (at {when}) and then rises to {n[low[0]:].max():,.0f}; a stochastic run would usually die out there. '
                    f'solver="gillespie" with ss.parallel(n_runs=...) shows how often, in the runs of msim.results.{name}.{infected[0].name} after that point', sim=sim)
        return

    def derived_values(self, n, new, outcomes=True, expected=False, seeds=None):
        """
        The results that are worked out from the number in each state and the flow along each transition

        Args:
            n (dict): the number in each state (in people) at each step: a series, or an array whose last dimension is the steps
            new (dict): the same for the flow along each transition
            outcomes (bool): whether to work out the outcomes (in a compartmental run: see `derived_outcomes()`)
            expected (bool): see `derived_outcomes()`
            seeds (list): see `derived_outcomes()`

        Returns a dict of the outcomes and the results given as expressions; and of the numerator and denominator of each ratio among them (see `ss.RatioResult`).
        """
        graph = self.graph
        out = self.derived_outcomes(new, expected=expected, seeds=seeds) if outcomes else sc.obj()
        parts = sc.obj()
        if graph.exprs:
            ctx = StockCtx(self, n, new, scale=1.0)
            for name,expr in graph.exprs.items():
                out[name] = ss.internals.expressions.evaluate(expr, ctx)
                if len(subs := ratio_parts(expr)) == 2:
                    parts[name] = [ss.internals.expressions.evaluate(sub, ctx) for sub in subs]
        return out, parts

    def store_derived(self, ti=None):
        """ The results given as expressions (e.g. prevalence), from the states and flows recorded: once the run is done, or up to time point `ti` when it pauses (`sim.run(until=)`) """
        if not self.graph.exprs:
            return
        res = self.mod.results
        n = sc.obj({name:res[name].values for name in self.graph.states})
        new = sc.obj({name:res[name].values for name in self.flowcounts if name in res})
        end = None if ti is None else ti + 1
        derived, parts = self.derived_values(n, new, outcomes=False)
        for name,vals in derived.items():
            res[name][:end] = vals if np.ndim(vals) == 0 else vals[:end]
        for name,arrs in parts.items(): # A ratio's numerator and denominator, from which it is aggregated over a period (see ss.RatioResult)
            for part,vals in zip(res[name].parts, arrs):
                if part.values is None or len(part.values) != len(res[name].values):
                    part.update(shape=len(res[name].values), timevec=res[name].timevec)
                part[:end] = vals if np.ndim(vals) == 0 else vals[:end]
        return

    def finalize_results(self):
        """ Once the results are final (and scaled: see `ss.Result._apply_scale()`), work out those given as expressions, and say where chance would matter """
        self.store_derived()
        self.fill_one_group()
        self.note_chance()
        return

    def fill_one_group(self):
        """ With one group (every stratification has one level), the values by group are the totals, which the solvers keep instead """
        if self.sim.groups.n_groups != 1:
            return
        for key,res in self.mod.results.items():
            if isinstance(res, ss.Result) and res.strata is not None and key not in self.derived_res and res.strata.shape[1] == 1:
                vals = np.asarray(res.values, dtype=float)
                res.strata[:] = (vals if res.group_ti is None else vals[res.group_ti])[:, None]
                if res._den_strata is not None:
                    res._den_strata[:] = 1.0 # The values are already the ratio
        return


class StockCtx(sc.prettyobj):
    """
    Evaluates result expressions (sums and ratios of states, and of flows) from the counts after the step

    It exists so that results are worked out the same way for every solver.

    Args:
        engine (`ss.solvers.Engine`): the engine
        stocks (dict): the number in each state: one number for the current step (the default), or an array over the steps
        flows (dict): the same for the flow along each transition
        ti (int/array): the time point, for one step, or for stocks by group, the time point of each row; if None, an array over the steps
        scale (float): the people each count stands for (default: as agents, the people each agent stands for; else 1)
    """
    def __init__(self, engine, stocks=None, flows=None, ti=None, scale=None):
        self.engine = engine
        self.stocks = engine.stocks if stocks is None else stocks
        self.flows = engine.flowcounts if flows is None else flows
        self.scale = scale if scale is not None else engine.scale if engine.agents else 1.0 # As agents, the stocks are numbers of agents
        self.ti = ti
        return

    def flow(self, flow):
        """ The number of people who made a transition in the step """
        return self.flows.get(flow.name, 0.0)*(self.scale if flow.tr.people else 1.0)

    def value(self, p):
        """ A parameter's value; one that varies in time is taken at the time point of the result, for a whole run or a step, whichever moment a rate reads it at """
        raw = p.raw
        if isinstance(raw, ss.internals.parameters.TimeValue) or (isinstance(raw, ss.by) and raw.varies):
            vals = self.engine.at_points(raw)
            vals = vals if self.ti is None else vals[self.ti]
            return vals[:, None] if np.ndim(self.ti) and np.ndim(vals) == 1 else vals # Rows by groups
        out = self.engine.value(p)
        if isinstance(raw, ss.internals.time.per): # A rate in a result is in its own unit, whatever the sim's (e.g. an inoculation rate per day), as the result says (res.unit)
            out = out/convert(ss.internals.time.per(1, raw.unit), self.engine.sim.unit_base)
        return out

    def prop(self, cond):
        errormsg = f'a result is a sum or ratio of states and flows, which {cond} (a property of each person) is not; for a result by a property, stratify by it (sim.stratify(...)) and use res.<result>.by(...), or count the people it holds for with an analyzer'
        raise ss.CapabilityError(errormsg)

    def stock(self, state):
        """ The number of people (or the count) in a state """
        scale = self.scale if state.people else 1.0
        return self.stocks[state.name] if np.ndim(scale) == 0 and scale == 1 else self.stocks[state.name]*scale

    def count(self, states):
        return sum(self.stock(s) for s in states)

    def frac(self, states):
        n = self.count(self.engine.graph.people_states)
        return np.divide(self.count(states), n, out=np.zeros(np.shape(n)), where=n>0)[()]

    local_count = count # A result is a total, wherever the people are
    local_frac = frac
