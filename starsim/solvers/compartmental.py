"""
Not for the user: the compartmental engine: a declared model run as groups of people (`ode`, `ide`, `binomial`, `gillespie`, and `tau`)

It exists so that a model with nothing per person can run faster than as agents, from the same declaration.

Used with: compartments; declared modules
"""
import copy
import contextlib
import numpy as np
import numba as nb
import sciris as sc
import starsim as ss
from .engine import Bunch, CountState, Engine, StockCtx, add_rows, at_starts, by_level, no_tables, is_step_function, dwell_by_group
from .deliveries import frac_of
sps = sc.lazyimport('scipy.sparse') # Imported when first used, since most runs never use it
spl = sc.lazyimport('scipy.linalg')
spo = sc.lazyimport('scipy.optimize')

__all__ = ['Compartmental', 'synced_event']

max_raced = 400 # The most compartments for the race between non-exponential dwell times out of one state for the same people (the product of their Erlang stages, per group): see Compartmental.build_layout()


def synced_event(tr, sim, home):
    """
    For a transition triggered by an event (`ss.on(other.tr)`, `ss.on(other.tr.to(B))`): the transition of another
    declared module it is, as Bunch(mod, tr, to), which a compartmental run realizes as a synchronized flow (see
    `Compartmental.init_syncs()`); None for anything else (an event of its own module, entering or leaving a state, or
    an event a module records in code)
    """
    trig = tr._trigger
    if trig is None or not trig.event or not isinstance(trig.x, ss.internals.conditions.Event):
        return None
    kind, obj, dst = trig.x.args
    if kind not in ['tr', 'to']:
        return None
    name = ss.internals.conditions.modname(obj.module)
    declared = [m.name for m in getattr(sim, 'declared', [])]
    if name in [None, home] or name not in declared:
        return None
    if getattr(obj, 'name', None) not in sim._declared_module(name).graph.transitions: # An event a module records in code
        return None
    return Bunch(mod=name, tr=obj.name, to=getattr(dst, 'name', dst))


def fingerprint(raw):
    """ What a parameter holds, to compare at each step: its numbers, or else the object itself, which an id stands for in the comparison (see `Compartmental.settled()`) """
    if isinstance(raw, (float, int)):
        return raw
    elif isinstance(raw, ss.TimePar):
        return fingerprint(raw.value)
    elif isinstance(raw, ss.par):
        return fingerprint(raw.raw)
    elif isinstance(raw, ss.Dist):
        return [fingerprint(v) for v in raw.pars.values()]
    elif isinstance(raw, ss.internals.parameters.TimeValue):
        shape = [fingerprint(v) if isinstance(v, np.ndarray) else tuple(v) if isinstance(v, list) else repr(v) for v in [getattr(raw, name) for name in ['times', 'interpolation', 'period'] if hasattr(raw, name)]] # How an ss.timeseries goes between its values, which can be changed in place; its times (e.g. dates) as they are, since printing thousands of them each step is slow
        return [fingerprint(getattr(raw, name)) for name in raw.fields] + [fingerprint(p.raw) for p in raw.pars] + shape
    elif isinstance(raw, dict):
        return [fingerprint(v) for v in raw.values()]
    elif isinstance(raw, (list, tuple)):
        return [fingerprint(v) for v in raw]
    elif isinstance(raw, ss.by):
        return [id(raw), fingerprint(raw.items)]
    return raw.tobytes() if isinstance(raw, np.ndarray) else (id(raw), raw)


def solver_code(sim):
    """ The kernels' number for the sim's solver (see `ss.solvers.numba.compartmental.solvers`): for the ODE, its integrator; the chain binomial with `discrete=True` is the discrete-time model as written, for which the kernels' `draw()` keeps the exponential for every exit """
    kn = ss.solvers.numba.compartmental
    if isinstance(sim.solver, ss.solvers.ode):
        return kn.solvers[sim.solver.integrator]
    if isinstance(sim.solver, ss.solvers.binomial) and sim.solver.discrete:
        return kn.solvers['whole']
    return kn.solvers[str(sim.solver)]


def kernel_list(items):
    """ A list for the kernels to take: a typed list for Numba's; a plain one for Rust's, which take any (making a typed list compiles it, about 1.5 s a session) """
    return list(items) if ss.solvers.backends.rust.on else nb.typed.List(items)


def run_many_parts(owner, rngs, ys, args, n_cols, outputs, state_of, rows, grp_state, grp_flow, start=0):
    """
    Many runs of a program that differ only in their seed (`rngs`), in calls to the kernels that take all of them (see `ss.solvers.numba.compartmental.run_many()`), for an
    engine or joint states (`owner`); a part of the run at a time, so the tables of values that vary in time (by group, at every step) are not all held at
    once. `args` are those of `run_args()`, and `outputs` the arrays the kernels fill: the stocks, flows and tallies, and those by group. The runs
    are taken from time point `start`, at which `ys` are their compartments
    """
    y0, program, dt, npts, solver, n_sub = args
    stocks, flows, stocks_g, flows_g, tally, tally_g = outputs
    length = max(int(50e6//(sum(len(table) for table in [program.fixed, program.mult, program.consts, program.rel_trans])*n_cols*8)), 1) # Steps per part
    kn = owner.kernels()
    if start and len(owner.latch_on):
        errormsg = f'the runs of {owner.mod.name} cannot be taken from time point {start}, since a modifier with until= ({sc.strjoin(m.name for m in owner.sim.modules if isinstance(m, ss.modify) and m.until is not None)}) remembers whether it is on, which a continued run would not know'
        raise ss.CapabilityError(errormsg)
    latches = np.zeros((len(ys),) + owner.latch_on.shape) # Each run's, kept between the parts
    while start < npts:
        end = min(start + length, npts) # The steps from start to end-1
        kn.run_many(rngs, ys, latches, program, dt, start, end, solver, n_sub, *owner.tables(start, end), owner.register, owner.shifts, stocks, flows, stocks_g, flows_g,
                    tally, tally_g, state_of, np.zeros(0, dtype=int) if rows is None else rows, grp_state, grp_flow)
        start = end
    return


def start_layout(owner):
    """
    How the compartments of an engine or joint states (`owner`) are laid out, for a start kept from its runs (see `given_start()`): the name and labels of
    each dimension, the levels of each group in each, the key of each compartment (None for joint states), and by disease its states and the column of each flow
    """
    joint = isinstance(owner, ss.solvers.joint_states.JointStates)
    g, engines = owner.sim.groups, owner.engines if joint else [owner]
    mods = [e.mod.name for e in engines]
    return sc.obj(dims=[(st.name, list(st.labels)) for st in g.strats], levels=np.asarray(g.group_levels).reshape(g.n_groups, -1),
                  comps=None if joint else [(c.state.name, str(c.track), c.stage) for c in owner.comps],
                  states={m:list(e.graph.states) for m,e in zip(mods, engines)}, flows={m:e.tr_index | e.transfer_index for m,e in zip(mods, engines)})


def relaid(y, old, owner, y0):
    """
    The compartments of a start kept from a sim laid out as `old` (see `start_layout()`), for the runs of `owner`, whose sim may add a dimension (e.g. a
    vaccine held by no one yet, or a new stratification) or a state (e.g. a new step of a cascade of care): those in each group are shared among the groups
    it becomes as the run would start (`y0`), and a new state starts empty; None if it can't be (a state, dimension, or level taken away, or joint states laid out otherwise)
    """
    new = start_layout(owner)
    if old.comps != new.comps:
        if old.comps is None or new.comps is None or not set(old.comps) <= set(new.comps):
            return None
        rows = [old.comps.index(key) if key in old.comps else None for key in new.comps]
        y = np.stack([y[..., r, :] if r is not None else np.zeros(y.shape[:-2] + y.shape[-1:]) for r in rows], axis=-2)
    if [d for d,_ in old.dims] == [d for d,_ in new.dims]:
        return y
    names = [name for name,_ in new.dims]
    if any(name not in names or labels != new.dims[names.index(name)][1] for name,labels in old.dims):
        return None
    pos = [names.index(name) for name,_ in old.dims]
    k = np.array([{tuple(row):i for i,row in enumerate(old.levels)}[tuple(row[pos])] for row in new.levels]) # The old group of each new one
    pop = np.asarray(y0, dtype=float).sum(axis=0)
    total = np.bincount(k, pop, minlength=len(old.levels))
    share = np.where(total[k] > 0, pop/np.where(total[k] > 0, total[k], 1), 0.0)
    return y[..., k]*share


def kept_history(start, engine):
    """ The totals of each state and flow before the start (see `given_start()`), by the engine's states and flows: none for those the start's sim did not have """
    name = engine.mod.name
    stocks, flows = start['stocks'][name], start['flows'][name]
    old = start.get('layout')
    if old is None:
        return stocks, flows
    states = list(engine.graph.states)
    s = np.zeros(stocks.shape[:-1] + (len(states),))
    for i,state in enumerate(states):
        if state in old.states[name]:
            s[..., i] = stocks[..., old.states[name].index(state)]
    f = np.zeros(flows.shape[:-1] + (engine.n_trans + len(engine.movers),))
    for key,i in (engine.tr_index | engine.transfer_index).items():
        if key in old.flows[name]:
            f[..., i] = flows[..., old.flows[name][key]]
    return s, f


def given_start(owner, start, ys, npts):
    """ The compartments of each run at the time point to take the runs from, and that time point, checked against the engine or joint states (`owner`) that takes them: see `ss.solvers.Compartmental.run_many()` """
    ti = int(start['ti'])
    y = start['y']
    if np.shape(y)[-2:] != ys.shape[1:] and start.get('layout') is not None: # Kept from a sim laid out otherwise, e.g. a fit projected with a vaccine
        y = relaid(np.asarray(y, dtype=float), start['layout'], owner, ys[0])
    y = np.broadcast_to(np.asarray(y, dtype=float), ys.shape).copy() if y is not None and np.shape(y)[-2:] == ys.shape[1:] else None
    if y is None or not 0 <= ti <= npts:
        what = f'compartments laid out as {np.shape(start["y"])[-2:]}, not as {ys.shape[1:]}' if y is None else f'time point {ti}, but the runs have {npts}'
        errormsg = f'The runs of {sc.strjoin(owner.names) if hasattr(owner, "names") else owner.mod.name} cannot be taken from the start given, since it has {what}; was it from a sim with another structure?'
        raise ss.CapabilityError(errormsg)
    return y, ti # A copy, since a broadcast is read-only, and Numba's kernels refuse to write to it (Rust's don't check)


exact_stages = '; give stages= on the transition to choose the stages, or run with solver="abm" for the dwell time as it is' # What to do instead of a dwell time approximated by Erlang stages


def mover(comps, matrix, name=None, transfer=None, dest=None, places=None, scaled=False):
    """
    A movement between groups (see `Compartmental.init_movers()`)

    Args:
        comps (list): the compartments it moves people in
        matrix (sparse): the rate from each group (row) to each (column)
        name (str): the transfer it is, whose flow is counted; None for aging, the stages of a transfer, migration, and the sim's own moves
        transfer (`ss.Transfer`): the declared transfer, if it is one
        dest (array): with several destinations, the destination of each entry of the matrix (see `Compartmental.mover_rates()`)
        places (tuple): for migration, where each entry goes, for a restart with new rates (see `Compartmental.restart_movement()`)
        scaled (bool): for migration by a movement model, whether the matrix is its rates at a scale of 1, which the scale multiplies (see `Compartmental.mover_rates()`)
    """
    return sc.obj(name=name, comps=comps, matrix=matrix, transfer=transfer, dest=dest, places=places, scaled=scaled)


def timed(leaf):
    """ Whether a leaf of an expression is a parameter whose value varies in time, worked out for every step at once (see `Compartmental.tables()`) """
    raw = getattr(leaf, 'raw', None)
    if not isinstance(leaf, ss.par) or isinstance(raw, ss.internals.parameters.by_func):
        return False
    return isinstance(raw, ss.internals.parameters.TimeValue) or (isinstance(raw, ss.by) and raw.varies)


def step_point(start, end, at):
    """ The time in a step (or each of an array of them) at which the ODE takes a value that varies in time: its middle (`at=0.5`), or its start (0) or end (1), just inside the step, so that a jump between steps (e.g. where a series with a period starts again) is in neither (see `parabola()`) """
    return {0:start + 1e-6*(end - start), 0.5:(start + end)/2, 1:end - 1e-6*(end - start)}[at]


def parabola(mid, start, end, xp=np):
    """
    The coefficients a and b of the parabola mid + a*s + b*s² through a value (or array of them) at the middle, start (s = -1), and end (s = 1)
    of a step, as the ODE takes a value that varies smoothly within a step (see `ss.solvers.numba.compartmental.staged()`); exactly 0 for
    a value held over the step (a step function, even an infinite rate)
    """
    a = xp.where(end == start, 0.0, (end - start)/2)
    b = xp.where((end == mid) & (start == mid), 0.0, (end - 2*mid + start)/2)
    return a, b


def counts_graph(graph):
    """
    The part of a graph that is not people, which an agent run steps as compartments (see `Compartmental._for_counts()`): every
    state, so that its rates can read the people, but only the transitions of counts, and transfers of their states
    """
    out = copy.copy(graph)
    out.transitions = ss.internals.graph.TransitionTable({name:tr for name,tr in graph.transitions.items() if not tr.people})
    out.inflows = [tr for tr in graph.inflows if not tr.people]
    out.exits = sc.obj({name:ss.internals.graph.new_exits() if graph.states[name].people else exits for name,exits in graph.exits.items()})
    out.outcomes = sc.obj()
    out.transfers = sc.obj()
    for name,tf in graph.transfers.items():
        states = [s for s in tf.states or [] if not graph.states[s].people] # With no states=, a transfer moves only people
        if states:
            out.transfers[name] = copy.copy(tf)
            out.transfers[name].states = states
    return out


def exact_dwells(sim):
    """ Whether each dwell time is run as it is, rather than as Erlang stages: `solver=ss.solvers.ode(dwells='exact')` """
    return getattr(sim.solver if sim.solver is not None else sim.pars.solver, 'dwells', None) == 'exact'

class Compartmental(Engine): # Never searched for distributions (see ss.internals.dists.no_dists()): it draws from its own generator, and the distributions in the model are found through its graph
    """
    Runs a graph as compartments: deterministically (`ode`, `ide`) or stochastically
    (`binomial`, `gillespie`, or `tau`)

    It exists so that the deterministic and stochastic forms share one engine.

    The states are expanded into compartments (one per branch and sub-stage) and the
    transitions into a flat list of flows, each with a source compartment, a rate,
    and the compartments it feeds. Every solver steps the same list of flows.
    """
    compartmental = True
    max_binomial = 100 # The most substeps the chain-binomial solver chooses in a step (see substeps())
    max_ngm = 1000 # The most compartments by groups for which binomial_substeps() works out R0 (the next-generation matrix takes two evaluations of the model for each)
    binomial_bias = 0.05 # The most rate × substep (x) the chain-binomial solver takes by default: each substep is Euler's step, drawn, off the ODE by an amount of order x (see binomial_substeps())
    max_bytes = 500e6 # The most memory that run_many() may use for the values of each group, over all its runs; above it, they are kept every few steps (see ss.solvers.group_rows())

    def own_dists(self):
        """ None: compartments draw from their own generator (see `make_rng()`), and read the model's distributions only for their numbers """
        return {}

    def __init__(self, module, sim, solver=None, graph=None):
        super().__init__(module, sim, solver, graph)
        self.held_stages = {} # Dwell times that may run as they are, whose note on stages waits for the layout (see note_stages())
        self.n_groups = sim.groups.n_groups
        self.laid_out = None # The groups it was laid out for, once it is: see build()
        self.last_flows = dict() # The flow along each transition in the last step, by group
        self.mark_keys = self.marks = None # The events that deliveries are triggered by, as (transition, destination), and the people each happened to in the last step, by compartment and group, followed wherever deliveries move them: see mark_events()
        self.steady = self.last_values = self.step_rows = self.watched = self.splits = self.state_matrix = None
        self.start_deps = self.start_held = self.start_y = self.kept_tables = None # See start_key() and tables() # See settled(), count_deaths(), and count_stocks()
        self.fresh = False
        self.born_of = dict() # For each birth driven by a flow that the kernels add, the flow whose children they added in the last step
        self.forced = dict() # People moved along a transition by an intervention (see force()) this step, by group, until the step is recorded
        self.program = None # The flows as arrays, for the kernels: see init_program()
        self.latch_on = None # The value of each latch in the rates (a modifier's until=), by group, which the run remembers from step to step as it does y (see ss.solvers.numba.compartmental.step())
        self.whole = None # Why the kernels cannot take the whole run in one call, as far as it is fixed when the sim is initialized (False if nothing stops them): see kernel_reason()
        self.given = None # The output of a run taken elsewhere, for run_all() to use: see ss.solvers.backends.jax
        self.warned_free = False # Whether equilibrium() has warned that the equilibrium is disease-free (see there)
        self.warm_start = False # See restart()
        self.warm = None # With sim.restart(warm_start=True), the shares at the last equilibrium, from which the next is solved for (see equilibrium())
        self.seed_y = None # With init='equilibrium', the compartments it is solved for from, for JAX (see ss.solvers.backends.jax.Equilibrium)
        self.paused = None # The time point a whole run paused at, taken by the kernels up to sim.run(until=), and what it has added up so far: see run_parts() and store_parts()
        self.jax_run = None # The run in JAX, if one has been made: see ss.solvers.backends.jax
        self.jax_only = None # The name of a function of your own (@ss.jit) in a rate, which only the run in JAX takes (see kernels())
        self.joint = next((c for c in sim.joint_states if module.name in c.names), None)
        self.rated = None # The time point it last worked out its rates for: see step_rates()
        self._n_sub = None # The chain binomial's substeps, once chosen: see substeps()
        self.tape = None # The expressions worked out once a step, in one call to the kernels: see init_tape()
        self.held_n = None # The size of each group, held while the next-generation matrix is worked out at a given state: see next_generation()
        self._target_key = None # The branch probabilities where the flows' targets were last worked out: see update_targets()
        self._landed = False # Whether a target's map depends on the branch fractions, so the program is packed again whenever they change: see flow_targets()
        self._counts_key = self._counts_mat = None # Which compartments each state sums, as a matrix, and the layout it is for: see state_counts()
        self._noted_transmit = False # Whether the note on a custom transmit() run as an ODE has been said: see step_transmit()
        self.syncs = [] # Flows synchronized with another module's transitions: see init_syncs()
        self.cures = [] # Treatments that cure people as a transition moves them, with rows of their own: see init_cures()
        self.cohort = None # Aging by cohort: see init_cohort()
        self.step_parts = None # In a run taken a step at a time, the shifts before the deliveries, then those of each delivery (None if they are to be packed again): see pre_shifts()
        self.branch_par = self.branch_vals = self.branch_key = None # The row of consts of each target and credit whose fraction varies in time, and their values at each step: see init_branches()
        self.foreign_pars = dict() # Counts of other diseases' states, as values worked out each step: see flatten_rates()
        self.latches = [] # The latches in the rates (a modifier's until=: see inline_modifiers()), and the row of the program's latch of each, by id (see flatten_rates())
        self.latch_rows = dict()
        self.stepped = None # The last time point it took its step at: see take_flows()
        self.contacts_by_group = False # Whether the program's contacts are by exposure and group: see make_program()
        self.newest = False # Whether a selection of a state takes the people who have been in it least first, as for the people a transition just moved: see tiers()
        self._tiers = None # The compartments of each state in tiers, and the layout they are for: see tiers()
        return

    @classmethod
    def _for_counts(cls, agents):
        """
        The states that are not people of an agent run (a reservoir, mosquitoes), as an ODE of compartments, so that they behave as they do in a
        compartmental run (fixed delays, transfers, modifiers by level); its compartments of people hold the agents, given at each step (see `Agents.step_counts()`)
        """
        self = cls(agents.mod, agents.sim, solver=ss.solvers.ode(), graph=counts_graph(agents.graph))
        self.init_dims()
        self.build()
        for attr in ['adjust', 'branch_adjust', 'adjust_dims', 'strain_adjust', 'rel_adjust', 'strain_weights']: # As the agents have them
            setattr(self, attr, getattr(agents, attr))
        self.init_movers(transfers_only=True) # The people age and move as agents
        self.steady = False # The people change between its steps, so the program is set again at each
        self._selector = ss.internals.conditions.Selector(self.sim, self.mod)
        self._selector.abm = False # Values by level (ss.by), as for its groups, not its agents
        return self

    def define(self):
        """ Replace the declared states on the module with their run-time form """
        if self.laid_out is None: # Laid out already, with its dimensions, if it was when the solver was chosen
            self.init_dims()
        for state in self.graph.states.values():
            self.mod.setattribute(state.name, CountState(self, state))
        return

    def init_pre(self):
        for name,tr in self.graph.transitions.items():
            if tr.may_die and tr.stays and self.integer:
                ss.note(f'"{name}" of "{self.mod.name}" splits between ss.dead and ss.stay: with solver="{self.solver}", the count of its deaths is drawn apart from the move, so agrees with the number who died on average, not in each run; run with solver="abm" or "ode" for counts that agree in each run', sim=self.sim)
        if self.laid_out is None:
            self.build()
        self.init_syncs()
        self.init_cures()
        self.init_adjust()
        self.init_movers()
        self.init_results()
        self.note_steps()
        return

    def aging_rates(self, strat):
        """
        The rate per year at which people age out of each age group (but the last): the density of people in the year below
        its upper edge, over the number in the group

        With a given split (ages uniform within each group), this is one over its width; with a named population, or
        the world's as a guess, it is from that pyramid, as agents age (so a group followed by a smaller one does not empty too fast).
        """
        cdf = self.sim.contact_rates.age_cdf(strat)
        lo, hi = strat.edges[:-1], strat.edges[1:]
        h = np.minimum(1.0, hi - lo) # A year below the edge, or the whole group if it is narrower
        size = cdf(hi) - cdf(lo)
        return np.divide((cdf(hi) - cdf(hi - h))/h, size, out=1/(hi - lo), where=size>0)

    def cohort_width(self, strat):
        """
        The width of the age groups in years, if people age by cohort (`ss.Sim(aging='cohort')`), or None if they age at a rate

        By cohort, everyone moves up one group at once, at the start and then once every width (Schenzle's realistic age structure,
        with single years), so a cohort stays together; between moves, a group's people are spread over its ages and the next, so
        groups wider than the moves (a year, or the step if longer) lag by up to a group width, with a warning.
        """
        if self.sim.pars.aging != 'cohort':
            return None
        widths = np.diff(strat.edges)
        why = 'there is one age group' if not len(widths) else 'the diseases are tracked jointly' if self.joint is not None else None
        if why is None and not np.allclose(widths, widths[0]):
            why = f'the age groups are of different widths ({", ".join(f"{label}: {w:n} years" for label,w in zip(strat.labels, widths))})'
        if why:
            fix = 'leave out aging= to age at a rate (single-year groups keep it close to cohorts)' if self.joint is not None else 'give groups of one width (e.g. single years), or leave out aging= to age at a rate'
            raise ss.CapabilityError(f'aging="cohort" moves everyone up one age group at once, which a compartmental run cannot do here, since {why}; {fix}')
        width = float(widths[0])
        if width > max(1.0, self.sim.t.dt_year) + 1e-9:
            ss.warn(f'aging="cohort" moves everyone up one "{strat.name}" group at once only every {width:n} years, so between moves people are up to {width:n} years older than their group (the youngest group is empty right after each move); use single-year groups, or leave out aging= to age at a rate (with narrow groups where precision matters)')
        return width

    def init_cohort(self, d, strat, comps, width):
        """ Aging by cohort along dimension d (see `cohort_width()`): where each group's people go, the group a step's values are averaged with (see `cohort_mean()`), and how many groups people move up at the start of each step """
        sim = self.sim
        coords, mult = sim.groups.group_coords, int(sim.groups.group_mults[d])
        groups = np.arange(self.n_groups)
        level = coords[:, d]
        to = groups + np.where(level < strat.n - 1, mult, 0)
        if sim.groups.group_fold is not None: # Moving into a group with no level of the dimension is moving to its first level (see mover_matrix())
            to = np.where(to == groups, to, sim.groups.group_fold[to])
        years = np.asarray(self.mod.t.yearvec, dtype=float)
        period = np.floor((years - years[0])/width + 1e-9).astype(int) # The period of one width that each time point is in
        self.cohort = sc.obj(comps=comps, to=to, below=np.where((level >= 1) & (level < strat.n - 1), groups - mult, groups), due=np.diff(period, prepend=-1))
        return

    def cohort_mean(self, val):
        """
        With aging by cohort, a value by group as its people meet it: between moves, the people of each age group but the first (those born since
        the last move) and the last (open-ended) are half the time in the ages of the group below, so take the mean of its value and the group's
        """
        if self.cohort is None or np.ndim(val) == 0 or np.shape(val)[-1] != self.n_groups:
            return val
        return 0.5*(val + val[..., self.cohort.below])

    def branch_probs(self, tr, ps=None):
        """ As `ss.solvers.Engine.branch_probs()`, as the people of each group meet them with aging by cohort (see `cohort_mean()`) """
        return [self.cohort_mean(p) for p in super().branch_probs(tr, ps)]

    def die_frac(self, tr, fracs, ev=None, uids=None):
        """ As `ss.solvers.Engine.die_frac()`; with ss.stay, averaged over the cohort here, since `fracs` (averaged already) do not determine it """
        out = super().die_frac(tr, fracs, ev=ev, uids=uids)
        return self.cohort_mean(out) if tr.stays else out

    def init_movers(self, transfers_only=False):
        """ Movement between groups: aging, and the declared transfers; or only these, for the counts of an agent run (see `_for_counts()`) """
        sim = self.sim
        graph = self.graph
        coords = sim.groups.group_coords
        mults = sim.groups.group_mults # How far apart adjacent levels of each dimension are
        self.movers = []
        self.cohort = None # Aging by cohort, which is not a mover: see init_cohort()
        shared = self.shared and not transfers_only
        for d,strat in enumerate(sim.groups.strats):
            comps = [ind for state in graph.people_states if self.applies[state.name][d] for ind in self.state_comps[state.name]]
            if strat.kind == 'age' and strat.edges is not None and comps and sim.pars.aging is not False and shared:
                if sim.unit is None:
                    ss.warn('nobody ages, since time is in timesteps and age is in years; give the sim a unit to turn aging on')
                    continue
                width = self.cohort_width(strat)
                if width is not None:
                    self.init_cohort(d, strat, comps, width)
                    continue
                rates = self.aging_rates(strat)/ss.years(1).to(sim.unit_base).value
                src = np.flatnonzero(coords[:, d] < strat.n - 1)
                matrix = self.mover_matrix(src, src + int(mults[d]), rates[coords[src, d]])
                self.movers.append(mover(comps, matrix))
        for name,tf in graph.transfers.items():
            d = sim.groups.dim_index(tf.dim)
            strat = sim.groups.strats[d]
            ng = self.n_groups
            if tf.increment is not None: # A counter: each level to the one k up (or down)
                self.note_counter(strat, f'the transfer "{name}" of "{self.mod.name}"')
                src = np.arange(ng)
                dsts = [strat.shifted(tf.increment)[coords[:, d]]]
            else:
                dsts = [strat.index(dst) for dst in tf.dsts]
                srcs = [strat.index(tf.src)] if tf.src is not None else [i for i in range(strat.n) if i != dsts[0]]
                src = np.flatnonzero(np.isin(coords[:, d], srcs))
            states = tf.states or [s.name for s in graph.people_states]
            comps = [ind for state in states if self.applies[state][d] for ind in self.state_comps[state]]
            s = next((i for i,strat in enumerate(sim.groups.strats) if getattr(strat, 'stages_of', None) == (self.mod.name, name)), None)
            k = 1 if s is None else sim.groups.strats[s].n
            shift = 0
            if s is not None: # Erlang stages (see ss.internals.dimensions.transfer_stages()): up a stage at k over the mean, and from the last to the level it moves to, at its first stage
                src = src[sim.groups.group_inside[src, s]] if sim.groups.group_fold is not None else src
                up = coords[src, s] < k - 1
                self.movers.append(mover(comps, self.mover_matrix(src[up], src[up] + int(mults[s]), float(k)), transfer=tf))
                src = src[~up]
                shift = (k - 1)*int(mults[s])
            moved = [src + (np.broadcast_to(dst, (ng,))[src] - coords[src, d])*int(mults[d]) - shift for dst in dsts]
            matrix = self.mover_matrix(np.tile(src, len(dsts)), np.concatenate(moved), np.repeat(np.arange(1.0, len(dsts) + 1), len(src))) # Tagged by the level each entry moves people to
            dest = matrix.data.astype(int) - 1 if tf.p is not None else None # With several, the fraction of each is applied with the rate: see mover_rates()
            matrix.data[:] = float(k)
            self.movers.append(mover(comps, matrix, name=name, transfer=tf, dest=dest))
        if sim.contact_rates.migration is not None and graph.people_states and shared: # People relocating between places
            d = sim.contact_rates.space
            scaled = sim.contact_rates.amount_par() is not None # By a movement model, whose scale can change during the run: its rates at a scale of 1 (see mover_rates())
            rates = sim.contact_rates.migration_at(1.0) if scaled else sim.contact_rates.migration
            src, dst = np.nonzero(rates[coords[:, d]]) # Each group, and each place its people move to
            matrix = self.mover_matrix(src, src + (dst - coords[src, d])*int(mults[d]), rates[coords[src, d], dst])
            self.movers.append(mover(self.people_comps, matrix, places=(src, dst, int(mults[d])), scaled=scaled)) # Where each entry goes, for a restart with new rates: see restart_movement()
        for move in (sim.groups.dim_moves if shared else []): # Movement that belongs to the sim, not to this module: e.g. the protection of a product waning
            d = sim.groups.dim_index(move.dim)
            src = np.flatnonzero(coords[:, d] == move.src)
            matrix = self.mover_matrix(src, src + (move.dst - move.src)*int(mults[d]), 1/self.convert(move.dur))
            comps = [ind for state in graph.people_states if self.applies[state.name][d] for ind in self.state_comps[state.name]]
            self.movers.append(mover(comps, matrix))
        for mv in self.movers: # The people due to leave a conveyor leave it over the step (in the ODE), so are not moved between groups within it
            mv.comps = [c for c in mv.comps if c not in self.leaving]
        return

    def mover_matrix(self, src, dst, rates):
        """
        The rates of a mover from group to group, as a sparse matrix (each group's people move along one dimension, so to only a few groups)

        Moving into a group with no level of a dimension is moving to its first level, so people outside a dimension's `who=` do not move along it.
        """
        ng = self.n_groups
        fold = self.sim.groups.group_fold
        if fold is not None:
            dst = fold[dst]
        rates = np.broadcast_to(rates, src.shape).astype(float)
        keep = (src != dst) & (rates != 0)
        matrix = sps.csr_array((rates[keep], (src[keep], dst[keep])), shape=(ng, ng)) # Summed where two entries fall in one place, and in order
        matrix.sum_duplicates()
        return matrix

    @property
    def shared(self):
        """ Whether this engine moves people in ways that belong to the sim rather than to the module (aging, relocating, the movement register): in joint states, only one does (see `ss.solvers.JointStates.lead`), since they all see the same people """
        return self.joint is None or self.joint.lead == self.mod.name

    def init_register(self):
        """ The movement register as arrays for the kernels (with no events, if there is none): see `ss.solvers.numba.compartmental.Register` """
        sim = self.sim
        mixing = sim.contact_rates
        ng = self.n_groups
        npts = self.mod.t.npts
        ints = lambda vals: np.array(vals, dtype=np.int64)
        ends = lambda lists: ints(np.cumsum([0] + [len(x) for x in lists]))
        if mixing.register is None or not self.graph.people_states:
            self.register = ss.solvers.numba.compartmental.Register(starts=ints([0]), src=ints([]), dst=ints([]), n=np.zeros(0), sel=ints([]), sel_starts=ints([0]), sel_comps=ints([]), sel_to=ints([]),
                                                ent_starts=ints([0]), ent_comps=ints([]), ent_w=np.zeros((0, ng)), pg_starts=ints([0]), pg_groups=ints([]), step=0)
            return self.register
        ev = mixing.events()
        d = mixing.space
        sets = self.register_sets()
        index = {(s.states, s.to_states):i for i,s in enumerate(sets)}
        chosen = [[c for name in s.chosen for c in self.state_comps[name]] for s in sets]
        def target(shift, name, i, comp): # The compartment people chosen from a compartment of a state go to: the same, or the matching one of the state they are moved to
            if name not in shift:
                return comp
            to = self.state_comps[shift[name]]
            return to[min(i, len(to) - 1)]
        moved_to = [[target(s.shift, name, i, c) for name in s.chosen for i,c in enumerate(self.state_comps[name])] for s in sets]
        added = []
        for s in sets:
            for name in s.added:
                tracks = [track for track in self.tracks[name] if track.first is not None]
                if len(self.tracks[name]) > 1 or not tracks:
                    if tracks:
                        why = f'which splits on entry into {len(self.tracks[name])} branches'
                        fix = f'add them to a state of their own that passes them on at a fast rate instead (e.g. "{name}_in" in the register, and {name}_in >> {name} @ ss.perday(1000))'
                    else:
                        why = 'in which nobody waits (they pass straight on)'
                        fix = f'give the transition out of it a fast rate instead (e.g. {name} >> ... @ ss.perday(1000))'
                    errormsg = f'The movement register adds people to "{name}", {why}, which a compartmental run cannot add people to yet; {fix}, or run with solver="abm"'
                    raise ss.CapabilityError(errormsg)
                added.append((tracks[0].first, self.inflow_local[name]))
        pg_starts, pg_groups = by_level(sim.groups.group_coords[:, d], sim.groups.strats[d].n)
        self.register = ss.solvers.numba.compartmental.Register(
            starts     = ints(np.searchsorted(ev.ti, np.arange(npts + 1))),
            src        = ev.src,
            dst        = ev.dst,
            n          = ev.n,
            sel        = ints([index[key] for key in ev.sets])[ev.set_of],
            sel_starts = ends(chosen),
            sel_comps  = ints([c for comps in chosen for c in comps]),
            sel_to     = ints([c for comps in moved_to for c in comps]),
            ent_starts = ends([s.added for s in sets]),
            ent_comps  = ints([comp for comp,w in added]),
            ent_w      = np.array([w for comp,w in added], dtype=float).reshape(len(added), ng),
            pg_starts  = ints(pg_starts),
            pg_groups  = ints(pg_groups),
            step       = int(sim.groups.group_mults[d]),
        )
        return self.register

    def mover_rates(self, base=False):
        """ The current rate matrix of each mover, from group to group; with `base=True`, without the rate of a transfer that is a parameter the kernels take at each step (see `par_transfer()`), or the scale of migration if it changes during the run (see `ss.solvers.ContactRates.varying_amount()`) """
        out = []
        for mover in self.movers:
            tf = mover.transfer
            if tf is None and mover.scaled and not (base and self.sim.contact_rates.varying_amount() is not None):
                out.append(mover.matrix*float(np.mean(self.value(self.sim.contact_rates.amount_par()))))
            elif tf is None:
                out.append(mover.matrix)
            else:
                rate = 1.0 if base and self.par_transfer(tf) else (self.eval(tf.rate) if tf.rate is not None else 1/self.eval(tf.dur))*self.mult_raw('transition', tf.name)
                matrix = mover.matrix.copy() # With the same entries, each times the rate of the group it is from
                rows = np.repeat(np.arange(self.n_groups), np.diff(matrix.indptr))
                matrix.data = matrix.data*(rate if np.ndim(rate) == 0 else np.asarray(rate)[rows])
                if mover.dest is not None: # And the fraction that moves to each level
                    ps = self.branch_fracs([f'{tf.name}.{dst}' for dst in tf.dsts], [None if p is None else self.eval(p) for p in tf.p], [None]*len(tf.p))
                    matrix.data = matrix.data*np.array([np.broadcast_to(p, (self.n_groups,)) for p in ps])[mover.dest, rows]
                out.append(matrix)
        return out

    def build(self):
        """ Lay out the compartments (after `init_dims()`): the dwell times, the protection between strains, and the compartments and flows; raises a `CapabilityError` for what has no compartmental form yet """
        self.init_dwells()
        self.init_immunity()
        self.build_layout()
        self.laid_out = (self.sim.groups, self.sim.groups.version)
        return self

    def current(self, solver=None):
        """ Whether the layout holds for the sim's groups now, and for its solver (or the one given): one made to choose the solver is used by the run unless the groups changed since (see `ss.solvers.make_engine()`) """
        return self.laid_out == (self.sim.groups, self.sim.groups.version) and self.solver == (solver or self.sim.solver)

    def build_layout(self):
        """ Expand the states into compartments and the transitions into flows """
        graph = self.graph
        self.comps = [] # One per (state, track, stage)
        self.state_comps = sc.obj({name:[] for name in graph.states})
        self.tracks = sc.obj() # For each state: the tracks an arrival is split between
        self.flows = []
        self.init_triggers()
        self.tr_index = {name:i for i,name in enumerate(list(graph.transitions) + graph.destinations())} # After the transitions, the flow to each destination of a transition with several ('cin.X')
        self._target_key = None # So that update_targets() works out where the new flows go
        self.tape = None # Likewise, the tape (see init_tape())
        self.uninfected = set(graph.uninfected) if self.sim.pars.branching else None # As a branching process: the states infection takes no one from (see held below)
        if self.uninfected is not None:
            back = [tr.name for tr in graph.transitions.values() if tr.source and any(src.name not in self.uninfected for src in tr.source) and any(dst.name in self.uninfected for dst in tr.dest or [])]
            if back:
                ss.note(f'"{self.mod.name}" runs as a branching process, so people who go back to the uninfected ({sc.strjoin(back)}) leave it: they are not counted there, nor infected again', sim=self.sim)

        def add_comp(state, track, stage):
            self.comps.append(Bunch(state=state, track=track, stage=stage))
            self.state_comps[state.name].append(len(self.comps) - 1)
            return len(self.comps) - 1

        def add_flow(tr, src, kind, named=True, to=None, stages=None):
            for strain in (self.strain_levels() if kind == 'contact' else [None]): # A transmission is one flow for each strain it can come from
                self.flows.append(Bunch(tr=tr, src=src, kind=kind, named=named and not tr.stays, to=to, stages=stages, index=self.tr_index[tr.name], strain=strain, record=None, routes=False,
                                        state=None if src is None else self.comps[src].state, rel_sus=1.0 if src is None else self.comps[src].state.rel_sus))
            return

        def add_exits(ind, state, exits, competing, stays, slot=None, stayed=False):
            """ The exits that act on a compartment: in a slot of a conveyor (see ss.solvers.numba.compartmental.convey()), or past it (slot=None), given how long people there have stayed (and not one they took ss.stay out of) """
            for other in competing:
                if stayed and other.stays:
                    continue
                if slot is None or stays.get(other.name, 0) <= slot:
                    add_flow(other, ind, 'hazard')
            for other in exits.contact:
                add_flow(other, ind, 'contact')
            if any(state is s for s in self.immune_states): # Infected again, by another strain, as far as the strains they carry do not protect them
                for other in [tr for tr in self.graph.transmissions if not getattr(tr, 'generated', False)]:
                    add_flow(other, ind, 'contact')
            return

        def add_raced(state, j, track, exits, competing, stays):
            """
            Several non-exponential dwell times out of a state for the same people (e.g. clearance against seeking care): each
            is a clock of Erlang stages, and they run at once, so a compartment for each combination of their stages (k1 × k2 for
            two). A stage of one clock moves people along its own axis, and its last stage is its exit, whatever stage the others
            are in; this is the exact form of the race between the Erlang dwells that agents draw
            """
            raced = track.raced
            ks = [self.dwells[tr.name].k for tr in raced]
            if np.prod(ks) > max_raced:
                raise ss.CapabilityError(f'"{raced[0].name}" and "{raced[1].name}" are non-exponential dwell times out of "{state.name}" for the same people: their race takes a compartment for each combination of their Erlang stages ({" × ".join(str(k) for k in ks)} = {np.prod(ks)}), more than {max_raced}.\n'
                                         f'     Give fewer stages (e.g. ss.Transition(..., stages=4)), or run with solver="abm".')
            combos = list(np.ndindex(*ks))
            inds = {combo:add_comp(state, j, None) for combo in combos}
            for combo in combos:
                ind = inds[combo]
                for e,(tr,k) in enumerate(zip(raced, ks)):
                    last = combo[e] == k - 1
                    to = None if last else inds[combo[:e] + (combo[e] + 1,) + combo[e+1:]]
                    add_flow(tr, ind, 'stage', named=last, to=to, stages=k)
                    self.flows[-1].raced = True # Not a chain of stages for the chain binomial (see self.chains)
                add_exits(ind, state, exits, competing, stays)
            kgs = [getattr(self.dwells[tr.name], 'kg', None) for tr in raced]
            if any(kg is not None for kg in kgs): # Ragged: a group with fewer stages of a clock enters further along its axis, so it passes through its own number
                start = np.ravel_multi_index([k - (np.full(self.n_groups, k) if kg is None else kg) for k,kg in zip(ks, kgs)], ks)
                track.starts = ([inds[combo] for combo in combos], start)
            return inds[combos[0]]

        self.conveyors = [] # The slots of each fixed delay and minimum stay, and the flow out of its last: see ss.solvers.numba.compartmental.convey()
        for name,state in graph.states.items():
            exits = graph.exits[name]
            tracks = []
            competing = list(exits.hazards) # Transitions that act on every compartment of the state
            staged = [tr for tr in exits.timed if self.dwells[tr.name].staged]
            competing += [tr for tr in exits.timed if not self.dwells[tr.name].staged]
            branches = exits.branches + sc.tolist(exits.remainder)
            stays = self.stays(name, exits, competing, staged, branches) # The slots of a conveyor that each transition with min_stay= acts on
            if branches: # Split on entry: one track per branch
                if staged:
                    self.unsupported(staged[0], f'a non-exponential dwell time out of "{name}" alongside branches with p=', f'Split on the way into "{name}" instead, e.g. S >> {{{name}_a: 0.2, {name}_b: None}}')
                for tr in branches:
                    p = tr.p[0] if tr.p is not None and not tr._split else None # A split between several destinations takes what the branches leave over
                    tracks.append(Bunch(tr=tr, p=p, immediate=tr.rate is None and (tr.dur is None or tr._immediate))) # With neither (or dur=0), nobody waits in the branch
            else:
                apart = len(staged) > 1 # Several, each for other people (who=, e.g. by sex): a track for each, which each group enters by the one it has (see apart_fracs())
                if apart and (stays or any(self.dwells[tr.name].fixed for tr in staged)):
                    self.unsupported(staged[1], f'two non-exponential dwell times out of "{name}" when one is a fixed delay or the state has min_stay=',
                                     'Give the fixed delay as Erlang stages instead (e.g. dur=ss.erlang(k=30, mean=ss.days(8)))' if not stays else None)
                if apart and any(tr._who_now is None for tr in staged): # For the same people: they race, as one track of stages by each (see add_raced())
                    tracks.append(Bunch(tr=None, p=None, immediate=False, raced=staged))
                else:
                    tracks += [Bunch(tr=tr, p=None, immediate=False, apart=apart) for tr in (staged or [None])]
            if exits.held: # People who took ss.stay, with no exit of their own (p=0, entered only from the split)
                tracks.append(Bunch(tr=None, p=ss.internals.expressions.par.inline(0.0), immediate=False, stay=True))
            for tr in exits.triggered: # Passed straight through in the groups where the trigger holds: see update_targets()
                if tr._trigger.outcome: # Moved when the outcome happens: see ss.solvers.deliveries.trigger_moves()
                    continue
                if tr._trigger.event: # Moved by the other module's flow (see init_syncs()), or at the end of the step (see step_triggers())
                    continue
                tracks.append(Bunch(tr=tr, p=None, immediate=True, trigger=True))

            for j,track in enumerate(tracks):
                tr = track.tr
                track.first = None
                if track.immediate:
                    continue
                if getattr(track, 'raced', None):
                    track.first = add_raced(state, j, track, exits, competing, stays)
                    continue
                dwell = self.dwells.get(tr.name) if tr is not None else None # None for a branch whose rate changes with time: a hazard out of its own compartment
                if dwell is not None and dwell.fixed: # A fixed delay: a conveyor for each whole number of steps it is split between (see delay_parts()), out of whose last slot people leave by it; a part of 0 steps passes straight through
                    track.parts = []
                    for n,w in self.delay_parts(tr):
                        slots = [add_comp(state, j, None) for i in range(n + 1)] if n else []
                        for i,ind in enumerate(slots): # The other exits act on every slot, the last until its people leave it (see ss.solvers.numba.compartmental.convey() and release_rates())
                            add_exits(ind, state, exits, competing, stays, slot=i)
                        if slots:
                            add_flow(tr, slots[-1], 'conveyor')
                            self.conveyors.append(Bunch(slots=slots, flow=self.flows[-1]))
                        track.parts.append((slots[0] if slots else None, w))
                    track.first = track.parts[-1][0]
                    continue
                own = tr is not None and tr.name in stays # A minimum stay of its own, after which its dwell time starts
                slot_rates = self.slot_rates(tr, dwell) if self.as_is(dwell) and not dwell.fixed and dwell.staged and not own and not getattr(track, 'apart', False) else None # The dwell time as it is (see as_is()), counted from entry, as another exit's minimum stay is
                if slot_rates is None and tr is not None and tr.name in self.held_stages: # As stages after all, e.g. after a minimum stay of its own
                    self.note_stages(tr.name, self.held_stages.pop(tr.name), held=True)
                fixed = slot_rates is not None # A dwell time as it is: a conveyor, out of which people leave by it
                n_slots = len(slot_rates) if fixed else max(stays.values(), default=0) # Or a minimum stay: a conveyor, then the rest of the state
                k = 0 if fixed else dwell.k if dwell is not None else 1
                running = bool(n_slots) and not fixed and dwell is not None and not own # Another exit's minimum stay, through which this dwell time's stages run: a conveyor for each stage
                grid = [[add_comp(state, j, s if running else None) for s in range(k if running else 1)] for i in range(n_slots + 1)] if n_slots else [] # By slot, then stage
                inds = [add_comp(state, j, i) for i in range(k)]
                track.first = (grid[0] if grid else inds)[0]
                kg = getattr(dwell, 'kg', None)
                track.starts = None if (kg is None or (grid and not running)) else (grid[0] if grid else inds, k - kg) # Ragged: a group with fewer stages enters further along, so it passes through its own number
                for i,row in enumerate(grid): # The other exits act on every slot, the last until its people leave it (see ss.solvers.numba.compartmental.convey() and release_rates())
                    for s,ind in enumerate(row):
                        add_exits(ind, state, exits, competing, stays, slot=i)
                        if slot_rates is not None and i < len(slot_rates) and slot_rates[i] > 0: # Leaving after this many steps, at the dwell time's own chance
                            add_flow(tr, ind, 'slot')
                            self.flows[-1].slot_rate = slot_rates[i]
                        if running:
                            last = s == k-1
                            add_flow(tr, ind, 'stage', named=last, to=None if last else (row if i < n_slots else inds)[s+1], stages=k) # From the last slot, on out of the conveyor
                for s in range(len(grid[0]) if grid else 0):
                    add_flow(tr if fixed else self.graph.transitions[next(iter(stays))], grid[-1][s], 'conveyor', named=fixed, to=None if fixed else inds[s])
                    self.conveyors.append(Bunch(slots=[row[s] for row in grid], flow=self.flows[-1]))
                for i,ind in enumerate(inds):
                    if tr is not None and dwell is None:
                        add_flow(tr, ind, 'hazard')
                    elif tr is not None:
                        last = i == k-1
                        add_flow(tr, ind, 'stage', named=last, to=None if last else inds[i+1], stages=k)
                    add_exits(ind, state, exits, competing, stays, stayed=getattr(track, 'stay', False))
            self.tracks[name] = tracks

        for tr in graph.inflows:
            add_flow(tr, None, 'inflow')
        if not isinstance(self.solver, ss.solvers.ode): # The stochastic solvers draw in the order of the flows: by the names of their states and transitions, so the draws do not depend on the order these are declared in (the ODE keeps the order given)
            rank = lambda c: (1, '', 0) if c is None else (0, self.comps[c].state.name, self.state_comps[self.comps[c].state.name].index(c))
            self.flows.sort(key=lambda flow: (*rank(flow.src), flow.tr.name, -1 if flow.strain is None else flow.strain))

        for flow in self.flows: # The expression each flow's rate is worked out from, if it is not a dwell time, and whether that can change within a step
            tr = flow.tr
            flow.expr = None if (flow.kind in ['stage', 'conveyor', 'slot'] or (flow.kind != 'contact' and tr.dur is not None)) else tr.rate
            if flow.kind == 'inflow' and flow.expr is not None and self.own_dims(tr.dest[0]): # Into a count with dimensions of its own (water by village): it reads the people at its own level of them
                flow.expr = self.counts_at(flow.expr, self.own_dims(tr.dest[0]))
            if flow.strain and tr.const is not None: # A part of the rate with no source of infection has no strain, so is counted once, with the first
                flow.expr = flow.expr - tr.const
            flow.dynamic = flow.expr is not None and any(isinstance(leaf, (ss.State, ss.internals.expressions.Count, ss.internals.expressions.HeldFrac)) for leaf in flow.expr.leaves)
            if tr.noise is not None and flow.expr is not None: # Noise on the rate is drawn inside the kernels, so the rate is worked out there (see flatten_rates())
                flow.dynamic = True
            flow.held = self.uninfected is not None and tr.acquisition and flow.src is not None and flow.state.name in self.uninfected # An infection in a branching process: an inflow at its rate per member of its source, which it takes no one from (see init_program())
            if flow.held:
                if flow.expr is None:
                    raise ss.CapabilityError(f'"{self.mod.name}.{tr.name}" is an infection with a dwell time rather than a rate, which a branching process cannot run as compartments; give it a rate, or run with solver="abm"')
                flow.dynamic = True
            flow.known = not flow.dynamic or (tr.noise is not None and not flow.held and not any(isinstance(leaf, (ss.State, ss.internals.expressions.Count, ss.internals.expressions.HeldFrac)) for leaf in flow.expr.leaves)) # A rate known before the step (noise aside, by its mean of 1), which sets the substeps

        self.check_noise()
        self.n_comps = len(self.comps)
        self.n_trans = len(self.tr_index)
        self.people_comps = [i for i,comp in enumerate(self.comps) if comp.state.people]
        self.y = np.zeros((self.n_comps, self.n_groups))
        self.leaving = {cv.slots[-1] for cv in self.conveyors} # The last slot of each conveyor, whose people leave it over the next step
        self.by_src = sc.ddict(list) # The flows out of each compartment, for the stochastic solvers (which release the last slot of a conveyor by itself)
        for flow in self.flows:
            if flow.kind != 'conveyor':
                self.by_src[None if flow.held else flow.src].append(flow) # A held flow is drawn as an inflow
        stage_flows = {flow.src:flow for flow in self.flows if flow.kind == 'stage' and flow.strain is None and not getattr(flow, 'raced', False) and flow.src not in self.leaving} # Not out of the last slot of a conveyor, whose stages lead on out of it
        self.chains = dict() # For the chain-binomial solver: for each compartment of a dwell time in stages, the number of stages left, its flow to the next, and the flow out of the last (see ss.solvers.numba.compartmental.draw_chain())
        for c,flow in stage_flows.items():
            d = flow.stages - self.comps[c].stage
            if flow.stages > 1 and self.comps[c].state.people: # The last stage too, so that a dwell is drawn whole, however fast its stages are
                self.chains[c] = (d, flow, stage_flows[c + d - 1])
        return

    def note_counter(self, strat, what):
        """ In a compartmental run, a note when a counter's levels are not one apart, so people within a wider level are taken to be at its lower edge when it goes up """
        if strat.edges is not None and np.any(np.diff(strat.edges) != 1):
            ss.note(f'{what} adds to "{strat.name}", whose levels ({sc.strjoin(strat.labels)}) are not one apart, so a compartmental run takes the people in each level to be at its lower edge; agents add to each person\'s own value', sim=self.sim, approx=True)
        return

    def varying_dwell(self, name, tr, raw, dw, to_unit):
        """
        A dwell time whose distribution has parameters with a value for each group (`ss.by`)

        Each group gets the Erlang stages that match its own mean and standard deviation (ragged stages); a function as well has no
        compartmental form. (Agents look the parameters up for each agent, and make one draw: see `Agents.varying_dwell()`.)
        """
        trans = ss.internals.transitions
        dw.family = type(raw).__name__
        dw.staged = True
        funcs = [key for key,val in trans.varying_pars(raw).items() if not isinstance(val, ss.by)]
        if funcs:
            raise ss.CapabilityError(f'"{name}" cannot run with solver="{self.solver}": its {dw.family} dwell time has a function as its parameter "{funcs[0]}", which compartments cannot lay out as stages; {dwell_by_group}')
        dims = [strat.name for strat in self.sim.groups.strats]
        for val in trans.varying_pars(raw).values():
            for dim in val.dims:
                if dim not in dims:
                    raise sc.KeyNotFoundError(f'the dwell time of "{name}" is given by "{dim}", but the model is not stratified by it. Add e.g. sim.stratify({dim}={["female", "male"] if dim in ["sex", "female"] else [...]}).')
        dw.varying = True
        grids = {key:val.per_group(self.sim, to_unit) for key,val in trans.varying_pars(raw).items()}
        plain = {k:v for k,v in trans.numeric_pars(raw, to_unit, per_agent=lambda val: None).items() if k not in grids}
        stats = [trans.dwell_stats(type(raw)(**{**plain, **{k:float(np.broadcast_to(g, (self.n_groups,))[i]) for k,g in grids.items()}}), lambda v: v) for i in range(self.n_groups)]
        dw.mean, dw.std = [np.array(x) for x in zip(*stats)]
        if tr.stages is not None:
            dw.kg = np.full(self.n_groups, tr.stages)
        elif trans.exact_stages(raw) is not None: # A gamma with the same whole-number shape in every group
            dw.kg = np.full(self.n_groups, trans.exact_stages(raw))
        else:
            dw.kg = np.array([trans.erlang_stages(m, s) for m,s in zip(dw.mean, dw.std)])
            dw.exact = False
            what = f'{sc.strjoin(sorted(set(dw.kg.tolist())), sep="|")} Erlang stages (each group keeps its mean)'
            ss.note(f'{name} has a {dw.family} dwell time that differs by group, approximated by {what}{exact_stages}', sim=self.sim, approx=True) # As for one dwell time (see note_stages())
            cv = np.max(np.divide(dw.std, dw.mean, out=np.zeros(len(dw.mean)), where=np.asarray(dw.mean) > 0))
            if cv > ss.solvers.choose.max_cv: # solver='auto' runs it as agents
                ss.note(f'{name} has a {dw.family} dwell time whose coefficient of variation is up to {cv:.3g}, so one exponential stage keeps only its mean, and its long tail is lost; run with solver="abm" to keep it', sim=self.sim, approx=True)
        dw.k = int(dw.kg.max())
        if np.all(dw.kg == dw.k):
            dw.kg = None # Not ragged
        return

    def note_stages(self, name, dw, held=False):
        """
        In a compartmental run, a dwell time that is not exponential or Erlang is approximated by Erlang stages, which is said in one line;
        for one that may run as it is (see as_is()), only once the layout has it as stages after all (`held=True`)
        """
        if not held and self.as_is(dw):
            self.held_stages[name] = dw
            return
        sim = self.sim
        unit = f' {sim._unit_name}s'
        std = dw.mean/np.sqrt(dw.k)
        if f'{std:.3g}' == f'{dw.std:.3g}':
            kept = f'mean {dw.mean:n}{unit} and std {std:.3g}{unit}, as given'
        else:
            kept = f'mean {dw.mean:n}{unit} kept; std {std:.3g}{unit}, against {dw.std:.3g}{unit} given'
        what = f'{dw.k} Erlang stage{"s" if dw.k > 1 else ""} ({kept})'
        fixed = ' (nearly fixed, not exponential)' if dw.std < dw.mean/2 else '' # e.g. ss.SIR(dur_inf=ss.days(7)), whose std is 1 day
        ide = ', since solver=ss.solvers.ode(dwells="exact") has no distribution function for it' if exact_dwells(sim) else ''
        ss.note(f'{name} has a {dw.family} dwell time{fixed}, approximated by {what}{ide}{exact_stages}', sim=sim, approx=True)
        if dw.std > ss.solvers.choose.max_cv*dw.mean: # solver='auto' runs it as agents
            ss.note(f'{name} has a {dw.family} dwell time whose coefficient of variation is {dw.std/dw.mean:.3g}, so one exponential stage keeps only its mean, and its long tail is lost; run with solver="abm" to keep it', sim=sim, approx=True)
        return

    def check_noise(self):
        """ Refuse noise on a rate (`ss.Transition(noise=)`) where it isn't drawn: it is drawn by the chain binomial, once a substep for each flow, and by tau-leaping once a leap, so a transition must be one flow; the ODE leaves it out (see `init_program()`), or with ss.options.approximations="error" refuses it """
        for tr in self.graph.transitions.values():
            if tr.noise is None or not tr.people: # A count changes as its expected value under every solver, so its noise is left out (see init_program())
                continue
            why = None
            if isinstance(self.solver, ss.solvers.gillespie):
                why = f'solver="{self.solver}", which takes one event at a time, so has no steps to draw it for'
            elif self.joint is not None:
                why = 'a disease tracked jointly with another'
            elif sum(flow.tr is tr and flow.expr is not None for flow in self.flows) > 1:
                why = 'a transition that is several flows (from several states or compartments, or for each strain), which would each draw their own'
            elif isinstance(self.solver, ss.solvers.ode) and ss.options.approximations == 'error': # Otherwise left out, with a note (see init_program())
                why = f'solver="{self.solver}" and ss.options.approximations="error", since the ODE would leave it out (its mean, 1)'
            if why:
                if why.startswith('a transition that is several flows'):
                    fix = 'Give each source its own transition, each with noise= (e.g. S >> I and R >> I), or run with solver="abm"'
                elif self.joint is not None:
                    fix = 'Run with solver="abm", or without noise='
                else:
                    fix = 'Run with solver="binomial", or without noise='
                raise ss.CapabilityError(f'"{self.mod.name}.{tr.name}" has noise on its rate (noise=), which cannot run with {why}.\n'
                                         f'     {fix}.')
        return

    def unsupported(self, tr, what, fix=None):
        """ Refuse what has no compartmental form yet, with the compartmental route if there is one (`fix`, e.g. 'Give it Erlang stages instead') """
        route = fix or 'Run with solver="abm"'
        raise ss.CapabilityError(f'"{tr.name}" cannot run with solver="{self.solver}": {what} has no compartmental form yet.\n     {route}.')

    def step_known(self):
        """ The step in the sim's unit, or None if it isn't known yet (laid out before the module is in a sim, for its equations: see ss.internals.display.flow_terms()) """
        step = getattr(getattr(self.mod, 't', None), 'dt', None) or getattr(getattr(self.sim, 'pars', None), 'dt', None) # The sim's, if the module has no timeline yet (see init_joint_states())
        return step.to(self.sim.unit_base).value if isinstance(step, ss.Duration) else None

    def whole_steps(self, tr, what, dur, lowest):
        """ A time as a number of whole steps (up; at least `lowest`), with a note if it is not one """
        step = self.step_known()
        if step is None: # One slot
            return max(lowest, 1)
        x = float(self.convert(dur))/step
        n = max(lowest, int(np.ceil(x - 1e-9)))
        if abs(x - round(x)) > 1e-6:
            unit = self.sim._unit_name
            dt = float(self.convert(dur))/x
            said = f'{tr.name} has {what} of {x*dt:n} {unit}s, which is {n} step{"s" if n != 1 else ""} ({n*dt:n} {unit}s) here (agents round each dwell to whole steps at random, keeping its mean)'
            ss.note(f'{said}; a step that divides it makes it exact', sim=self.sim, approx=True)
        return n

    def delay_parts(self, tr):
        """
        A fixed delay (`ss.constant`), plus any minimum stay before it, as whole steps: (steps, fraction) for each whole number of steps
        it is split between, those either side of it, so that its mean is kept (as agents round each dwell to whole steps at random: see
        `Agents.whole_steps()`), e.g. [(1, 0.5), (2, 0.5)] for 1.5 steps, and [(0, 0.5), (1, 0.5)] for half a step; one slot if the step isn't known yet
        """
        step = self.step_known()
        if step is None:
            return [(1, 1.0)]
        dur = self.dwells[tr.name].mean + (float(self.convert(tr.min_stay)) if getattr(tr, 'min_stay', None) is not None else 0.0)
        x = float(self.convert(dur))/step
        n = int(np.floor(x + 1e-6))
        f = x - n
        return [(max(n, 1), 1.0)] if f <= 1e-6 else [(n, 1 - f), (n + 1, f)]

    def stays(self, name, exits, competing, staged, branches):
        """
        For each transition out of a state with a minimum stay (`min_stay=`): the first slot of a conveyor it acts on

        A person in slot j has been in the state j whole steps, and agents count a stay as whole steps
        too (see `Agents.stayed()`). A dwell time with a minimum stay of its own starts after it, so its stages come
        after the conveyor; a fixed delay with one is a longer conveyor (see `delay_parts()`). Another exit's dwell
        time runs from entry, as for agents: as it is, along the conveyor (see `as_is()`), or with its stages in each slot.
        """
        stays = sc.obj()
        for tr in competing + staged + exits.contact + branches:
            after = getattr(tr, 'min_stay', None)
            if after is None:
                continue
            if branches:
                self.unsupported(tr, f'a minimum stay (min_stay=) out of "{name}", which splits on entry (p=),', f'Split on the way into "{name}" instead, e.g. S >> {{{name}_a: 0.2, {name}_b: None}}, with min_stay= on each exit')
            elif tr in exits.contact:
                self.unsupported(tr, 'a minimum stay (min_stay=) on a transmission', fix=f'Add a state before "{name}" with a fixed stay instead, e.g. S0 >> {name} @ ss.constant(ss.days(5)), with people entering S0')
            elif tr in staged and self.dwells[tr.name].fixed:
                continue
            stays[tr.name] = self.whole_steps(tr, 'a minimum stay', after, lowest=0)
        for tr in staged:
            if tr.name in stays and stays[tr.name] != max(stays.values()):
                self.unsupported(tr, f'a dwell time that starts after a minimum stay, out of "{name}" with a longer stay,',
                                 f'Make the shorter stay a state of its own (e.g. {name}_early >> {name} @ ss.constant(ss.days(2)), counted with {name} where it matters), and give the other exit\'s min_stay= less that stay')
        return stays

    def init_post(self):
        """ Set the initial conditions """
        self.inline_modifiers()
        fracs, counts = self.init_fractions()
        self.update_targets()
        amounts = sc.obj({name:frac*self.total_pop*self.state_split[name] for name,frac in fracs.items()})
        first = self.graph.default_state.name if self.graph.people_states else None
        if first in amounts and len(amounts) > 1: # The first state has the rest of the people in each of its groups (which, for a dimension it does not have, take in every level)
            xp = self.xp
            others = xp.broadcast_to(sum(val for name,val in amounts.items() if name != first), (self.n_groups,))
            placed = np.bincount(self.collapse[first], weights=others, minlength=self.n_groups) if self.checking else xp.bincount(self.collapse[first], weights=others, length=self.n_groups)
            amounts[first] = xp.maximum(self.total_pop*self.state_split[first] - placed, 0)
        infected = {state.name for tr in self.graph.acquisitions for state in tr.dest} # Where an infection puts people
        for name,amount in amounts.items():
            self.y = self.arrive(name, amount, self.y, before=name in infected)
        for name,count in counts.items():
            self.y = self.arrive(name, count*self.state_split[name], self.y, before=name in infected)
        burnin = self.mod.burnin_plan(self) # People part way through at the start (ss.Pregnancy's burnin=)
        if burnin is not None:
            self.backfill_burnin(burnin)
        if self.graph.init_fn is not None: # From a function of the sim (init=)
            self.y = self.given_start(self.y)
        if self.graph.equilibrium: # Its people split among the compartments as at the model's equilibrium, from where they start
            self.seed_y = self.y
            if self.checking: # Traced, it is solved for in JAX instead (see ss.solvers.backends.jax.Equilibrium)
                self.y = self.equilibrium(warm_start=self.warm_start)
        if self.integer: # People are whole; a count that is not people (a reservoir) need not be. Each state keeps its total, so that one index case spread over many groups is not rounded away
            states = [state.name for state in self.graph.people_states]
            totals = self.round_preserving(np.array([self.y[self.state_comps[name]].sum() for name in states]))
            for name,total in zip(states, totals):
                self.y[self.state_comps[name]] = self.round_preserving(self.y[self.state_comps[name]], total)
        if any(not tr.static for tr in self.triggers) and self.joint is None: # Those a trigger on time or counts holds for move on before the start, not counted as flows
            self.sweep_triggers()
            for name in self.flowcounts:
                self.flowcounts[name] = 0.0
            self.forced = dict()
        if self.sim.contact_rates.register is not None and self.joint is None: # The events dated at the start (in joint states, they happen to everyone once the diseases have their people: see ss.solvers.JointStates.init())
            self.check_short(self.kernels().apply_events(self.make_rng(stream=2), self.y, self.init_register(), 0, self.integer))
        self.count_stocks() # The results at the first time point are the start
        self.n_start = sum(self.y[np.array(self.state_comps[s.name], dtype=int)].sum() for s in self.graph.infected if s.people) # The number infected at the start: see note_chance()
        self.mod.setattribute('dists', None) # Compartments draw from the engine's own generator, so the module's distributions are never sampled and need not be advanced each step
        return

    def given_start(self, y):
        """
        The compartments at the start from `init=` given as a function of the sim: it gives the share of each group's people in each
        compartment, laid out as `y` (one column, or a 1-D array, if there are no groups), and each group keeps its size as placed in `y`;
        a compartment that is not people (e.g. mosquitoes) takes its amount as given
        """
        name = self.mod.name
        shares = np.array(ss.utils.call_fn(self.graph.init_fn, self=self.mod, sim=self.sim), dtype=float)
        if shares.ndim == 1 and self.n_groups == 1:
            shares = shares[:, None]
        if shares.shape != y.shape:
            rows = sc.strjoin(f'{state}: {rows}' for state,rows in self.state_comps.items())
            errormsg = f'init= of "{name}" is a function, which must give the share of each group in each compartment, laid out as {name}.y: shape {y.shape} (rows {rows}), not {shares.shape}'
            raise ValueError(errormsg)
        people = self.people_comps
        totals = shares[people].sum(axis=0)
        sizes = y[people].sum(axis=0)
        if not np.all(np.isfinite(shares)) or np.any(shares < 0) or np.any((np.abs(totals - 1) > 1e-6) & (sizes > 0)):
            errormsg = f'init= of "{name}" is a function, which must give shares that are not negative and that sum to 1 over the compartments of people in each group; the sums are {np.round(totals, 6)}'
            raise ValueError(errormsg)
        out = shares.copy()
        out[people] = shares[people]/np.where(totals > 0, totals, 1)*sizes
        return out

    def backfill_burnin(self, sp):
        """
        A module's people who start part way through (`ss.Pregnancy(burnin=True)`: see its `burnin_plan()`): each group's
        fraction of the first state (`sp.frac()`) is moved to the target, spread evenly over its compartments (stages, or the
        slots of a fixed time), as if they entered uniformly over the steps before the start (the module's fraction takes off those
        who would have left on the way)
        """
        first, target = self.state_comps[self.graph.default_state.name], self.state_comps[sp.target[0]]
        moved = self.y[first]*np.asarray(sp.frac(), dtype=float)
        self.y[first] -= moved
        self.y[target] += moved.sum(axis=0)/len(target)
        ss.note(sp.note, sim=self.sim)
        return

    def restart(self, warm_start=False):
        """ Go back to the start of the run, with the current values of the parameters and the seed (and `warm_start`, for `equilibrium()`): see `ss.Sim.restart()` """
        self.warm_start = warm_start
        self.steady = self.last_values = self.step_rows = self.res_found = None
        self.rng = self.make_rng()
        self.kernel_rng = self.make_rng(stream=1)
        self.step_parts = self.paused = self.marks = None
        self.cache.clear()
        if self.latch_on is not None: # Every latch is off at the start
            self.latch_on[:] = 0
        key = self.start_key()
        if key is not None and key == self.start_held: # As the last start: see start_key()
            self.y = self.start_y.copy()
            self.count_stocks()
        else:
            self.y = np.zeros((self.n_comps, self.n_groups))
            self.init_post()
            self.start_held, self.start_y = key, None if key is None else self.y.copy()
        for name,info in self.outcomes.items():
            info.update(now=0.0, n=0.0, total=0.0)
            info.kernel = self.delay_kernel(self.graph.outcomes[name].delay) # With the delay's value now (e.g. as fitted)
            info.pending = np.zeros((len(info.kernel) + 1, self.n_groups))
            if info.stay is not None:
                info.leaving[:] = 0
        return

    def modifier_amounts(self):
        """ The amount of each modifier (or efficacy of each product), as its fingerprint, to tell when one is given a new value (see `start_key()` and `par_values()`) """
        return [fingerprint(m.efficacy if isinstance(m, ss.products.Effect) else m.amount) for mods in self.sim.modifiers.values() for m in mods]

    def start_key(self):
        """
        What the compartments at the start and the branches depend on, or None if that cannot be told: while it is the same, a
        restart takes them as they were, and a sweep of a value that they do not read (e.g. a rate) need not work them out again
        """
        if self.start_deps is None:
            self.start_deps = self.find_start_deps()
        if self.start_deps is False:
            return None
        amounts = self.modifier_amounts()
        return [amounts, *[fingerprint(p.raw) for p in self.start_deps]]

    def find_start_deps(self):
        """ The parameters read by the start and the branches (see `start_key()`), or False if something else can change them, or doing it has an effect of its own """
        graph = self.graph
        plain = [track for tracks in self.tracks.values() for track in tracks]
        if self.joint is not None or self.triggers or self.sim.contact_rates.register is not None or self.mod.burnin_plan(self) is not None or self.branch_adjust or self.graph.equilibrium or self.graph.init_fn is not None:
            return False
        if any(getattr(track, 'apart', False) or getattr(track, 'trigger', False) or getattr(track.tr, '_who_now', None) is not None for track in plain):
            return False
        if any(kind == 'branch' for name,kind,*rest in self.sim.modifiers):
            return False
        found = []
        def walk(obj): # Whether everything in a value is a number or a parameter
            if isinstance(obj, ss.par):
                found.append(obj)
                return not isinstance(obj.raw, (ss.internals.expressions.Expr, ss.Dist, ss.internals.parameters.TimeValue, ss.by)) and not callable(obj.raw)
            elif isinstance(obj, ss.internals.expressions.Expr):
                return all(isinstance(leaf, ss.par) and walk(leaf) for leaf in obj.leaves)
            elif isinstance(obj, (list, tuple)):
                return all(walk(val) for val in obj)
            elif isinstance(obj, ss.by):
                return not obj.varies and walk(list(obj.items))
            return obj is None or isinstance(obj, (float, int, np.number, np.ndarray))
        values = [track.p for track in plain]
        values += [val for tr in graph.transitions.values() for val in [tr.p, tr.p_stay, tr.p_die]]
        values += [val for state in graph.states.values() for val in [state.init, state.init_n]] + [graph.init_prev]
        return found if all(walk(val) for val in values) else False

    def restart_movement(self):
        """
        Put the movement between places, worked out again from new values of its parameters (see `ss.geo.Mobility.fitted()`), into the program, as a restart with them needs (see `ss.Sim.restart()`); False if the new values move people between places the old ones did not, so the sim must be built again

        The program keeps its entries, which the new values fill (one that becomes 0 stays as an
        entry of 0), so a compiled run and the gradients' check that the layout is the same both hold.
        """
        mixing = self.sim.contact_rates
        def onto(new, rows, cols):
            """ The entries of a new sparse matrix at the old one's, or None if it has others """
            vals = np.asarray(new[rows, cols], dtype=float).ravel() if len(rows) else np.zeros(0)
            return vals if np.count_nonzero(vals) == np.count_nonzero(new.data) else None
        p = self.program
        moving = mixing.varying_amount() is not None
        if p is not None and mixing.frac is not None:
            vals = onto(mixing.frac, p.sh_pair[0], p.sh_pair[1])
            if vals is None:
                return False
            p.sh_val[:] = vals
            if moving: # Worked out by the kernels from its amount, a row of consts: see make_program()
                base = onto(mixing.base, p.sh_pair[0], p.sh_pair[1])
                if base is None:
                    return False
                p.sh_base[:] = base
        for mover in self.movers:
            if mover.places is not None:
                src, dst, step = mover.places
                coords = self.sim.groups.group_coords[:, mixing.space]
                new = self.mover_matrix(src, src + (dst - coords[src])*step, (mixing.migration_at(1.0) if mover.scaled else mixing.migration)[coords[src], dst])
                old = mover.matrix
                vals = onto(new, np.repeat(np.arange(old.shape[0]), np.diff(old.indptr)), old.indices)
                if vals is None:
                    return False
                mover.matrix = old.copy()
                mover.matrix.data = vals
        return True

    @staticmethod
    def at_home(frac):
        """ Whether a time fraction between places (a sparse array) keeps everyone at home, as `np.allclose(frac, np.eye(P))` would say, without forming either """
        coo = frac.tocoo()
        diag = coo.row == coo.col
        home = np.zeros(frac.shape[0])
        home[coo.row[diag]] = coo.data[diag]
        return bool(np.all(np.abs(coo.data[~diag]) <= 1e-8) and np.all(np.abs(home - 1) <= 1e-8 + 1e-5))

    @staticmethod
    def round_preserving(y, total=None):
        """ Round to whole numbers, keeping the total (or making it the whole number `total`) """
        out = np.floor(y)
        extra = int(round((y.sum() if total is None else total) - out.sum()))
        if extra > 0:
            order = np.argsort((out - y).ravel(), kind='stable')[:extra] # Largest remainders first
            out.ravel()[order] += 1
        return out

    @property
    def integer(self):
        return self.solver.integer

    @property
    def owner(self):
        """ What holds the people and the program that runs them: this engine, or the joint states its disease is tracked jointly in (see `ss.solvers.JointStates`), whose program steps them all """
        return self if self.joint is None else self.joint

    @property
    def engines(self):
        """ The engines whose people its program holds, as joint states': this one """
        return [self]

    def flows_of(self, flows):
        """ The flows of each engine its program holds, as joint states': this one's """
        return [flows]

    #%% The context used to evaluate expressions

    def count(self, states, total=True):
        out = 0
        for state in states:
            out = out + self.y[self.state_comps[state.name]].sum(axis=0)
        return out.sum() if total else out

    def set_count(self, state, value):
        """ Set the number in a state, keeping its split between groups and sub-compartments """
        inds = self.state_comps[state.name]
        current = self.y[inds]
        total = current.sum()
        if total > 0:
            self.y[inds] = current*(value/total)
        else:
            self.y[inds[0]] = value*self.state_split[state.name]
        return

    def n_people(self, total=True):
        out = self.y[self.people_comps].sum(axis=0) if self.held_n is None else self.held_n # Held while the next-generation matrix is worked out at a given state
        return out.sum() if total else out

    def local_count(self, states):
        """ The number in some states as a rate reads it: of people, in the same place; of a count that is not people, at each group's own level of the count's dimensions (mosquitoes in the same village), where the count is kept """
        mixing = self.sim.contact_rates
        kept = [state for state in states if not state.people and self.applies[state.name].any()] # A count with no dimensions is the same everywhere
        rest = [state for state in states if all(state is not s for s in kept)]
        out = sum((self.count([state], total=False)[self.collapse[state.name]] for state in kept), 0.0)
        if rest:
            out = out + (self.count(rest) if mixing.space is None else np.bincount(mixing.places, weights=self.count(rest, total=False))[mixing.places])
        return out

    def level_counts(self, expr):
        """
        For the kernels, which read a count in each place: a count of states that are not people that have dimensions of their own besides the places
        (mosquitoes by village), read at each group's own level of them (see `local_count()`); made once (see `at_levels()`)
        """
        key = ('levels', id(expr))
        if key not in self.foreign_pars:
            rest = [state for state in expr.states if not self.own_dims(state)]
            terms = [ss.internals.expressions.Count(rest)] if rest else []
            terms += [self.at_levels(state, self.own_dims(state)) for state in expr.states if self.own_dims(state)]
            out = sum(terms[1:], terms[0])
            self.foreign_pars[key] = out if expr.kind == 'n' else out/ss.internals.expressions.Count(self.graph.people_states)
        return self.foreign_pars[key]

    def at_levels(self, states, dims):
        """
        The number in some states read at each group's own level of some dimensions: if they are all the sim's besides the places, in the group itself;
        else as the sum over their levels of an indicator of the level times the count weighted by it, `Σ_l [at l]·([at l]*W).n`, added in pairs,
        so the expression is about log2(levels) deep (but its cost grows as the square of the levels)
        """
        groups = self.sim.groups
        if all(d in dims for d,strat in enumerate(groups.strats) if strat.kind != 'space'): # Each group is a level of its own
            return ss.internals.expressions.Count(sc.tolist(states), kind='group')
        names = [groups.strats[d].name for d in dims]
        shape = [groups.strats[d].n for d in dims]
        terms = []
        for level in np.ndindex(*shape):
            onehot = np.zeros(shape)
            onehot[level] = 1
            at = ss.par.inline(ss.by(onehot, dims=names), name=f'level {sc.strjoin(level)} of {sc.strjoin(names)}')
            terms.append(at*ss.internals.expressions.Count(sc.tolist(states), weights={state:at for state in sc.tolist(states)}))
        while len(terms) > 1:
            terms = [terms[i] + terms[i+1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
        return terms[0]

    def counts_at(self, expr, dims):
        """ A rate of an inflow into a count with dimensions of its own, with each count of people in it read at the inflow's level of those dimensions (shedding by the infected in each village), not over everyone """
        def fn(e):
            if not isinstance(e, ss.internals.expressions.Count) or e.weighted or e.kind == 'total' or not all(state.people for state in e.states):
                return e
            along = [d for d in dims if any(self.applies[state.name][d] for state in e.states)]
            if not along:
                return e
            n = self.at_levels(e.states, along)
            return n if e.kind == 'n' else n/self.at_levels(self.graph.people_states, along)
        return ss.internals.expressions.transform(expr, fn)

    def eval(self, expr):
        """ An expression's value: from the tape, if it is on it (see `init_tape()`), else worked out here """
        if self.tape is None or self.tape.met is not self.met_counts(): # Made again once the contact matrices are known, which take some counts off it
            self.init_tape()
        if id(expr) in self.tape.roots and self._routes is None and self._route is None and 'series' not in self.cache and self.checking: # Not for the values of every step at once (see tables()), nor while traced (see xp)
            return self.tape_values()[id(expr)]
        return ss.internals.expressions.evaluate(expr, self)

    def init_tape(self):
        """
        Put the expressions that are worked out once a step for every group alike (the branch probabilities, and the rates
        of the flows other than infection) on a tape that the kernels work out in one call (see `ss.solvers.numba.compartmental.evaluate()`)

        Each part is on the tape once, however many expressions it is in: the same parameter, the same number, a count of the
        same states, or the same operation on the same parts. This matters for an imported model, whose expressions can share
        large parts (an Atomica model's parameter functions, which it writes out where they are used). An expression with a
        part the tape does not have (exposure, a condition, another disease's states, a function of the sim, ...) is left to
        `ss.internals.expressions.evaluate()`.
        """
        E = ss.internals.expressions
        kn = ss.solvers.numba.compartmental
        ops, a, b = [], [], []
        entries = dict() # The position of each entry, by what it is made of
        pars = dict() # The parameters, by their key: (row, the parameter, whether its value is fixed)
        sets = dict() # The sets of states counted
        known = dict() # The key of each part seen, by id (or None if it is not on the tape); the parts are held below, so no id is reused
        met = self.met_counts()

        def key(e):
            """ What a part is made of, as a key, adding it and its parts to the tape; None if it cannot be on it """
            k = known.get(id(e), False)
            if k is not False:
                return k
            k = None
            if isinstance(e, E.BinOp):
                ka, kb = key(e.a), key(e.b)
                if ka is not None and kb is not None:
                    k = entry((e.op, ka, kb), kn.opcodes[e.op], entries[ka], entries[kb])
            elif isinstance(e, E.Func) and e.fn is None and e.name in E.Func.lowered: # E.g. expit(x) as 1/(1 + exp(-x)), as evaluate() works it out
                k = key(e.lower())
            elif isinstance(e, E.Func) and e.fn is None and e.name in kn.opcodes:
                ks = [key(arg) for arg in e.args]
                unary = kn.opcodes[e.name] >= kn.EXP
                if None not in ks and len(ks) == (1 if unary else 2):
                    k = entry((e.name, *ks), kn.opcodes[e.name], *[entries[k] for k in ks])
            elif isinstance(e, ss.par):
                raw = e.raw
                fixed = e.literal and sc.isnumber(raw)
                varies = isinstance(raw, (E.Expr, dict, ss.peract)) or (callable(raw) and not isinstance(raw, (ss.internals.parameters.TimeValue, ss.Dist, ss.by)))
                if not varies:
                    pk = ('number', repr(float(raw))) if fixed else ('par', id(e)) # The same number, wherever it is written
                    pars.setdefault(pk, (len(pars), e, fixed))
                    k = entry(pk, kn.CONST, pars[pk][0])
            elif isinstance(e, E.Count) and e.kind != 'group' and not e.weighted and not e.trans and not self.split_states(e.states)[1] and id(e) not in met and not any(self.own_dims(state) for state in e.states): # Read in each place (see level_counts())
                names = tuple(state.name for state in e.states)
                sets.setdefault(names, len(sets))
                k = entry(('count', e.kind, names), dict(n=kn.COUNT, total=kn.TOTAL, frac=kn.FRAC)[e.kind], sets[names])
            known[id(e)] = k
            held.append(e)
            return k

        def entry(k, op, x, y=-1):
            if k not in entries:
                entries[k] = len(ops)
                ops.append(op)
                a.append(x)
                b.append(y)
            return k

        held = []
        roots = dict()
        exprs = [p for tr in self.graph.transitions.values() for p in sc.tolist(tr.p) + [tr.p_stay, tr.p_die] if p is not None]
        exprs += [flow.expr for flow in self.flows if flow.expr is not None and flow.kind != 'contact']
        if self.joint is None: # Diseases tracked jointly count their states together
            for expr in exprs:
                k = key(expr)
                if k is not None:
                    roots[id(expr)] = entries[k]
        mixing = self.sim.contact_rates
        ng = self.n_groups
        states = [names for names in sets]
        comps = [self.state_comps[name] for names in states for name in names]
        consts = np.zeros((len(pars), ng))
        for row,p,fixed in pars.values():
            if fixed:
                consts[row] = float(p.raw)
        self.tape = sc.obj(
            roots  = roots, # The position of each expression on the tape, by its id
            held   = held,
            met    = met, # The counts the contact matrices act on, which are not on it
            pars   = [(row, p) for row,p,fixed in pars.values() if not fixed], # Those worked out each step
            consts = consts,
            out    = np.zeros((len(ops), ng)),
            grouped = np.zeros(len(ops), dtype=bool),
            prog   = kn.Tape(
                ops           = kn.check_ops(ops) if ops else np.zeros(0, dtype=int),
                a             = np.array(a, dtype=int),
                b             = np.array(b, dtype=int),
                const_grouped = np.zeros(len(pars), dtype=bool),
                set_starts    = np.cumsum([0] + [len(names) for names in states]),
                state_starts  = np.cumsum([0] + [len(c) for c in comps]),
                state_comps   = np.array([i for c in comps for i in c], dtype=int),
                places        = np.array(mixing.places, dtype=int) if mixing.space is not None else np.zeros(ng, dtype=int),
                n_places      = max(mixing.places) + 1 if mixing.space is not None else 1,
                local         = mixing.space is not None,
                people        = np.array(self.people_comps, dtype=int),
                has_frac      = kn.FRAC in ops,
            ),
        )
        return

    def tape_values(self):
        """ The value of each expression on the tape, worked out once a step (or again, whenever the values it uses can have changed, as the engine's other cached values are) """
        key = ('tape', id(self.y))
        if key not in self.cache:
            t = self.tape
            ng = self.n_groups
            for row,p in t.pars:
                val = np.asarray(self.value(p), dtype=float)
                t.prog.const_grouped[row] = val.ndim > 0
                t.consts[row] = val
            ss.solvers.backends.compiling.choose().evaluate(self.y, t.prog, t.consts, t.out, t.grouped)
            self.cache[key] = {i:(t.out[j].copy() if t.grouped[j] else float(t.out[j, 0])) for i,j in t.roots.items()}
        return self.cache[key]

    def reduce(self, value, state=None, what=None):
        """ A modified value is a scalar or one value per group (and per step, for a series over the steps); if it differs by state (the second-last axis), the value for the state it is used for """
        if np.ndim(value) >= 2:
            if value.shape[-2] == 1 or np.all(value == value[..., :1, :]):
                return value[..., 0, :]
            elif state is None or not state.people:
                raise ss.CapabilityError(f'a modifier of "{what}" has a condition on the state people are in, which cannot run with solver="{self.solver}" for a quantity that is not tied to one state.\n'
                                         f'     Run with solver="abm".')
            return value[..., self.selector.states.index(state.name), :]
        return value

    def state_counts(self):
        """ The number of people in each state (rows) and group (columns) """
        if not isinstance(self.y, np.ndarray): # A view of the compartments of diseases tracked jointly (see ss.solvers.Joint)
            return np.array([self.y[self.state_comps[name]].sum(axis=0) for name in self.selector.states]).reshape(self.selector.shape)
        key = (id(self.state_comps), len(self.y))
        if self._counts_key != key: # Which compartments each state sums, as a matrix, made again if the layout changes
            mat = np.zeros((len(self.selector.states), len(self.y)))
            for i,name in enumerate(self.selector.states):
                mat[i, self.state_comps[name]] = 1
            self._counts_key, self._counts_mat = key, mat
        return (self._counts_mat @ self.y.reshape(len(self.y), -1)).reshape(self.selector.shape) # As np.tensordot(axes=1), which is slow for small arrays

    def take(self, y, frac):
        """ Some of the people in a compartment: a fraction, or a draw where the solver keeps whole numbers """
        frac = np.clip(frac, 0, 1)
        return self.rng.binomial(y.astype(int), frac).astype(float) if self.integer else y*frac

    def whole_people(self, sel, N=None):
        """ The number of people selected (a fraction of each state and group, of `N`, the people in each), as whole people where the solver keeps whole numbers (rounded at random where they are not whole already) """
        c = sel*(self.state_counts() if N is None else N)
        if not self.integer:
            return c
        c = np.where(np.isclose(c, np.round(c)), np.round(c), c)
        return np.floor(c + self.rng.random(c.shape))

    def split(self, sel, probs):
        """ Those selected, split between some outcomes with the chance of each (summing to 1): those fractions of them, or, where the solver keeps whole numbers, whole people drawn """
        if not self.integer:
            return [sel*p for p in probs]
        N = self.state_counts()
        left, rest, out = self.whole_people(sel, N), 1.0, []
        for p in probs[:-1]:
            k = self.rng.binomial(left.astype(np.int64), np.clip(np.divide(p, rest, out=np.zeros(np.broadcast_shapes(np.shape(p), np.shape(rest))), where=np.asarray(rest)>0), 0, 1))
            out.append(frac_of(k, N))
            left, rest = left - k, rest - p
        return out + [frac_of(left, N)]

    def whole_moves(self, chosen, names, N=None):
        """ The number to move from each compartment of some states (`given=` of `move_states()` and `shift()`): where the solver keeps whole numbers, the whole people chosen in each state and group (of `N`, the people in each), drawn at random from its compartments (tier by tier: see `tiers()`); else None """
        if not self.integer:
            return None
        N = self.state_counts() if N is None else N
        given = {}
        for name in names:
            s = self.selector.states.index(name)
            k = np.round(chosen[s]*N[s]).astype(np.int64)
            for comps in self.tiers(name):
                have = np.round(self.y[comps]).astype(np.int64)
                left = have.sum(axis=0)
                k_tier = np.minimum(k, left)
                k = k - k_tier
                out = np.zeros(have.shape)
                for i in range(len(comps) - 1): # A multivariate hypergeometric draw in every group at once, one compartment at a time
                    left -= have[i]
                    out[i] = self.rng.hypergeometric(have[i], left, k_tier)
                    k_tier = k_tier - out[i].astype(np.int64)
                out[-1] = k_tier
                given.update(zip(comps, out))
        return given

    def tiers(self, name):
        """
        The compartments of a state, in tiers by how far into the state their people are (the fewest moves within it from a compartment
        that people enter it by): with `newest` set, a selection that is a fraction of the state takes the people in the first tier
        first, then the next, as the people a transition just moved are those who have been in the state least (e.g. the first slot
        of a fixed delay, or the first Erlang stages); otherwise all its compartments are one tier, each giving the same fraction
        """
        if not self.newest:
            return [self.state_comps[name]]
        if self._tiers is None or self._tiers[0] is not self.comps:
            nxt = {c:[] for c in range(len(self.comps))} # The moves within each state: to the next stage, or the next slot of a conveyor
            for flow in self.flows:
                if flow.to is not None and flow.src is not None and self.comps[flow.to].state is self.comps[flow.src].state:
                    nxt[flow.src].append(flow.to)
            for cv in self.conveyors:
                for a,b in zip(cv.slots[:-1], cv.slots[1:]):
                    nxt[a].append(b)
            reached = {b for to in nxt.values() for b in to}
            depth = {c:0 for c in nxt if c not in reached} # Entered only from outside the state
            front = list(depth)
            while front: # Breadth first, so each is at its fewest moves
                new = []
                for a in front:
                    for b in nxt[a]:
                        if b not in depth:
                            depth[b] = depth[a] + 1
                            new.append(b)
                front = new
            tiers = {}
            for state,comps in self.state_comps.items():
                levels = sorted({depth.get(c, 0) for c in comps})
                tiers[state] = [[c for c in comps if depth.get(c, 0) == lev] for lev in levels]
            self._tiers = (self.comps, tiers)
        return self._tiers[1][name]

    def comp_fracs(self, name, frac, y):
        """ The fraction to take of each compartment of a state (of `y`, by compartment and group), for a selection that is a fraction of the people in the state in each group (`frac`): tier by tier (see `tiers()`) """
        tiers = self.tiers(name)
        if len(tiers) == 1:
            return dict.fromkeys(tiers[0], frac)
        want = frac*y[self.state_comps[name]].sum(axis=0)
        out = {}
        for comps in tiers:
            have = y[comps].sum(axis=0)
            take = np.minimum(want, have)
            out.update(dict.fromkeys(comps, frac_of(take, have)))
            want = want - take
        return out

    def targets(self, changes):
        """ The group that each group's people move to when their level in some dimensions is changed (`{dimension index: level}`) """
        sim = self.sim
        out = np.arange(self.n_groups)
        for d,level in changes.items():
            coords = sim.groups.group_coords[:, d]
            level = sim.groups.strats[d].target(level)[coords] # A level, or a counter's ('+', amount)
            out = out + (level - coords)*int(sim.groups.group_mults[d])
        return sim.groups.folded(out)

    def shift(self, frac, changes, given=None):
        """
        Move a fraction of the people in each state and group to another group, without changing their state

        Args:
            frac (arr): the fraction to move, states by groups
            changes (dict): the level to move them to, for each dimension that changes
            given (dict): the number to move from each compartment instead, by group (see `ss.solvers.CompartmentalDelivery.whole_moves()`)
        """
        target = self.targets(changes)
        moving = target != np.arange(self.n_groups)
        moved = np.zeros(self.n_groups)
        for s,name in enumerate(self.selector.states):
            fracs = self.comp_fracs(name, frac[s], self.y) if given is None else None
            for comp in self.state_comps[name]:
                y = self.y[comp] # A copy, for an engine whose compartments are a view (see ss.solvers.Joint)
                n = (self.take(y, fracs[comp]) if given is None else given[comp])*moving
                self.carry_marks(comp, y, n, target)
                y -= n
                np.add.at(y, target, n)
                self.y[comp] = y
                moved += n
        return moved

    def force(self, frac, tr, dst, srcs=None, y=None, given=None, strain=None):
        """ Move a fraction of the people in each state a transition leaves from (or in `srcs`), and each group, to a state, counted in the transition's flow if there is one (as when a treatment cures); a synchronized flow moves other modules' coordinates too; with `y`, of those people (by compartment and group) rather than the engine's; with `given`, the number from each compartment; with `strain`, infected with that strain (see `move_states()`) """
        syn = self.syncs_of(tr, dst.name) if tr is not None else []
        total, recorded = self.move_states(frac, tr.source if srcs is None else srcs, dst, syn=syn, y=y, move=self.moves(tr) if tr is not None else None, given=given, strain=strain) # With its change of level
        if tr is None:
            return total
        self.flowcounts[tr.name] += recorded.sum()
        self.forced[tr.name] = self.forced.get(tr.name, 0) + recorded
        if syn:
            self.pass_syncs({sy.row:recorded*sy.mask for sy in syn})
        return recorded

    def move_states(self, frac, srcs, dst, syn=None, y=None, move=None, given=None, strain=None):
        """ Move a fraction of the people in each of some states, and each group, to a state: along a transition (see `force()`), or along none, as a one-off move (`ss.vaccinate(S >> V)`); with `syn` (synchronized flows), also returns the moves in this module's own groups; with `y`, of those people rather than the engine's; with `given`, the number to move from each compartment instead (see `move_some()`); with `strain`, a new infection with that strain, recorded as the flow of each strain is """
        own = y is None # Of the engine's own people; a fraction of people of their own (as `force_part()` treats) is the same of each compartment
        y = self.y if y is None else y
        total = np.zeros(self.n_groups)
        recorded = np.zeros(self.n_groups)
        entry = self.entry[dst.name][0]
        for state in srcs:
            if not state.people:
                continue
            s = self.selector.states.index(state.name)
            base = self.dim_map(state.name, dst.name, strain=strain, move=move)
            dim_map = self.synced(base, syn) if syn else base
            rec = base if strain is None else self.dim_map(state.name, state.name, strain, record=True)
            fracs = self.comp_fracs(state.name, frac[s], y) if own and given is None else dict.fromkeys(self.state_comps[state.name], frac[s])
            for comp in self.state_comps[state.name]:
                n = self.take(y[comp], fracs[comp]) if given is None else given[comp]
                if own:
                    self.carry_marks(comp, y[comp], n)
                y[comp] -= n
                total += n if dim_map is None else n @ dim_map
                recorded += n if rec is None else n @ rec # In this module's own groups, before the others' coordinates move
        if self.integer and len(entry) > 1: # Whole people, split at random between the branches of the destination
            left, rest = total.copy(), 1.0
            for ind,w in entry[:-1]:
                k = self.rng.binomial(left.astype(int), np.clip(w/rest, 0, 1))
                y[ind] += k
                left, rest = left - k, rest - w
            y[entry[-1][0]] += left
        else:
            y = self.arrive(dst.name, total, y)
        return (total, recorded) if syn is not None else total

    def move_some(self, srcs, dst, p=None, n=None, where=None, outside=None):
        """
        A one-off move from code (`ss.move()`): a fraction `p` of the people in some states (or `n` of them, exactly where the solver keeps
        whole people; of those for whom `where` holds) to a state, or to and from outside the model (`dst` or `srcs` empty, and for
        people, `outside`: 'dead' and 'outside', or 'unborn' and 'outside'), which the other diseases follow (see `others_follow()`);
        returns the number moved
        """
        comps = [comp for state in srcs for comp in self.state_comps[state.name]]
        sel = 1.0 if where is None else np.broadcast_to(np.asarray(self.selector.select(where), dtype=float), self.selector.shape) # The fraction of each state and group for whom it holds
        have = self.y[comps]
        if where is not None:
            have = have*np.array([sel[self.selector.states.index(state.name)] for state in srcs for _ in self.state_comps[state.name]])
        total = have.sum()
        if n is not None:
            p = min(n/total, 1.0) if total > 0 else 0.0
        if not (srcs[0] if srcs else dst).people: # A count: an exact fraction, as its flows are
            moved = have*p if srcs else n*self.state_split[dst.name]
            for comp,amount in zip(comps, moved):
                self.y[comp] -= amount
            if dst is not None:
                self.y = self.arrive(dst.name, moved.sum(axis=0) if srcs else moved, self.y)
            return float(moved.sum())
        if not srcs: # People added: born or arriving, placed as declared births and arrivals are
            split = (self.inflow_splits if outside == 'unborn' else self.state_split)[dst.name]
            added = n*split
            if self.integer: # Whole people, rounded at random
                k = int(n) + int(self.rng.random() < n - int(n))
                added = self.rng.multinomial(k, split/split.sum()).astype(float) if split.sum() > 0 else 0*split
            self.y = self.arrive(dst.name, added, self.y)
            self.others_follow(added, added=True)
            return float(added.sum())
        given = None
        if n is not None and self.integer: # Exactly n whole people, chosen at random from those there
            draw = self.rng.multivariate_hypergeometric(np.round(have).astype(np.int64).ravel(), int(min(round(n), round(total))))
            given = dict(zip(comps, draw.reshape(have.shape).astype(float)))
        frac = np.full(self.selector.shape, float(p)) if np.ndim(p) == 0 else np.broadcast_to(p, self.selector.shape)
        if dst is None:
            return float(self.remove_people(frac*sel, srcs, given=given).sum())
        return float(self.move_states(frac*sel, srcs, dst, given=given).sum())

    def remove_people(self, frac, srcs, given=None):
        """ Take a fraction of the people in each of some states and groups (or `given`, the number from each compartment) out of the model, and the same people out of the other diseases (see `others_follow()`); returns the number by group """
        removed = np.zeros(self.n_groups)
        for state in srcs:
            s = self.selector.states.index(state.name)
            fracs = self.comp_fracs(state.name, frac[s], self.y) if given is None else None
            for comp in self.state_comps[state.name]:
                n = self.take(self.y[comp], fracs[comp]) if given is None else given[comp]
                self.carry_marks(comp, self.y[comp], n)
                self.y[comp] = self.y[comp] - n
                removed += n
        self.others_follow(removed)
        return removed

    def others_follow(self, change, added=False):
        """
        Have the other diseases lose (or with `added`, gain) the people this one lost or gained from code (`ss.move()` to or from
        outside the model), by group, so that every disease has the same people. Diseases tracked jointly with this one (see
        `ss.solvers.JointStates`) have them already. A disease run apart loses them from its states in proportion, in each group, as it
        has them, which is exact on average: it runs apart since its states do not depend on this one's, so within a group, which of
        its states someone is in does not depend on which of this one's they are in. People added are in its first state, as at birth.
        """
        sim = self.sim
        others = [mod.engine for mod in sim.declared if mod.engine is not self and getattr(mod.engine, 'people_comps', None)]
        others = [engine for engine in others if self.joint is None or engine.joint is not self.joint]
        if not others:
            return
        if sim.joint_states: # Groups that include the states of other diseases, which this one's people are not counted by
            raise ss.CapabilityError(f'"{self.mod.name}" adds or removes people from code (ss.move() to or from outside the model), and the states of {sc.strjoin(n for c in sim.joint_states for n in c.names)} are tracked jointly apart from it, which a compartmental run cannot follow yet.\n'
                                     f'     Declare the arrivals or departures instead, e.g. imports=ss.immigration(I, n=5), or I >> ss.dead @ rate.')
        for engine in others:
            if added:
                engine.y = engine.arrive(engine.graph.default_state.name, change, engine.y)
                continue
            comps = engine.people_comps
            have = np.array([engine.y[c] for c in comps])
            total = have.sum(axis=0)
            if engine.integer: # Whole people, chosen at random from those there
                out = np.zeros_like(have)
                for g in np.flatnonzero(change > 0):
                    out[:, g] = engine.rng.multivariate_hypergeometric(have[:, g].astype(np.int64), int(min(round(change[g]), total[g])))
            else:
                out = have*np.divide(change, total, out=np.zeros_like(total), where=total>0)
            for c,amount in zip(comps, out):
                engine.y[c] = engine.y[c] - amount
        return

    def move_frac(self, tr, frac, srcs):
        """ Move a fraction of each state and group (within the sources `srcs`) along a triggered transition: with p=, that fraction of them; with several destinations, split between them """
        ps = self.branch_probs(tr) if tr._split else [self.selector.per_person(tr.p[0]) if tr.p else 1.0]
        N = self.state_counts()
        if self.integer: # Whole people, split between the destinations (and, with p=, staying), and exactly those moved
            for dst,part in zip(tr.dest, self.split(frac, ps + [1 - sum(ps)])):
                cur = self.state_counts()
                now = frac_of(part*N, cur)
                self.force(now, tr, dst, srcs=srcs, given=self.whole_moves(now, [s.name for s in srcs], cur))
            return
        for dst,p in zip(tr.dest, ps): # Each as a fraction of those still in the source
            cur = self.state_counts()
            self.force(np.clip(np.divide(frac*p*N, cur, out=np.zeros_like(cur), where=cur>0), 0, 1), tr, dst, srcs=srcs)
        return

    def step_triggers(self):
        """
        The transitions moved by an event of this module (`when=` one of its transitions), at the end of each step: the fraction of each
        source state and group the step's event happened to moves then, as a delivery's people do (triggers on conditions are
        passed straight through instead: see `update_targets()` and `sweep_triggers()`)
        """
        for tr in self.event_triggers:
            srcs = [s for s in tr.source if s.people]
            frac = np.asarray(self.selector.select(tr._trigger.x), dtype=float)*self.selector.in_states([s.name for s in srcs])
            if tr._who_now is not None and tr._who_now is not tr._trigger.x:
                frac = frac*self.selector.select(tr._who_now)
            if frac.any(): # The people the event just moved, who have been in their state least (see tiers())
                self.newest = True
                try:
                    self.move_frac(tr, frac, srcs)
                finally:
                    self.newest = False
        return

    def event_frac(self, name, to=None, marked=True):
        """
        The people who went through a transition in the last step (or one of its branches, `to`), as a fraction of the state they are now in, by group;
        with `marked`, in the groups that deliveries have moved them to since, if a delivery is triggered by it (see `mark_events()`)
        """
        tr = self.graph.transitions[name]
        out = self.selector.nobody()
        flow = self.last_flows.get(name)
        key = (name, to)
        marks = self.marks[self.mark_keys.index(key)] if marked and self.marks is not None and key in self.mark_keys else None
        if flow is None and marks is None:
            return out
        for dst,p in zip(tr.dest, self.branch_probs(tr)):
            if dst.people and to in [None, dst.name]:
                n = self.count([dst], total=False)
                num = flow*p if marks is None else marks[self.state_comps[dst.name]].sum(axis=0)
                out[self.selector.states.index(dst.name)] = np.clip(np.divide(num, n, out=np.zeros(self.n_groups), where=n>0), 0, 1)
        return out

    def mark_events(self):
        """
        After a step: the people each event that a delivery is triggered by happened to (`marks`), by compartment and group, as the same share of
        each group of the state it moved them to; any move between groups or out of the state before the delivery reads them (by another delivery,
        in the kernels or here: see `carry_marks()`) takes them along, so the delivery finds them wherever they are, as agents are found
        """
        if self.mark_keys is None:
            keys = []
            for mod in self.sim.interventions():
                for cond in [getattr(mod, '_trigger', None), getattr(mod, '_who_now', None)]:
                    for leaf in ss.internals.conditions.event_leaves(cond):
                        if isinstance(leaf, ss.internals.conditions.Event) and leaf.kind in ['tr', 'to'] and ss.internals.conditions.modname(leaf.module) == self.mod.name and leaf.obj.name in self.graph.transitions:
                            keys.append((leaf.obj.name, leaf.dst_name if leaf.kind == 'to' else None))
            self.mark_keys = list(dict.fromkeys(keys))
        if not self.mark_keys:
            return
        self.marks = np.zeros((len(self.mark_keys), self.n_comps, self.n_groups))
        for i,(name,to) in enumerate(self.mark_keys):
            frac = self.event_frac(name, to, marked=False)
            for s,state in enumerate(self.selector.states):
                if frac[s].any():
                    comps = self.state_comps[state]
                    self.marks[i, comps] = self.y[comps]*frac[s]
        return

    def carry_marks(self, comp, have, n, target=None):
        """ The people events happened to (see `mark_events()`) move with the people of their compartment, the same share of each group: n of the `have` there, to the groups `target` (by group), or out of the state """
        if self.marks is None:
            return
        moved = self.marks[:, comp]*np.divide(n, have, out=np.zeros(self.n_groups), where=have > 0)
        self.marks[:, comp] -= moved
        if target is not None:
            for i in range(len(moved)):
                np.add.at(self.marks[i, comp], target, moved[i])
        return

    def stock(self, state):
        if self.n_groups > 1:
            self.stock_groups[state.name] = self.count([state], total=False)
        return self.count([state])

    def count_weighted(self, states, expr):
        """ A weighted count (`(ss.by(biting=w)*I).n`, `A.n_infectious`): the people in each state and group counted by the group's weight (and infectiousness), in the same place """
        out = 0.0
        for state in states:
            out = out + self.count([state], total=False)*self.weight(expr, state)
        mixing = self.sim.contact_rates
        out = np.broadcast_to(out, (self.n_groups,))
        if mixing.space is None:
            return float(out.sum())
        return np.bincount(mixing.places, weights=out)[mixing.places]

    def weight(self, expr, state):
        """ What each group's people in a state count as in a weighted count: their weight, times their infectiousness for `n_infectious` (as in `exposure()`) """
        coef = (expr.weights or {}).get(state)
        out = 1.0 if coef is None else np.asarray(self.eval(coef), dtype=float)
        if expr.trans:
            out = out*state.rel_trans*self.mult_raw('rel_trans', state=state)
        return out

    def count_matrices(self):
        return self.sim.contact_rates.count_terms()

    def met_count(self, states, expr):
        """ The number of people in some states met through the contact matrices, by group: as `exposure()`, on the number (each counted by its weight in a weighted count) rather than the fraction """
        mixing = self.sim.contact_rates
        mults = [self.contact_mult(term.name) for term in mixing.terms] if self.net_mods else None
        num = sum(self.count([state], total=False)*self.weight(expr, state) for state in states) if expr.weighted else self.count(states, total=False)
        return mixing.exposure(num, self.n_people(total=False), mults, counts=True)

    def held_frac(self, expr):
        """ The fraction holding a product (`itn.held_frac`): the fraction of the people in the same place who hold it, by what each level of holding it counts as (see `ss.internals.expressions.HeldFrac.level_weights()`) """
        sim = self.sim
        product = self.product_of(expr)
        weights = expr.level_weights(sim)
        level = sim.groups.group_coords[:, sim.groups.dim_index(product.dim)]
        n = self.n_people(total=False)
        num = n*weights[np.clip(level, 0, len(weights) - 1)]
        mixing = sim.contact_rates
        if mixing.space is None:
            return float(num.sum()/max(n.sum(), 1e-12))
        return (np.bincount(mixing.places, weights=num)/np.maximum(np.bincount(mixing.places, weights=n), 1e-12))[mixing.places]

    def exposure(self, state):
        """ Exposure to people in a state through the sim's mixing: the chance that a contact is with someone in that state """
        infectious = self.count([state], total=False)*state.rel_trans*self.mult_raw('rel_trans', state=state)
        if self._strain is not None and self.applies[state.name][self.strain]: # Only the people who carry this strain
            infectious = infectious*self.strain_weights[self.sim.groups.group_coords[:, self.strain], self._strain]
        mixing = self.sim.contact_rates
        mults = [self.contact_mult(term.name) for term in mixing.terms] if self.net_mods else None
        if self._routes is not None: # A beta for each route (for each source state, under the partner-change model)
            routes = self._routes[state.name] if isinstance(self._routes, dict) else self._routes
            mults = [beta*mult for beta,mult in zip(routes, mults or [1.0]*len(routes))]
        if self._rtr is not None: # Modifiers of the transmission on some routes
            mults = [r*mult for r,mult in zip(self.route_mults(*self._rtr), mults or [1.0]*len(mixing.terms))]
        return mixing.exposure(infectious, self.n_people(total=False), mults)

    def prop(self, cond):
        """ A property of people or a condition, in a rate (see `ss.internals.expressions.Prop`): its value for each group (for a condition, the fraction of the group it holds for; on states, of the people in the state the flow leaves) """
        out = np.asarray(cond.eval(self.selector), dtype=float)
        if out.ndim == 2 and out.shape[0] > 1: # By state
            src = self._src
            if src is None or src.name not in self.selector.states:
                raise ss.CapabilityError(f'the condition {cond} is on states, which in a compartmental run is known only for the people leaving a state by a rate; run with solver="abm"')
            out = out[self.selector.states.index(src.name)]
        return out[0] if out.ndim == 2 else out

    #%% Flows

    def call_uids(self, func, p=None):
        """ A function that takes uids, which a compartmental run does not have (see `Agents.call_uids()`) """
        name = getattr(func, '__name__', 'function')
        raise ss.CapabilityError(f'the function "{name}" cannot run with solver="{self.solver}": it takes uids, which exist only per agent; drop uids and give a value from the sim instead, e.g. ss.par(lambda sim: ss.perday(0.1))')

    def clock(self, clock):
        """ A clock, which a compartmental run does not keep (see `Agents.clock()`) """
        raise ss.CapabilityError(f'{clock} cannot run with solver="{self.solver}" yet: a clock is kept per agent, and its compartmental form (levels of elapsed time) is not built yet.\n'
                                 f'     As compartments, split the state at the time that matters, e.g. I1 >> I2 @ ss.constant(ss.days(5)), each with its own rates.')

    def mother(self, expr):
        """ `ss.mother(x)`, which needs agents (see `Agents.mother()`) """
        if expr.include_born:
            raise ss.CapabilityError(f'{expr} cannot run with solver="{self.solver}": it reads each agent\'s mother, and compartments do not know who anyone\'s mother is.\n'
                                     f'     Run with solver="abm", or leave the solver as "auto".')
        raise ss.CapabilityError(f'{expr} cannot run with solver="{self.solver}": the mother of an unborn person is kept per agent, and compartments have no fetuses.\n'
                                 f'     Run with solver="abm", or leave the solver as "auto".')

    def stay_comp(self, name, tr=None):
        """ The compartment of a state for people who stay in it with no exit of their own """
        comp = next((track.first for track in self.tracks[name] if getattr(track, 'stay', False)), None)
        if comp is None: # E.g. a split with ss.stay on a transmission, whose rate takes people out of S without one
            what = f'"{self.mod.name}.{tr.name}"' if tr is not None else f'a transition out of "{name}"'
            raise ss.CapabilityError(f'{what} sends some of those it moves back to "{name}" (ss.stay), which cannot run with solver="{self.solver}" for a transition at a rate; '
                                     f'give the share that moves in the rate instead, e.g. S >> I @ 0.6*rate for {{I: 0.6, ss.stay: None}}, or run with solver="abm"')
        return comp

    #%% Synchronized flows: a transition of another module triggered by one of this module's

    def init_syncs(self):
        """
        Synchronized flows: a transition of another module triggered by a transition of this one
        (`ss.on(a.tr)`, or a branch, `ss.on(a.tr.to(X))`). The two modules are tracked jointly (`ss.solvers.JointStates`),
        so this module's flow also carries the other's coordinate from the source of its transition to its destination,
        in the same flow: exact. Each has a row of its own after the transitions, which the flow credits, and which the
        other module records as its transition's flow (see `pass_syncs()`)
        """
        sim = self.sim
        self.syncs = []
        self._sync_maps = {}
        moved = {id(flow.tr) for flow in self.flows}
        for mod in sim.declared:
            for otr in (mod.graph.transitions.values() if mod is not self.mod else []):
                ev = synced_event(otr, sim, mod.name)
                if ev is None or ev.mod != self.mod.name:
                    continue
                tr = self.graph.transitions[ev.tr]
                where = f'"{mod.name}.{otr.name}" (triggered by {otr._trigger.x.label}) cannot run with solver="{sim.solver}"'
                if self.joint is None or mod.name not in self.joint.names:
                    raise ss.CapabilityError(f'{where}: "{mod.name}" and "{self.mod.name}" are not tracked jointly. Run with solver="abm".')
                if otr._who_now is not None:
                    raise ss.CapabilityError(f'{where} with who=: a synchronized flow moves everyone in its source. Put the condition in the source states, or run with solver="abm".')
                if id(tr) not in moved:
                    raise ss.CapabilityError(f'{where}: "{self.mod.name}.{tr.name}" moves people with no wait (passed through on entry), so it has no flow of its own to synchronize with. Run with solver="abm".')
                if not otr.dest or any(not st.people for st in otr.source + otr.dest):
                    raise ss.CapabilityError(f'{where}: a synchronized flow moves people between states of people (not to ss.dead or a count). '
                                             f'Give it a rate of its own instead, the same on average, e.g. {otr.source[0].name if otr.source else "X"} >> ss.dead @ beta*{self.mod.name}.I.frac, with who={self.mod.name}.{tr.source[0].name if tr.source else "S"}.')
                self.syncs.append(Bunch(tr=tr, to=ev.to, mod=mod, otr=otr, row=self.n_trans, S=None, mask=None, rec=None))
                self.n_trans += 1
                if self.integer and len(tr.dest) > 1: # Otherwise it is exact
                    ss.note(f'{mod.name}.{otr.name} is triggered by {otr._trigger.x.label}, a synchronized flow, which moves people in {mod.name} as {self.mod.name}.{tr.name} moves them; with solver="{sim.solver}" its count is drawn apart from the move, so agrees with it on average', sim=sim)
        return

    def syncs_of(self, tr, dst):
        """ The synchronized flows of a transition (to a destination), with their maps worked out """
        return [self.sync_maps(sy) for sy in self.syncs if sy.tr is tr and sy.to in [None, dst]]

    def sync_maps(self, sy):
        """
        For a synchronized flow: the map between groups that moves the other module's coordinate (its dimension in the
        joint) from the levels of its transition's source to those of its destination (entry, split by its branches),
        the fraction of each group that it moves, and where the flow is recorded in the other module's groups
        """
        if sy.S is not None:
            return sy
        sim = self.sim
        groups = sim.groups
        other = sy.mod.engine
        if not hasattr(other, 'entry'):
            other.update_targets()
        d, a = groups.dim_index(sy.mod.name), groups.dim_index(self.mod.name)
        strat = groups.strats[d]
        coords, mults = groups.group_coords, groups.group_mults
        ng = self.n_groups
        level = lambda ind: other.people_comps.index(ind)
        def scalar(w, what):
            w = np.broadcast_to(np.asarray(w, dtype=float), (ng,))
            if np.ptp(w) > 1e-12:
                raise ss.CapabilityError(f'"{sy.mod.name}.{sy.otr.name}" is triggered by {sy.otr._trigger.x.label}, and {what} differs between groups, which a synchronized flow cannot carry yet. Run with solver="abm".')
            return float(w[0])
        dst = sc.ddict(float) # Level of the other's dimension -> fraction, for people leaving the source
        ps = [scalar(p, 'its branch probability') for p in other.branch_probs(sy.otr)]
        for state,p in zip(sy.otr.dest, ps):
            comps, credits = other.entry[state.name]
            if credits:
                raise ss.CapabilityError(f'"{sy.mod.name}.{sy.otr.name}" is triggered by {sy.otr._trigger.x.label}, and its destination "{state.name}" is passed straight through, which a synchronized flow cannot carry yet. Run with solver="abm".')
            for ind,w in comps:
                dst[level(ind)] += p*scalar(w, 'where its destination is entered')
        stay = 1 - sum(ps)
        S = np.zeros((ng, ng))
        mask = np.zeros(ng)
        inside = np.zeros(ng, dtype=bool) # The groups whose people are in the other's source
        src = {l:(state.name, l) for state in sy.otr.source for l in strat.state_levels[state.name]}
        for g in range(ng):
            b = coords[g, d]
            if b not in src:
                S[g, g] = 1.0
                continue
            mask[g] = 1 - stay
            inside[g] = True
            for l,w in dst.items():
                S[g, g + (l - b)*int(mults[d])] += w
            if stay > 1e-12: # ss.stay: to the source state's compartment with no exit of its own
                held = [t for t in other.tracks[src[b][0]] if getattr(t, 'stay', False)]
                l = level(held[0].first) if held else b
                S[g, g + (l - b)*int(mults[d])] += stay
        own = sc.ddict(float) # This module's level after the move, where the other's flow is recorded
        for state,p in zip(sy.tr.dest, self.branch_probs(sy.tr)):
            if sy.to in [None, state.name]:
                for ind,w in self.entry[state.name][0]:
                    if ind in self.people_comps:
                        own[self.people_comps.index(ind)] += float(np.mean(p))*float(np.mean(w))
        total = sum(own.values()) or 1.0
        rec = [(g, groups.folded(g - coords[g, d]*int(mults[d]) + (l - coords[g, a])*int(mults[a])), w/total) for g in np.flatnonzero(mask) for l,w in own.items()] # From each of this module's groups to the other's
        sy.S, sy.mask, sy.inside = groups.fold_matrix(S), mask, inside
        sy.rec = tuple(np.array(v) for v in zip(*rec)) if rec else (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
        return sy

    def synced(self, dim_map, syn):
        """ The map of a flow along a transition that other modules' transitions are triggered by: its own, then moving their coordinates """
        if not syn:
            return dim_map
        key = (id(dim_map),) + tuple(sy.row for sy in syn)
        if key not in self._sync_maps:
            if len(syn) > 1 and not np.any(np.sum([sy.inside for sy in syn], axis=0) > 1): # From different sources (e.g. starting from N, restarting from L): each moves the people in its own source as they were, not those another has just moved
                eye = self.sim.groups.fold_matrix(np.eye(self.n_groups))
                both = eye + sum(sy.S - eye for sy in syn)
                out = both if dim_map is None else dim_map @ both
            else:
                out = dim_map
                for sy in syn:
                    out = sy.S if out is None else out @ sy.S
            self._sync_maps[key] = (dim_map, out) # The map is kept with it, so its id is not reused
        return self._sync_maps[key][1]

    @staticmethod
    def sync_rec(sy, val):
        """ A synchronized flow by this module's groups (the last axis), as the other module's """
        gi, gj, w = sy.rec
        out = np.zeros(val.shape)
        np.add.at(out.T, gj, (val[..., gi]*w).T)
        return out

    def pass_syncs(self, flows):
        """ After a step, or a move by an intervention: give each module whose transition is triggered by one of this one's the people its flow moved, as its transition's flow """
        for sy in self.syncs:
            if isinstance(flows, dict) and sy.row not in flows:
                continue
            val = np.asarray(flows[sy.row], dtype=float)
            if not val.any():
                continue
            val = self.sync_rec(sy, val)
            other = sy.mod.engine
            name = sy.otr.name
            if other.stepped == other.mod.ti: # It has taken its step already: add to what it recorded
                other.add_flow(name, val)
            else:
                other.flowcounts[name] += val.sum()
                other.forced[name] = other.forced.get(name, 0) + val
        return

    def init_triggers(self):
        """ Triggers (`ss.on()`): on states and strata, the compartments where they hold vanish; on time or counts, they are applied at each step """
        sim = self.sim
        self.triggers = [tr for tr in self.graph.transitions.values() if tr._trigger is not None and not tr._trigger.event and not tr._trigger.outcome]
        self.event_triggers = [tr for tr in self.graph.transitions.values() if tr._trigger is not None and tr._trigger.event and synced_event(tr, sim, self.mod.name) is None] # An event of this module: moved at the end of the step, see step_triggers()
        for tr in self.triggers:
            tr.static = ss.internals.conditions.is_static(tr._trigger.x, sim) and ss.internals.conditions.is_static(tr._who_now, sim)
            if tr.static:
                ss.note(f'{tr.name} is triggered by {tr._trigger}: arrivals where it holds go straight to {sc.strjoin(d.name for d in tr.dest)}; people who come to meet it by aging, a transfer, or another disease are moved at the next step', sim=sim)
        return

    def trigger_frac(self, tr):
        """ Where a trigger holds, as the fraction of each state (rows) and group (columns) it selects """
        sel = self.selector
        out = np.asarray(sel.select(tr._trigger.x), dtype=float)
        if tr._who_now is not None:
            out = out*np.asarray(sel.select(tr._who_now), dtype=float)
        return np.broadcast_to(out, (len(sel.states), self.n_groups))

    def trigger_mask(self, tr, name):
        """ The groups of a state where a trigger on states and strata holds (1) or not (0); 0 for one on time or counts, which is applied at each step instead: see sweep_triggers() """
        if not tr.static:
            return np.zeros(self.n_groups)
        return np.clip(self.trigger_frac(tr)[self.selector.states.index(name)], 0, 1)

    def sweep_triggers(self):
        """ At each step: move the people a trigger holds for who are still in its source (who arrived by aging, a transfer, or another disease's move, or for whom a condition on time or counts has come to hold) """
        for tr in self.triggers:
            frac = np.array(self.trigger_frac(tr))
            rows = [self.selector.states.index(s.name) for s in tr.source if s.people]
            keep = np.zeros(frac.shape[0], dtype=bool)
            keep[rows] = True
            frac = np.where(keep[:, None], frac, 0.0)
            if not np.any(frac > 0):
                continue
            rest = 1.0
            for dst,p in zip(tr.dest, self.branch_probs(tr)):
                p_dst = np.divide(p, rest, out=np.zeros(np.broadcast(p, rest).shape), where=np.asarray(rest) > 0)
                self.force(frac*p_dst, tr, dst)
                frac = frac*(1 - p_dst)
                rest = rest - p
        return

    def update_targets(self, pack=True):
        """ Work out where each flow's arrivals go; done once per step, since branch probabilities can change (and only worked out again if they have); and put them in the program, unless `pack=False` """
        probs = self.entry_probs()
        dests = sc.obj() # The probability of each destination of each transition, worked out once
        def dest_probs(tr):
            if tr.name not in dests:
                dests[tr.name] = self.branch_probs(tr)
            return dests[tr.name]
        if self.checking: # (Always worked out while traced)
            key = [np.asarray(p, dtype=float) for fracs in probs.values() for p in fracs] + [np.asarray(p, dtype=float) for tr in self.graph.transitions.values() if tr.dest is not None and tr._split for p in dest_probs(tr)]
            key = [(a.shape, a.tobytes()) for a in key] # Compared as bytes, which is much quicker than np.array_equal() for these small arrays
        else:
            key = None
        if key is not None and key == self._target_key:
            return
        self._target_key = key
        self.entry = sc.obj() # For each state: [(compartment, weight)] and [(transition index, weight, parent)], where a credit's parent is the one it is nested in (its index in the list), or -1
        for name in self.tracks:
            comps, credits = [], []
            self.enter(name, 1.0, comps, credits, probs, dest_probs)
            self.entry[name] = (comps, credits)
        for flow in self.flows:
            self.flow_targets(flow, dest_probs)
        if self.program and pack:
            weights = [item[1] for flow in self.flows for item in flow.targets + flow.credits]
            if self._landed or not self.checking or len(weights) != len(self._weights) or not all(np.array_equal(a, b) for a,b in zip(weights, self._weights)):
                self.pack_targets()
        return

    def entry_probs(self):
        """ For each state, the fraction of the people arriving in it who take each of its tracks (see `update_targets()`), with their branch probabilities and triggers """
        probs = sc.obj()
        for name,tracks in self.tracks.items():
            plain = [tr for tr in tracks if not getattr(tr, 'trigger', False)]
            apart = [track for track in plain if getattr(track, 'apart', False)]
            ps = self.apart_fracs(name, apart) if apart else [None if tr.p is None else self.eval(tr.p) for tr in plain]
            mults = self.where_mults([tr.tr for tr in plain], name, [self.branch_mult(tr.tr) for tr in plain]) # With each branch's who=: closed in the groups it does not hold in
            probs[name] = [self.cohort_mean(p) for p in self.branch_fracs([tr.tr for tr in plain], ps, mults)] # As the people of each group meet them, with aging by cohort
            if len(plain) < len(tracks): # Triggers on states and strata: in the groups where one holds, arrivals pass straight through (the compartments vanish)
                left = np.ones(self.n_groups)
                masks = []
                for track in tracks[len(plain):]:
                    mask = self.trigger_mask(track.tr, name)*left
                    masks.append(mask)
                    left = left - mask
                probs[name] = [p*left for p in probs[name]] + masks
        return probs

    def enter(self, name, weight, comps, credits, probs, dest_probs, path=(), parent=-1):
        """
        Where the people arriving in a state (`weight` of them) go (see `update_targets()`): the compartments they wait in, added to `comps`, and the
        transitions they pass straight through, added to `credits`, following them into the states those lead to

        Args:
            name (str): the state
            weight (float/array): the fraction of the flow arriving in it
            comps (list): (compartment, weight), added to
            credits (list): (transition index, weight, parent), added to, where a credit's parent is the one it is nested in (its index in the list), or -1
            probs (dict): the fraction taking each track of each state (see `entry_probs()`)
            dest_probs (func): the probability of each destination of a transition
            path (tuple): the states passed through to get here, to find a loop
            parent (int): the credit this one is nested in
        """
        if name in path: # The same-step cascade, by construction: see ss.solvers.Agents.junctions
            cycle = ' -> '.join(path[path.index(name):] + (name,))
            back = [tr for tr in self.triggers if any(s.name == name for s in tr.source) and any(d.name == name for d in tr.dest)] # A triggered split that sends the rest back, e.g. S >> {V: 0.8, S: None} at an age
            if back:
                tr = back[0]
                other = next((d.name for d in tr.dest if d.name != name), 'V')
                raise ss.CapabilityError(f'"{tr.name}" of "{self.mod.name}" is triggered ({tr._trigger}) and sends some people back to {name}, a loop with no wait, which compartments cannot do; '
                                         f'give a delivery instead, e.g. ss.Delivery({name} >> {other}, who=ss.at_age(ss.years(0.75)), coverage=0.8)')
            raise ValueError(f'moves with no wait out of the states of "{self.mod.name}" form a loop: {cycle}.\n'
                                 f'     Give one of them a rate or a duration, or change the branches so they do not lead back.')
        def through(tr, wp): # Nobody waits: pass straight through to the transition's destination
            dps = dest_probs(tr)
            die = self.die_frac(tr, dps) # Those who took ss.dead leave the model, as by an outflow
            credits.append((self.tr_index[tr.name], wp*(sum(dps) + die if tr.stays else 1), parent))
            me = len(credits) - 1
            for dst,dp in zip(tr.dest, dps):
                sub = me
                if tr._ends:
                    credits.append((self.tr_index[f'{tr.name}.{dst.name}'], wp*dp, me))
                    sub = len(credits) - 1
                self.enter(dst.name, wp*dp, comps, credits, probs, dest_probs, path + (name,), sub)
            if tr.may_die and tr._ends and tr.stays: # Otherwise, the flow less the flows to its states (see count_deaths())
                credits.append((self.tr_index[f'{tr.name}.dead'], wp*die, me))
            if tr.stays: # Those who took ss.stay
                comps.append((self.stay_comp(name), wp*(1 - sum(dps) - die)))

        for track,p in zip(self.tracks[name], probs[name]):
            if track.immediate: # Nobody waits in this branch
                through(track.tr, weight*p)
            elif getattr(track, 'parts', None) is not None: # A fixed delay, split between whole numbers of steps (see delay_parts())
                for first,w in track.parts:
                    if first is None:
                        through(track.tr, weight*p*w)
                    else:
                        comps.append((first, weight*p*w))
            elif getattr(track, 'starts', None) is not None:
                inds, start = track.starts
                for j in np.unique(start):
                    comps.append((inds[j], weight*p*(start == j)))
            else:
                comps.append((track.first, weight*p))
        return

    def flow_targets(self, flow, dest_probs):
        """ Where one flow's people go (`flow.targets`), what else it counts as (`flow.credits`), and the destination it is recorded as for each target (`flow.recs`): see `update_targets()` """
        if flow.to is not None: # A move to the next sub-stage
            flow.targets, flow.credits, flow.recs = [(flow.to, 1.0, None)], [], [-1]
        else:
            flow.targets, flow.credits, flow.recs = [], [], []
            src = None if flow.src is None else flow.state.name
            ps = dest_probs(flow.tr)
            for dst,p in zip(flow.tr.dest, ps):
                if self.gives_back(src, dst.name): # In a branching process, they leave the model instead
                    continue
                comps, credits = self.entry[dst.name]
                recs = [self.tr_index[f'{flow.tr.name}.{dst.name}'] if (flow.named or flow.tr.stays) and flow.tr._ends else -1]*len(comps) # Also counted in the flow to this destination
                cu = next((cu for cu in self.cures if cu.tr is flow.tr and cu.x == dst.name), None)
                if cu is not None: # Some of them treated as they arrive (see init_cures()): those cured go to the cure's state instead, and those treated and not cured stay, each recorded in a row of the treatment's
                    cc, ccred = self.entry[cu.cure.dst.name]
                    q = cu.cov*cu.p
                    credits = [(ind, w*(1 - q), par) for ind,w,par in credits] + [(ind, w*q, par + len(credits) if par >= 0 else -1) for ind,w,par in ccred]
                    recs = recs + [cu.rows[1]]*len(comps) + [cu.rows[0]]*len(cc)
                    comps = [(ind, w*(1 - cu.cov)) for ind,w in comps] + [(ind, w*(cu.cov - q)) for ind,w in comps] + [(ind, w*q) for ind,w in cc]
                syn = self.syncs_of(flow.tr, dst.name)
                for ind,w in comps:
                    dim_map = self.synced(self.dim_map(src, self.comps[ind].state.name, flow.strain, move=self.moves(flow.tr)), syn) # Moving other modules' coordinates too (a synchronized flow)
                    if dim_map is not None and np.ndim(w): # A branch fraction decided on entry, by the groups people land in, which can have a dimension the source lacks
                        landed = dim_map*w
                        total = landed.sum(axis=1)
                        flow.targets.append((ind, p*total, np.divide(landed, total[:, None], out=np.zeros_like(landed), where=total[:, None] > 0)))
                        self._landed = True # The map changes with the fractions, so the program is packed again whenever they do
                    else:
                        flow.targets.append((ind, w*p, dim_map)) # (compartment, fraction, where in it)
                flow.recs += recs
                off = len(flow.credits) # Credits are (transition index, weight, parent): the credit it is nested in, -1 for none, or -2 if it overlaps the others (drawn on its own)
                flow.credits += [(ind, w*p, par + off if par >= 0 else -1) for ind,w,par in credits]
                flow.credits += [(sy.row, p*sy.mask, -2) for sy in syn] # Moved in another module too
            die = self.die_frac(flow.tr, ps) # Those who took ss.dead go to no compartment: they leave the model, as by an outflow
            if flow.tr.may_die and flow.tr._ends and flow.tr.stays: # Otherwise, the flow less the flows to its states (see count_deaths())
                flow.credits.append((self.tr_index[f'{flow.tr.name}.dead'], die, -2))
            if flow.tr.stays and src is not None: # Those who took ss.stay go to the state's compartment with no exit of its own, and are not in the flow
                flow.targets.append((self.stay_comp(src, flow.tr), 1 - sum(ps) - die, None))
                flow.recs.append(-1) # One for each target, so those of the flows after it line up
                if flow.kind != 'stage' or flow.to is None:
                    flow.credits.append((flow.index, sum(ps) + die, -2))
            if flow.strain is not None:
                flow.record = self.dim_map(src, src, flow.strain, record=True)
            elif self.enters(flow.tr, flow.state): # Recorded at the level people arrive at, e.g. E -> I where only I has a clinical status
                flow.record = self.dim_map(src, flow.tr.dest[0].name)
            if isinstance(self.solver, ss.solvers.ode):
                for tr in self.flow_births(kernels=True):
                    self.birth_targets(flow, tr)
            elif flow.kind == 'inflow' and flow.tr in self.flow_births(kernels=True): # The groups that the parents' children are born into: see ss.solvers.numba.compartmental.add_births()
                flow.record = self.birth_map(flow.tr)
        return

    def init_cures(self):
        """
        The treatments that cure some of the people a transition moves as they arrive (see `ss.solvers.CompartmentalDelivery.in_flow()`), one for each
        transition, each with two rows of its own after the transitions: the flow records those it cured, and those it treated and did not cure, in them
        (see `flow_targets()`), as whole people where the solver keeps them, and after the step counts those cured in the cure's transition (see `take_flows()`)
        """
        self.cures = []
        for mod in self.sim.interventions():
            spec = mod.in_compartments.in_flow() if isinstance(mod, ss.Event) and mod._dis is self.mod and mod.in_compartments is not None else None
            if spec is not None and not any(cu.tr is spec['tr'] for cu in self.cures): # Any other steps as it is
                self.cures.append(Bunch(delivery=mod, rows=[self.n_trans, self.n_trans + 1], last=np.zeros((2, self.n_groups)), **spec))
                self.n_trans += 2
        return

    def as_is(self, dwell):
        """
        Whether a dwell time runs as it is, as a conveyor of whole steps (see slot_rates()), rather than as Erlang stages: under
        solver=ss.solvers.ode(dwells='exact'), any whose distribution function is known; under every compartmental solver, one that takes only whole
        numbers of steps (an `ss.choice` of them, e.g. days with daily steps), which is then exact, as it is for agents
        """
        if getattr(dwell, 'dist', None) is None or getattr(dwell, 'scale', None) is not None or getattr(dwell, 'varying', False) or self.step_known() is None: # e.g. a transfer's stages (see ss.internals.dimensions.transfer_stages()), which have no distribution here
            return False
        elif exact_dwells(self.sim):
            return ss.internals.transitions.dwell_cdf(dwell.raw, self.convert) is not None
        elif not isinstance(dwell.raw, ss.choice):
            return False
        a = np.asarray(ss.internals.transitions.numeric_pars(dwell.raw, self.convert)['a'], dtype=float)
        steps = (np.arange(a) if a.ndim == 0 else a)/self.step_known()
        return bool(np.all(steps >= 1) and np.allclose(steps, np.round(steps)))

    def slot_rates(self, tr, dwell, most=5000):
        """
        A dwell time as it is (see as_is()), as a conveyor of whole steps, with the rate of leaving each slot that gives the
        distribution's own chance of leaving after that many steps (rounded to the nearest), out to the step by which all but
        1e-6 have left, whose slot is the last: everyone left there leaves in the next step, as from a fixed delay. People
        arrive in slot 0 through a step, so its rate is the one that gives its chance over the rest of the step they arrived in

        Returns the rates of the slots before the last
        """
        cdf = ss.internals.transitions.dwell_cdf(dwell.raw, self.convert)
        dt = self.step_known()
        G = cdf((np.arange(most + 1) + 0.5)*dt) # The fraction who leave within each number of steps, to the nearest step
        rates = []
        before = 0.0
        for j in range(most + 1):
            left = 1 - before
            if 1 - G[j] <= 1e-6 or left <= 1e-12: # The last slot
                return np.array(rates)
            q = min((G[j] - before)/left, 1 - 1e-15)
            if j == 0 and q > 1e-9: # Arrivals come through the step, so they spend half of it in slot 0 on average: the rate at which q of them leave before its end
                rates.append(spo.brentq(lambda x: 1 + np.expm1(-x)/x - q, 1e-12, 2/(1 - q) + 1)/dt)
            elif j == 0: # So few that the root is 2q (to first order), too small for the root-finder (e.g. a lognormal, with almost nobody leaving in the first step)
                rates.append(2*q/dt)
            else:
                rates.append(-np.log1p(-q)/dt)
            before = G[j]
        raise ss.CapabilityError(f'the dwell time of "{self.mod.name}.{tr.name}" lasts more than {most} steps, too many slots for exact dwell times (solver=ss.solvers.ode(dwells="exact")); take a longer step, or run with solver="ode" (Erlang stages)')

    def gives_back(self, src, dst):
        """ In a branching process, whether a move from one state to another is from the infected side back into the uninfected side, which it takes people out of the model by instead """
        return self.uninfected is not None and src is not None and src not in self.uninfected and dst in self.uninfected

    def apart_fracs(self, name, tracks):
        """ For several non-exponential dwell times out of a state, each for other people (who=): the fraction of each group that enters each one's track, 1 for the one it has (the first, if none) """
        ng = self.n_groups
        firsts = [next(flow for flow in self.flows if flow.tr is track.tr and flow.src == track.first) for track in tracks]
        active = np.array([np.broadcast_to(np.asarray(self.flow_mult(flow)) > 0, (ng,)) for flow in firsts], dtype=float)
        both = active.sum(axis=0) > 1
        if both.any():
            trs = [track.tr.name for track,a in zip(tracks, active[:, both]) if a.any()]
            raise ss.CapabilityError(f'"{trs[0]}" and "{trs[1]}" are non-exponential dwell times out of "{name}" for the same people, which have no compartmental form yet; give each a who= for other people (e.g. ss.person.female and ss.person.male), or run with solver="abm"')
        active[0] += active.sum(axis=0) == 0 # Those with none of them stay in the first, where nothing moves them
        return list(active)

    def flow_births(self, kernels=None):
        """ This module's births driven by a flow (`ss.birth(when=)`); with `kernels`, only those that the kernels add (True), or only those added in Python after each step (False): see `births_taken()` """
        own = [tr for tr in self.graph.inflows if getattr(tr, 'birth_on', None) is not None and ss.internals.conditions.modname(tr.birth_on.module) in [None, self.mod.name]] # Not another module's children, placed here by the joint states (see ss.solvers.init_joint_states())
        return own if kernels is None else [tr for tr in own if self.births_taken(tr) == kernels]

    def births_taken(self, tr):
        """
        Whether the kernels add the births driven by a flow: under the ODE, as one more place that the flow's people go to (see `birth_targets()`), and under the
        stochastic solvers, at the end of each step (see `ss.solvers.numba.compartmental.add_births()`). Not for diseases tracked jointly, counts that are not
        people, a flow with a capacity (some of which is given back), or newborns who pass straight through the state they are born into
        """
        on = tr.birth_on.tr
        people = tr.people and on.people
        return self.joint is None and people and on.name in self.tr_index and getattr(on, 'capacity', None) is None and not self.entry[tr.dest[0].name][1]

    def n_children(self, tr):
        """ The mean number of children at each birth driven by a flow, and whether it is the same whole number each time """
        n = tr.n_born.raw if isinstance(tr.n_born, ss.par) else tr.n_born
        if isinstance(n, ss.Dist):
            return float(ss.internals.transitions.dwell_stats(n, self.convert)[0]), False
        if callable(n):
            raise ss.CapabilityError(f'children= of "{self.mod.name}.{tr.name}" is a function of the parents, which only agents have: run with solver="abm", or give a number or a distribution')
        return float(n), float(n) == int(n)

    def birth_targets(self, flow, tr):
        """ Under the ODE: the children born as people move along a flow, as more targets of it, and a credit to the births (by the group of the parents: see `place_births()`) """
        on = self.tr_index[tr.birth_on.name]
        frac = sum([w for ind,w,par in flow.credits if ind == on], 1.0 if flow.named and flow.index == on else 0.0) # The fraction of the flow that is counted as the transition that drives them
        if not np.any(frac):
            return
        n = self.n_children(tr)[0]*frac
        into = self.birth_map(tr)
        for ind,w in self.entry[tr.dest[0].name][0]:
            if into is not None and np.ndim(w): # A branch fraction by the groups they are born into, as in flow_targets()
                landed = into*w
                total = landed.sum(axis=1)
                flow.targets.append((ind, n*total, np.divide(landed, total[:, None], out=np.zeros_like(landed), where=total[:, None] > 0)))
                self._landed = True
            else:
                flow.targets.append((ind, n*w, into))
            flow.recs.append(-1)
        flow.credits.append((self.tr_index[tr.name], n, -2))
        return

    def place_births(self, flows, kept=None):
        """ The flows by group (see `count_deaths()`), with the births that the ODE took as part of another flow, which it counts in the parents' groups, in the groups the children are born into """
        if flows.shape[-1] != self.n_groups or not isinstance(self.solver, ss.solvers.ode): # Totals, which are the same; or births the kernels counted where they are
            return flows
        for tr in self.flow_births(kernels=True):
            ind, into = self.tr_index[tr.name], self.birth_map(tr)
            if into is not None and (kept is None or ind in kept):
                j = ind if kept is None else list(kept).index(ind)
                flows = np.array(flows) # A copy, which can be written to
                flows[..., j, :] = flows[..., j, :] @ into
        return flows

    def add_per_births(self):
        """ After a step: the children of those who went through a transition with births driven by its flow (`ss.birth(when=)`), `children` for each; of everyone, or if the kernels have added those of their own flows, of those moved since in Python (e.g. by a delivery) """
        for tr in self.flow_births():
            flow = np.broadcast_to(self.last_flows.get(tr.birth_on.name, 0.0), (self.n_groups,)) - self.born_of.get(tr.name, 0.0)
            if not flow.any():
                continue
            born = self.bear(tr, flow)
            for engine,other in self.births_of(tr): # Counted as this module's births, and as the children other modules place (ss.birth(when=) of this transition)
                engine.add_flow(other.name, born)
        return

    def bear(self, tr, flow):
        """ Add the children of the people who went through a transition, by their group; returns the children, by the group they are born into """
        n, whole = self.n_children(tr)
        into = self.birth_map(tr)
        if not self.integer:
            born = n*flow if into is None else n*flow @ into
        elif whole: # Exactly as many for each parent, in groups drawn at random
            k = np.round(n*flow).astype(int)
            born = k.astype(float) if into is None else self.rng.multinomial(k, into).sum(axis=0).astype(float)
        else:
            born = self.rng.poisson(n*flow if into is None else n*flow @ into).astype(float)
        self.y = self.arrive(tr.dest[0].name, born, self.y)
        return born

    def births_of(self, tr):
        """ The engine and inflow of each declared module with an `ss.birth(when=)` of the same transition as `tr` (this module's own first) """
        per = (ss.internals.conditions.modname(tr.birth_on.module) or self.mod.name, tr.birth_on.name)
        out = []
        for mod in self.sim.declared:
            for other in mod.graph.inflows:
                if getattr(other, 'birth_on', None) is not None and (ss.internals.conditions.modname(other.birth_on.module) or mod.name, other.birth_on.name) == per:
                    out.append((mod.engine, other))
        return sorted(out, key=lambda pair: pair[0] is not self)

    def birth_map(self, tr):
        """ Where the children of the people in each group are born (rows to columns): the youngest group of each dimension, by the split of the others, in their parents' place; or None if that is their parents' group """
        key = ('birth', tr.name)
        if key not in self.maps:
            groups = self.sim.groups
            coords = groups.group_coords
            out = np.ones((groups.n_groups, groups.n_groups))
            for d,strat in enumerate(groups.strats):
                if strat.kind == 'space':
                    out *= coords[:, d][:, None] == coords[:, d][None, :]
                else:
                    out *= np.asarray(self.inflow_factor(tr, d))[None, :]
            out = groups.fold_matrix(out)
            self.maps[key] = None if np.array_equal(out, np.eye(len(out))) else out
        return self.maps[key]

    def arrive(self, name, amount, y, before=False):
        """
        Add an amount to a state, split between its tracks; with before=True, as if they arrived a step before (people infectious at the start, who
        have been so for the first step, as agents date them), so one slot along a conveyor; under the ODE, which releases a conveyor's last slot over
        the step rather than after it, half one slot along and half in the first, so they leave when agents do on average
        """
        along = {conv.slots[0]:conv.slots[1] for conv in self.conveyors if len(conv.slots) > 1} if before else {}
        half = 0.5 if isinstance(self.solver, ss.solvers.ode) else 0.0
        for ind,w in self.entry[name][0]:
            if ind in along:
                y = self.put(y, ind, half*amount*w, add=True)
                y = self.put(y, along[ind], (1 - half)*amount*w, add=True)
            else:
                y = self.put(y, ind, amount*w, add=True)
        return y

    def flow_base(self, flow):
        """ The rate of a flow before its multipliers: the only part that can depend on the number in each compartment """
        if flow.kind == 'inflow' and getattr(flow.tr, 'birth_on', None) is not None: # Births driven by a flow: added with it, or after each step (see births_taken())
            return 0.0
        elif flow.kind == 'conveyor': # The last slot of a conveyor has no rate: its people leave in the step after they reach it, as its inflow in the program (see ss.solvers.numba.compartmental.convey())
            return 1.0
        elif flow.kind == 'slot': # A slot of a dwell time as it is: see slot_rates()
            return flow.slot_rate
        elif flow.expr is None:
            kg = self.dwells[flow.tr.name].kg if flow.kind == 'stage' else None # Ragged stages: each group's own number
            return ((flow.stages if kg is None else kg) if flow.kind == 'stage' else 1)/self.dwell_mean(flow.tr.name)
        routes = flow.routes if flow.routes is not False else self.route_betas(flow)
        rtr = (flow.tr, flow.state) if flow.kind == 'contact' and self.route_mods(flow.tr) else None
        with self.evaluating(strain=flow.strain, routes=routes, rtr=rtr, src=flow.state): # The state, for a condition on states in the rate (see prop())
            return self.eval(flow.expr)

    def route_betas(self, flow):
        """
        For a transmission with a beta for each route (beta=dict(home=..., school=...)), or with a route that has acts: the beta
        of each term of the mixing, which exposure() applies (and the beta itself is then 1); None otherwise
        """
        flow.routes = None
        if flow.kind != 'contact':
            return None
        nets = {ss.networks.standardize_netkey(name):net for name,net in self.sim.all_networks().items()}
        terms = self.sim.contact_rates.terms
        lasting = any('partnership' in term for term in terms) # Under the partner-change model, by source state
        acts = lasting or any(getattr(net, 'has_acts', False) for net in nets.values())
        betas = [leaf for leaf in flow.expr.leaves if isinstance(leaf, ss.par) and (isinstance(leaf.raw, (dict, ss.peract)) or (acts and leaf.slot == 'rate'))]
        if len({id(b) for b in betas if isinstance(b.raw, dict)}) > 1:
            raise ss.CapabilityError(f'"{flow.tr.name}" has a rate for each route with its own sources (e.g. dict(random=b*(A + 0.5*B), home=b2*(A + B))), which only agents can run yet: run with solver="abm", or give one beta for each route times the same sources, e.g. dict(random=b, home=b2)*(A + 0.5*B).')
        if betas:
            raw = betas[0].raw
            def route(term, state=None): # The keys of a dict are checked when the sim is initialized
                if term.name is None: # Mixing of everyone with everyone, with no network
                    errormsg = f'"{flow.tr.name}" has a beta for each route (a dict), which needs those networks, but the sim has no network: give one with networks=' # A beta per act with none is refused when the sim is built (see check_betas())
                    raise ValueError(errormsg)
                key = ss.networks.standardize_netkey(term.name)
                val = ss.networks.route_beta(raw, term.name) if isinstance(raw, dict) else raw
                net = nets.get(key)
                if 'partnership' in term:
                    return self.partnership_infections(val, net, term, flow, state)
                return float(self.plain_value(val))
            flow.routes = {state.name:[route(term, state) for term in terms] for state in flow.tr.terms} if lasting else [route(term) for term in terms]
            self.routed.add(id(betas[0]))
        return flow.routes

    def partnership_infections(self, val, net, term, flow, state):
        """
        Under the partner-change model (see `ss.solvers.ContactRates.partnerships()`), the infections that a partnership with
        someone in a source state, formed now, gives the people in each group before it stops being able to, with the
        partnerships the source already had when infected spread over the time they are in the source state

        Its chance of transmitting is `T = H/(H + k)` with `k = 1/D̄ + c`, for partnerships that end at a constant rate, or
        `H/(H + c)·(1 − E[exp(−(H + c)·T)])` over their duration `T` otherwise; `H` is the hazard per unit time in the
        partnership (acts per unit time times the hazard per act in the direction from the partner's side, or the beta
        itself on a network without acts), and `c` the rate `e` at which the partner leaves the source state plus that at
        which the person leaves the state they are infected from. For a curable infection, a person who recovers within
        the partnership (at rate `b`, back to that state) can be infected again, so a partnership gives `T/(1 − T·a)`
        infections, with `a = b/(b + e + 1/D̄)`. The partnerships a source has when infected, besides the one that infected
        them, are `x = E[k(k−1)]/E[k]` of the target number of partners `k`, plus that one, which they infect again if
        it recovers first (`a`); spread over the time in the source state, they add `e·(x + a)` to the `1/g` partnerships
        formed per unit time (`g = D̄/E[k]`, for someone who takes part), a first-order pair correction. It does not follow
        who is partnered with whom, so for a curable infection in long partnerships it still runs high with concurrency and
        low with one partner at a time (which a pair approximation, with partnerships as compartments, would fix).
        """
        pt = term.partnership
        if getattr(net, 'has_acts', False):
            h = np.asarray(self.act_hazards(val, net), dtype=float)*pt.acts
        else:
            h = np.atleast_1d(np.asarray(self.plain_value(val), dtype=float))
        exit = self.exit_rate(state)
        c = exit + self.exit_rate(flow.state)
        side = pt.group_side
        names = list(net.sides or {})
        dirs = net.directions
        out = np.zeros(self.n_groups)
        for g in range(self.n_groups):
            if side[g] < 0:
                continue
            d = f'{names[term.src_side]}2{names[side[g]]}' if names else None
            if d is not None and d not in dirs: # No partnership joins these sides
                continue
            k = dirs.index(d) if d is not None else 0
            H = h[k] if h.ndim == 1 else h[k][g]
            if pt.durs is None:
                out[g] = H/(H + c + 1/pt.dur)
            else:
                out[g] = H/(H + c)*(1 - np.mean(np.exp(-(H + c)*pt.durs))) if H + c > 0 else 0.0
        again = self.exit_rate(state, to=flow.state) # A curable infection: a partner who recovers can be infected again within the partnership
        again = again/(again + exit + 1/pt.dur)
        out = out/(1 - out*again)
        return out*(1 + exit*term.gap*(term.excess + again))

    def exit_rate(self, state, to=None):
        """ The rate at which people leave a state other than by infection (one over their mean time in it), as a mean over groups; with `to`, only by the transitions to that state """
        exits = self.graph.exits[state.name]
        mean = lambda v: float(np.mean(v))
        keep = lambda tr: to is None or to in (tr.dest or [])
        rate = sum(1/mean(self.dwell_mean(tr.name)) for tr in exits.timed if tr.name in self.dwells and keep(tr))
        rate += sum(mean(self.flow_base(flow)*self.flow_mult(flow)) for flow in self.flows if flow.state is state and any(flow.tr is tr and keep(tr) for tr in exits.hazards))
        branches = [tr for tr in exits.branches + [exits.remainder] if tr is not None and tr.name in self.dwells and keep(tr)]
        if branches: # Split on entry: one over the mean of their times
            rate += 1/mean([mean(self.dwell_mean(tr.name)) for tr in branches])
        return rate

    def branch_where(self, tr):
        """ Whether a transition is a branch out of each of its sources whose who= is on states and strata, so closes it at entry (see `branch_mult()`) rather than changing its rate """
        return tr._who_now is not None and ss.internals.conditions.is_static(tr._who_now, self.sim) and all(tr in self.graph.exits[s.name].branches + sc.tolist(self.graph.exits[s.name].remainder) for s in tr.source if s.people)

    @staticmethod
    def trait_mean(mod, a, sim):
        """ Whether an attribute (`ss.attr`) has a compartmental form: a trait drawn from a distribution, with no modifier, which a compartmental run takes at its mean (see `attr()`) """
        return a.kind == 'trait' and isinstance(a.value, ss.Dist) and not sim.modifiers.get((mod.name, 'attr', a.name))

    def mult_raw(self, kind, name=None, state=None):
        """ As `ss.solvers.Engine.mult_raw()`, and for each person's `rel_sus` or `rel_trans` given as a distribution (`ss.SIR(rel_trans=ss.gamma(...))`, a trait), its mean (see `attr()`) """
        out = super().mult_raw(kind, name, state)
        if kind in ['rel_sus', 'rel_trans'] and kind in self.graph.attrs:
            out = out*self.attr(self.graph.attrs[kind])
        return out

    def attr(self, a):
        """ An attribute in a compartmental run: a trait is the mean of its distribution, as a parameter that is a distribution is (see `trait_mean()`) """
        mod = a.module if isinstance(a.module, ss.Module) else self.mod
        if not self.trait_mean(mod, a, self.sim):
            raise ss.CapabilityError(f'the attribute "{a.name}" is kept per agent, so cannot run with solver="{self.solver}"; as compartments, give it as classes chosen at the event, e.g. S >> {{I_low: 0.5, I_high: None}}')
        return ss.internals.transitions.dwell_stats(a.value, self.convert)[0]

    def flow_mult(self, flow):
        """ The multipliers on a flow's rate, which hold for the whole step """
        tr = flow.tr
        mult = 1.0
        if flow.kind == 'conveyor': # When people leave a conveyor is fixed
            mods = [m for m in self.sim.modifiers.get((self.mod.name, 'transition', tr.name), []) if not (m.name == f'where_{self.mod.name}_{tr.name}' and self.branch_where(tr))] # A branch's own who= closes it at entry instead: see branch_mult()
            if flow.named and mods:
                raise ss.CapabilityError(f'"{tr.name}" has a fixed delay and a modifier, which cannot run with solver="{self.solver}": a compartmental run keeps the delay as a conveyor of whole steps, so cannot shorten or lengthen it.\n'
                                         f'     Give it Erlang stages instead, which a modifier can change (e.g. dur=ss.erlang(k=20, mean=ss.days(8))), or run with solver="abm".')
            return mult
        elif flow.kind == 'contact':
            mult = flow.rel_sus*self.mult_raw('rel_sus', state=flow.state)
            if flow.strain is not None and self.strain_adjust[tr.name] is not None:
                mult = mult*self.strain_adjust[tr.name][flow.strain]
            if flow.state.name in self.protect: # Protected in part by the strains they carry
                mult = mult*self.protection(flow.state, self.sim.groups.group_coords[:, self.strain], flow.strain)
            if flow.strain is not None and self.sim.modifiers.get((self.mod.name, 'strain_sus', None)): # By a product against acquiring the strain
                mult = mult*self.strain_effect(flow.strain, state=flow.state)
            if flow.strain is not None and self.carriage is not None and self.applies[flow.state.name][self.strain] and self.superinfects(tr, flow.state): # Infected with another strain while staying in the same state: only if they do not carry it already
                mult = mult*self.can_take(self.sim.groups.group_coords[:, self.strain], flow.strain)
        elif tr.acquisition and flow.src is not None: # An acquisition that is not contact-mediated, e.g. by a bite rate: the susceptibility of its source too
            mult = flow.rel_sus*self.mult_raw('rel_sus', state=flow.state)
        if self.adjust[tr.name] is not None:
            mult = mult*self.adjust[tr.name]
        if flow.kind == 'contact' and self.mod.custom_transmit and not self._own_rates: # Moved by the disease's own transmit() at each step instead (see step_transmit())
            return 0.0
        mods = self.sim.modifiers.get((self.mod.name, 'transition', tr.name))
        if mods and flow.src is not None and any(m.active and getattr(m, '_who_now', None) is not None for m in mods): # Applied to a share of each group: mixed by the chance of leaving in the step (see ss.modify.apply()), so by the rate, flow by flow
            rate = np.asarray(self.flow_base(flow)*mult, dtype=float)
            self.rate_dt = (rate[:, None, :] if self.cache.get('series') and rate.ndim == 2 else rate)*self.dt # A series over the steps (rows) gets an axis for the states the modifier's selection is by (see reduce())
            try:
                return mult*self.clip(self.reduce(ss.connectors.combine(mods, 1.0, self), state=flow.state, what=tr.name), f'{self.mod.name}.{tr.name}')
            finally:
                self.rate_dt = None
        return mult*self.mult_raw('transition', tr.name, state=flow.state) # An inflow's too

    def transmitted(self, tr, by_strain=False):
        """
        The number infected in the step in each group by a transmission, as the solver works it out at the start of the step (the default of a
        declared disease's `transmit()`, see `ss.Disease.transmit()`): each person in its source compartments has a chance of 1 − exp(−rate·dt), so
        it is that fraction of them, or, where the solver keeps whole people, a random draw; with `by_strain=True`, a dict of the
        expected number by the strain acquired (None without strains)
        """
        total = dict() # By strain (None without strains)
        rates = dict() # By source compartment
        with self.evaluating(own_rates=True):
            for flow in self.flows:
                if flow.tr is tr and flow.kind == 'contact':
                    rate = np.broadcast_to(np.asarray(self.flow_base(flow)*self.flow_mult(flow), dtype=float), self.n_groups)
                    total[flow.strain] = total.get(flow.strain, 0) + self.y[flow.src]*-np.expm1(-np.maximum(rate, 0)*self.dt)
                    rates[flow.src] = rates.get(flow.src, 0) + np.maximum(rate, 0)
        return total if by_strain else sum((self.take(self.y[src], -np.expm1(-rate*self.dt)) for src,rate in rates.items()), np.zeros(self.n_groups))

    def step_transmit(self):
        """ Move those a declared disease's own `transmit()` gives for each of its transmissions, at the start of the step (see `ss.Disease.transmit()`): from its source states in proportion, in each group, counted in its flow; exactly that many, as whole people where the solver keeps them """
        mod = self.mod
        if not self._noted_transmit: # Under every compartmental solver: even one that only returns super().transmit() changes the run
            self._noted_transmit = True
            how = 'the ODE does not integrate its transmissions within the step (first order in dt)' if isinstance(self.sim.solver, ss.solvers.ode) else f'solver="{self.sim.solver}" moves the cases it gives once a step, not within it, so the results depend on the step'
            ss.note(f'"{mod.name}" has a transmit() of its own, which is taken once a step, at its start, so {how}; to keep transmission within the step, write it as a rate of the states instead (e.g. S >> I @ beta*I), not a function, which is also held through the step', sim=self.sim)
        for tr in self.graph.transmissions:
            out = mod.call_transmit(tr)
            if isinstance(out, (ss.uids, ss.BoolArr)):
                raise ss.CapabilityError(f'transmit() of "{mod.name}" gave agents (UIDs) for "{tr.name}", but it is run with solver="{self.sim.solver}", which has no agents: give the number infected in each group (or one number), e.g. with if isinstance(self.sim.solver, ss.solvers.abm): ... else: ...')
            count = np.broadcast_to(np.asarray(out, dtype=float), self.n_groups)
            if tr.may_die:
                raise ss.CapabilityError(f'transmit() of "{mod.name}" for "{tr.name}" (with ss.dead as a destination) cannot run with solver="{self.sim.solver}" yet; transmit into the infected state only, and give the deaths a transition of their own, e.g. I >> ss.dead @ rate')
            comps = sorted({flow.src for flow in self.flows if flow.tr is tr and flow.kind == 'contact'})
            states = list({id(self.comps[c].state):self.comps[c].state for c in comps}.values())
            have = sum(self.y[c] for c in comps) if comps else np.zeros(self.n_groups)
            if self.integer: # Whole people: a count that is not whole (e.g. half the cases) is rounded at random, so its mean is kept
                count = np.minimum(np.floor(count + self.rng.random(self.n_groups)), have)
                left, there = count.copy(), {c:self.y[c].copy() for state in states for c in self.state_comps[state.name]} # Those still to be moved, and those they are chosen from
            ratio = frac_of(count, have)
            expected = self.transmitted(tr, by_strain=True) if self.strain is not None else {None:1.0} # With strains, the count is split between them in proportion to the solver's own flows
            total = sum(expected.values())
            if self.strain is not None: # Where no one infects yet (e.g. cases brought in), split by the strains' own fractions
                fracs = self.sim.groups.strats[self.strain].fractions
                given = {strain:fracs[strain] for strain in expected}
                expected = {strain:np.where(total > 0, e, given[strain]) for strain,e in expected.items()}
                total = sum(expected.values())
            taken = 0.0 # The fraction of the source states moved so far, so that each move takes its share of the people there at the start
            for strain,e in expected.items():
                for dst,p in zip(tr.dest, self.branch_probs(tr)): # And between the destinations, by their probabilities
                    share = ratio*frac_of(e, total)*p
                    given = None
                    if self.integer: # Their share of those not moved yet, chosen at random from the people there at the start
                        n = self.rng.binomial(left.astype(np.int64), np.clip(frac_of(share, ratio - taken), 0, 1))
                        left -= n
                        given = {c:np.zeros(self.n_groups) for c in there}
                        for g in np.flatnonzero(n):
                            for c,k in zip(comps, self.rng.multivariate_hypergeometric([int(there[c][g]) for c in comps], n[g])):
                                given[c][g] = k
                                there[c][g] -= k
                    frac = np.zeros(self.selector.shape)
                    for state in states:
                        frac[self.selector.states.index(state.name)] = frac_of(share, 1 - taken)
                    self.force(frac, tr, dst, srcs=states, strain=strain, given=given)
                    taken = taken + share
        return

    def rates(self):
        """ The rate of every flow, per unit time and per member of its source compartment (or in total, for an inflow) """
        return [self.flow_base(flow)*self.flow_mult(flow) for flow in self.flows]

    #%% The program run by the kernels

    def init_program(self):
        """
        Flatten the flows into arrays for the kernels: see `ss.solvers.numba.compartmental`

        A value that is a function of the sim is called once a step (see `refresh_program()`),
        and held within it, unless it gives an expression of the model's states (`I.n`), which
        is flattened in its place (and again whenever the expression changes). A beta for each
        route, and a modifier of a network's contacts for some people only (`who=`), make the
        contacts through each term differ by exposure and group (see `set_contacts()`).
        """
        self.init_func_exprs()
        rates = self.flatten_rates()
        mixing = self.program_mixing()
        self.init_exposures(rates)
        self.program = self.make_program(rates, mixing)
        if self.latch_on is None or self.latch_on.shape != (rates.n_latch, self.n_groups): # Otherwise remembered when the program is made again during the run
            self.latch_on = np.zeros((rates.n_latch, self.n_groups))
        self.set_contacts()
        self.pack_targets()
        self.certain() # Which refuses an infinite rate of arrivals
        if self.kernel_rng is None: # As a whole run starts with, so stepping gives the same run (kept when the program is made again in the run)
            self.kernel_rng = self.make_rng(stream=1)
        ode = isinstance(self.solver, ss.solvers.ode)
        noisy = [tr.name for tr in self.graph.transitions.values() if tr.noise is not None and (ode or not tr.people)]
        if noisy:
            who = f'"{self.mod.name}" runs as an ODE' if ode and not self.sim.solver.agents else f'the counts of "{self.mod.name}" (its states that are not people) change as their expected value under every solver'
            ss.note(f'{who}, which leaves out the noise on the rate of {sc.strjoin(noisy)} (its mean, 1)', sim=self.sim, approx=True) # With ss.options.approximations="error", noise on people under the ODE is refused already by check_noise()
        return

    def inline_modifiers(self):
        """
        Make each modifier that multiplies a rate while a comparison of this module's counts holds (`when=I.n >= 1000`) part of the rate, as `1 + (multiply - 1)*(I.n >= 1000)`;
        or, with `until=` another comparison (`until=I.n <= 500`), from when the first holds until the second does, as `1 + (multiply - 1)*latch(I.n >= 1000, I.n <= 500)`

        The kernels work this out as they do any rate, so the run needs no Python between its steps. The ODE reads a plain
        comparison at each stage of a step, not once a step; a latch is worked out once, at the start of the step, as the
        modifier is applied in Python. Anything else about the modifier leaves it to be applied each step.
        """
        sim, graph = self.sim, self.graph
        compares = lambda e: isinstance(e, ss.internals.expressions.Func) and e.name in ss.internals.expressions.comparisons
        for key,mods in list(sim.modifiers.items()):
            if key[0] != self.mod.name or self.joint is not None or any(m.op == 'add' for m in mods):
                continue
            for m in list(mods):
                expr = getattr(m, '_who_now', None)
                simple = isinstance(m, ss.modify) and compares(expr) and m.op == 'multiply' and (m.until is None or compares(m.until))
                if not simple or m.hold is not None or m.start is not None or m.stop is not None or m.frac is not None or m._when_date is not None or not m.constant_amount:
                    continue
                if any(isinstance(leaf, ss.internals.expressions.Count) and any(all(state is not own for own in graph.states.values()) for state in leaf.states) for e in [expr, m.until] if e is not None for leaf in e.leaves):
                    continue
                amount = 1 - m.amount if m.efficacy is not None else m.amount
                on = expr if m.until is None else ss.internals.expressions.Func('latch', expr, m.until)
                factor = 1 + (amount - 1)*on
                named = lambda e: [leaf for leaf in getattr(e, 'leaves', []) if isinstance(leaf, ss.par) and leaf.name == key[2]]
                if key[1] == 'par':
                    if any(named(e) for tr in graph.transitions.values() for e in [tr.dur] + sc.tolist(tr.p)):
                        continue
                    change = lambda e: ss.internals.expressions.substitute(e, {id(leaf):leaf*factor for leaf in named(e)})
                    flows = [flow for flow in self.flows if flow.expr is not None and named(flow.expr)]
                else:
                    change = lambda e: e*factor
                    flows = [flow for flow in self.flows if flow.tr is graph.transitions.get(key[2]) and flow.expr is not None]
                if key[1] not in ['par', 'transition'] or not flows or any(flow.strain or (isinstance(self.solver, ss.solvers.binomial) and not flow.dynamic) for flow in flows): # The substeps of the chain binomial are chosen from the rates known at the start
                    continue
                if m.until is not None:
                    self.latches.append(on)
                for flow in flows:
                    flow.expr, flow.dynamic, flow.known = change(flow.expr), True, False
                    if flow.tr.rate is not None:
                        flow.tr.rate = flow.expr
                        flow.tr.const, flow.tr.terms = ss.internals.expressions.linear(flow.expr)
                mods.remove(m)
                m.inlined = True
                self.whole = None # Worked out again
        return

    def latch(self, expr, on, off):
        """ The value of a latch in a rate (see `inline_modifiers()`), as the kernels work it out at the start of a step: 1 where `on` holds, 0 where `off` does, and otherwise as it was """
        row = self.latch_rows.get(id(expr))
        was = 0.0 if row is None or self.latch_on is None else self.latch_on[row]
        return np.where(on > 0, 1.0, np.where(off > 0, 0.0, was))

    def init_func_exprs(self):
        """ Call each value that is a function of the sim, to find those that give an expression of the model's states, which are worked out within the step """
        self.time_pars = [] # The parameters whose value changes over time
        self.series = dict() # Their values at each step: see tables()
        self.func_exprs = dict() # For a function of the sim that gives an expression of the model's states (I.n), by the id of its parameter: the parameter, the expression, and its key (see expr_key())
        for flow in self.flows:
            for leaf in ([] if flow.expr is None else flow.expr.leaves):
                if isinstance(leaf, ss.par) and callable(leaf.raw) and not isinstance(leaf.raw, (ss.Dist, ss.internals.parameters.TimeValue)):
                    if id(leaf) not in self.func_exprs:
                        out = self.call(leaf.raw, leaf)
                        if isinstance(out, ss.internals.expressions.Expr):
                            self.func_exprs[id(leaf)] = (leaf, out, self.expr_key(out))
                    if id(leaf) in self.func_exprs: # Worked out within the step, as the expression is
                        flow.dynamic, flow.known = True, False
        return

    def flatten_rates(self):
        """ The operations of the kernels for each rate: what they act on, in order; the operations, and where each flow's start; the size of stack they need; and the row of consts of each mover's rate (see `init_program()`) """
        kn = ss.solvers.numba.compartmental
        pars, sets, exposures, latches = dict(), dict(), dict(), dict() # What the operations act on, in order
        ops, args, starts = [], [], [0]

        def add(items, key, val=None):
            """ The position of an item, adding it if it is new """
            items.setdefault(key, val)
            return list(items).index(key)

        def check(p):
            raw = getattr(p, 'raw', None) # None for a property of people (ss.person.age), which does not change
            if isinstance(raw, ss.internals.expressions.Expr): # A parameter given as an expression (ss.par(0.3*ss.seasonal(...))): what varies in it
                for leaf in raw.leaves:
                    check(leaf)
                return
            varies = isinstance(raw, ss.internals.parameters.TimeValue) or (isinstance(raw, ss.by) and raw.varies)
            if varies and not any(p is par for par in self.time_pars):
                self.time_pars.append(p)

        met = self.met_counts()
        interned = dict() # A number for what each part of a rate is made of
        keyed = dict() # Each part's number, by id (the parts are held in held, so no id is reused)
        held = []

        def part_key(e):
            """ What an operation in a rate is made of, as a number, the same for equal parts (as on the tape: see init_tape()) """
            k = keyed.get(id(e))
            if k is None:
                if isinstance(e, ss.internals.expressions.BinOp):
                    parts = (e.op, part_key(e.a), part_key(e.b))
                elif isinstance(e, ss.internals.expressions.Func):
                    parts = (e.name,) + tuple(part_key(arg) for arg in e.args)
                elif isinstance(e, ss.par) and e.literal and sc.isnumber(e.raw):
                    parts = ('number', repr(float(e.raw)))
                elif isinstance(e, ss.internals.expressions.Count) and not e.weighted:
                    parts = ('count', e.kind, e.trans, tuple(state.name for state in e.states), id(e) in met)
                else:
                    parts = ('part', id(e))
                k = keyed[id(e)] = interned.setdefault(parts, len(interned))
                held.append(e)
            return k

        def count_uses(e, uses, reps=None):
            """ How many times each operation is used in a rate, once each part used more than once is worked out once (and a part of each operation, in reps) """
            if isinstance(e, (ss.internals.expressions.BinOp, ss.internals.expressions.Func)):
                k = part_key(e)
                uses[k] = uses.get(k, 0) + 1
                if reps is not None:
                    reps.setdefault(k, e)
                if uses[k] == 1:
                    for child in ([e.a, e.b] if isinstance(e, ss.internals.expressions.BinOp) else e.args):
                        count_uses(child, uses, reps)
            return

        plains = dict() # Whether each part is plain, by its number

        def plain(e):
            """ Whether a part means the same in every rate: no exposure (which is for a strain and routes) and nothing for the state a flow leaves """
            k = part_key(e)
            if k not in plains:
                if isinstance(e, ss.internals.expressions.BinOp):
                    plains[k] = plain(e.a) and plain(e.b)
                elif isinstance(e, ss.internals.expressions.Func):
                    plains[k] = all(plain(arg) for arg in e.args)
                else:
                    plains[k] = not isinstance(e, (ss.State, ss.internals.expressions.Prop)) and not (isinstance(e, ss.par) and id(e) in self.func_exprs)
            return plains[k]

        shared = sc.obj(common={}, local={}, done={}, uses={}, flow=None) # The register of each part several rates share, and of each one rate uses twice; those worked out so far; the uses in the rate being flattened; and its flow, if its exposures are its own (see saturation())

        def flatten(expr, strain, routes=None, rtr=None, keep=True):
            """
            Add the operations for an expression, and return the size of stack they need (`rtr`: the transmission and its source state, if modifiers act on it on some routes);
            a part that several rates share, or that this rate uses twice, is worked out once, and stored (and kept on the stack, unless keep=False)
            """
            if not isinstance(expr, (ss.internals.expressions.BinOp, ss.internals.expressions.Func)):
                return flatten_part(expr, strain, routes, rtr)
            k = part_key(expr)
            if k in shared.done:
                ops.append(kn.LOAD)
                args.append(shared.done[k])
                return 1
            depth = flatten_part(expr, strain, routes, rtr)
            if k in shared.common:
                reg = shared.common[k]
            elif shared.uses.get(k, 0) > 1:
                reg = shared.local[k] = len(shared.common) + len(shared.local)
            else:
                return depth
            shared.done[k] = reg
            ops.append(kn.STORE)
            args.append(reg)
            if keep:
                ops.append(kn.LOAD)
                args.append(reg)
            return depth

        def count_set(expr):
            """ The set of a count in the program: its compartments, or for a weighted count, each with the row of consts that weights it (see weight()) """
            if not expr.weighted:
                return tuple(c for state in expr.states for c in self.state_comps[state.name])
            members = []
            for state in expr.states:
                row = -1
                coef = (expr.weights or {}).get(state)
                if coef is not None or expr.trans:
                    for leaf in getattr(coef, 'leaves', []): # So a weight that varies in time is in the tables
                        check(leaf)
                    key = (id(expr), state.name)
                    if key not in self.foreign_pars:
                        self.foreign_pars[key] = ss.par.inline((lambda e, s: lambda sim: self.weight(e, s))(expr, state), name=f'the weight of {state.name} in {ss.internals.expressions.format_expr(expr)}')
                    row = add(pars, id(self.foreign_pars[key]), self.foreign_pars[key])
                members += [(c, row) for c in self.state_comps[state.name]]
            return tuple(members)

        def flatten_part(expr, strain, routes=None, rtr=None):
            """ The operations for one part of an expression (see flatten()) """
            if isinstance(expr, ss.internals.expressions.BinOp):
                a = flatten(expr.a, strain, routes, rtr)
                b = flatten(expr.b, strain, routes, rtr)
                ops.append(kn.opcodes[expr.op])
                args.append(0)
                return max(a, b + 1)
            elif isinstance(expr, ss.internals.expressions.Func) and expr.fn is None and expr.name in expr.lowered: # E.g. expit(x) as 1/(1 + exp(-x)), which the kernels have
                return flatten(expr.lower(), strain, routes, rtr)
            elif isinstance(expr, ss.internals.expressions.Func) and expr.fn is not None: # A function of your own, in JAX: only the run in JAX takes it (see kernels())
                depths = [flatten(arg, strain, routes, rtr) + i for i,arg in enumerate(expr.args)]
                ops.append(kn.CALL)
                args.append(ss.internals.expressions.jax_index(expr.fn, len(expr.args)))
                self.jax_only = expr.name
                return max(depths)
            elif isinstance(expr, ss.internals.expressions.Func):
                depths = [flatten(arg, strain, routes, rtr) + i for i,arg in enumerate(expr.args)]
                ops.append(kn.LATCH if expr.name == 'latch' else kn.opcodes[expr.name])
                args.append(add(latches, part_key(expr)) if expr.name == 'latch' else 0) # A latch, remembered in its row of the program's latch
                return max(depths)
            elif isinstance(expr, ss.par):
                if id(expr) in self.func_exprs: # A function that gives an expression
                    return flatten(self.func_exprs[id(expr)][1], strain, routes, rtr)
                check(expr)
                ops.append(kn.CONST)
                args.append(add(pars, ('number', repr(float(expr.raw))) if expr.literal and sc.isnumber(expr.raw) else id(expr), expr)) # The same number, wherever it is written, once
            elif isinstance(expr, ss.internals.expressions.Count) and id(expr) in met and not (expr.weighted and self.joint is not None): # Met through the contact matrices: the number, as an exposure to the count's set (and a fraction, over everyone in the same place)
                ops.append(kn.EXPOSURE)
                args.append(add(exposures, (count_set(expr), None, None, None, None), (None, None, None, None)))
                if expr.kind == 'frac':
                    flatten_part(ss.internals.expressions.Count(self.graph.people_states, kind='n'), strain)
                    ops.append(kn.DIV)
                    args.append(0)
                    return 2
            elif isinstance(expr, ss.internals.expressions.Count) and expr.weighted and self.joint is None and not self.split_states(expr.states)[1]: # A weighted count: each state's compartments counted by its weight, a row of consts (see weight())
                ops.append(kn.COUNT)
                args.append(add(sets, count_set(expr)))
            elif isinstance(expr, ss.internals.expressions.Count) and (self.split_states(expr.states)[1] or expr.weighted): # Another disease's states, or a weighted count of diseases tracked jointly, counted once a step, as a function of the sim is
                if id(expr) not in self.foreign_pars:
                    self.foreign_pars[id(expr)] = ss.par.inline((lambda e: lambda sim: self.count_expr(e))(expr), name=f'{ss.internals.expressions.format_expr(expr)} (counted by its disease)')
                return flatten(self.foreign_pars[id(expr)], strain, routes, rtr)
            elif isinstance(expr, ss.internals.expressions.Count) and expr.kind == 'group': # In the group itself (see at_levels())
                ops.append(kn.GROUP)
                args.append(add(sets, count_set(expr)))
            elif isinstance(expr, ss.internals.expressions.Count) and not expr.weighted and expr.kind != 'total' and any(self.own_dims(state) for state in expr.states): # A count that is not people with dimensions of its own (see level_counts())
                return flatten(self.level_counts(expr), strain, routes, rtr)
            elif isinstance(expr, ss.internals.expressions.HeldFrac): # The fraction holding a product, worked out once a step
                if id(expr) not in self.foreign_pars:
                    self.foreign_pars[id(expr)] = ss.par.inline((lambda e: lambda sim: self.held_frac(e))(expr), name=f'{expr} (worked out each step)')
                return flatten(self.foreign_pars[id(expr)], strain, routes, rtr)
            elif isinstance(expr, ss.internals.expressions.Count):
                ops.append(kn.COUNT if expr.kind == 'n' else kn.TOTAL if expr.kind == 'total' else kn.FRAC)
                args.append(add(sets, count_set(expr)))
            elif isinstance(expr, ss.internals.expressions.Prop): # A value for each group, which does not change (a condition on states: for the state the flow leaves)
                key = (id(expr), getattr(self._src, 'name', None))
                if key not in self.foreign_pars:
                    self.foreign_pars[key] = ss.par.inline(self.prop(expr.cond), name=str(expr.cond))
                return flatten(self.foreign_pars[key], strain, routes, rtr)
            elif isinstance(expr, ss.internals.expressions.attr): # A trait, at the mean of its distribution (see attr())
                if id(expr) not in self.foreign_pars:
                    self.foreign_pars[id(expr)] = ss.par.inline(self.attr(expr), name=f'{expr.name} (its mean)')
                return flatten(self.foreign_pars[id(expr)], strain, routes, rtr)
            elif isinstance(expr, ss.State):
                routes = routes[expr.name] if isinstance(routes, dict) else routes # Under the partner-change model, for each source state
                ops.append(kn.EXPOSURE)
                args.append(add(exposures, (expr.name, strain, None if routes is None else tuple(tuple(np.atleast_1d(r).tolist()) for r in routes), None if rtr is None else (rtr[0].name, rtr[1].name), None if shared.flow is None else id(shared.flow)), (expr, routes, rtr, shared.flow)))
            else:
                errormsg = f'"{self.mod.name}" has a rate with a part the compartmental solvers cannot work out: {expr!r}'
                raise TypeError(errormsg)
            return 1

        depth = 1
        n_local = 0 # The most parts any rate keeps of its own (see ss.solvers.numba.compartmental.LOAD)
        flow_uses = [{} for flow in self.flows]
        reps = dict() # A part of each kind, for working out those several rates share
        for flow,uses in zip(self.flows, flow_uses):
            if flow.dynamic:
                count_uses(flow.expr, uses, reps)
        if not isinstance(self.solver, ss.solvers.gillespie) and self.joint is None: # The parts several rates share, worked out first; not for the exact solver (whose places work out a few rates at a time) or for diseases tracked jointly (whose program is joined rate by rate)
            n_flows = {}
            for uses in flow_uses:
                for k in uses:
                    n_flows[k] = n_flows.get(k, 0) + 1
            shared.common = {k:i for i,k in enumerate(k for k,n in n_flows.items() if n > 1 and plain(reps[k]))}
            for k in shared.common:
                if k not in shared.done:
                    depth = max(depth, flatten(reps[k], None, keep=False))
        starts[0] = len(ops)
        for flow,uses in zip(self.flows, flow_uses):
            if flow.dynamic:
                routes = (flow.routes if flow.routes is not False else self.route_betas(flow)) if flow.kind == 'contact' else None
                rtr = (flow.tr, flow.state) if flow.kind == 'contact' and self.route_mods(flow.tr) else None
                shared.uses, shared.local = uses, {}
                shared.done = {k:shared.common[k] for k in shared.common}
                shared.flow = flow if flow.kind == 'contact' and self.saturates else None # Over a network whose edges saturate, each flow by contact has its own exposures, each with the factor of its own rate
                with self.evaluating(src=flow.state):
                    depth = max(depth, flatten(flow.expr, flow.strain, routes, rtr))
                shared.flow = None
                if flow.held: # Times the people in its source, in its own group
                    ops += [kn.GROUP, kn.MUL]
                    args += [add(sets, (flow.src,)), 0]
                    depth = max(depth, 2)
                sigma = flow.tr.noise if flow.tr.people else None # A count changes as its expected value
                if sigma is not None: # Times gamma noise, drawn in each substep (see ss.solvers.numba.compartmental.NOISE)
                    check(sigma)
                    ops.append(kn.NOISE)
                    args.append(add(pars, ('number', repr(float(sigma.raw))) if sigma.literal and sc.isnumber(sigma.raw) else id(sigma), sigma))
                n_local = max(n_local, len(shared.local))
            else:
                for leaf in ([] if flow.expr is None else flow.expr.leaves) + sc.tolist(self.dwells.get(flow.tr.name, Bunch(par=None)).par):
                    check(leaf)
            starts.append(len(ops))
        for cv in self.conveyors: # After the flows' operations, each conveyor's (its flow, then its slots): see ss.solvers.numba.compartmental.convey()
            ops += [kn.CONVEY]*(len(cv.slots) + 1)
            args += [next(i for i,flow in enumerate(self.flows) if flow is cv.flow)] + cv.slots
            starts.append(len(ops))
        for tr in (self.flow_births(kernels=True) if self.integer else []): # And each birth driven by a flow (its own flow, the transition that drives it, and whether each has the same number of children): see ss.solvers.numba.compartmental.add_births()
            ops += [kn.BIRTH]*3
            args += [next(i for i,flow in enumerate(self.flows) if flow.tr is tr), self.tr_index[tr.birth_on.name], int(self.n_children(tr)[1])]
            starts.append(len(ops))

        mover_pars = [] # The row of consts of each mover's rate, if it is a parameter that a whole run takes at each step (see par_transfer()), or -1
        moving = self.sim.contact_rates.varying_amount() # The amount of movement between places, if it changes during the run, as a row of consts too
        if moving is not None and moving.module is not self.mod:
            errormsg = f'the movement between places changes during the run, by "{moving.module.name}.pars.{moving.name}", which in a compartmental run "{self.mod.name}" does not see; give each disease the places in its own stratify(), or run with solver="abm"'
            raise ss.CapabilityError(errormsg)
        for mover in self.movers:
            tf = mover.transfer
            if tf is not None and self.par_transfer(tf):
                check(tf.rate)
                mover_pars.append(add(pars, id(tf.rate), tf.rate))
            elif tf is None and mover.scaled and moving is not None:
                check(moving)
                mover_pars.append(add(pars, id(moving), moving))
            else:
                mover_pars.append(-1)
        if moving is not None:
            check(moving)
        sh_par = add(pars, id(moving), moving) if moving is not None and self.sim.contact_rates.frac is not None else -1
        cap_par, cap_set = [], [] # The capacity of each flow's transition, as a row of consts, and the set of its destination's compartments (see ss.solvers.numba.compartmental.cap_flows())
        for flow in self.flows:
            cap = getattr(flow.tr, 'capacity', None)
            if cap is not None:
                check(cap)
            cap_par.append(-1 if cap is None else add(pars, id(cap), cap))
            cap_set.append(-1 if cap is None else add(sets, tuple(self.state_comps[flow.tr.dest[0].name])))
        self.latch_rows = {id(e):latches[part_key(e)] for e in self.latches if part_key(e) in latches} # Equal latches share a row
        for p in self.branch_pars(): # Branch probabilities that vary in time, which the kernels take from the tables (see init_branches())
            check(p)
        return sc.obj(pars=pars, sets=sets, exposures=exposures, ops=ops, args=args, starts=starts, depth=depth + len(shared.common) + n_local, mover_pars=mover_pars, sh_par=sh_par, cap_par=cap_par, cap_set=cap_set, n_latch=len(latches))

    def program_mixing(self):
        """ The mixing as the kernels take it: the groups of each place, and the arrays of each term """
        sim = self.sim
        mixing = sim.contact_rates
        ng = self.n_groups
        place_of = np.array(mixing.places) if mixing.space is not None else np.zeros(ng, dtype=int)
        pl_starts, pl_groups = by_level(place_of, place_of.max() + 1)
        self._local_mixing = all(term.kind == 'homogeneous' for term in mixing.terms) and (mixing.space is None or mixing.time_frac is None or (self.at_home(mixing.time_frac) and mixing.varying_amount() is None))

        # Exposure: each group is in one cell of each mixing term, and the cells are mixed by the time fraction between places and the term's matrix between levels (see ContactRates.term_exposure())
        nt = len(mixing.terms)
        sizes = np.ones(nt, dtype=int)
        block = np.ones(nt, dtype=int)
        levels = np.zeros((nt, ng), dtype=int)
        use = np.zeros((3, nt), dtype=bool) # Whether the time fraction is used before prevalence is worked out, the matrix after, and then the time fraction
        for t,term in enumerate(mixing.terms):
            if term.kind == 'homogeneous' and mixing.space is not None: # People mix where they are
                levels[t] = mixing.places
                sizes[t] = sim.groups.strats[mixing.space].n
                use[:, t] = [mixing.frac is not None and mixing.present, False, mixing.frac is not None]
            elif term.kind != 'homogeneous':
                levels[t] = term.cells if 'cells' in term else sim.groups.group_coords[:, term.dim]
                block[t] = len(term.matrix)
                sizes[t] = term.get('size', block[t])
                use[:, t] = [bool(term.get('pre')), True, bool(term.get('post'))]
        mat = np.zeros((nt, block.max(), block.max()))
        for t,term in enumerate(mixing.terms):
            if use[1, t]:
                mat[t, :block[t], :block[t]] = term.matrix
        return sc.obj(pl_starts=pl_starts, pl_groups=pl_groups, nt=nt, sizes=sizes, block=block, levels=levels, use=use, mat=mat, frac=mixing.frac)

    def init_exposures(self, rates):
        """ What each operation that reads an exposure needs, kept for each run, and the parameters of the operations """
        self.prog_pars = list(rates.pars.values())
        self.prog_exposures = []
        self.prog_routes = [] # The beta of each term of the mixing, for an exposure through a transmission with a beta for each route (or None)
        self.prog_rtrs = [] # The transmission and its source state, for an exposure through a transmission that modifiers act on, on some routes (or None)
        self.prog_flows = [] # The flow whose own exposure it is, over a network whose edges saturate (or None: see saturation())
        for (name,strain,key,rkey,fkey),(state,routes,rtr,flow) in rates.exposures.items():
            rates.sets.setdefault(self.exposure_comps(name))
            masked = strain is not None and self.applies[name][self.strain] # Only the people who carry this strain
            self.prog_exposures.append((state, self.strain_weights[self.sim.groups.group_coords[:, self.strain], strain] if masked else 1.0))
            self.prog_routes.append(routes)
            self.prog_rtrs.append(rtr)
            self.prog_flows.append(flow)
        return

    def exposure_comps(self, name):
        """ The set of an exposure in the program: of a state, by its name, or of a count that the contact matrices act on, which is its key (see `flatten_rates()`) """
        return name if isinstance(name, tuple) else tuple(self.state_comps[name])

    def exposure_trans(self, state, mask):
        """ The infectiousness of an exposure in the program, by group: of a state, with its modifiers and strain (mask); 1 for a count (whose state is None) """
        return 1.0 if state is None else state.rel_trans*self.mult_raw('rel_trans', state=state)*mask

    def make_program(self, rates, mix):
        """ The arrays of the kernels' program (see `ss.solvers.numba.compartmental.Program`), with what is set later (by `set_contacts()` and `pack_targets()`, and each step) left empty """
        sim = self.sim
        mixing = sim.contact_rates
        kn = ss.solvers.numba.compartmental
        ng, nf, nt = self.n_groups, len(self.flows), mix.nt
        exposures = rates.exposures
        by_group = self.contacts_by_group = any(routes is not None for routes in self.prog_routes) or any(getattr(m, '_who_now', None) is not None for m in self.net_mods) or any(self.prog_rtrs) or self.saturates # Contacts by exposure and group: see set_contacts()
        by_group = self.contacts_by_group = by_group or any(np.ndim(self.contact_mult(term.name)) for term in mixing.terms) # e.g. a modifier of a network's contacts by age (ss.by)
        frac = mix.frac # Sparse, or None if no place shares its people
        if frac is not None:
            frac.sort_indices() # A full matrix of entries is read as one, in order (see ss.solvers.numba.compartmental.frac())
        sh_pair = np.array([np.repeat(np.arange(frac.shape[0]), np.diff(frac.indptr)), frac.indices] if frac is not None else [[], []], dtype=int)
        sh_val = frac.data.astype(float) if frac is not None else np.zeros(0)
        setlist = list(rates.sets)
        members = [[m if isinstance(m, tuple) else (m, -1) for m in item] for item in setlist] # A weighted count's are (compartment, row of its weight)
        order = {id(flow):i for i,flow in enumerate(self.flows)}
        flat = lambda lists: np.array([i for item in lists for i in item], dtype=int)
        ends = lambda lists: np.cumsum([0] + [len(item) for item in lists])

        return kn.Program(
            n_trans    = self.n_trans,
            src        = np.array([-1 if flow.src is None or flow.kind == 'conveyor' or flow.held else flow.src for flow in self.flows], dtype=int), # The types are given for a disease with no flows
            named      = np.array([flow.named for flow in self.flows], dtype=bool),
            index      = np.array([flow.index for flow in self.flows], dtype=int),
            record     = np.full(nf, -1),
            inflow     = np.array([np.full(ng, self.n_children(flow.tr)[0]) if flow.src is None and getattr(flow.tr, 'birth_on', None) is not None else self.inflow_split(flow.tr) if flow.src is None else np.ones(ng) if flow.held else np.zeros(ng) for flow in self.flows], dtype=float).reshape(nf, ng), # For the flow out of a conveyor, set by the ODE each step (see ss.solvers.numba.compartmental.convey()); for births driven by a flow, whose own rate is 0, the children each time
            fixed      = np.zeros((nf, ng)),
            mult       = np.ones((nf, ng)),
            depth      = rates.depth,
            starts     = np.array(rates.starts, dtype=int),
            ops        = kn.check_ops(rates.ops),
            args       = np.array(rates.args, dtype=int),
            consts     = np.zeros((len(rates.pars), ng)),
            set_starts = ends(setlist),
            set_comps  = flat([[c for c,row in item] for item in members]),
            set_w      = flat([[row for c,row in item] for item in members]),
            people     = np.array([c for c in self.people_comps if self.uninfected is None or self.comps[c].state.name in self.uninfected], dtype=int), # The population a rate divides by: in a branching process, the uninfected
            has_det    = any(self.det_flow(flow) for flow in self.flows),
            det        = np.array([self.det_flow(flow) for flow in self.flows], dtype=bool),
            places     = np.array(mixing.places) if mixing.space is not None else np.zeros(ng, dtype=int),
            n_places   = sim.groups.strats[mixing.space].n if mixing.space is not None else 1,
            exp_set    = np.array([setlist.index(self.exposure_comps(name)) for name,strain,key,rkey,fkey in exposures], dtype=int),
            exp_n      = np.array([isinstance(name, tuple) for name,strain,key,rkey,fkey in exposures], dtype=bool),
            rel_trans  = np.ones((len(exposures), ng)),
            levels     = mix.levels,
            sizes      = mix.sizes,
            block      = mix.block,
            contacts   = np.array([term.get('contacts', 1.0) for term in mixing.terms], dtype=float).reshape(1, nt, 1)*np.ones((len(exposures), 1, ng) if by_group and exposures else (1, 1, 1)),
            use        = mix.use,
            mat        = mix.mat,
            sh_pair    = sh_pair,
            sh_val     = sh_val,
            tgt_starts = np.zeros(nf + 1, dtype=int),
            tgt_comp   = np.zeros(0, dtype=int),
            tgt_w      = np.zeros((0, ng)),
            tgt_map    = np.zeros(0, dtype=int),
            tgt_rec    = np.zeros(0, dtype=int),
            crd_starts = np.zeros(nf + 1, dtype=int),
            crd_index  = np.zeros(0, dtype=int),
            crd_w      = np.zeros((0, ng)),
            crd_parent = np.zeros(0, dtype=int),
            maps       = np.zeros((0, ng, ng)),
            n_movers   = len(self.movers),
            mov_starts = np.array([ends([mover.comps for mover in self.movers]), ends([mover.matrix.data for mover in self.movers])], dtype=int),
            mov_comps  = flat([mover.comps for mover in self.movers]),
            mov_pair   = np.array([flat([np.repeat(np.arange(ng), np.diff(mover.matrix.indptr)) for mover in self.movers]), flat([mover.matrix.indices for mover in self.movers])], dtype=int).reshape(2, -1),
            mov_rate   = np.zeros(sum(mover.matrix.nnz for mover in self.movers)),
            mov_base   = np.concatenate([matrix.data for matrix in self.mover_rates(base=True)] + [np.zeros(0)]),
            mov_par    = np.array([row for mover,row in zip(self.movers, rates.mover_pars) for _ in range(mover.matrix.nnz)], dtype=int),
            src_starts = ends(list(self.by_src.values())),
            src_flows  = flat([[order[id(flow)] for flow in flows] for flows in self.by_src.values()]),
            src_chain  = np.array([self.chains[src][0] if src in self.chains else 0 for src in self.by_src], dtype=int),
            src_stage  = np.array([order[id(self.chains[src][1])] if src in self.chains else -1 for src in self.by_src], dtype=int),
            src_last   = np.array([order[id(self.chains[src][2])] if src in self.chains else -1 for src in self.by_src], dtype=int),
            local      = False, # Set in pack_targets()
            pl_starts  = mix.pl_starts,
            pl_groups  = mix.pl_groups,
            tgt_par    = np.zeros(0, dtype=int), # Set in pack_targets()
            crd_par    = np.zeros(0, dtype=int),
            sh_par     = np.full(len(sh_val), rates.sh_par, dtype=int),
            sh_base    = mixing.base.data.astype(float) if rates.sh_par >= 0 else np.zeros(len(sh_val)),
            cap_par    = np.array(rates.cap_par if any(k >= 0 for k in rates.cap_par) else [], dtype=int), # None, if no transition has a capacity, so the kernels skip it
            cap_set    = np.array(rates.cap_set if any(k >= 0 for k in rates.cap_par) else [], dtype=int),
        )

    def set_contacts(self):
        """ The contacts through each term of the mixing in the program, times the modifiers of the network's contacts and of a transmission on a route; by exposure and group, with the beta of each route, if they differ by any of these """
        p = self.program
        terms = self.sim.contact_rates.terms
        by_group = self.contacts_by_group # As the program was made with them (see make_program()), also with one exposure in one group
        if not self.prog_exposures or (p.contacts.shape[0] == p.contacts.shape[2] == 1 and not self.net_mods and not by_group): # Not used, or as built
            return
        mults = [self.contact_mult(term.name) for term in terms] if self.net_mods else [1.0]*len(terms)
        for e in range(p.contacts.shape[0]):
            routes = self.prog_routes[e] if p.contacts.shape[0] > 1 or p.contacts.shape[2] > 1 or by_group else None
            rmults = self.route_mults(*self.prog_rtrs[e]) if self.prog_rtrs[e] is not None else [1.0]*len(terms)
            for t,term in enumerate(terms):
                beta = (1.0 if routes is None else routes[t])*rmults[t]
                self.set_program('contacts', (e, t), term.get('contacts', 1.0)*mults[t]*beta*self.saturation(e, term, beta))
        return

    @property
    def saturates(self):
        """ Whether a term of the mixing is a network whose edges each transmit at most once in a step (see `saturation()`) """
        return any(term.get('edges') is not None for term in self.sim.contact_rates.terms)

    def saturation(self, e, term, beta=1.0):
        """
        The fraction of the transmission of mass action that a network's edges give as agents: (1 − e^(−b·D))/(b·D), for edges that
        transmit at rate b over a step D (the longer of the network's and the disease's), by group (of the people who would be
        infected); 1 for any other term of the mixing

        As agents, an edge transmits at most once to its susceptible end in a step, with every factor of its hazard in the exponent
        (see `ss.Network.transmit()`), so the force of infection through K contacts per unit time is K·(1 − e^(−b·D))/D, not K·b
        (see `ss.solvers.ContactRates.edge_dur()`). Each flow by contact has its own exposures here (see `flatten_rates()`), so b is that
        flow's own: the coefficient of the exposure's state in its rate (with a beta for each route, that route's, given as `beta`),
        times the susceptibility of each group, its modifiers, and the mean infectiousness of the state. A flow from several source
        states takes the factor of each, not that of their mean. It is worked out each step, so a beta that varies in time is followed.

        Args:
            e (int): the exposure in the program
            term (obj): the term of the mixing
            beta (float/array): the beta of the term's route, already in the contacts (1 if the beta is in the rate)
        """
        if term.get('edges') is None:
            return 1.0
        if 'edge_dur' not in term:
            term.edge_dur = ss.solvers.ContactRates.edge_dur(term.edges, self.sim)
        D = None if term.edge_dur is None else max(term.edge_dur, float(ss.solvers.engine.convert(self.mod.dt, self.sim.unit_base))) # The disease transmits only at its own steps, over the edges there are then
        flow = self.prog_flows[e]
        state, mask = self.prog_exposures[e]
        if D is None or flow is None or state is None:
            return 1.0
        coef = next((c for s,c in flow.tr.terms.items() if s.name == state.name), None)
        if coef is None:
            return 1.0
        with self.evaluating(strain=flow.strain, routes=self.prog_routes[e], rtr=self.prog_rtrs[e], src=flow.state): # A beta for each route is 1 here, and given as beta
            rate = np.asarray(self.eval(coef), dtype=float)
        trans = np.asarray(self.exposure_trans(state, mask), dtype=float)
        trans = trans[trans > 0].mean() if np.any(trans > 0) else 0.0
        bD = np.broadcast_to(np.asarray(beta*rate*self.flow_mult(flow)*trans, dtype=float)*D, self.n_groups)
        return np.divide(-np.expm1(-bD), bD, out=np.ones(self.n_groups), where=bD > 1e-12)

    def route_mods(self, tr):
        """ Whether modifiers act on a transmission on some of its routes (`ss.modify(..., network=)`) """
        return any(self.sim.modifiers.get((self.mod.name, 'route', f'{tr.name}@{term.name}')) for term in self.sim.contact_rates.terms)

    def route_mults(self, tr, state):
        """ The multiplier on the contacts through each term of the mixing, from the modifiers of a transmission on that route: `1 − frac·(1 − multiply)`, a number or one for each group (of the people who would be infected) """
        out = []
        for term in self.sim.contact_rates.terms:
            mult = 1.0
            for m in self.sim.modifiers.get((self.mod.name, 'route', f'{tr.name}@{term.name}')) or []:
                if m.active:
                    mult = mult*self.reduce(m.apply(1.0, self), state=state, what=f'{tr.name} on {term.name}')
            out.append(mult)
        return out

    @staticmethod
    def expr_key(out):
        """ What a function's expression is made of, to tell when it changes: its text, and the exact value of each number in it (None if it is not an expression) """
        if not isinstance(out, ss.internals.expressions.Expr):
            return None
        return (ss.internals.expressions.format_expr(out), tuple(repr(leaf.raw) for leaf in out.leaves if isinstance(leaf, ss.par)))

    def prog_value(self, par):
        """ The value of a parameter in the program: a beta for each route is 1 here (with any modifiers), since it is applied to the exposure through each (see `set_contacts()`) """
        return self.modified(par, 1.0) if (isinstance(par.raw, dict) or id(par) in self.routed) else self.value(par)

    @staticmethod
    def det_flow(flow):
        """ Whether a flow is of a state that is not people, so is never drawn as whole events """
        return not (flow.state.people if flow.src is not None else flow.tr.dest[0].people)

    def pack_targets(self):
        """ Put where each flow goes into the program; done again whenever a branch probability changes """
        ng = self.n_groups
        maps = dict() # Each map that is used, once

        def which(dim_map):
            if dim_map is None:
                return -1
            maps.setdefault(id(dim_map), dim_map)
            return list(maps).index(id(dim_map))

        self._weights = [item[1] for flow in self.flows for item in flow.targets + flow.credits] # To tell when they change
        targets = [(ind, w, which(dim_map)) for flow in self.flows for ind,w,dim_map in flow.targets + self.emptied(flow)]
        credits = [(ind, w, par + start if par >= 0 else par) for flow,start in zip(self.flows, np.cumsum([0] + [len(flow.credits) for flow in self.flows])) for ind,w,par in flow.credits]
        tgt_w, crd_w = self.target_weights()
        held = self.branch_par if self.branch_par is not None and len(self.branch_par[0]) == len(targets) and len(self.branch_par[1]) == len(credits) else None
        self.program = self.program._replace(
            record     = np.array([which(flow.record) for flow in self.flows], dtype=int),
            tgt_starts = np.cumsum([0] + [len(flow.targets) + len(self.emptied(flow)) for flow in self.flows]),
            tgt_comp   = np.array([item[0] for item in targets], dtype=int),
            tgt_w      = tgt_w,
            tgt_map    = np.array([item[2] for item in targets], dtype=int),
            tgt_rec    = np.array([rec for flow in self.flows for rec in flow.recs + [-1]*len(self.emptied(flow))], dtype=int),
            crd_starts = np.cumsum([0] + [len(flow.credits) for flow in self.flows]),
            crd_index  = np.array([item[0] for item in credits], dtype=int),
            crd_w      = crd_w,
            crd_parent = np.array([item[2] for item in credits], dtype=int),
            maps       = np.array(list(maps.values()), dtype=float).reshape(len(maps), ng, ng),
            tgt_par    = held[0] if held is not None else np.full(len(targets), -1),
            crd_par    = held[1] if held is not None else np.full(len(credits), -1),
        )
        capped = [flow for flow in self.flows if getattr(flow.tr, 'capacity', None) is not None]
        for flow in capped: # Those it takes over the capacity go back to its source, by its own flow (see ss.solvers.numba.compartmental.cap_flows())
            others = [f for f in self.flows if f.tr is flow.tr and f is not flow]
            tr = flow.tr
            if flow.src is None or others or len(tr.dest) != 1 or tr.stays or tr.may_die or not tr.people or flow.credits or any(r >= 0 for r in flow.recs) or any(dim_map is not None for ind,w,dim_map in flow.targets) or flow.record is not None or self.joint is not None:
                why = 'into several states' if len(tr.dest) != 1 or tr.stays or tr.may_die else 'out of a state in stages' if others else 'of counts that are not people' if not tr.people else 'of diseases tracked jointly' if self.joint is not None else 'that moves people between groups or is counted as other transitions'
                fix = f'give each destination its own transition, with the capacity on one, e.g. {flow.state.name} >> H @ 0.3*rate with capacity=, and {flow.state.name} >> R @ 0.7*rate' if why == 'into several states' else 'run it with solver="abm"'
                raise ss.CapabilityError(f'"{self.mod.name}.{tr.name}" has a capacity, which in compartments is for a transition at a rate from one state into one other, not one {why}; {fix}')
        local = self._local_mixing and not maps and not capped and not len(self.latch_on) and self.program.contacts.shape[0] == self.program.contacts.shape[2] == 1 and all(flow.record is None for flow in self.flows) # Places do not affect each other within a step: see ss.solvers.numba.compartmental.gillespie_places() (which has no start of the step, where a latch is worked out)
        self.program = self.program._replace(local=local and (not isinstance(self.solver, ss.solvers.gillespie) or self.certain() is None)) # The exact solver place by place works out its own rates, so does not take an infinite one (and only it reads this)
        return

    @staticmethod
    def emptied(flow):
        """ The target that empties the last slot of a conveyor, for the flow out of it (see `ss.solvers.numba.compartmental.convey()`) """
        return [(flow.src, -1.0, None)] if flow.kind == 'conveyor' else []

    def target_weights(self):
        """ The fraction of each flow that goes to each of its targets, and that each of its credits counts, by group, as the program holds them (see `pack_targets()`) """
        ng = self.n_groups
        xp = self.xp
        weights = lambda ws: xp.array([xp.broadcast_to(w, ng) for w in ws], dtype=float).reshape(len(ws), ng)
        return weights([item[1] for flow in self.flows for item in flow.targets + self.emptied(flow)]), weights([item[1] for flow in self.flows for item in flow.credits])

    def time_branches(self):
        """
        Whether a branch probability varies in time (an `ss.timeseries`, or an `ss.by` of them), so that the kernels take where people go from a row of
        the tables at each step (see `branch_rows()`); not for diseases tracked jointly, nor where the groups people land in depend on the fractions
        """
        return bool(self.branch_pars())

    def branch_pars(self):
        """ The parameters in branch probabilities that vary in time, if the kernels take them from the tables (see `time_branches()`) """
        if self.joint is not None or self._landed:
            return []
        leaves = [leaf for tr in self.graph.transitions.values() for p in sc.tolist(tr.p) + [tr.p_die, tr.p_stay] if p is not None for leaf in p.leaves if timed(leaf)] # With the chances of ss.dead and ss.stay, kept apart from p
        return list({id(leaf):leaf for leaf in leaves}.values())

    def time_series(self, pars=None, at=0.5):
        """ Each value that varies in time (or each of `pars`) at every step of the run (at its middle, or with `at`, its start (0) or end (1): see `table_years()`), as steps by groups (one group, if it is the same for all), worked out once for as long as it is the same (see `tables()`) """
        series = dict()
        for par in (self.time_pars if pars is None else pars):
            raw = par.raw
            if not self.checking: # Traced (see xp): not kept
                vals = raw.series(self.table_years(raw, at), self.sim, self.convert)
                series[id(par)] = self.xp.asarray(vals, dtype=float).reshape(len(vals), -1)
                continue
            kept = self.series.get((id(par), at))
            inner = tuple(p.raw for p in (raw.pars if isinstance(raw, ss.internals.parameters.TimeValue) else [])) # The values of any parameters inside it, which can change between runs
            if kept is None or kept[0] is not raw or kept[2] != inner:
                vals = raw.series(self.table_years(raw, at), self.sim, self.convert) # Every year at once (its values converted, then interpolated as numbers, as held_value() takes them; for an ss.by, years by groups)
                kept = self.series[(id(par), at)] = (raw, np.array(vals, dtype=float).reshape(len(vals), -1), inner)
            series[id(par)] = kept[1]
        return series

    def branch_rows(self):
        """
        The fractions of the targets and credits that vary in time with a branch probability (see `time_branches()`), at every step of the run at
        once, from the values at each step as the tables take them: the targets and credits that vary, and their fractions, as steps by those by
        groups, as rows of consts for the kernels to set them from at each step (see `ss.solvers.numba.compartmental.set_targets()`)
        """
        npts, ng = self.mod.t.npts, self.n_groups
        now = (self.entry, self._target_key, [(flow.targets, flow.credits, flow.recs) for flow in self.flows]) # The targets as they are now, which the program holds, put back afterwards (rather than worked out again)
        self.cache.clear()
        self.cache.update(self.time_series(self.time_pars + [par for par in self.branch_pars() if not any(par is p for p in self.time_pars)]))
        self.cache['series'] = True # So the tape, which is for one step, is not used (see tape_values())
        self._target_key = None
        self.update_targets(pack=False)
        steps = lambda ws: np.array([np.broadcast_to(w if np.ndim(w) == 2 else np.reshape(w, (1, -1)), (npts, ng)) for w in ws], dtype=float).reshape(len(ws), npts, ng).swapaxes(0, 1)
        tws = steps([item[1] for flow in self.flows for item in flow.targets + self.emptied(flow)])
        cws = steps([item[1] for flow in self.flows for item in flow.credits])
        self.cache.clear()
        self.entry, self._target_key, targets = now
        for flow,(tgts, creds, recs) in zip(self.flows, targets):
            flow.targets, flow.credits, flow.recs = tgts, creds, recs
        vary = lambda ws: np.flatnonzero(np.any(ws != ws[:1], axis=(0, 2)))
        vt, vc = vary(tws), vary(cws)
        return vt, vc, np.concatenate([tws[:, vt], cws[:, vc]], axis=1)

    def init_branches(self):
        """ Where people go at each step of the run, if a branch probability varies in time (see `branch_rows()`), and a row of consts in the program for each fraction that does; before the tables are worked out, which add these rows """
        if not self.time_branches():
            self.branch_par = self.branch_vals = None
            return
        key = [*self.par_values(), self.mod_values(), self.mod.t.npts]
        if self.branch_key != key:
            vt, vc, vals = self.branch_rows()
            n = len(self.prog_pars)
            tp, cp = np.full(len(self.program.tgt_w), -1), np.full(len(self.program.crd_w), -1)
            tp[vt] = n + np.arange(len(vt))
            cp[vc] = n + len(vt) + np.arange(len(vc))
            self.branch_par, self.branch_vals, self.branch_key = (tp, cp), vals, key
        n = len(self.prog_pars) + self.branch_vals.shape[1]
        if self.program.consts.shape[0] != n or not np.array_equal(self.program.tgt_par, self.branch_par[0]):
            self.program = self.program._replace(consts=np.zeros((n, self.n_groups)), tgt_par=self.branch_par[0], crd_par=self.branch_par[1])
        return

    def set_program(self, name, idx, val):
        """ Put a value in a part of the program: in place, or while the model is traced (see `xp`), in a new program with a new JAX array for that part """
        if self.checking:
            getattr(self.program, name)[idx] = val
        else:
            self.program = self.program._replace(**{name:self.put(getattr(self.program, name), idx, val)})
        return

    def refresh_program(self):
        """ Set the numbers in the program that hold for this step: the rates that do not depend on the compartments, and the values the others use """
        if self.func_exprs and any(self.expr_key(self.call(par.raw, par)) != key for par,out,key in self.func_exprs.values()): # A function now gives another expression
            self.init_program()
        p = self.program
        mean = self.cohort_mean
        put = self.set_program
        for i,flow in enumerate(self.flows):
            if flow.dynamic:
                put('mult', i, mean(self.flow_mult(flow)))
            else:
                put('fixed', i, mean(self.flow_base(flow)*self.flow_mult(flow)))
        for i,par in enumerate(self.prog_pars):
            put('consts', i, mean(self.prog_value(par)))
        for i,(state,mask) in enumerate(self.prog_exposures):
            put('rel_trans', i, mean(self.exposure_trans(state, mask)))
        if len(p.sh_par) and p.sh_par[0] >= 0: # The movement between places, as it is this step (see ss.solvers.ContactRates.step_movement())
            put('sh_val', slice(None), self.sim.contact_rates.frac.data)
        for par,name in [(p.tgt_par, 'tgt_w'), (p.crd_par, 'crd_w')]: # Branch fractions that vary in time, as the program holds them now (see branch_rows())
            if par.size and par.max() >= 0:
                for t in np.flatnonzero(par >= 0):
                    put('consts', par[t], getattr(self.program, name)[t])
        if self.net_mods or any(self.prog_rtrs) or self.saturates:
            self.set_contacts()
        for i,matrix in enumerate(self._mover_rates):
            put('mov_rate', slice(p.mov_starts[1, i], p.mov_starts[1, i+1]), matrix.data)
        return self.program

    @property
    def at_start(self):
        """ Whether values that vary in time are taken at the start of the step: by Euler's method and the discrete-time models, which read everything there, as models written in those forms do """
        solver = self.sim.solver
        return (isinstance(solver, ss.solvers.ode) and solver.integrator in ('euler', 'discrete')) or (isinstance(solver, ss.solvers.binomial) and solver.discrete)

    @property
    def staged(self):
        """ Whether values vary smoothly in time under the ODE by RK4, which takes them at the time of each stage, from their values at the start, middle, and end of each step (see `parabola()`) """
        return self.smooth and isinstance(self.sim.solver, ss.solvers.ode) and not self.at_start

    def at_middle(self, at=0.5):
        """ Take values that vary smoothly in time at the middle of the step, which runs from time point `ti` to the next (or with `at`, at its start or end), as `tables()` does, so that a stepped run takes the same values as a whole one """
        if self.smooth and not self.at_start:
            years, ti = self.mod.t.yearvec, self.mod.t.ti
            end = years[ti+1] if ti + 1 < len(years) else years[-1] + (years[-1] - years[-2] if len(years) > 1 else 0) # As table_years() has it, to the last bit
            self.year = step_point(years[ti], end, at)
            self.cache.clear()
        return

    def settled(self):
        """
        Whether the program from the last step still holds, so the rates of this one need not be worked out again

        A module with a step of its own stops a run being taken whole, but usually changes nothing the rates depend on. So, if
        nothing else needs Python between the steps (`kernel_reason()`), the only thing that can change them is a parameter set
        by that module, which is looked for at each step, as is the amount of a modifier. Values that vary in time then come
        from the tables of a whole run. A modifier added during the run is seen at the step it is added, and from then on, as
        a modifier may do anything, each step works out its own values.
        """
        if self.steady is None:
            self.steady = self.joint is None and self.kernel_reason() is None
        self.fresh = False
        if self.steady:
            values = self.par_values()
            self.fresh = values == self.last_values
            added = self.last_values is not None and values[0] != self.last_values[0]
            self.last_values = values
            if added or (not self.fresh and self.step_rows is not None and self.step_rows is not no_tables): # The tables are out of date, so each step works out its own values from now on
                self.steady = False
        return self.fresh

    def par_values(self):
        """ What the rates are worked out from, to compare with those of the last step (see `settled()`) """
        if self.watched is None:
            self.watched = self.graph.all_pars()
        amounts = self.modifier_amounts()
        return [len(amounts), amounts, *[fingerprint(p.raw) for p in self.watched], *[fingerprint(state.rel_trans) for state,mask in self.prog_exposures if state is not None]]

    def step_tables(self):
        """ For a step in the kernels: the tables and row to take its values from, or, with these set in the program already, no tables, and a row of -1 if they are as in the last step """
        if self.fresh:
            if self.step_rows is None:
                ti = self.mod.t.ti
                self.init_branches()
                tables = self.tables() # This goes back to the start of the run
                self.sim.t.ti = self.mod.t.ti = ti
                self.cache.clear()
                self.step_rows = tuple(tables) if any(len(table) > 1 for table in tables) else no_tables
            return (no_tables, -1) if self.step_rows is no_tables else (self.step_rows, self.mod.t.ti)
        ends = []
        for at in ([0, 1] if self.staged else []): # The values at the start and end of the step too, for the ODE to take at each stage, as in a whole run (see tables())
            self.at_middle(at)
            self.refresh_program()
            ends.append([np.array(getattr(self.program, name))[None] for name in ss.solvers.backends.jax.table_fields])
        self.at_middle()
        self.refresh_program()
        self.year = None
        if ends:
            mids = [np.array(getattr(self.program, name))[None] for name in ss.solvers.backends.jax.table_fields]
            return tuple(np.concatenate([mid, *parabola(mid, *edge)], axis=1) for mid,*edge in zip(mids, *ends)), 0
        return no_tables, 0 if self.smooth else -1 # Not the same as in the last step

    def changes(self, y, flows, rates):
        """ The rate of change of each compartment at `y` from some flows at the given rates: from new infections (arrivals only), and from the others; see `next_generation()` """
        new, other = np.zeros_like(y), np.zeros_like(y)
        for flow,rate in zip(flows, rates):
            dy = new if flow.new else other
            if flow.kind == 'conveyor': # A conveyor, as stages whose stays add up to its length: half a step in its first slot and in its last, as in the ODE
                rate = 2/self.dt
            amount = rate*y[flow.src] if flow.src is not None else rate*self.inflow_split(flow.tr)
            if flow.src is not None and not flow.new:
                dy[flow.src] -= amount
            for ind,w,dim_map in flow.targets:
                dy[ind] += amount*w if dim_map is None else (amount*w) @ dim_map
        return new, other

    def chain_start(self, group):
        """
        The compartment where the people of a group of linked states (see `ss.internals.graph.Graph.linked()`) are with no immunity, for `next_generation()`:
        the first state, if it is in the group, else the one state that the group is infected from (e.g. S_H2 of a second host species), or None if it has none
        """
        graph = self.graph
        ids = {id(s) for s in group}
        if id(graph.default_state) in ids:
            first = graph.default_state
        else:
            sources = list({id(s):s for tr in graph.acquisitions for s in tr.source or [] if id(s) in ids}.values())
            if len(sources) > 1:
                errormsg = f'"{self.mod.name}" has people in states ({sc.strjoin(s.name for s in group)}) that no transition links to {graph.default_state.name}, and that are infected from more than one of them ({sc.strjoin(s.name for s in sources)}), so its R0 cannot tell which state they are in with no immunity; '
                errormsg += 'work it out from deriv() instead: with a few people in I, R0 = (dI/dt + rate·I)/(rate·I), with dI/dt from d.deriv(y) and rate the rate of leaving I'
                raise ValueError(errormsg)
            first = sources[0] if sources else None
        return None if first is None else self.state_comps[first.name][0]

    def next_generation(self, start=False, y=None):
        """
        The next-generation matrix at the disease-free state, `F V⁻¹`, over the infected compartments of every group

        The infected compartments are those of the states people are infected into or
        infect from, of any count (such as a reservoir, or infectious mosquitoes) that the
        rate of an infection uses, and of the counts that infected people's numbers move
        a count into (mosquitoes biting them). A new infection is a flow from any other
        compartment into one of these. At the disease-free state, nobody is infected, and everyone (the infected at the start too)
        is in the first state, or in the state their own chain of states starts from if no transition links it to
        the first (e.g. S_H2 of a second host species; see `chain_start()`), so R0 is in a population with no immunity; with `start=True`,
        the people not infected are as they start (and only the infected are moved), for the reproduction number at the start. Each group keeps its size, except that
        the people filled by a constant inflow (births of a number a day) and the counts filled by any inflow (mosquitoes not infected)
        are at their equilibrium, from the rates at the disease-free state. Given the compartments `y` (one row per compartment, one
        column per group), the matrix is instead at that state as it is, for the reproduction number at that time (see `ss.Disease.Rt()`).
        The matrices (sparse) are built from the rates of the flows, and those of infection by perturbing each infected state (one of its compartments) in each group in turn. Returns None if nothing moves people into an infected state.
        See `ss.Disease.R0()`.
        """
        graph = self.graph
        states = {id(s) for s in graph.infected}
        found = None
        while found != states: # Until nothing more is found, since each count found can lead to another
            found = set(states)
            for flow in self.flows: # A count that infection depends on, such as a water reservoir, and the states that infection leads to
                if flow.src is not None and id(flow.state) not in states and flow.expr is not None:
                    single = [leaf.states[0] for leaf in flow.expr.leaves if isinstance(leaf, ss.internals.expressions.Count) and len(leaf.states) == 1]
                    counts = {id(s) for s in single if not s.people}
                    by_infected = not flow.state.people and any(id(s) in states for s in single) # A count moved by the number infected, e.g. mosquitoes biting them
                    if counts or by_infected:
                        states |= counts | {id(dst) for dst in flow.tr.dest}
        infected = [i for i,comp in enumerate(self.comps) if id(comp.state) in states]
        self.update_targets()
        for flow in self.flows:
            flow.new = flow.src is not None and flow.src not in infected and any(ind in infected for ind,w,dim_map in flow.targets)
        if not any(flow.new for flow in self.flows): # Not an infection
            return None

        saved = self.y, self.held_n, self.sim.modifiers # Working out the rates sets the compartments, so they are put back afterwards, even after an error
        if y is None: # At the disease-free state, without the interventions' modifiers (a lockdown from day 0): those of connectors are part of the model, and are kept
            ivs = {id(iv) for iv in self.sim.interventions.values()}
            self.sim.modifiers = sc.ddict(list, {key:[m for m in mods if id(m) not in ivs] for key,mods in self.sim.modifiers.items()})
            self.cache.clear()
        try:
            F, V = self.ngm_parts(infected, start, y)
        finally:
            self.y, self.held_n, self.sim.modifiers = saved
            self.cache.clear()
        F.eliminate_zeros()
        rows = np.flatnonzero(np.diff(F.indptr)) # Only the compartments infection puts people in have rows of F V⁻¹ that are not zero: each is a solve with V, which is sparse
        try:
            lu = sps.linalg.splu(V.T.tocsc())
        except RuntimeError as e: # Singular
            raise np.linalg.LinAlgError(str(e)) from e
        ngm = np.zeros(F.shape)
        if len(rows):
            ngm[rows] = lu.solve(F[rows].toarray().T).T
        return ngm

    def ngm_parts(self, infected, start, y):
        """ The matrices F and V of `next_generation()`, over the infected compartments; it sets the compartments, which `next_generation()` puts back """
        graph = self.graph
        if y is not None: # At a given state, as it is, with the size of each group held, so that one more infected person adds to the infected rather than to the people (R0 × S/N in an SIR)
            y0 = np.array(y, dtype=float)
            self.held_n = y0[self.people_comps].sum(axis=0)
            settle = []
        else: # Nobody infected: the infected at the start are in the state their chain of states starts from (e.g. S), so it does not depend on how many, or on which groups they are in
            y0 = self.y.copy()
            for group in graph.linked():
                first = self.chain_start(group)
                if first is not None:
                    comps = [i for s in group for i in self.state_comps[s.name] if i != first and (i in infected or not start)] # With no immunity (not start), everyone is
                    y0[first] += y0[comps].sum(axis=0)
                    y0[comps] = 0
            for group in graph.linked(people=False): # Infected counts too (e.g. mosquitoes), in the state they are infected from
                comps = [i for s in group for i in self.state_comps[s.name]]
                sources = {flow.src for flow in self.flows if flow.new and flow.src in comps}
                if len(sources) == 1:
                    y0[sources.pop()] += y0[[i for i in comps if i in infected]].sum(axis=0)
            y0[infected] = 0
            settle = [i for i,comp in enumerate(self.comps) if i not in infected and (not comp.state.people or not start)]
        if settle: # Their equilibrium, from the rates at the disease-free state: of counts (mosquitoes not infected), and of people filled by a constant inflow (births of a number a day)
            self.y = y0
            self.cache.clear()
            gain, loss = np.zeros_like(y0), np.zeros_like(y0)
            varies = set() # People filled by an inflow that depends on the people, such as births per person, who keep their number
            for flow,rate in zip(self.flows, self.rates()):
                if flow.src is not None:
                    loss[flow.src] += rate
                elif flow.kind == 'inflow':
                    for ind,w,dim_map in flow.targets:
                        amount = rate*self.inflow_split(flow.tr)*w
                        gain[ind] += amount if dim_map is None else amount @ dim_map
                        if flow.dynamic and self.comps[ind].state.people:
                            varies.add(ind)
            for c in settle:
                if c not in varies:
                    settles = (gain[c] > 0) & (loss[c] > 0)
                    y0[c] = np.where(settles, np.divide(gain[c], loss[c], out=np.zeros_like(gain[c]), where=settles), y0[c])
        G = self.n_groups
        pos = np.full((self.n_comps, G), -1) # The row (and column) of each infected compartment of each group in F and V
        pos[infected] = np.arange(len(infected)*G).reshape(len(infected), G)
        n = pos.max() + 1
        F, V = ([], [], []), ([], [], []) # Sparse: the rows, columns, and values of their entries (summed where they repeat)
        def add(J, dst, src, block): # The change in dst (by group, rows) per person in src (by group, columns), where both are infected compartments
            if pos[dst, 0] >= 0 and pos[src, 0] >= 0:
                r, c = np.nonzero(block)
                J[0].append(pos[dst][r])
                J[1].append(pos[src][c])
                J[2].append(block[r, c])

        self.y = y0
        self.cache.clear()
        rates, movers = self.rates(), self.mover_rates()
        for flow,rate in zip(self.flows, rates): # With each rate as it is, the flows out of a compartment are its people times the rate, so their part of the matrices is the rates
            if flow.src is None:
                continue
            J, sign = (F, 1) if flow.new else (V, -1) # V is minus the change from flows other than new infections
            rate = np.broadcast_to(np.asarray(2/self.dt if flow.kind == 'conveyor' else rate, dtype=float), (G,))
            if not flow.new:
                add(V, flow.src, flow.src, np.diag(rate))
            for ind,w,dim_map in flow.targets:
                rw = np.broadcast_to(rate*w, (G,))
                add(J, ind, flow.src, sign*(np.diag(rw) if dim_map is None else (rw[:, None]*dim_map).T))
        for mover,matrix in zip(self.movers, movers):
            block = matrix.toarray().T - np.diag(matrix.sum(axis=1))
            for c in mover.comps:
                add(V, c, c, -block)
        for cv in self.conveyors:
            for i,(a,b) in enumerate(zip(cv.slots[:-1], cv.slots[1:])):
                k = (2 if i == 0 else 1)/self.dt*np.eye(G)
                add(V, a, a, k)
                add(V, b, a, -k)

        dynamic = [k for k,flow in enumerate(self.flows) if flow.dynamic] # The rates that change with the compartments (infection), by central differences, which are exact for rates that are linear or frequency-dependent in the infected
        if dynamic:
            eps = 1e-6*max(1.0, y0.sum())
            flows = [self.flows[k] for k in dynamic]
            def dynamic_rates(y):
                self.y = y
                self.cache.clear()
                return [self.flow_base(flow)*self.flow_mult(flow) for flow in flows]
            by_state = sc.ddict(list) # The rates read the compartments only as the number in each state, so one person more in any compartment of a state changes them alike: each state is perturbed once
            for i in infected:
                by_state[self.comps[i].state.name].append(i)
            for comps in by_state.values():
                i = comps[0]
                for g in range(G):
                    up, down = y0.copy(), y0.copy()
                    up[i, g] += eps
                    down[i, g] -= eps
                    diff = [(u - d)/(2*eps) for u,d in zip(dynamic_rates(up), dynamic_rates(down))]
                    new, other = self.changes(y0, flows, diff)
                    for J,col in [(F, new[infected].ravel()), (V, -other[infected].ravel())]:
                        r = np.flatnonzero(col)
                        J[0].append(np.tile(r, len(comps)))
                        J[1].append(np.repeat(pos[comps, g], len(r)))
                        J[2].append(np.tile(col[r], len(comps)))
        return [sps.csr_matrix((np.concatenate(J[2] or [[]]), (np.concatenate(J[0] or [[]]).astype(int), np.concatenate(J[1] or [[]]).astype(int))), shape=(n, n)) for J in [F, V]]

    #%% The rate of change, and the equilibrium

    @contextlib.contextmanager
    def program_at(self, t=None):
        """
        The program with its values at time `t` (default: the current time point), for `deriv()` and `equilibrium()`: yields the function
        of the compartments that gives their rate of change, from the kernels (see `ss.solvers.numba.compartmental.deriv()`), and puts
        the program and the time back as they were afterwards
        """
        name = self.mod.name
        if self.joint is not None:
            others = sc.strjoin([f'"{n}"' for n in self.joint.names if n != name])
            raise ss.CapabilityError(f'"{name}" is tracked jointly with {others} (a condition on the states of another disease), so its compartments are not its own and have no rate of change or equilibrium of their own; '
                                     f'for a steady state, start the sim earlier and let it settle (a burn-in) instead of init="equilibrium"')
        if self.conveyors:
            raise ss.CapabilityError(f'"{name}" has a fixed delay or a minimum stay, whose people move all at once at each step rather than at a rate, so its compartments have no rate of change; give it a duration with stages instead, e.g. ss.erlang(k=4, mean=ss.years(1))')
        tl, sim = self.mod.t, self.sim
        saved_ti, saved_rates = (sim.t.ti, tl.ti), getattr(self, '_mover_rates', None)
        if t is None:
            ti, year = min(max(tl.ti, 0), tl.npts - 1), tl.yearvec[min(max(tl.ti, 0), tl.npts - 1)]
        else:
            time = tl.to_time(t, name='t=')
            ti = ss.connectors.to_ti(sim, t, name='t=')
            ti -= ti > 0 and not ss.connectors.reached(tl.tvec[ti], time) # The step the time is in, not the next
            year = tl.yearvec[ti] + (time - tl.tvec[ti]).years
        p = self.program
        fields = ss.solvers.backends.jax.diff_fields + ss.solvers.backends.jax.table_fields
        saved = None if p is None else (p, [getattr(p, f).copy() for f in fields])
        try:
            sim.t.ti = tl.ti = ti
            self.year = year
            self.cache.clear()
            self.update_targets()
            self._mover_rates = self.mover_rates()
            if self.program is None:
                self.init_program()
            name_inf = self.certain()
            if name_inf is not None:
                raise ss.CapabilityError(f'"{name_inf}" of "{name}" has a probability of 1 over a period, an infinite rate, so the compartments have no rate of change; give it as a rate')
            if len(self.program.cap_par):
                raise ss.CapabilityError(f'A transition of "{name}" has a capacity, which caps its flow at each step rather than as a rate, so the compartments have no rate of change; for a steady state, start the sim earlier and let it settle (a burn-in)')
            p = self.refresh_program()
            kn, latch = self.kernels(), self.latch_on.copy()
            yield lambda y: kn.deriv(self.kernel_rng, np.ascontiguousarray(y, dtype=float).reshape(-1, *np.shape(y)[-2:]), latch, p, no_tables, -1).reshape(np.shape(y)) # For one set of compartments, or several
        finally:
            if saved is not None and not self.checking: # Traced, the program was replaced, not changed
                self.program = saved[0]._replace(**dict(zip(fields, saved[1])))
            elif saved is not None:
                self.program = saved[0]
                for f,val in zip(fields, saved[1]):
                    getattr(self.program, f)[...] = val
            sim.t.ti, tl.ti = saved_ti
            self._mover_rates = saved_rates
            self.year = None
            self.cache.clear()
        return

    def deriv(self, y=None, t=None):
        """ The rate of change of each compartment in each group at `y` (default: as they are now), with the values at time `t` (default: the current time point): see `ss.Disease.deriv()` """
        y = self.y if y is None else np.asarray(y, dtype=float)
        if y.shape != (self.n_comps, self.n_groups):
            raise ValueError(f'y of "{self.mod.name}" is its compartments by its groups, shape {(self.n_comps, self.n_groups)} (as {self.mod.name}.y is), not {y.shape}')
        with self.program_at(t) as f:
            return f(y)

    def components(self):
        """ The groups that people move between (by transfers, or births into another group), as sets that each keep their own size: the label of each group's set """
        p = self.program
        pairs = [p.mov_pair[:, p.mov_rate != 0]]
        pairs += [np.array(np.nonzero(p.maps[m])) for m in np.unique(p.tgt_map[p.tgt_map >= 0])]
        rows, cols = np.concatenate(pairs, axis=1)
        links = sps.coo_array((np.ones(len(rows)), (rows, cols)), shape=(self.n_groups, self.n_groups))
        return sps.csgraph.connected_components(links, directed=True, connection='weak')[1]

    def kept_sizes(self):
        """ The groups whose sizes are given, as the label of each group: those of every stratification but the strains, which people move between as they are infected """
        coords = self.sim.groups.group_coords
        if self.strain is not None:
            coords = np.delete(coords, self.strain, axis=1)
        return np.unique(coords, axis=0, return_inverse=True)[1].ravel()

    @staticmethod
    def growth(J, lead=None, above=0.0, m=8):
        """
        The fastest rate at which anything grows in the linear system dx/dt = J*x (the largest real part of the eigenvalues of J), and the direction that grows

        A small matrix is taken whole. For a larger one, whose eigenvalues are most of the cost of finding an equilibrium, it is estimated by
        Arnoldi's method on the inverse of (above*I - J), from one factorization, less how far it may be off: good enough to choose a step by, not to say that an equilibrium is stable.

        Args:
            J (array): the matrix
            lead (array): a guess at the direction, e.g. the last one
            above (float): a rate that nothing is expected to grow faster than (above 0)
            m (int): the number of directions to look in
        """
        n = len(J)
        if n <= 30: # Where taking all of it is about as fast
            return np.linalg.eigvals(J).real.max(), lead
        lu = spl.lu_factor(above*np.eye(n) - J, check_finite=False)
        Q, H = np.zeros((m + 1, n)), np.zeros((m + 1, m))
        lead = np.ones(n) if lead is None else lead
        Q[0] = lead/np.linalg.norm(lead)
        for j in range(m):
            w = spl.lu_solve(lu, Q[j], check_finite=False)
            for _ in range(2): # Twice, so that the directions stay at right angles
                along = Q[:j+1] @ w
                w -= along @ Q[:j+1]
                H[:j+1, j] += along
            H[j+1, j] = np.linalg.norm(w)
            if H[j+1, j] < 1e-12: # There are no more
                m = j + 1
                break
            Q[j+1] = w/H[j+1, j]
        vals, vecs = np.linalg.eig(H[:m, :m])
        vals = np.where(vals == 0, 1e-300, vals)
        off = H[m, m-1]*np.abs(vecs[-1])/np.abs(vals)**2 # How far each rate may be off (the residual of its direction, through 1/vals): a rate counts only as far as it is certain, since one that is not can be far too high
        rates = (above - 1/vals).real - off
        k = np.argmax(rates)
        return rates[k], np.abs((vecs[:, k] @ Q[:m]).real) + 1e-6 # Never quite without any direction

    def equilibrium(self, y=None, t=None, max_iter=200, warm_start=False):
        """
        The compartments at the model's equilibrium, from `y` (default: as they are now), with the values at time `t` (default: the current time point): see `ss.Disease.equilibrium()`, and `init='equilibrium'` in `ss.Disease`

        It is solved for from the compartments given (at the start, with the disease's seeding), by pseudo-transient continuation:
        implicit Euler steps of the shares that grow longer as the model settles, until they are Newton's method, so that it
        finds the equilibrium that the model goes to from its start. Each set of groups that people move between (by ageing,
        or births into another group: see `components()`) is held at its size, and its shares settle, with the people of every
        compartment changing at the same rate (0 in a population of constant size, or the rate it grows at). The size of each
        group is then put back as it started, with its people split among the compartments as at the equilibrium. If the
        equilibrium found is unstable (the disease-free one, where the disease would grow), it is moved off it and solved again.

        With `warm_start`, it is solved for from the last equilibrium found, if any, which takes about a third of the steps; in a model with more
        than one stable equilibrium, it can then be another than the one the model goes to from `y` (see `ss.Sim.restart()`).
        """
        fix = 'Start it from a burn-in instead: run a sim for long enough, and give the shares at its end as init='
        y0 = self.y.copy() if y is None else np.array(y, dtype=float)
        if y0.shape != (self.n_comps, self.n_groups):
            raise ValueError(f'y of "{self.mod.name}" is its compartments by its groups, shape {(self.n_comps, self.n_groups)} (as {self.mod.name}.y is), not {y0.shape}')
        people = np.zeros(self.n_comps, dtype=bool)
        people[self.people_comps] = True
        with self.program_at(t) as f:
            labels = self.components()
            K = labels.max() + 1
            member = (labels[None, None, :] == np.arange(K)[:, None, None]) & people[None, :, None] # The people's compartments of each set of groups
            sizes = np.array([y0[m].sum() for m in member])
            empty = sizes <= 0 # Sets of groups nobody is in, and nobody moves into from the others (e.g. those a program not yet started protects, when its protection never wanes): left empty, and solved for without them
            if empty.all():
                raise ValueError(f'"{self.mod.name}" has nobody in it, so it has no equilibrium to start from')
            on = np.flatnonzero(~member[empty].any(axis=0).ravel()) # What is solved for: all but the empty sets' compartments (flattened, as are the shares)
            member, rows = member[~empty], [] # The equation of each set replaced by its total: its largest compartment's
            for m in member:
                held = (m*np.maximum(y0, 0)).ravel()
                rows.append(np.searchsorted(on, np.flatnonzero(held == held.max())[0]))
            scale = np.broadcast_to(np.where(empty, 1.0, sizes)[labels], y0.shape).ravel() # The size of the set of each compartment and group
            lab = np.broadcast_to(np.cumsum(~empty)[labels] - 1, y0.shape).ravel()[on] # Each one's set, among those with people
            sums = member.reshape(len(member), -1)[:, on].astype(float).T # Each set's people
            def F(U): # The rate of change of the shares (each set's people summing to 1), for each row of U
                Y = np.zeros((len(U), y0.size))
                Y[:, on] = U*scale[on]
                dz = f(Y.reshape(-1, *y0.shape)).reshape(len(U), -1)[:, on]/scale[on]
                growth = (dz @ sums)/(U @ sums) # The rate each set's people grow at, so that their total stays as it is
                return dz - growth[:, lab]*U
            n = len(on)
            def slopes(u): # F, and its Jacobian by forward differences, all in one call
                du = 1e-7*np.maximum(np.abs(u), 1e-6)
                Fs = F(np.vstack([u, u + np.diag(du)]))
                return Fs[0], ((Fs[1:] - Fs[0])/du[:, None]).T
            unstable = f'The equilibrium of "{self.mod.name}" is unstable, so the model would not stay there (e.g. it keeps oscillating around it). {fix}'
            warm = warm_start and self.warm is not None and self.warm.size == n
            u = self.warm if warm else y0.ravel()[on]/scale[on]
            Fu, J = slopes(u)
            fastest = max(np.abs(np.diag(J)).max(), 1e-12)
            h = (1e8 if warm else 0.1)/fastest # Implicit Euler steps, from about a tenth of the fastest rate (or at once Newton's method, near an equilibrium)
            lead, growing = None, 0.0
            for attempt in range(3):
                settled = 0 # How many steps in a row nothing has grown: after two, the model is drawn to where it is, so the steps need not follow it there (whether it stays is checked at the end)
                for it in range(30 if warm else max_iter):
                    A = np.eye(n)/h - J
                    b = Fu.copy()
                    for m,r in zip(member, rows):
                        A[r] = m.ravel()[on]
                        b[r] = 1 - u[m.ravel()[on]].sum()
                    du = np.linalg.solve(A, b)
                    falling = (du < 0) & (u > 0)
                    frac = np.min(0.9*u[falling]/-du[falling], initial=1.0) # So that no compartment loses more than 90% of its people in one step
                    v = u + min(frac, 1.0)*du
                    v[v < 1e-15] = 0 # Emptied: less than one person in 1e15
                    done = frac >= 1 and h*fastest >= 1e6 and np.all(np.abs(du) <= 1e-10*np.abs(v) + 1e-14)
                    h = min(h*(1000 if settled >= 2 else 10), 1e12/fastest) if frac >= 1 else h/2 # Longer steps while they keep every compartment from emptying
                    u = v
                    Fu, J = slopes(u)
                    if done:
                        break
                    if settled < 2 or frac < 1: # Or again where a step empties a compartment, which long steps do on their way to an equilibrium where it is empty, though it may grow there (e.g. the infection, once immunity wanes after an epidemic)
                        growing, lead = self.growth(J, lead, above=max(2*growing, 0.02*fastest))
                        if growing > (1e-9 if n <= 30 else 1e-7)*fastest: # Steps short enough to follow a mode that grows (e.g. the infection, away from the disease-free state), which longer ones would damp
                            h = min(h, 0.5/growing)
                            settled = 0
                        else:
                            growing = 0.0
                            settled += 1
                else:
                    if warm: # Too far from the last one
                        self.warm = None
                        return self.equilibrium(y0, t, max_iter, warm_start)
                    if np.abs(Fu).max() <= 1e-12*fastest: # It is at one, with steps held short since something still grows
                        raise RuntimeError(unstable)
                    raise RuntimeError(f'The equilibrium of "{self.mod.name}" was not found in {max_iter} steps (the rate of change is still {np.abs(Fu).max():.2g} of its people per unit of time). {fix}')
                vals = np.linalg.eigvals(J)
                if vals.real.max() <= 1e-6*fastest: # Stable
                    break
                vals, vecs = np.linalg.eig(J)
                away = np.abs(vecs[:, np.argmax(vals.real)].real) # Unstable (e.g. disease-free, where the disease would grow): off it, the way it is unstable, and again
                u = u + 1e-3*away/away.max()
                h = 0.1/fastest
                Fu, J = slopes(u)
            else:
                raise RuntimeError(unstable)
        if warm_start:
            self.warm = u
        y = np.zeros(y0.size)
        y[on] = u*scale[on]
        y = y.reshape(y0.shape)
        infected = [i for s in self.graph.infected if s.people for i in self.state_comps[s.name]]
        if infected and y0[infected].any() and not y[infected].any(): # Seeded, but nobody infected at the equilibrium: said once for the sim (a fit's restarts often find it), then as a note
            msg = f'the equilibrium of "{self.mod.name}" is disease-free, with nobody infected: with these values, the infection dies out from where it starts'
            if self.warned_free:
                ss.note(msg, sim=self.sim)
            else:
                ss.warn(msg + ' (said once for this sim)')
                self.warned_free = True
        kept = self.kept_sizes()
        have, want = [np.bincount(kept, weights=vals[people].sum(axis=0))[kept] for vals in [y, y0]]
        if np.any((have <= 0) & (want > 0)):
            raise RuntimeError(f'At the equilibrium of "{self.mod.name}", some of its groups have nobody in them, though they start with people. {fix}')
        apart = np.abs(have - want)/np.where(empty, np.inf, sizes)[labels]
        if apart.max() > 0.01: # Sizes given (e.g. by a stratification's fractions) that the model does not keep: kept, but the start is not quite steady
            g, groups = np.argmax(apart), self.sim.groups
            where = ', '.join(f'{strat.name}={strat.labels[lev]}' for strat,lev in zip(groups.strats, groups.group_levels[g]) if lev >= 0)
            ss.note(f'"{self.mod.name}" starts with the shares of its equilibrium in each group, and with the sizes of the groups as given, which are not those of the equilibrium ({where}: {want[g]/sizes[labels[g]]:.1%} of its people as given, {have[g]/sizes[labels[g]]:.1%} at the equilibrium), so its start is not quite steady', sim=self.sim)
        return y*np.divide(want, have, out=np.zeros_like(want), where=have > 0)[None, :]

    #%% A whole run in the kernels

    def certain(self):
        """ The name of a transition with an infinite rate (a probability of 1 over the period) at the start, which the kernels take as everyone moving at once (see `ss.solvers.numba.compartmental.certain()`), and which JAX and the exact solver by place do not; or None (and None while traced, when it was checked at the values it was built with: see `xp`) """
        for flow in self.flows if self.checking else []:
            if flow.kind != 'conveyor' and (not flow.dynamic or flow.src is None) and np.isinf(np.asarray(self.flow_base(flow)*self.flow_mult(flow), dtype=float)).any():
                name = flow.tr.name if flow.tr is not None else 'a transition'
                if flow.src is None: # Nobody to move: a rate of arrivals
                    raise ValueError(f'"{name}" of "{self.mod.name}" brings people in at a probability of 1 over a period, an infinite rate, which in compartments is an infinite number of arrivals. Give it as a rate (e.g. ss.peryear(0.05)), or run as agents (solver="abm")')
                return name
        if self.checking and any(np.isinf(self.prog_value(par)).any() for par in self.prog_pars):
            return 'a parameter'
        return None

    def kernel_reason(self):
        """ Why the whole run cannot be taken in one call to the kernels (something in Python needs to see the model between one step and the next), in a few words, or None if it can: see `ss.solvers.why_not()` """
        return ss.solvers.why_not(self.sim, 'compiled', mods=[self.mod])

    @property
    def transfer_index(self):
        """ The position of each transfer among the flows of a whole run (after the transitions, with the other movers) """
        return {mover.name:self.n_trans + i for i,mover in enumerate(self.movers) if mover.transfer is not None and mover.name is not None} # Not the moves between the stages of a transfer

    def constant_transfer(self, tf):
        """ Whether a transfer's rate holds for the whole run, so its mover can be set once before it (see `run_args()`): a rate or duration of plain values, with no modifiers """
        if self.sim.modifiers.get((self.mod.name, 'transition', tf.name)):
            return False
        exprs = [expr for expr in [tf.rate, tf.dur] + sc.tolist(tf.p) if expr is not None]
        return all(isinstance(leaf, ss.par) and not callable(leaf.raw) and not (isinstance(leaf.raw, ss.by) and (leaf.raw.varies or isinstance(leaf.raw, ss.internals.parameters.by_func))) for expr in exprs for leaf in expr.leaves)

    def par_transfer(self, tf):
        """
        Whether a transfer's rate is a parameter that varies in time (e.g. aging at a rate given for each year), and nothing else of it does,
        so that a whole run takes it from the program's values at each step, as it does a flow's (see `ss.solvers.numba.compartmental.set_movers()`)
        """
        raw = getattr(tf.rate, 'raw', None)
        if self.sim.modifiers.get((self.mod.name, 'transition', tf.name)) or tf.dur is not None or not isinstance(tf.rate, ss.par):
            return False
        varies = isinstance(raw, ss.internals.parameters.TimeValue) or (isinstance(raw, ss.by) and not isinstance(raw, ss.internals.parameters.by_func) and raw.varies)
        return varies and all(isinstance(leaf, ss.par) and not callable(leaf.raw) and not isinstance(leaf.raw, ss.by) for p in sc.tolist(tf.p) if p is not None for leaf in p.leaves)

    def tables(self, start=0, stop=None):
        """
        The parts of the program that can change over time, at each step (or as a single entry, if nothing varies)

        A value that varies in time is worked out for every step at once. Modifiers that depend only on time are applied
        to the steps between the times they change, each span worked out at once in the same way; only a modifier that
        could change at any step (e.g. one that follows a smooth time series) is worked out step by step. The tables of a
        whole run are kept for as long as everything they are worked out from is the same, so a sim that is run again,
        with the same values, does not work them out again.

        Args:
            start (int): the first step to give the tables for (for a run taken a part at a time: see `run_parts()`)
            stop (int): the step after the last (default: to the end)
        """
        sim = self.sim
        mod = self.mod
        npts = mod.t.npts
        whole = start == 0 and stop is None
        stop = npts if stop is None else stop
        self.cache.clear()
        mods = [m for key,ms in sim.modifiers.items() if key[0] == mod.name for m in ms if not getattr(m, 'constant', False)] # Modifiers that depend on more than the parameters
        values = [*self.par_values(), self.mod_values(), npts] if whole and self.checking and all(getattr(m, 'tabulated', False) for m in mods) else None # (Not kept while traced)
        if values is not None and self.kept_tables is not None and self.kept_tables[0] == values: # The same as for the last run
            self.cache.update(self.kept_tables[2])
            return list(self.kept_tables[1])
        series = self.time_series()
        ends = [self.time_series(at=at) for at in (0, 1)] if self.staged else [] # At the start and end of each step too, for the ODE to take at each stage (see parabola())
        grouped = [] # Whether any value of each table differs by group (otherwise ss.solvers.backends.jax.capture() keeps it once for all of them)

        def table(vals):
            """ The values by group, at each step if any of them varies in time (a series over the steps), and otherwise once """
            steps = any(np.ndim(val) == 2 and len(val) > 1 for val in vals)
            grouped.append(any(np.shape(val)[-1] > 1 for val in vals if np.ndim(val))) # A series is steps by groups
            vals = [val[start:stop] if np.ndim(val) == 2 and len(val) > 1 else val for val in vals] # The steps asked for
            shape = (stop - start if steps else 1, self.n_groups)
            xp = self.xp
            if xp is np: # Filled in place, as the kernels read it (steps by values by groups)
                out = np.empty((shape[0], len(vals), shape[1]))
                for i,val in enumerate(vals):
                    out[:, i, :] = val
                return out
            return xp.array([xp.broadcast_to(val, shape) for val in vals], dtype=float).reshape(len(vals), *shape).swapaxes(0, 1)

        def values_at(series):
            """ The values of each table, with the values that vary in time as series over the steps """
            self.cache.clear()
            if series:
                self.cache.update(series)
                self.cache['series'] = True # So the tape, which is for one step, is not used (see tape_values())
            return self.step_values()

        def all_tables():
            """
            Every table, with the values that vary in time as series over the steps, and the modifiers as they are on the current step; with `ends`,
            each table with a row for each step has the parabolas of its values within each step after them (whatever they are, so that it has
            the same shape when traced: see parabola())
            """
            n = len(next(iter(series.values()))) if ends and series else 0
            if n > 1: # Worked out once for the middle, start, and end of every step together, as one series three times as long, then split
                xp = self.xp
                stacked = values_at({key:xp.concatenate([series[key], ends[0][key], ends[1][key]]) for key in series})
                third = lambda val, i: val[i*n:(i+1)*n] if getattr(val, 'ndim', 0) == 2 and len(val) == 3*n else val
                tables, *edges = [[[third(val, i) for val in vals] for vals in stacked] for i in range(3)]
            else:
                tables, edges = values_at(series), [values_at(e) for e in ends]
            for k,(mid, *edge) in enumerate(zip(tables, *edges)):
                if ends and any(np.ndim(val) == 2 and len(val) > 1 for val in mid):
                    a, b = zip(*[parabola(*vals, xp=self.xp) for vals in zip(mid, *edge)])
                    tables[k] = [*mid, *a, *b]
            return [table(vals) for vals in tables]

        changing = self.changing_steps(start, stop) if mods else None
        if not mods:
            tables = all_tables()
        elif changing is not None: # Modifiers that switch on and off at known steps: the tables of each span between them, with them as they are in it
            bounds = sorted({start, stop} | {ti for ti in changing if start < ti < stop})
            spans = []
            for a,b in zip(bounds[:-1], bounds[1:]):
                sim.t.ti = mod.t.ti = min(a, npts - 1) # The step from a, which is step a (see ss.internals.loop.Loop)
                spans.append([t[a-start:b-start] if len(t) > 1 else self.xp.broadcast_to(t[0], (b - a, *t.shape[1:])) for t in all_tables()])
            tables = [self.xp.concatenate(parts) for parts in zip(*spans)]
            grouped = [True]*4
        else: # Modifiers that could change at any step: work out every part of the program at each step (and stage), with them applied
            ss.solvers.fall_back(sim, f'the modifiers of "{mod.name}" are worked out in Python at each step before the run, since they change on steps that cannot be told in advance')
            rows = {at:[] for at in ([0.5, 0, 1] if ends else [0.5])} # At the middle of each step, and its start and end for the ODE to take at each stage (see parabola())
            for ti in range(start, stop):
                sim.t.ti = mod.t.ti = min(ti, npts - 1) # The step from ti, which is step ti (see ss.internals.loop.Loop)
                for at,vals in rows.items():
                    self.at_middle(at)
                    self.cache.clear()
                    vals.append(self.step_values())
            shape = (self.n_groups,)
            xp = self.xp
            tables = [[xp.array([[xp.broadcast_to(val, shape) for val in row[k]] for row in rs], dtype=float).reshape(len(rs), len(rs[0][k]), self.n_groups) for k in range(4)] for rs in rows.values()]
            tables = [xp.concatenate([mid, *parabola(mid, *edge, xp=xp)], axis=1) for mid,*edge in zip(*tables)] if ends else tables[0]
            grouped = [True]*4
        sim.t.ti = mod.t.ti = 0
        self.year = None
        self.cache.clear()
        self.tables_by_group = grouped
        for key,vals in series.items(): # For the results, a value is a series over the steps (and over the groups, for an ss.by)
            self.cache[key] = vals[:, 0] if vals.shape[1] == 1 else vals
            self.cache['series'] = True
        if self.branch_vals is not None and self.branch_vals.shape[1]: # Branch fractions that vary in time, as rows of consts (see init_branches())
            xp = self.xp
            consts = tables[2] if len(tables[2]) > 1 else xp.repeat(tables[2], stop - start, axis=0)
            vals = self.branch_vals[start:stop]
            if len(self.prog_pars) and consts.shape[1] == 3*len(self.prog_pars): # Staged (see parabola()), the branch fractions held over each step
                consts = xp.split(consts, 3, axis=1)
                vals = [vals, xp.zeros_like(vals), xp.zeros_like(vals)]
                tables[2] = xp.concatenate([part for pair in zip(consts, vals) for part in pair], axis=1)
            else:
                tables[2] = xp.concatenate([consts, vals], axis=1)
        if self.checking:
            tables = [np.ascontiguousarray(table) for table in tables]
        if values is not None:
            self.kept_tables = (values, tables, dict(self.cache))
        return list(tables)

    def step_values(self):
        """ The values of the four tables of the program (see `tables()`) as they are now: the fixed rate of each flow, its multiplier, the program's values, and the infectiousness of each exposure """
        mean = self.cohort_mean
        return [[0.0 if flow.dynamic else mean(self.flow_base(flow)*self.flow_mult(flow)) for flow in self.flows],
                [mean(self.flow_mult(flow)) if flow.dynamic else 1.0 for flow in self.flows],
                [mean(self.prog_value(par)) for par in self.prog_pars],
                [mean(self.exposure_trans(state, mask)) for state,mask in self.prog_exposures]]

    def mod_values(self):
        """ What the modifiers are worked out from, beyond their amounts (see `par_values()`): when they act, on whom, and how; to tell whether the tables of the last run still hold """
        keys = ['op', 'amount', 'efficacy', 'frac', 'start', 'stop', '_when_date', '_who_now', 'hold', 'until', 'networks']
        out = []
        for mods in self.sim.modifiers.values():
            for m in mods:
                vals = [getattr(m, key, None) for key in keys]
                vals = [[fingerprint(leaf) for leaf in val.leaves] if isinstance(val, ss.internals.expressions.Expr) else fingerprint(val) for val in vals] # An expression's parameters can be given new values
                out.append([id(m), vals])
        return out

    def changing_steps(self, start, stop):
        """ The steps on which the modifiers of this module change, if all they do is switch on and off at a date, so the tables need working out only on those steps; or None if they could change on any step """
        sim = self.sim
        mods = [m for key,mods in sim.modifiers.items() if key[0] == self.mod.name for m in mods if not getattr(m, 'constant', False)] # Not those that are the same at every step
        if any(not isinstance(m, ss.modify) or not m.tabulated for m in mods):
            return None
        timed = [p.name for p in self.time_pars]
        if any(kind == 'par' and name in timed for (modname, kind, name),ms in sim.modifiers.items() if modname == self.mod.name and ms): # A modifier of a value that varies in time is applied to it at each step
            return None
        per_step = lambda raw: isinstance(raw, ss.internals.parameters.by_func) or (callable(raw) and not isinstance(raw, (ss.Dist, ss.internals.parameters.TimeValue, ss.by)))
        if any(per_step(p.raw) for p in self.graph.all_pars()): # A function of the sim, called at each step
            return None

        def in_time(val):
            """ Whether an amount or `frac` varies in time (a number for each group does not) """
            raws = [leaf.raw if isinstance(leaf, ss.par) else leaf for leaf in (val.leaves if isinstance(val, ss.internals.expressions.Expr) else [val])]
            return any(isinstance(raw, ss.internals.parameters.TimeValue) or (isinstance(raw, ss.by) and raw.varies) or (callable(raw) and not isinstance(raw, ss.by)) for raw in raws)

        def first_step(passed):
            """ The first step of these at which something that is passed once has been passed, or `stop`, by bisection """
            lo, hi = start, stop
            while lo < hi:
                mid = (lo + hi)//2
                sim.t.ti = min(mid, self.mod.t.npts - 1) # As tables() reads it
                if passed():
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        steps = set()
        for m in mods:
            if in_time(m.amount) or in_time(m.frac): # A step function changes only where its value does; anything else, at any step
                if m.frac is not None or not isinstance(m.amount, ss.timeseries) or not is_step_function(m.amount) or m.amount.period is not None:
                    sim.t.ti = 0
                    return None
                steps.update(first_step(lambda: sim.t.now('year') + 1e-9 >= year) for year in m.amount.years(sim))
            if m._when_date is not None: # A condition on time alone, read once for each step
                on = []
                for ti in range(start, stop):
                    sim.t.ti = min(ti, self.mod.t.npts - 1)
                    on.append(ss.internals.conditions.holds_now(m._when_date, sim))
                steps.update((start + 1 + np.flatnonzero(np.diff(on))).tolist())
            for val in [m.start, m.stop]:
                if val is not None:
                    time = ss.connectors.to_time(sim, val)
                    steps.add(first_step(lambda: ss.connectors.reached(sim.t.now(), time)))
        sim.t.ti = 0
        return steps

    def table_years(self, raw, at=0.5):
        """ The year of each row of the tables, one a step, for a value that varies in time: the middle of the step (or with `at`, its start (0) or end (1)), or its start for a step function, which is held from there, and for the solvers that read everything there (see `at_start`) """
        t = self.mod.t
        years = np.array(t.yearvec, dtype=float)
        ends = np.append(years[1:], years[-1] + (years[-1] - years[-2] if len(years) > 1 else 0))
        return years if is_step_function(raw) or self.at_start else step_point(years, ends, at)

    def run_args(self, tables=True):
        """ What the kernels need for a whole run, apart from the seed (and the tables, unless `tables=False`) """
        sim = self.sim
        key = self.start_key()
        if key is None or key != self.start_held: # Otherwise, as worked out at the start
            self.update_targets()
        self._mover_rates = self.mover_rates()
        for i,matrix in enumerate(self._mover_rates):
            self.set_program('mov_rate', slice(self.program.mov_starts[1, i], self.program.mov_starts[1, i+1]), matrix.data)
        solver = solver_code(sim)
        if self.register is None:
            self.init_register()
        self.init_shifts()
        self.init_branches()
        return [self.y, self.program, self.dt, self.mod.t.npts, solver, self.substeps()], self.tables() if tables else None

    def kernels(self):
        """ The kernels to take the run with: see `ss.solvers.backends.compiling.choose()` """
        if self.jax_only is not None:
            no = ss.solvers.why_not(self.sim, 'jax') if self.sim.initialized else None
            raise ss.CapabilityError(f'{self.jax_only}() in a rate of "{self.mod.name}" is a function of your own (@ss.jit), which only an ODE run in JAX from start to finish takes' + (f', but here {no}' if no else '') +
                                     f'; otherwise, drop @ss.jit and call it from a function of the sim, e.g. S >> I @ ss.par(lambda sim: ss.perday({self.jax_only}(sim.diseases.{self.mod.name}.I.n, ...)))')
        return ss.solvers.backends.compiling.choose()

    def init_shifts(self):
        """ The deliveries that the kernels take in a whole run (see `ss.Event.tabulated`), as arrays: see `ss.solvers.numba.compartmental.Shifts` """
        self.deliveries = [mod for mod in self.sim.interventions() if isinstance(mod, ss.Event) and mod._dis is self.mod and mod.tabulated]
        nc, ng, npts = len(self.comps), self.n_groups, self.mod.t.npts
        same = np.arange(ng)
        blank = dict(sel=0.0, cov=0.0, mult=None, to=same, rest=same, take=1.0, miss=same, land=0.0, cap=np.inf, credit=-1, src=None, keep=None, left=None) # A delivery that does nothing
        rows = [] # Each delivery, as a row or several (see CompartmentalDelivery.shifts()), and for routine delivery that records who has been offered it, the new spells of being eligible before it (and after a transfer), each as a delivery that reaches nobody: see CompartmentalDelivery.respell()
        skips = [] # For who=ss.at_age(), as ss.Event._skip_past(): on the first step it is due, those eligible (already past the age) are recorded as offered it, reaching nobody, before anyone moves up an age group (so those who reach the age in the first move get it)
        shift_of = [] # The rows of each delivery itself
        bounds = [] # And with its new spells, from the first to the last
        for mod in self.deliveries:
            row = len(rows)
            own = mod.in_compartments.shifts()
            due = own[0]['due']
            respell = mod.in_compartments.respell()
            if mod._at_age is not None and respell is not None:
                first = np.zeros_like(due)
                first[np.argmax(due)] = due.any()
                skips.append(dict(due=first, sel=own[0]['sel'], rest=own[0]['rest']))
            if respell is not None:
                rows.append(dict(due=due, sel=respell[0], rest=respell[1]))
            shift_of.append((len(rows), len(rows) + len(own)))
            rows += own
            if respell is not None and mod.product is None and mod.changes: # A transfer ends the spell of those it moves
                rows.append(dict(due=due, sel=respell[0], rest=respell[1]))
            bounds.append((row, len(rows)))
        A = int(self.cohort.due.max()) if self.cohort is not None else 0 # Aging by cohort first, as agents age at the end of the step before: a row for each group people move up at once
        S = len(skips)
        K = S + A + len(rows)
        due = np.zeros((K, npts), dtype=np.bool_)
        sel, cov = np.zeros((K, nc, ng)), np.zeros((K, nc, ng))
        mult, row_of = [np.ones((1, ng))], np.zeros((K, npts), dtype=np.int64)
        to, rest, miss = [np.zeros((K, ng), dtype=np.int64) for _ in range(3)]
        take = np.ones((K, ng))
        land = np.zeros((K, nc, ng))
        cap = np.full((K, npts), np.inf)
        credit, src, keep, left = [np.full(K, -1) for _ in range(4)]
        held = {key:i for i,key in enumerate(dict.fromkeys(row['src'] for row in rows if row.get('src') is not None))} # The people that a later row is offered to, kept as they are reached
        for k in range(S, S + A):
            due[k] = self.cohort.due > k - S
            sel[k, self.cohort.comps] = cov[k, self.cohort.comps] = 1.0
            to[k], rest[k], miss[k] = self.cohort.to, same, self.cohort.to
        for k,row in [*enumerate(skips), *enumerate(rows, S + A)]:
            row = blank | row
            for arr,key in [(due, 'due'), (to, 'to'), (rest, 'rest'), (miss, 'miss'), (land, 'land'), (cap, 'cap'), (credit, 'credit')]:
                arr[k] = row[key]
            for arr,key in [(src, 'src'), (keep, 'keep'), (left, 'left')]:
                arr[k] = held.get(row[key], -1)
            take = self.put(take, k, row['take']) # A JAX value while the model is traced, for an all-or-nothing product's efficacy as a parameter
            if row['mult'] is not None: # A row for each step it is due
                row_of[k, row['due']] = sum(len(m) for m in mult) + np.arange(len(row['mult']))
                mult.append(row['mult'])
            sel_k, cov_k = [self.xp.broadcast_to(row[key], self.selector.shape) for key in ['sel', 'cov']]
            for s,name in enumerate(self.selector.states):
                for comp in self.state_comps[name]:
                    sel = self.put(sel, (k, comp), sel_k[s])
                    cov = self.put(cov, (k, comp), cov_k[s])
        mult = np.concatenate(mult) if all(isinstance(m, np.ndarray) for m in mult) else self.xp.concatenate(mult)
        self.shifts = ss.solvers.numba.compartmental.Shifts(due=due, sel=sel, cov=cov, mult=mult, row=row_of, to=to, rest=rest, take=take, miss=miss, land=land, cap=cap, credit=credit, src=src, keep=keep, left=left)
        self.shift_of = [slice(S + A + a, S + A + b) for a,b in shift_of]
        self.held = np.zeros((len(held), nc, ng)) # In a run taken a step at a time (see take_shifts())
        self.n_pre = S + A
        self.shift_rows = [slice(S + A + a, S + A + b) for a,b in bounds]
        return self.shifts

    def pre_shifts(self):
        """
        In a run taken a step at a time (e.g. `sim.run(until=)`), at the start of the step, before the interventions: the shifts that come before
        the deliveries in a whole run (see `init_shifts()`), those already past an age a delivery is given at, and the cohort move; so every
        intervention sees the people aged, whatever its order. Each delivery the kernels take is packed apart, for `step_shifts()`
        """
        if self.step_parts is None: # As a whole run packs them at its start (see run_args())
            sh = self.init_shifts()
            self.step_parts = [sh._replace(**{k:getattr(sh, k)[part] for k in sh._fields if k != 'mult'}) for part in [slice(None, self.n_pre), *self.shift_rows]]
        self.take_shifts(self.step_parts[0])
        return

    def step_shifts(self, mod):
        """
        In a run taken a step at a time, take a delivery that the kernels take in a whole run, when it steps, as they do, from the same generator:
        each in the order of the interventions, as a whole run takes them, so stepping gives the same run, and a delivery that steps in Python
        between them acts between them (see `pre_shifts()`)
        """
        k = self.deliveries.index(mod)
        tally = self.take_shifts(self.step_parts[1 + k])
        own, first = self.shift_of[k], self.shift_rows[k].start
        mod.in_compartments.store_shifts(tally[own.start - first:own.stop - first][None], start=self.mod.ti)
        return

    def take_shifts(self, sh):
        """ Take the shifts due at this step, as the kernels do; returns their tally """
        tally = np.zeros((len(sh.to), ss.solvers.numba.compartmental.N_TALLY, self.n_groups))
        if not sh.due[:, self.mod.ti].any():
            for k in [*sh.keep, *sh.left]: # It reached nobody, for those that follow it
                if k >= 0:
                    self.held[k] = 0.0
        else:
            if self.kernel_rng is None: # Before the engine's first step, which makes it (see init_program())
                self.kernel_rng = self.make_rng(stream=1)
            self.kernels().apply_shifts(self.kernel_rng, self.y, sh, self.mod.ti, self.integer, tally, self.held, self.marks)
            names = {i:name for name,i in self.tr_index.items()}
            for k in np.flatnonzero((sh.credit >= 0) & sh.due[:, self.mod.ti]): # Those a treatment cured, counted in its transition's flow, as force() counts them
                name = names[sh.credit[k]]
                self.flowcounts[name] += tally[k, 2].sum()
                self.forced[name] = self.forced.get(name, 0) + tally[k, 2]
        return tally

    def run_all(self, use_jax=False, stop=None):
        """
        Take every step of the run in one call to the kernels (or to JAX: see `ss.solvers.backends.jax`), and fill in the results from what comes back;
        with `stop`, only the steps before that time point, from where the run paused (`sim.run(until=)`), a part at a time (see `run_parts()`)
        """
        tally = None
        if self.given is None and self.joint is not None: # Together with the other diseases in the joint states, by one program: the first to be asked takes the run, and gives each its part
            self.joint.run(use_jax=use_jax)
        if self.given is not None: # The run has been taken already, by ss.solvers.backends.jax or the joint states
            out, self.given = self.given, None
        elif use_jax:
            out = ss.solvers.backends.jax.run(self)
        elif self.rows is not None or self.keep_at is not None or stop is not None or self.paused is not None: # The results by group are kept every few steps, so the run is taken a part at a time, and only those are kept; or the compartments are kept at a time point, where a part ends; or the run pauses, or goes on from a pause
            self.store_parts(self.run_parts(stop))
            return
        else:
            args, tables = self.run_args()
            tally = np.zeros((self.mod.t.npts, len(self.shifts.to), ss.solvers.numba.compartmental.N_TALLY, self.n_groups))
            y, *rest = args
            out = self.kernels().run(self.make_rng(stream=1), y, self.latch_on, *rest, *tables, self.register, self.shifts, tally, 0)
            for k,mod in enumerate(self.deliveries):
                mod.in_compartments.store_shifts(tally[:, self.shift_of[k]])
        y, stocks, flows, short = out
        if self.joint is None:
            self.y = y
        else: # Into the joint states' compartments, of which this engine's are a view
            self.y[:] = y
        if tally is None and getattr(self, 'deliveries', None): # The ODE taken in JAX: the deliveries' results, from the compartments at each time point they happened at
            self.store_replayed(stocks)
        self.check_short(short)
        self.store_parts([(0, stocks, flows)])
        return

    def ratio_names(self):
        """ The results given as expressions, and the standard prevalence if it is kept by group as a ratio (see `init_results()`) """
        return list(self.graph.exprs) + [name for name in getattr(self, 'ratios', {}) if name not in self.graph.exprs]

    def store_run(self, key, total, by_group=None):
        """ Store a result of a whole run: its total at each time point, and its values by group if it keeps them; returns the totals """
        res = self.mod.results[key]
        res[:] = total
        if getattr(res, 'strata', None) is not None:
            res.strata[:] = by_group
        return res.values

    def group_needs(self):
        """ The states and flows (by position) that are needed by group: those of the results that keep their values by group, and what they are worked out from """
        graph = self.graph
        res = self.mod.results
        has = lambda key: getattr(res.get(key), 'strata', None) is not None
        exprs = any(has(name) for name in graph.exprs) # A sum or ratio by group can use any state or flow
        sources = {key for name,info in self.outcomes.items() if has(name) or has(f'n_{name}') for key,_ in info.sources} # The flows that outcomes kept by group come from
        kept_s = [i for i,name in enumerate(graph.states) if exprs or has(name)]
        kept_f = [ind for name,ind in (self.tr_index | self.transfer_index).items() if exprs or has(name) or name in sources]
        return kept_s, kept_f

    def run_parts(self, stop=None, part_bytes=50e6):
        """
        Take a whole run a part at a time, in calls to the kernels that each take as many steps as fit in `part_bytes`

        Yields the time point each part starts at, and its compartments and flows at each of its time points (as `ss.solvers.numba.compartmental.run()`
        returns them). The deliveries' results are stored as it goes. With `self.keep_at`, a part also ends at that time point, and
        the compartments there are kept, as `self.kept_y` (see `ss.fitting.run_kept()`). With `stop`, the run pauses before that time point
        (`sim.run(until=)`), and the next call goes on from there, with the same random numbers (and anyone moved in between, e.g. by `force()`,
        counted in the flows of the next step, as a run taken a step at a time counts them).
        """
        args, _ = self.run_args(tables=False)
        y, program, dt, npts, solver, n_sub = args
        stop = npts if stop is None else stop
        if self.paused is None: # From the start
            start = 0
            self.kernel_rng = self.make_rng(stream=1)
        else:
            start = self.paused.ti
        for tr in self.flow_births(kernels=True): # The children of those moved since the pause
            if tr.birth_on.name in self.forced:
                self.forced[tr.name] = self.forced.get(tr.name, 0) + self.bear(tr, self.forced[tr.birth_on.name])
                y = self.y
        rng = self.kernel_rng
        per_point = (self.n_comps + program.n_trans + program.n_movers + len(program.consts))*self.n_groups*8 # The compartments and flows, and the tables of values that vary in time
        length = max(int(part_bytes//per_point), 1) # Steps per part, which can end within a row of the results by group: store_parts() adds each part's flows into its rows
        short = 0.0
        kn = self.kernels()
        whole = self.tables() if self.rows is None else None # Unless they are large (by group, at every step), those of the whole run, kept while the values are the same, of which each part takes its steps
        while start < stop:
            end = min(start + length, stop) # The steps from start to end-1
            if self.keep_at is not None and start < self.keep_at < end:
                end = self.keep_at
            tally = np.zeros((end - start, len(self.shifts.to), ss.solvers.numba.compartmental.N_TALLY, self.n_groups))
            tables = self.tables(start, end) if whole is None else [t if len(t) == 1 else t[start:end] for t in whole]
            y, stocks, flows, more = kn.run(rng, y, self.latch_on, program, dt, end, solver, n_sub, *tables, self.register, self.shifts, tally, start)
            short += more
            if end == self.keep_at:
                self.kept_y = y.copy()
            for name in list(self.forced): # Moved since the pause
                flows[0, self.tr_index[name]] += self.forced.pop(name)
            for k,mod in enumerate(self.deliveries):
                mod.in_compartments.store_shifts(tally[:, self.shift_of[k]], start=start, done=end == npts)
            yield (start, stocks, flows)
            start = end
        self.y = y
        self.check_short(short)
        return

    def store_parts(self, parts):
        """
        The results of a whole run, from its compartments and flows at each time point, taken in one part or a part at a time;
        the results by group are kept at each time point, or every few steps (see `ss.solvers.group_rows()`)

        Args:
            parts (iterable): the time point each part starts at, and the compartments and flows at each of its time points (see `run_parts()`)

        A run that pauses before its end (`sim.run(until=)`) keeps what it has added up, and the results are those so far, until it goes on.
        """
        mod = self.mod
        graph = self.graph
        res = mod.results
        npts, ng = mod.t.npts, self.n_groups
        rows, starts = (self.rows, self.group_ti) if self.rows is not None else (np.arange(npts), np.arange(npts)) # A row for each time point, unless kept every few steps
        states = list(graph.states)
        n_flows = self.n_trans + len(self.movers)
        kept_s, kept_f = self.group_needs()
        pos_s, pos_f = {i:j for j,i in enumerate(kept_s)}, {i:j for j,i in enumerate(kept_f)}
        grouped = self.outcomes and ng > 1 # Outcomes are then worked out by group, from the flows they come from by group at each step
        sources = sorted({key for info in self.outcomes.values() for key,weight in info.sources if key in self.tr_index}) if grouped else []
        steady = lambda weight: all(isinstance(leaf, ss.par) and not callable(leaf.raw) and not isinstance(leaf.raw, ss.by) for leaf in weight.leaves) # A weight of plain parameters is the same at every step
        whole = grouped and not any(isinstance(weight, ss.internals.expressions.Expr) and not steady(weight) for info in self.outcomes.values() for key,weight in info.sources) # For the whole run at once (see derived_outcomes()), unless a weight is an expression, which can change in time: then a step at a time, as a stepped run does
        if self.paused is not None: # Going on from a pause
            totals, groups, src = self.paused.added
        else:
            totals = sc.obj(stocks=np.zeros((len(states), npts)), flows=np.zeros((n_flows, npts)))
            groups = sc.obj(stocks=np.zeros((len(starts), len(kept_s), ng)), flows=np.zeros((len(starts), len(kept_f), ng))) # Only those needed
            src = sc.obj({key:np.zeros((npts, ng)) for key in sources}) if whole else None # The flows the outcomes come from, by step and group
            if grouped:
                for name in self.outcomes:
                    for key in [name, f'n_{name}']:
                        if getattr(res.get(key), 'strata', None) is not None:
                            res[key].strata[:] = 0
        reached = self.paused.ti if self.paused is not None else npts # The time point the run has reached
        for start,stocks,flows in parts:
            reached = start + len(stocks)
            flows = self.count_deaths(flows)
            tis = start + np.arange(len(stocks))
            span = slice(start, reached) # The same time points, as a slice, which is faster to write to
            by_state = np.stack([stocks[:, comps[0]] if len(comps) == 1 else stocks[:, comps].sum(axis=1) for comps in (self.state_comps[name] for name in states)], axis=1) # Time points by states by groups
            totals.stocks[:, span] = by_state.sum(axis=-1).T
            totals.flows[:, span] = flows.sum(axis=-1).T
            at_starts(groups.stocks, rows, starts, tis, by_state if len(kept_s) == len(states) else by_state[:, kept_s])
            add_rows(groups.flows, rows, tis, flows if kept_f == list(range(n_flows)) else flows[:, kept_f])
            if whole:
                for key in sources:
                    src[key][tis] = flows[:, self.tr_index[key]]
            elif grouped:
                for j,ti in enumerate(tis):
                    mod.t.ti = ti
                    self.cache.clear() # Values held for a step (see Engine.call() and by_group()) are for another step
                    self.flow_groups = sc.obj({key:flows[j, self.tr_index[key]] for key in sources})
                    self.step_outcomes()
        if whole:
            tis = np.arange(npts)
            for key,vals in self.derived_outcomes(sc.obj({key:vals.T for key,vals in src.items()})).items():
                vals = np.ascontiguousarray(vals.T) # Steps by groups
                res[key][:] = vals.sum(axis=1)
                if getattr(res[key], 'strata', None) is not None:
                    if key in self.outcomes: # A flow, added up over the steps of each row
                        add_rows(res[key].strata, rows, tis, vals)
                    else: # The number at the start of each row
                        at_starts(res[key].strata, rows, starts, tis, vals)
        self.flow_groups = sc.obj()
        self.paused = sc.obj(ti=reached, added=(totals, groups, src)) if reached < npts else None
        self.sim.t.ti = mod.t.ti = reached - 1
        store = self.store_run
        stock_g = lambda i: groups.stocks[:, pos_s[i]] if i in pos_s else None # By group, if needed
        flow_g = lambda ind: groups.flows[:, pos_f[ind]] if ind in pos_f else None
        for i,name in enumerate(states):
            store(name, totals.stocks[i], stock_g(i))
        new = sc.obj({name:store(name, totals.flows[ind], flow_g(ind)) for name,ind in self.tr_index.items()})
        for name,ind in self.transfer_index.items():
            store(name, totals.flows[ind], flow_g(ind))
        outcomes = self.derived_outcomes(new) if not grouped else {} # The results given as expressions are worked out once the run is done (see store_derived())
        stratified = [name for name in self.ratio_names() if getattr(res[name], 'strata', None) is not None]
        if stratified: # Sums and ratios of states by group: from the states at the start of each row, and the flows over it
            ctx = StockCtx(self, sc.obj({name:stock_g(i) for i,name in enumerate(states)}), sc.obj({name:flow_g(ind) for name,ind in self.tr_index.items()}), ti=np.arange(npts) if self.rows is None else self.group_ti)
            for name in stratified:
                if name in self.ratios:
                    res[name].strata[:], res[name]._den_strata[:] = [ss.internals.expressions.evaluate(part, ctx) for part in self.ratios[name]]
                else:
                    res[name].strata[:] = ss.internals.expressions.evaluate(graph.exprs[name], ctx)
        for key,vals in outcomes.items():
            res[key][:] = vals
        self.cache.clear()
        return

    def store_replayed(self, stocks):
        """ The results of the deliveries of a run taken in JAX, worked out again from the compartments at each time point they happened at (exact, since the run is an ODE) """
        sh = self.shifts
        tally = np.zeros((self.mod.t.npts, len(sh.to), ss.solvers.numba.compartmental.N_TALLY, self.n_groups))
        for ti in np.flatnonzero(sh.due.any(axis=0)):
            if ti < len(stocks):
                self.kernels().apply_shifts(self.rng, np.array(stocks[ti]), sh, ti, False, tally[ti], self.held) # Expected numbers, so nothing is drawn; at the step from ti
        for k,mod in enumerate(self.deliveries):
            mod.in_compartments.store_shifts(tally[:, self.shift_of[k]])
        return

    def run_many(self, seeds, start=None, restart=True):
        """
        Take many runs that differ only in their seed, in calls to the kernels that take all of them, a part of the run at a time

        With `start`, the runs are taken from a later time point, each from compartments of its own, with what came before given
        (e.g. a run drawn by a particle filter, to project from: see `ss.fitting.ParticleFilter`); the results by group are then not kept,
        since what came before is given as totals.

        Args:
            seeds (list): the seed of each run, as would be given to the sim as `rand_seed`
            start (dict): `ti`, the time point to take the runs from; `y`, the compartments of each run there (runs by compartments by groups); and `stocks` and `flows`, by the module's name, how many were in each state and the flow along each transition and mover in each run at each time point before it (runs by time points by states, or by flows)
            restart (bool): whether to restart the engine first; False when `sim.restart()` has just restarted it, as for each set of values of `ss.parallel(sim, pars=...)`

        Returns each result that is a single series, as runs by steps, and (as `out.groups`) the
        values by group of the results that keep them, as runs by rows by groups: a row for each
        time point, or for every few steps if that would take more than `max_bytes` of memory (with
        the time point of each row as `out.group_ti`; see `ss.solvers.group_rows()`).
        """
        graph = self.graph
        res = self.mod.results
        if restart:
            self.restart()
        args, _ = self.run_args(tables=False)
        y0, npts = args[0], args[3]
        rngs = kernel_list([self.make_rng(stream=1, seed=seed) for seed in seeds]) # The random numbers that each run would have
        ng = self.n_groups
        states = list(graph.states)
        state_of = np.array([states.index(comp.state.name) for comp in self.comps])
        n_flows = self.program.n_trans + self.program.n_movers

        kept_s, kept_f = self.group_needs() if start is None else ([], []) # The states and flows to keep by group
        rows = group_ti = None
        if ng > 1 and (kept_s or kept_f or self.deliveries) and start is None:
            row_bytes = len(seeds)*(len(kept_s) + len(kept_f) + 2*len(self.shifts.to))*ng*8
            rows, group_ti = ss.solvers.group_rows(self.sim, npts, row_bytes, self.max_bytes, name=self.mod.name)
            rows = np.arange(npts) if rows is None else rows
        grp_state, grp_flow = np.full(len(states), -1), np.full(n_flows, -1)
        grp_state[kept_s] = np.arange(len(kept_s))
        grp_flow[kept_f] = np.arange(len(kept_f))
        n_rows = 0 if rows is None else rows[-1] + 1
        n_runs, nd = len(seeds), len(self.shifts.to)
        stocks, flows = np.zeros((n_runs, npts, len(states), 1)), np.zeros((n_runs, npts, n_flows, 1))
        stocks_g, flows_g = np.zeros((n_runs, n_rows, len(kept_s), ng)), np.zeros((n_runs, n_rows, len(kept_f), ng))
        tally, tally_g = np.zeros((n_runs, npts, nd, ss.solvers.numba.compartmental.N_TALLY, 1)), np.zeros((n_runs, n_rows, nd, ss.solvers.numba.compartmental.N_TALLY, ng))
        ys = np.repeat(y0[None], n_runs, axis=0) # The compartments of each run
        ti = 0
        if start is not None:
            ys, ti = given_start(self, start, ys, npts)
            if np.any(self.shifts.due[:, :ti]): # Its tallies, and its effect if it was not in the run the start came from, would be missing
                raise ss.CapabilityError(f'the runs of {self.mod.name} cannot be taken from time point {ti}, since a delivery ({sc.strjoin(mod.name for mod in self.deliveries)}) is due before it, which a continued run would leave out')
        run_many_parts(self, rngs, ys, args, ng, (stocks, flows, stocks_g, flows_g, tally, tally_g), state_of, rows, grp_state, grp_flow, start=ti)
        flows, flows_g = self.count_deaths(flows), self.count_deaths(flows_g, kept_f) # As a single run counts them
        if start is not None:
            stocks[:, :ti, :, 0], flows[:, :ti, :, 0] = kept_history(start, self)
        out = self.collect(stocks, flows, grouped=None if rows is None else (stocks_g, flows_g, kept_s, kept_f, group_ti), seeds=seeds)
        out.deliveries = sc.obj({mod.name:mod.in_compartments.many_shifts(tally[:, :, self.shift_of[k]], None if rows is None else tally_g[:, :, self.shift_of[k]], group_ti) for k,mod in enumerate(self.deliveries)})
        return out

    def collect(self, stocks, flows, expected=False, grouped=None, seeds=None):
        """
        The results of many runs, from the number in each state and the flow along each transition and mover

        Args:
            stocks (array): runs by steps by states by groups (or by one group, the total)
            flows (array): runs by steps by transitions and movers by groups (or one)
            expected (bool): whether outcomes of whole events are their expected number, rather than drawn (as a particle filter needs)
            grouped (tuple): from `run_many()`: some states and flows by group instead, as runs by rows by states (or flows) by groups, which states and flows they are, and the time point of each row (or None for every one)
            seeds (list): the seed of each run, for the draws of the outcomes (see `derived_outcomes()`)

        Returns the results as `run_many()` describes them.
        """
        graph = self.graph
        res = self.mod.results
        states = list(graph.states)
        by_group = grouped is None and stocks.shape[-1] == self.n_groups and self.sim.groups.strats != [] # Whether the values of each group were kept
        groups = sc.obj()
        denoms = sc.obj() # The denominators by group of the ratios kept by group
        group_ti = None
        if by_group or grouped is not None:
            if by_group:
                stocks_g, flows_g, kept_s, kept_f = stocks, flows, range(len(states)), range(flows.shape[2])
            else:
                stocks_g, flows_g, kept_s, kept_f, group_ti = grouped
            pos = {ind:j for j,ind in enumerate(kept_f)}
            for j,i in enumerate(kept_s):
                groups[states[i]] = stocks_g[:, :, j, :]
            for name,ind in (self.tr_index | self.transfer_index).items():
                if ind in pos:
                    groups[name] = flows_g[:, :, pos[ind], :]
            stratified = [name for name in self.ratio_names() if getattr(res.get(name), 'strata', None) is not None]
            if stratified and all(name in groups for name in states): # Sums and ratios of states by group, as in run_all()
                ctx = StockCtx(self, sc.obj({name:groups[name] for name in states}), sc.obj({name:groups[name] for name in self.tr_index if name in groups}), ti=np.arange(self.mod.t.npts) if group_ti is None else group_ti)
                for name in stratified:
                    if name in self.ratios:
                        groups[name], denoms[name] = [ss.internals.expressions.evaluate(part, ctx) for part in self.ratios[name]]
                    else:
                        groups[name] = ss.internals.expressions.evaluate(graph.exprs[name], ctx)
        outcomes = None # With the flows by group at every step: the outcomes by group, and their totals as the sums of them
        if (by_group or grouped is not None) and group_ti is None and self.outcomes:
            new_g = {name:np.moveaxis(flows_g[:, :, pos[ind], :], -1, 1) for name,ind in self.tr_index.items() if ind in pos} # Runs by groups by steps
            if all(key in new_g or key in self.outcomes for info in self.outcomes.values() for key,_ in info.sources):
                outs_g = self.derived_outcomes(new_g, expected=expected, seeds=seeds)
                for key,vals in outs_g.items():
                    groups[key] = np.moveaxis(vals, 1, -1)
                outcomes = sc.obj({key:vals.sum(axis=1) for key,vals in outs_g.items()})
        if groups:
            for key in list(groups.keys()):
                if getattr(res.get(key), 'strata', None) is None:
                    del groups[key]
        stocks, flows = stocks.sum(axis=-1), flows.sum(axis=-1)
        n = sc.obj({name:stocks[:, :, i] for i,name in enumerate(states)})
        new = sc.obj({name:flows[:, :, ind] for name,ind in self.tr_index.items()})
        out = sc.obj({name:vals for name,vals in n.items()})
        out.update(new)
        out.update({name:flows[:, :, ind] for name,ind in self.transfer_index.items()})
        derived, parts = self.derived_values(n, new, outcomes=outcomes is None, expected=expected, seeds=seeds)
        out.update(derived)
        if outcomes is not None:
            out.update(outcomes)
        out.groups = groups
        out.denoms = denoms
        out.parts = parts
        out.group_ti = group_ti
        self.cache.clear()
        return out

    def derived_outcomes(self, new, expected=False, names=None, seeds=None):
        """ What `step_outcomes()` does on each step, for every step at once (with `expected`, outcomes of whole events are their expected number, rather than drawn); only the outcomes in `names`, if given (with those they are worked out from); for many runs (the first dimension of the flows), each drawn from the random numbers of its seed in `seeds` """
        npts = self.mod.t.npts
        draw = self.integer and not expected
        if draw and seeds is not None: # Each run drawn as the run on its own draws, rather than all from one generator
            saved, runs = self.rng, []
            for r,seed in enumerate(seeds):
                self.rng = self.make_rng(seed=seed)
                runs.append(self.derived_outcomes({k:v[r:r+1] for k,v in new.items()}, names=names))
            self.rng = saved
            return sc.obj({k:np.concatenate([run[k] for run in runs]) for k in runs[0]})
        out = sc.obj()
        todo = sc.obj({name:info for name,info in self.outcomes.items() if names is None or name in names})
        if draw and todo: # A step at a time, each outcome in turn, as step_outcomes() draws them, so a run drawn whole is the run taken a step at a time
            return self.drawn_outcomes(todo, new)
        for name,info in todo.items():
            amount = 0.0
            for key,weight in info.sources:
                flow = new[key] if key in new else out[key]
                if isinstance(weight, ss.internals.expressions.Expr):
                    weight = self.eval(weight)
                    if np.ndim(weight) == 1 and np.ndim(flow) >= 2 and np.shape(flow)[-2] == len(weight): # A weight for each group, with the flows by group
                        weight = weight[:, None]
                amount = amount + flow*weight
            kernel = info.kernel
            now = amount*kernel[0] if len(kernel) == 1 else np.apply_along_axis(np.convolve, -1, amount, kernel)[..., :npts]
            if info.stay is not None: # Each arrival leaves after its stay; the number in it at each time point is that at the start of its step, from the steps before
                leaving = np.apply_along_axis(np.convolve, -1, now, info.stay)[..., :npts]
                inside = np.cumsum(now - leaving, axis=-1)
                out[f'n_{name}'] = np.concatenate([np.zeros(inside.shape[:-1] + (1,)), inside[..., :-1]], axis=-1)
            elif info.p_leave is not None:
                current = np.zeros(now.shape[:-1])
                out[f'n_{name}'] = np.zeros(now.shape)
                for ti in range(now.shape[-1]): # Every step, or every one of the steps given (a particle filter gives those a data point depends on)
                    out[f'n_{name}'][..., ti] = current # At the start of the step
                    current = current + now[..., ti] - current*info.p_leave
            out[name] = now
        return out

    def drawn_outcomes(self, todo, new):
        """ The outcomes of `derived_outcomes()` when they are drawn: a step at a time, by `Engine.report_outcome()`, with the runs and groups (all but the last dimension of the flows) side by side """
        shape = np.shape(next(iter(new.values())))
        n_steps = shape[-1]
        flat = lambda vals: np.broadcast_to(vals, shape).reshape(-1, n_steps) # Runs and groups side by side, by steps
        flows = {key:flat(np.asarray(vals, dtype=float)) for key,vals in new.items()}
        width = int(np.prod(shape[:-1]))
        out = sc.obj()
        bufs = sc.obj()
        weights = sc.obj()
        for name,info in todo.items():
            bufs[name] = sc.obj(pending=np.zeros((len(info.kernel) + 1, width)), leaving=None if info.stay is None else np.zeros((len(info.stay) + 1, width)), n=np.zeros(width))
            weights[name] = []
            for key,weight in info.sources:
                weight = self.eval(weight) if isinstance(weight, ss.internals.expressions.Expr) else weight
                if np.ndim(weight) == 1 and len(shape) >= 2 and shape[-2] == len(weight): # A weight for each group, with the flows by group
                    weight = flat(weight[:, None])[:, 0]
                weights[name].append(weight)
            out[name] = np.zeros((width, n_steps))
            if info.stay is not None or info.p_leave is not None:
                out[f'n_{name}'] = np.zeros((width, n_steps))
        vals = self.whole_outcomes(todo, flows, weights, width)
        if vals is not None:
            return sc.obj({key:(out[key] + val).reshape(shape) for key,val in vals.items()})
        for ti in range(n_steps):
            for name,info in todo.items():
                amount = 0.0
                for (key,_),weight in zip(info.sources, weights[name]):
                    amount = amount + self.outcome_frac(flows[key][:, ti] if key in flows else out[key][:, ti], weight, True)
                if f'n_{name}' in out: # At the start of the step
                    out[f'n_{name}'][:, ti] = bufs[name].n
                out[name][:, ti] = self.report_outcome(info, bufs[name], np.asarray(amount, dtype=float), ti, True)
        return sc.obj({key:vals.reshape(shape) for key,vals in out.items()})

    def whole_outcomes(self, todo, flows, weights, width):
        """ The outcomes drawn all at once, by name: with no delay or stay, an outcome's only draws are binomials of the flows it comes from, one call in the same order as a step at a time; or None if any has more than that """
        if not all(len(info.kernel) == 1 and info.stay is None and info.p_leave is None and all(key in flows for key,_ in info.sources) for info in todo.values()):
            return None
        parts = [(name, flows[key], weight) for name,info in todo.items() for (key,_),weight in zip(info.sources, weights[name])]
        if not all(np.all((0 <= np.asarray(weight)) & (np.asarray(weight) <= 1)) for _,_,weight in parts):
            return None
        flow = np.stack([part[1] for part in parts]) # Parts by width by steps
        frac = np.broadcast_to(np.stack([np.broadcast_to(part[2], (width,)) for part in parts])[:, :, None], flow.shape)
        whole = np.floor(flow)
        drawn = self.rng.binomial(whole.astype(int).transpose(2, 0, 1), frac.transpose(2, 0, 1)).transpose(1, 2, 0) + (flow - whole)*frac
        out = sc.obj()
        for i,(name,_,_) in enumerate(parts):
            out[name] = out.get(name, 0) + drawn[i]*todo[name].kernel[0]
        return out

    #%% Stepping

    def substeps(self):
        """
        The number of substeps to take in each timestep (0 to let the solver choose)

        The chain-binomial solver takes enough substeps that its step bias is small, as far as
        the rates are known at the start (at most `max_binomial`): see `binomial_substeps()`.
        Each substep is off the ODE by an amount of order rate × dt (an acute stage of 1.7
        months at monthly steps can take everyone infected from 9% to 51%). It moves people through as many stages of a dwell time as
        they pass in a substep (see `ss.solvers.numba.compartmental.draw_chain()`), so it is the dwell's mean
        that counts, not its stages; a fixed delay is a conveyor of whole steps, so its length doesn't count. `ss.solvers.binomial(discrete=True)`
        takes whole steps, as most chain-binomial models (and frameworks' discrete-time
        models) do.
        """
        n_sub = getattr(self.sim.solver, 'substeps', None)
        if n_sub is None and isinstance(self.solver, ss.solvers.binomial):
            if self._n_sub is None:
                self._n_sub = self.binomial_substeps()
            n_sub = self._n_sub
        return n_sub or 0

    def binomial_substeps(self):
        """
        The substeps the chain-binomial solver takes in each step, from the fastest total rate out of a compartment of people at the start (see `substeps()`)

        Each substep is Euler's step, drawn (rate × substep of a compartment leaves by a dwell's rate, so each stay keeps its mean; 1 − exp(−rate × substep) by a rate that depends on the compartments, such as the force of infection; a dwell in stages is passed exactly), so it is off the ODE by an
        amount of order x, with x its total rate out times the substep. So x is kept to `binomial_bias` (5%); and near the
        epidemic threshold, where the prevalence moves by the bias in R over R0 - 1 (an SIS's endemic prevalence is 1 - 1/R0), to
        0.1 × |R0 - 1| (an SIS with R0 = 1.05 gave 0.083 for 0.048 at whole steps). A fixed delay doesn't count, since its people
        don't leave at a rate: a model whose only exits are fixed delays takes whole steps, which keeps its final size
        but lowers its peak (by about 15% for an SIR at a fifth of the delay a step); `ss.solvers.binomial(substeps=3)` gives about 5%, for
        about twice the time.
        """
        totals = {} # The rates out of each compartment, summed: e.g. recovery and death from I
        for flow in self.flows:
            if flow.src is not None and flow.known and flow.kind != 'conveyor' and flow.state.people:
                rate = np.ravel(self.flow_base(flow)*self.flow_mult(flow))/(flow.stages if flow.kind == 'stage' else 1) # A dwell in stages, by its mean
                rate = np.where(np.isfinite(rate), rate, 0.0)
                totals[flow.src] = totals.get(flow.src, 0.0) + rate
        fastest = max((np.max(rate, initial=0.0) for rate in totals.values()), default=0.0)
        x_max = self.binomial_bias
        R0 = None
        if fastest > 0 and len(self.comps)*self.n_groups <= self.max_ngm: # R0, if it has one (an infection written as a rate, e.g. beta*I.frac, is one too), and if it is quick to work out
            try:
                ngm = self.next_generation()
                R0 = float(np.max(np.abs(np.linalg.eigvals(ngm)))) if ngm is not None and ngm.size else None
            except (np.linalg.LinAlgError, ValueError): # Not every model has one (e.g. no way back from the infected states, or no state its people start from)
                R0 = None
            if R0 is not None and np.isfinite(R0):
                x_max = min(x_max, 0.1*abs(R0 - 1))
        h = x_max/fastest if fastest > 0 else np.inf # The length of a substep, in the sim's unit, rounded to the nearest power of 2 of it (so x is within √2 of x_max), so that halving dt halves the substeps and keeps their length (see sim.check_dt())
        h = 2.0**np.round(np.log2(h)) if np.isfinite(h) and h > 0 else np.inf
        need = int(np.ceil(self.dt/h - 1e-9)) if np.isfinite(h) else 1
        n_sub = max(need, 1)
        if n_sub > self.max_binomial:
            n_sub = self.max_binomial
            unit = self.sim._unit_name
            near = f' (R0 = {R0:.3g}, near the epidemic threshold, where a small bias in R moves the prevalence a lot)' if R0 is not None and x_max < self.binomial_bias else ''
            ss.note(f'"{self.mod.name}" has a rate of {fastest:.3g} per {unit} out of a state{near}, so the chain-binomial solver would take {need} substeps a step to keep its step bias small; it takes {n_sub}, with rate × dt = {fastest*self.dt/n_sub:.2g} in each. A smaller dt, substeps=, or solver="tau" follows it more closely', sim=self.sim)
        if self.conveyors and n_sub % 2 == 0: # Odd, so that the people due to leave a conveyor leave after the middle draw, and the delay is its length (see ss.solvers.numba.compartmental.convey())
            n_sub += 1
        return n_sub

    def step_state(self):
        return

    def step(self):
        """ Advance the compartments by one timestep """
        if self.triggers: # Those who came to meet a trigger since the last step
            self.cache.clear()
            self.update_targets()
            self.sweep_triggers()
        self.step_rates()
        if self.mod.custom_transmit: # Its own transmit(), taken at the start of the step
            self.step_transmit()
        owner = self.owner
        if owner is not self and self is not owner.engines[-1]: # In joint states, the last disease to step takes the step for all of them, once each has worked out its rates
            return
        first = owner.engines[0] # Whose step and substeps the program takes (the diseases of joint states have the same step)
        sim, dt, kn, rng = self.sim, first.dt, owner.kernels(), owner.kernel_rng
        tables, row = owner.step_tables()
        y, flows = kn.one_step(rng, owner.y, owner.latch_on, owner.program, dt, solver_code(sim), first.substeps(), tables, row)
        if sim.contact_rates.register is not None: # The events dated at the end of the step, the next time point
            owner.check_short(kn.apply_events(rng, y, owner.register, first.mod.ti + 1, first.integer))
        if isinstance(sim.solver, ss.solvers.gillespie) and owner.program.local and owner.program.has_det: # By place, the counts are settled after the events, as in SimInf
            kn.settle_places(y, owner.program, dt, flows)
        owner.y = y
        parts = owner.flows_of(flows)
        for engine,part in zip(owner.engines, parts):
            engine.take_flows(part)
        for engine,part in zip(owner.engines, parts): # Synchronized flows, once every engine has recorded its own
            if engine.syncs:
                engine.pass_syncs(part)
        return

    def step_rates(self):
        """ The rates of the step, worked out again if the interventions have changed them since it started (see `settled()`), and the program, the first time """
        self.rated = self.mod.ti
        self.cache.clear()
        if self.settled():
            return
        self.update_targets()
        self._mover_rates = self.mover_rates()
        if self.program is None:
            self.init_program()
        return

    def count_deaths(self, flows, kept=None):
        """
        For a split between states and ss.dead (with no ss.stay): those who died are its flow less those who went to a state, so the two agree in each run; flows
        are by flow along the axis before the last (the groups), every flow, or only those `kept` (their indices), as `run_many()` keeps them by group. Births are then put in the groups they are in (see `place_births()`)
        """
        if self.splits is None:
            self.splits = [tr for tr in self.graph.transitions.values() if tr.may_die and tr._ends and not tr.stays]
        pos = None if kept is None else {ind:j for j,ind in enumerate(kept)}
        copied = False
        for tr in self.splits:
            inds = [self.tr_index[name] for name in [tr.name, f'{tr.name}.dead'] + [f'{tr.name}.{dst.name}' for dst in tr.dest]]
            if pos is not None:
                if not all(ind in pos for ind in inds): # Not kept by group
                    continue
                inds = [pos[ind] for ind in inds]
            if not copied:
                flows = np.array(flows) # A copy, which can be written to
                copied = True
            whole, dead, *dests = inds
            flows[..., dead, :] = flows[..., whole, :] - sum(flows[..., j, :] for j in dests)
        return self.place_births(flows, kept)

    def count_stocks(self):
        """ As `ss.solvers.Engine.count_stocks()`, for every state at once """
        if self.state_matrix is None:
            self.state_matrix = np.zeros((len(self.graph.states), self.n_comps))
            for i,name in enumerate(self.graph.states):
                self.state_matrix[i, self.state_comps[name]] = 1
        counts = self.state_matrix @ (self.y if self.checking else self.xp.asarray(self.y))
        self.stocks.update(zip(self.graph.states, counts.sum(axis=1).tolist() if self.checking else list(counts.sum(axis=1))))
        if self.n_groups > 1:
            self.stock_groups.update(zip(self.graph.states, counts))
        return

    def add_flow(self, name, val, counted=False):
        """ Add people to the flow along a transition in the last step (`last_flows`), by group (`flow_groups`), and to its total (`flowcounts`, unless `counted` already) """
        if not counted:
            self.flowcounts[name] += np.sum(val)
        self.last_flows[name] = self.last_flows.get(name, 0) + val
        if self.n_groups > 1:
            self.flow_groups[name] = self.last_flows[name]
        return

    def take_flows(self, flows):
        """ After a step: the flow along each transition and mover over it, by group, and the people at its end """
        flows = self.count_deaths(flows)
        self.born_of = {tr.name:flows[self.tr_index[tr.birth_on.name]].copy() for tr in self.flow_births(kernels=True)} # Whose children the kernels have added
        for cu in self.cures: # Those a treatment cured as they arrived, counted in its transition's flow (see init_cures())
            cu.last = flows[cu.rows].copy()
            flows[self.tr_index[cu.cure.tr.name]] += cu.last[0]
        totals = flows.sum(axis=1).tolist()
        forced = self.forced
        grouped = self.n_groups > 1
        for name,ind in self.tr_index.items():
            self.flowcounts[name] += totals[ind] # Moves by an intervention are counted already
            flow = flows[ind]
            if forced:
                flow = flow + forced.pop(name, 0) # As the transition's own, for who= and the results by group
            self.last_flows[name] = flow
            if grouped:
                self.flow_groups[name] = flow
        if self.triggers or self.event_triggers: # At the end of the step, after its flows: those its events happened to, and those a trigger now holds for who are still in its source (e.g. moved by a transfer), as agents move them in the step
            self.step_triggers()
            self.cache.clear() # The flows have moved people since the rates were worked out
            self.sweep_triggers()
            for name in list(self.forced):
                self.add_flow(name, self.forced.pop(name), counted=True) # Counted already, by force()
        self.add_per_births()
        self.mark_events()
        for i,mover in enumerate(self.movers):
            if mover.name is not None:
                self.flowcounts[mover.name] += totals[self.n_trans + i]
                if grouped:
                    self.flow_groups[mover.name] = flows[self.n_trans + i]
        self.stepped = self.mod.ti
        return
