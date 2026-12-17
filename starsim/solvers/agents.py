"""
Not for the user: the agent engine: a declared model run as agents (`abm`)

Its parts are in `agents_expressions.py` (expressions), `agents_moving.py` (moves), `agents_stepping.py` (the step), `agents_branching.py`
(branching processes), and `agents_transmission.py` (transmission, and `Transmission`, which diseases written as code use too).

Used with: agents; declared and coded modules
"""
import numpy as np
import sciris as sc
import starsim as ss
from .engine import CountState, Engine, times
from .compartmental import Compartmental, fingerprint
from .agents_expressions import Expressions
from .agents_moving import Moving
from .agents_stepping import Stepping
from .agents_branching import Branching
from .agents_transmission import Transmission, Transmitting

__all__ = ['agent_solver', 'Transmission', 'Agents']

def suggested_step(module):
    """ The step that a declared module's class suggests it run by as agents (its `suggested_solver`: `ss.solvers.abm(stepping=...)`, or the step by name), or None """
    val = getattr(module, 'suggested_solver', None)
    if val is None or isinstance(val, ss.solvers.abm):
        return getattr(val, 'stepping', None)
    steps = [s for s in ss.solvers.abm.options['stepping'][1] if s is not None]
    step = val.removeprefix('abm-') if isinstance(val, str) else None # 'wholestep', or as it was once spelled, 'abm-wholestep'
    if step not in steps:
        errormsg = f'"{module.name}" has suggested_solver={val!r}, but it must be ss.solvers.abm(stepping=...) or one of its steps, {sc.strjoin(steps)}'
        raise ValueError(errormsg)
    return step


def internal(arr):
    """ Mark an array as the engine's bookkeeping rather than a property of people (see `ss.Arr.internal`) """
    arr.internal = True
    return arr


def agent_solver(module, sim, why=False):
    """
    How a declared module's agents are stepped, one of the steps of `ss.solvers.abm()` ('midstep', 'wholestep', or 'events'): its own
    (`ss.Disease(..., solver=ss.solvers.abm(stepping=...))`), if it has one; else the sim's, if it names one (`ss.Sim(solver=ss.solvers.abm(stepping=...))`);
    else what its class suggests (`suggested_solver = ss.solvers.abm(stepping='wholestep')` in the class body); else 'midstep'.
    With `why=True`, also where it came from: `'own'`, `'sim'`, `'suggested'`, or `'default'`.
    """
    own = getattr(module, 'solver', None)
    ran = sim.solver if isinstance(sim.solver, ss.solvers.abm) else ss.solvers.abm()
    suggested = suggested_step(module)
    if own is not None and own.stepping is not None:
        step, source = own.stepping, 'own'
    elif ran.stepping is not None:
        step, source = ran.stepping, 'sim'
    elif suggested is not None:
        step, source = suggested, 'suggested'
    else:
        step, source = 'midstep', 'default'
    return (step, source) if why else step


class RateNoise(sc.prettyobj):
    """
    Gamma white noise on a transition's rate as agents (`ss.Transition(noise=)`), as a modifier of it: a multiplier with
    mean 1 and variance sigma²/dt, drawn once a step for each group, as the chain binomial draws it in each of its steps
    (see `ss.solvers.numba.compartmental.noise()`; Bretó et al. 2009)

    Args:
        tr (Transition): the transition
    """
    op = 'multiply'
    active = True
    tabulated = False
    constant = False

    def __init__(self, tr):
        self.tr = tr
        self.name = f'noise on {tr.name}'
        self.ti = None
        self.values = None
        return

    def draw(self, engine):
        """ The multiplier in each group this step, drawn once a step """
        if self.ti != engine.ti:
            sigma = float(np.asarray(engine.eval(self.tr.noise)).flat[0])
            n = engine.sim.groups.n_groups
            if sigma > 0:
                var, h = sigma**2, engine.dt
                self.values = engine.rng.gamma(h/var, var/h, size=n)
            else:
                self.values = np.ones(n)
            self.ti = engine.ti
        return self.values

    def apply(self, value, engine):
        values = self.draw(engine)
        if engine.selector.abm: # For each agent, by their group
            values = values[engine.sim.groups.group_raw()] if len(values) > 1 else values[0]
        return value*values

    def describe(self):
        return f'{self.name:<16s} multiply=gamma white noise, sigma={self.tr.noise}'


class Agents(Expressions, Moving, Stepping, Branching, Transmitting, Engine, Transmission):
    """
    Runs a graph as agents

    It exists so that a declared model can run with individuals, for what compartments cannot hold.

    Each state that holds people is a boolean array over agents. A dwell time is
    sampled when an agent enters a state and the exit is scheduled; rates that depend
    on the state of the model are drawn each step, with competing rates out of one
    state resolved in a single draw; and contact-mediated transitions are drawn over
    the sim's networks. States that are not people stay plain counts.
    """
    agents = True

    def define(self):
        """ Create the per-agent states and the distributions """
        mod = self.mod
        graph = self.graph
        self.init_bookkeeping()
        self.init_dims()
        self.wholestep = agent_solver(mod, self.sim) == 'wholestep' # A discrete-time model: everything read at the start of a step takes effect at its end, rates over whole steps on those in the state at its start, stays rounded up to whole steps, and a latent stay starting at the step's end (see enter())
        for obj in list(graph.states.values()) + list(graph.attrs.values()): # Remove the declarations, which are replaced by their run-time form
            if obj.name in mod.__dict__:
                delattr(mod, obj.name)
        for key in ['rel_sus', 'rel_trans']:
            mod.__dict__.pop(key, None)
        hazards = self.define_arrays()
        self.define_dists(hazards)
        return

    def define_arrays(self):
        """
        The arrays of each agent the engine keeps on the module: each state, and the times that something reads (of entering a state, of
        leaving one, of a scheduled exit, of a delay after an event), the attributes, and the states that are counts; returns the rates out of each state
        """
        mod = self.mod
        graph = self.graph
        arrs = [ss.FloatArr('rel_sus', default=1.0, label='Relative susceptibility', shared=True), # No memory until something sets them; the modifiers on them are applied by current_value()
                ss.FloatArr('rel_trans', default=1.0, label='Relative transmission', shared=True)]
        self.exits_of = {state.name: graph.exits[state.name].branches + sc.tolist(graph.exits[state.name].remainder) + graph.exits[state.name].timed for state in graph.people_states} # The exits scheduled when people enter each state: its branches, and its timed exits (the earliest is taken), by index
        self.scheduled = [name for name,exits in self.exits_of.items() if exits] # The states with exits that are scheduled when people enter them
        self.loops_of = {name:np.array([any(getattr(dst, 'name', None) == name for dst in (tr.dest or [])) for tr in exits], dtype=bool) for name,exits in self.exits_of.items()} # Which exits lead back to the state: a decision taken again, e.g. FPsim's choice of method
        self._rescaled = None # Which exits of each state are rescaled when their speed changes: see rescaled_of()
        self.init_dwells()
        modifies = lambda m: isinstance(m, ss.modify) or bool(getattr(getattr(m, 'product', None), 'effects', None)) # A modifier, or a delivery of a product with an efficacy
        rescalable = any(modifies(m) for m in list(self.sim.interventions()) + list(self.sim.connectors())) or any(self.varies(dw) for dw in self.dwells.values()) # Whether a dwell time can change after it is drawn: see rescale_exits()
        strats = list(graph.strats) + [s for s in self.sim.groups.sim_strats if s not in graph.strats]
        adjusted = {self.sim.groups.dim_index(s.name) for s in strats if any(key.rpartition('.')[2] in graph.transitions for key in s.adjust)}
        rescalable = rescalable or bool(adjusted & self.changing_dims) # Or a multiplier by level, for people who can change level
        read = None if self.sim.solver.keep_times else set() # The times of entering a state kept for code to read (None for all); the engine keeps those of the states it schedules exits from, that a clock reads, or whose exits have min_stay=
        clocks = [tuple(clock.names) for m in list(self.sim.declared) + list(self.sim.connectors()) + list(self.sim.interventions()) for clock in ss.solvers.choose.clocks_of(m)] # The clocks the sim's modules read (of this module's states or another's)
        clocks += ss.internals.expressions.Clock.sets_of(mod) # And those made of this module's states for code to read, but no one else's: the names of states alone would match another module's, or one of an earlier sim
        clocked = {name for names in clocks for name in names} # The states a clock reads, whose times of entering are kept
        infected = {d.name for tr in graph.transmissions for d in tr.dest if getattr(d, 'people', False)} # The states people can enter at a step's end, by an infection or the moves at once after it
        todo = list(infected)
        while todo:
            exits = graph.exits[todo.pop()]
            onward = exits.branches + sc.tolist(exits.remainder) + exits.timed + self.triggers # A dwell time can round to no steps; a trigger can be anywhere
            for d in {d.name for tr in onward for d in (tr.dest or []) if getattr(d, 'people', False)} - infected:
                infected.add(d)
                todo.append(d)
        hazards = {state.name:[tr for tr in graph.exits[state.name].hazards if not tr.undriven and not self.never(tr)] for state in graph.people_states} # The rates out of each state; a transition with no driver (or a rate of 0 for the run) is only by intervention, so nothing to draw
        self.halved = set() if self.wholestep else infected & {s.name for s in graph.infectious if hazards[s.name]}
        self.midway = set() if self.wholestep else infected - {s.name for s in graph.infectious} # The states people can enter by an infection that are not sources of it (a latent state), whose stays start halfway through the step: see enter()
        self.late = set() # The states with a late_ array: see enter()
        unkept = [state.name for state in graph.people_states if read is not None and not state.keep_time and state.name not in read and state.name not in self.scheduled and state.name not in clocked and not any(getattr(tr, 'min_stay', None) is not None for tr in graph.exits[state.name].hazards)]
        exited = {s.name for tr in graph.transitions.values() if any(getattr(d, 'people', False) for d in (tr.dest or [])) for s in (tr.source or []) if getattr(s, 'people', False)}
        self.lefts = {self.state_index[name]:f'ti_left_{name}' for name in self.state_index if name in exited and name not in unkept} # The engine's time each agent last left a state that leads to another and whose time of entering is kept, for its stays: see enter() and ss.BoolArr.stays
        for state in graph.people_states:
            name = state.name
            arrs += [ss.BoolState(name, label=state.label or name)]
            if name not in unkept: # Only if something reads it, to save memory
                arrs.append(ss.TimeArr(f'ti_{name}', label=f'Time of entering {name}'))
                arrs.append(internal(ss.Arr(f'shift_{name}', dtype=np.float32, nan=0, default=0, label=f'Steps from the engine\'s time of entering {name} to the step\'s index'))) # Whole steps, or half a step for a latent state entered by an infection (see enter()) # See stamp()
                if self.state_index[name] in self.lefts:
                    arrs.append(internal(ss.FloatArr(f'ti_left_{name}', label=f'The engine\'s time of last leaving {name}'))) # See enter()
            if name in self.scheduled: # Only for a state with scheduled exits, to save memory
                arrs += [ss.TimeArr(f'ti_exit_{name}', label=f'Scheduled time of leaving {name}'),
                         internal(ss.Arr(f'exit_{name}', dtype=np.int8, nan=-1, label=f'Scheduled exit from {name}'))] # Which of the exits, as 8-bit integers
                if rescalable: # Only needed if a rate can change after dwell times are drawn: see rescale_exits()
                    arrs.append(internal(ss.FloatArr(f'mult_{name}', default=1.0, label=f'Speed of the scheduled exit from {name}, when it was scheduled')))
            if hazards[name] and (name in self.scheduled or name in self.halved) and not self.wholestep: # See enter()
                arrs.append(internal(ss.FloatArr(f'late_{name}', default=0.0, label=f'The fraction of a step of the competing rates out of {name} missed in the step of entering it (less than 0 if too much)')))
                self.late.add(name)
        self.attrs = graph.attrs # Attributes: an array each (for a derived one, its values when last worked out); see fire() and attr_values()
        self.on_event = [a for a in self.attrs.values() if a.events] # Set at events, in the order declared
        self.traits = [a for a in self.attrs.values() if a.kind == 'trait']
        self.derived = graph.derived
        self._drawing = False
        if self.on_event:
            arrs.append(internal(ss.FloatArr('left_exit', label='The scheduled exit from the state each agent last left')))
        for a in self.attrs.values():
            arrs.append(ss.FloatArr(a.name, default=None if a.kind == 'derived' else a.default, label=a.label or a.name))
            if a.combine == 'first':
                arrs.append(ss.BoolArr(f'had_{a.name}', label=f'Whether {a.name} has been set'))
        self.sets = sc.obj() # The sets of states with a clock, and the name of the array of the time each person entered the set: see ss.internals.expressions.Clock
        people = [state.name for state in graph.people_states]
        for names in dict.fromkeys(clocks): # Each set of more than one state once, in the order found
            if len(set(names)) > 1 and all(name in people for name in names):
                key = tuple(sorted(set(names), key=people.index))
                if key not in self.sets:
                    self.sets[key] = f'ti_{"_or_".join(key)}'
                    arrs.append(ss.TimeArr(self.sets[key], label=f'Time of entering {" | ".join(key)} from outside it'))
        self.sets_of = {name:[(arr, [self.state_index[k] for k in key]) for key,arr in self.sets.items() if name in key] for name in people} # For each state, the sets with a clock it is in, and their states
        self.spread = dict() # A parameter that is a distribution across people: each agent's own value, drawn when they are made
        for p in graph.spread_pars():
            self.spread[id(p)] = f'par_{p.name}'
            arrs.append(ss.FloatArr(f'par_{p.name}', default=ss.internals.transitions.numeric_dist(p.raw, self.convert), label=f'Value of {p.name}'))
        self.delays = {tr.name:tr._trigger.delay for tr in self.triggers if tr._trigger.delay is not None} # when=ss.on(event, delay=): each person's time after it (see triggered())
        for name in self.delays:
            arrs.append(ss.TimeArr(f'ti_after_{name}', label=f'Scheduled time of {name}, after its event'))
        self.tf_dists = {name:dist for name,tf in graph.transfers.items() if (dist := self.transfer_dist(tf, per_agent=self.agent_values)) is not None} # A transfer whose dur= is a distribution: each person's time is drawn when they can first move, and they move when it is up (see step_transfers())
        for name in self.tf_dists:
            arrs.append(ss.TimeArr(f'ti_move_{name}', label=f'Scheduled time of the transfer {name}'))
        mod.define_states(*arrs, overwrite=True) # Overwrite, since in the class form the declarations are class attributes
        for state in graph.people_states:
            if state.name not in unkept:
                mod[f'ti_{state.name}'].shift = mod[f'shift_{state.name}']
        for name in unkept: # Setting it does nothing, and reading it says how to keep it
            mod.setattribute(f'ti_{name}', ss.internals.arrays.Unkept(f'ti_{name}', mod))
        for state in graph.people_states: # Each change to who is in a state is counted: see wrote()
            mod[state.name].watch = ss.internals.arrays.Watch(self)
        self.counter = None # The states that are not people, as compartments: see init_pre()
        for state in graph.count_states:
            mod.setattribute(state.name, CountState(self, state))

        return hazards

    def define_dists(self, hazards):
        """ The engine's distributions, each called at most once a step: for the start, each state's branches and exits, each transition's destinations, the delays and transfers, the people added, and the attributes """
        mod = self.mod
        graph = self.graph
        strains = next((strat.strains for strat in graph.strats if strat.strains is not None), None)
        self.dists = sc.obj()
        self.by_groups = dict() # Whether the rate of each transmission is the same for everyone in a group: see same_in_group()
        add = self.add_dist
        def copy(dist):
            """ A copy of a distribution of the model, for the engine to draw from: without the sim and module it may be linked to already (by a module that reads it, e.g. a modifier of an attribute), so it is this disease's, and steps with it """
            sim, module = dist.sim, dist.module
            dist.sim = dist.module = None
            try:
                return sc.dcp(dist)
            finally:
                dist.sim, dist.module = sim, module
        add('init', ss.random())
        add('init_round', ss.random()) # Which way the number in each state of a group is rounded: see round_random()
        add('seed_who', ss.random()) # Who is seeded, by an init_prev for each agent: see init_post()
        add('seed_where', ss.random()) # Where the seeded go, if a new infection has several destinations: see seed()
        add('move', ss.random()) # Who code moves (ss.move()): see move_some()
        if graph.born_into is not None:
            add('born_where', ss.random()) # Which state newborns made by code start in: see born_where()
        if type(self.mod).burnin_plan is not ss.Disease.burnin_plan:
            add('burnin', ss.random()) # Who starts part way through, and since when: see backfill_burnin()
        for state in graph.people_states:
            init = state.init.raw if isinstance(state.init, ss.par) else state.init
            if isinstance(init, ss.by) or (isinstance(init, ss.internals.expressions.Expr) and ss.internals.expressions.per_person_in(init)): # For a fraction given for each person's own properties: see init_post()
                add(f'init_{state.name}', ss.random())
        for state in graph.people_states:
            add(f'branch_{state.name}', ss.random())
            add(f'exit_{state.name}', ss.random())
        carriage = any(getattr(strat, 'carries', None) is not None for strat in self.sim.groups.strats)
        self.lifetables = {name:None for name,tr in graph.transitions.items() if getattr(tr, 'lifetable', None) is not None} # Who dies in each step by each life table: see step_lifetables()
        for name in self.lifetables:
            add(f'life_{name}', ss.random())
        self.competing = {state.name: [tr for tr in hazards[state.name] if tr.name not in self.lifetables] for state in graph.people_states} # The rates drawn each step: a life table's deaths are drawn once for each person instead, see step_lifetables()
        for name,competing in self.competing.items():
            if competing:
                add(f'entry_{name}', ss.random()) # The competing rates of the step people enter in: see finish_moves()
        self.listed = [state.name for state in graph.people_states if self.competing[state.name] or self.exits_of[state.name]] # The states whose agents step_state() goes through
        for name,tr in graph.transitions.items():
            add(f'dst_{name}', ss.random())
            if tr.capacity is not None:
                add(f'capacity_{name}', ss.random()) # Who it takes, when not everyone fits (see admit())
            if tr._trigger is not None and tr._trigger.outcome:
                add(f'trig_{name}', ss.random()) # Who of the people of the outcome move: see ss.solvers.deliveries.trigger_moves()
            add(f'mix_{name}', ss.random())
            if carriage and tr.contact:
                add(f'pass_{name}', ss.random()) # Which strain someone who carries several passes on
            if any(isinstance(level, tuple) and level[0] == 'matrix' for level in (tr.move or {}).values()):
                add(f'level_{name}', ss.random()) # Which strains are left (see ss.strains.prepare())
            if tr.contact and strains is not None:
                add(f'pick_{name}', ss.random()) # Which of several contacts who reach someone in a step infects them (see transmit())
                add(f'protect_{name}', ss.random()) # Whether someone protected in part against the strain that reaches them over a network is infected
        for name,delay in self.delays.items():
            raw = ss.internals.transitions.by_dist(getattr(delay, 'raw', None))
            add(f'after_{name}', ss.internals.transitions.numeric_dist(raw, self.convert, per_agent=self.agent_values) if isinstance(raw, ss.Dist) else ss.random()) # A scalar is the mean of an exponential, as for any dur=
        for name,tf in graph.transfers.items():
            add(f'transfer_{name}', self.tf_dists.get(name, ss.random()))
            if tf.p is not None:
                add(f'transfer_to_{name}', ss.random()) # Which level they move to
        if self.sim.contact_rates.migration is not None:
            add('migrate', ss.random())
        adders = [f'born_{tr.name}' for tr in graph.inflows if tr.people] + ['added'] # What adds people: births, code (ss.move() from outside the model), and a movement register
        if self.sim.contact_rates.register is not None:
            add('register', ss.random()) # The order in which people in a place are chosen
            adders.append('register')
        for key in adders: # For the people added: their state, and their level of each dimension other than place and age
            add(f'{key}_state', ss.random())
            for strat in self.sim.groups.strats:
                if strat.kind not in ['space', 'age']:
                    add(f'{key}_{strat.name}', ss.random())
        self.entered_dims = [] # A dimension that only some states have: the level people take when they enter one of those states (see enter_dims())
        for d,strat in enumerate(self.sim.groups.strats):
            if strat.name in [own.name for own in graph.strats] and strat.states is not None:
                add(f'enter_{strat.name}', ss.random())
                self.entered_dims.append((d, strat, f'enter_{strat.name}'))
        for tr in graph.inflows: # Births at a crude rate: which woman is each child's mother (see step_births())
            if getattr(tr, 'mother_ages', None) is not None and tr.people and not tr.migration:
                add(f'mother_{tr.name}', ss.random())
        for tr in graph.inflows: # Births driven by a flow: the number of children of each parent (see step_per())
            if getattr(tr, 'birth_on', None) is not None and tr.people and isinstance(tr.n_born, ss.Dist):
                add(f'n_{tr.name}', copy(tr.n_born))
        for tr in graph.inflows: # Births: the sex of the children, if the birth gives it or the people's fraction female is by age (otherwise it is drawn as anyone added is: see add_people())
            p = ss.solvers.p_female_birth(self.sim, tr)
            if p is not None and tr.people and (tr.p_female is not None or self.sim.people.female_by_age is not None): # Its stream keeps the name sex_<transition>
                add(f'sex_{tr.name}', copy(p) if isinstance(p, ss.Dist) else ss.bernoulli(p=p))
        self.attr_dists = dict() # Each distribution an attribute is drawn from, and the key of its copy: see draw_attr()
        for a in self.attrs.values():
            values = [('', a.value)] if a.kind in ['drawn', 'trait'] else [(f'event{j}_', v) for j,(_,v) in enumerate(a.by_event or [])] # Each event's own
            values += [('init_', a.init_value)] if a.init_value is not None else [] # And the value before any event, if drawn
            for prefix,value in values:
                for i,p in enumerate(ss.internals.expressions.dists_in(value)):
                    key = f'attr_{a.name}_{prefix}{i}'
                    add(key, ss.internals.transitions.numeric_dist(p.value, self.convert, per_agent=self.agent_values)) # In the sim's unit, as a dwell time is (a distribution of typed values would draw them in steps)
                    self.attr_dists[id(p.value)] = key
        mod.setattribute('trans_rng', ss.multi_random('source', 'target'))
        for name,dw in self.dwells.items():
            add(f'dwell_{name}', dw.dist if dw.dist is not None else ss.expon(mean=1.0) if dw.k == 1 else ss.gamma(shape=dw.k, scale=1/dw.k)) # A unit-mean exponential (or Erlang), scaled by the mean when used
        return

    def init_bookkeeping(self):
        """ The engine's attributes as a run starts, including those that its parts (the mixins) read and that are set later (in define(), or by the engine as it runs), each with its value until then """
        mod = self.mod
        graph = self.graph
        self.events = dict() # The agents who went through each transition this step
        self.also = type(mod).also_happened is not ss.Disease.also_happened # Whether the module says whom else an event happens to: see record()
        self.live = None # The number of agents in each state by group, kept up to date from the census: see census() and wrote()
        self.unscheduled = None # The states that people have been put in other than by the engine's moves (by code, or at the start) since the last step, so that may have people with no exit scheduled; None for any state
        self.live_total = None # The number alive in each group, likewise
        self.n_counted = 0 # The agents (by UID) that the number alive has been kept for: see alive_counts()
        self.start = None # The number in each state by group at the start of the step
        self.start_weighted = None # The same, with each agent counted by its weight, if agents' weights differ (people.scale)
        self._members = None # The agents in each state at the start of the step (those that step_state() needs), while its rates are worked out
        self.forced = dict() # The agents moved along a transition by an intervention (see force()), who are events from the next step
        self._admitted = dict() # For a transition with a capacity: the step, and the agents it has taken in it (see admit())
        self._kept_exits = {} # For each split with ss.stay triggered by when=, the exits of those it moved, for those who stay (see stay())
        self._step_pairs = [] # Who infected whom over the networks in this step's transmissions: see sources()
        self.held = None # As a branching process: the number in each state of the uninfected, by group, which are counts rather than agents (see init_branching())
        self._drawn_ti = -1 # The step whose competing rates have been drawn: see enter()
        self.batches = [] # Who entered a state, from where, and when, for the events of branches and of entering and leaving states: see event_uids()
        self.n_batches = 0 # The number of each batch, in the order recorded, so what is new since a number is found at the end: see unseen()
        self.last_batch = dict() # The number of the last batch of each transition, so a trigger on it can tell at once that nothing has happened since it looked: see new_events()
        self._phase = (-1, 0) # Where the engine is in a step: see start_phase()
        self.moved_early = None # Moved by code (ss.move()) before the start, so they have no history to fill in: see fire_placed()
        self.state_index = {state.name:i for i,state in enumerate(graph.people_states)}
        self.source_inds = [self.state_index[state.name] for state in graph.infectious if state.name in self.state_index] # The sources of infection, by index: a state entered from one is not dated midway (see enter())
        self.triggers = [tr for tr in graph.transitions.values() if tr._trigger is not None and not tr._trigger.outcome] # Moved by ss.on(): see triggered(); those on the outcome of a delivery move as it happens (see ss.solvers.deliveries.trigger_moves())
        self.trigger_mods = set().union(*[ss.internals.conditions.module_refs(tr._trigger.x) for tr in self.triggers]) # The modules whose changes they react to
        self._seen = dict() # The events each trigger on an event has seen already
        self._absent = set() # The triggers on an event of a module not in the sim, which never fire (noted once: see new_events())
        self.lifelong = dict() # Values by sex for everyone, by UID, and the parameters of the distributions that use them, kept for the run: see by_people() and agent_pars()
        self.lifelong_used = dict() # For each, the number of agents (by UID) made when it was worked out: the arrays have room for agents not yet made, whose values (e.g. their sex) are not known until they are
        self._news = False # Whether anyone has moved since the modules that react to this one last looked: see notify()
        self._subscribers = None
        self._started = False
        self._backfill = None # While people are back-dated: see backfill()
        self.round = (None, 0, None) # The step and the round of moves within it that the engine's draws are keyed by, and the transition it is for: see new_round()
        self._round_seeds = {} # The seeds of the rounds named by a transition: see round_seed()
        self._source = None # The module whose rounds these are, if not this one, and the rounds of the others: see new_round()
        self._rounds = {}
        self._route_memo = None # The coefficients worked out on each route in a transmission: see route_beta()
        self._route_kept = {} # Those that are fixed for the run (see is_route_fixed()), and whether each coefficient is
        self._kept_pars = self._kept_values = None # The parameters, and what they held, when the values above were kept: see check_kept()
        self._draw_how = {} # How each of the engine's distributions is drawn from: see draw()
        self._died = [] # Deaths by its transitions in the step: see uncount_deaths()
        self._fired_seen = {} # For each trigger on a delivery's or product's event, who it has seen it for: see unseen_fired()
        self._row = None # Who has had half a step of the competing rates of the state they entered in the state-change row: see finish_moves()
        self._infecting = False # While the infections of the step, and the moves at once after them, are made: see enter()
        self.halved = set() # The sources of infection that people can enter by an infection, who have half a step of their rates at the first draw: see enter()
        self._junctions = None # The states passed through at once: see junctions
        self._leaving = None # The people leaving a state and the states they leave, while clocks (see clock_values()) are read for them
        self._uids = None # The agents being evaluated: see eval_for()
        self._for_uids = False
        self._memo = None # Values of parts of expressions kept while several are evaluated for the same agents: see compile()
        self.compiled = dict() # Each expression evaluated, as a function: see eval()
        self.attrs = dict() # The attributes (see define())
        self.traits = [] # Those drawn once for each person
        self.on_event = [] # Those set at events
        self.derived = dict() # Those worked out from others
        self.derived_res = None # The stratification of each result kept by one (see Engine.init_derived_results())
        self.rel_adjust = None # Multipliers by level on infectiousness and susceptibility (see Engine.init_adjust())
        self._fixed = dict() # Whether the fractions of each branch and split depend only on fixed values: see branch_fixed() and dest_fixed()
        self._sweep = None # The order of the same-step cascade, once worked out: see sweep()
        self._changing_dims = None # The dimensions whose level people can change, once known: see changing_dims
        self._attrs_on = dict() # The attributes set at each kind of event: see attrs_on()
        self._new_strains = None # While transmitting with strains, the strain each new case was infected with: see set_strain()
        self._carry = 0.0 # The fraction of an agent left over from rounding the people a register adds: see step_register()
        return

    def init_pre(self):
        for tr in self.graph.transmissions: # Not yet built for agents either, so not silently ignored
            if getattr(tr, 'min_stay', None) is not None:
                raise ss.CapabilityError(f'"{tr.name}" has a minimum stay (min_stay=), which a transmission cannot have yet; put it on the transition out of the state before, or out of the state infected people enter')
        for tr in self.graph.transitions.values(): # Noise on a rate (noise=): a multiplier on it, drawn once a step for each group, as the chain binomial draws it (counts are an ODE: see init_pre())
            if tr.noise is not None and tr.people:
                self.sim.modifiers[(self.mod.name, 'transition', tr.name)].append(RateNoise(tr))
        for tr in self.graph.inflows: # The amount is worked out by group, but a modifier's by agent
            if tr.rate is not None and tr.people and self.added_dims(tr):
                raise ss.CapabilityError(f'a modifier adds to (or sets) the inflow "{self.mod.name}.{tr.name}" by level (e.g. add=ss.by(patch=[...])), which agents cannot run yet; give it one number, or run with solver="ode" or "binomial"')
        self.init_immunity()
        self.init_adjust()
        if self.graph.count_states: # Stepped as a compartmental run steps them, with the agents as its people (see step_counts())
            self.counter = Compartmental._for_counts(self)
        self.init_results()
        self.note_steps()
        for arr in self.mod.state_list:
            if isinstance(arr, ss.TimeArr):
                arr.t = self.mod.t
        return

    def par_mods(self, p):
        """ The modifiers on a module parameter (none for a literal value, or one with no name) """
        return self.sim.modifiers.get((self.mod.name, 'par', p.name), []) if p.name and not p.literal else []

    @property
    def n_slots(self):
        """ The length of the arrays of people (the agents made, and room for more), by UID """
        return len(self.mod.rel_sus.raw)

    def groups(self, uids, state=None):
        """ The group of each agent; given a state, the group they are counted in while in it (which leaves out the dimensions the state does not have) """
        out = self.sim.groups.group_raw()[uids]
        return out if state is None else self.collapse[state.name][out]

    def weights(self, uids):
        """ The number of people each of some agents stands for relative to the others (`people.scale`), or None if every agent stands for the same number """
        people = self.sim.people
        return people.scale.raw[uids] if people.scale.weighted else None

    def n_of(self, uids):
        """ The number of people some agents stand for, before the population scale: their number, or, if agents are weighted (`people.scale`), the sum of their weights """
        return len(uids) if not self.sim.people.scale.weighted else float(self.sim.people.scale.raw[uids].sum())

    def strain_raw(self):
        """ The strain each agent carries, as an array indexed by UID """
        return self.sim.groups.level_raw(self.strain)

    def adjusted(self, name, uids):
        """ The multiplier on a transition for each agent, from the multipliers by level of the stratifications (a strain's) (1 if there is none), and their susceptibility if it is an acquisition that is not contact-mediated (see `transmit()` for those) """
        adjust = self.adjust[name]
        if adjust is None and not self.sim.modifiers.get((self.mod.name, 'transition', name)) and not self.mult_raw_extra('transition') and not self.graph.transitions[name].acquisition: # The usual case
            return 1.0
        out = 1.0 if adjust is None else adjust[self.groups(uids)]
        tr = self.graph.transitions[name]
        if tr.acquisition and not tr.contact:
            out = out*self.mod.rel_sus[uids]*self.mult('rel_sus', None, uids)
            for src in tr.source:
                if src.rel_sus != 1:
                    out = out*np.where(self.mod[src.name][uids], src.rel_sus, 1.0)
        return out*self.mult('transition', name, uids)

    def members(self, state):
        """
        The agents in a state, as UIDs

        Read from the state's array directly rather than through the living agents
        (`.uids`), which is several times faster for a large population: anyone who
        has died has already left every state (see `die()`).
        """
        return ss.uids(ss.solvers.numba.passes.flatnonzero(self.mod[state.name].raw))

    def adjusted_rel(self, kind, state=None):
        """ The multiplier on rel_trans or rel_sus for each agent (by UID), for those in a state that has the dimension """
        key = ('rel_adjust', kind)
        if key not in self.cache:
            out = 1.0
            for d,vals in self.rel_adjust[kind]:
                inside = np.zeros(self.n_slots, dtype=bool)
                for s in self.graph.people_states:
                    if self.applies[s.name][d]:
                        inside |= self.mod[s.name].raw
                out = out*np.where(inside, self.sim.groups.group_vals(d, vals)[self.sim.groups.group_raw()], 1.0)
            self.cache[key] = out
        return self.cache[key]

    def mult_raw_extra(self, kind):
        """ Whether mult_raw() has a multiplier on a kind of quantity other than its modifiers: the multipliers by level of the stratifications (a strain's) """
        return bool(self.rel_adjust and self.rel_adjust.get(kind))

    def lifelong_mods(self, mods):
        """ Whether modifiers only say who a quantity is for, by something that never changes (e.g. a transition with `who=ss.person.female`), so each person's multiplier stays the same for the whole run """
        return all(type(m) is ss.modify and m.op == 'multiply' and m.start is None and m.stop is None and m._when_date is None and not m.holding and m.frac is None and sc.isnumber(m.amount) and m._who_now is not None and self.is_fixed(m._who_now) for m in mods)

    def mult(self, kind, name, uids):
        """ The multiplier on a quantity for some agents, from its modifiers """
        mods = self.sim.modifiers.get((self.mod.name, kind, name))
        if mods and kind == 'transition' and self.lifelong_mods(mods): # For these agents only
            out = 1.0
            for m in mods:
                out = out*np.where(self.selector.select(m._who_now)[uids] > 0, m.amount, 1.0)
            return out
        out = self.mult_raw(kind, name)
        return out if np.ndim(out) == 0 else out[uids]

    def move_levels_of(self, tr, dst, uids):
        """ The change of level of a transition with `move=` or `increment=`, for the agents it takes to a state """
        for d,level in self.moves(tr):
            strat = self.sim.groups.strats[d]
            arr = self.sim.people[strat.attr]
            if isinstance(level, tuple) and level[0] == 'matrix': # A level drawn from each one's row, for those going where it applies (see ss.strains.prepare())
                if self.applies[dst.name][d] and len(uids):
                    cdf = np.cumsum(np.array(level[1])[np.asarray(arr[uids], dtype=int)], axis=1)
                    arr[uids] = np.minimum((cdf <= self.draw(f'level_{tr.name}', uids)[:, None]).sum(axis=1), strat.n - 1)
            else:
                arr[uids] = strat.moved(arr[uids], level)
            self.sim.groups.groups_changed(uids)
        return

    def force(self, uids, tr, dst, srcs=None, ti=None):
        """ Move agents who are in a state a transition leaves from (or in `srcs`) to a state, counted in the transition's flow if there is one (as when a treatment cures), with its change of level; dated at the step's start, or at `ti`. Returns the uids moved (fewer than given if its capacity is full) """
        self.new_round()
        if getattr(tr, 'capacity', None) is not None and len(uids): # Those that fit, of those in its sources (see admit())
            uids = self.admit(tr, uids[self.in_states_for([s.name for s in (tr.source if srcs is None else srcs) if s.people], uids)])
        if tr is not None and self.moves(tr): # Their new levels, before they enter (as for a move by the transition itself)
            inside = np.logical_or.reduce([self.mod[s.name].raw[uids] for s in (tr.source if srcs is None else srcs) if s.people]) if len(uids) else np.zeros(0, dtype=bool)
            self.move_levels_of(tr, dst, uids[inside])
        moved = self.move_states(uids, tr.source if srcs is None else srcs, dst, tr=tr, ti=ti)
        if tr is None:
            return moved
        self.flowcounts[tr.name] += self.n_of(moved)
        if self.sim.groups.n_groups > 1 and len(moved):
            self.add_flow_groups(tr.name, self.groups(moved, dst), moved)
        key = f'{tr.name}.{dst.name}'
        if key in self.flowcounts: # One destination of a transition with several
            self.flowcounts[key] += self.n_of(moved)
            if self.sim.groups.n_groups > 1 and len(moved):
                self.add_flow_groups(key, self.groups(moved, dst), moved)
        self.forced[tr.name] = ss.uids.concatenate([self.forced[tr.name], moved]) if tr.name in self.forced else moved
        if self._started and (self.triggers or self.subscribers) and len(moved): # Onward at once, if a trigger holds for them now
            self._moved = []
            self.finish_moves(self.ti)
        return moved

    def trigger(self, tr, cond, sel):
        """
        A transition triggered by the outcome of a delivery (see `ss.solvers.deliveries.trigger_moves()`): those it was delivered to (`sel`, as uids or a mask) who are in
        the transition's source, and for whom `cond` holds (if any), move, each to a destination drawn in its fractions (or with its probability)
        """
        srcs = [s for s in tr.source if s.people]
        uids = sel if isinstance(sel, ss.uids) else ss.uids(np.flatnonzero(sel))
        if len(uids):
            uids = uids[self.in_states_for([s.name for s in srcs], uids)]
        if cond is not None and len(uids):
            uids = uids[np.asarray(self.selector.select(cond), dtype=bool)[uids]]
        if not len(uids):
            return
        ps = [np.broadcast_to(p, len(uids)) for p in (self.branch_probs_for(tr, uids) if tr._split else [self.eval_for(tr.p[0], uids) if tr.p else 1.0])]
        self.new_round() # A way in from code: see new_round()
        rvs = self.draw(f'trig_{tr.name}', uids)
        edges = np.cumsum([np.zeros(len(uids))] + ps, axis=0)
        for k,dst in enumerate(tr.dest):
            self.force(uids[(rvs >= edges[k]) & (rvs < edges[k+1])], tr, dst, srcs=srcs)
        return

    def move_states(self, uids, srcs, dst, tr=None, ti=None):
        """ Move the agents who are in some states to a state: along a transition (see `force()`), or along none, as a one-off move, dated at the step's start (or at `ti`); returns those moved """
        mod = self.mod
        moved = []
        frm = []
        for state in srcs:
            if state.people:
                inds = uids[mod[state.name][uids]]
                if self.derived_trs and tr is not None:
                    self.derived_flows(tr, state, inds)
                if self.on_event and state.name in self.scheduled:
                    mod.left_exit[inds] = mod[f'ti_exit_{state.name}'].raw[inds]
                mod[state.name][inds] = False
                self.clear_exit(state.name, inds)
                moved.append(inds)
                frm.append(np.full(len(inds), self.state_index[state.name]))
        moved = ss.uids.concatenate(moved) if moved else ss.uids()
        srcs = np.concatenate(frm) if frm else -1
        self.fire(tr, moved, srcs, self.state_index.get(dst.name, -1)) # The attributes the move sets, before the dwell times that can read them
        self.enter(dst, moved, self.ti if ti is None else ti, tr=tr, srcs=srcs)
        if not self._started:
            self.moved_early = moved if self.moved_early is None else ss.uids.concatenate([self.moved_early, moved])
        if tr is None and self.stocks and self.sim.loop.index == 0: # A one-off move before the first step (e.g. ss.move() in init_post(), or after sim.init()): the start, recorded already (see init_post()), is recorded again with them
            self.count_stocks()
        return moved

    def move_some(self, srcs, dst, p=None, n=None, uids=None, where=None, outside=None):
        """
        A one-off move from code (`ss.move()`): a fraction `p` of the agents in some states (or `n` people, as a whole number of agents,
        rounded at random; or of `uids`, those given; or of those for whom `where` holds), chosen at random, to a state; or to and from
        outside the model (`dst` or `srcs` empty, and for people, `outside`: 'dead' and 'outside', or 'unborn' and 'outside'), as
        agents who die (or leave) at the end of the step, or are made now; returns the number of people moved
        """
        if not (srcs[0] if srcs else dst).people: # A count: an exact fraction, as its flows are
            return self.counter.move_some(srcs, dst, p=p, n=n, where=where, outside=outside)
        mod = self.mod
        self.new_round()
        if not srcs: # Made: n people, as a whole number of agents
            return len(self.add_from_outside(dst, self.round_agents(n), newborn=outside == 'unborn'))*self.scale
        cands = ss.uids.concatenate([mod[state.name].uids for state in srcs])
        if uids is not None:
            cands = cands.intersect(uids)
        if where is not None:
            cands = cands[np.asarray(self.selector.select(where), dtype=bool)[cands]]
        if n is None and np.ndim(p) == 0 and p == 1: # Everyone: no random numbers to draw
            chosen = cands
        else:
            draws = self.draw('move', cands)
            if n is None:
                chosen = cands[draws < p]
            else:
                k = min(self.round_agents(n), len(cands))
                chosen = cands[np.sort(np.argsort(draws, kind='stable')[:k])]
        if dst is None: # They die, or leave, at the end of the step, as other deaths do
            people = self.sim.people
            chosen = chosen[~((people.ti_dead.raw[chosen] == self.sim.ti) | (people.ti_removed.raw[chosen] == self.sim.ti))] # Not those already dying in this step
            if outside == 'outside':
                self.sim.people.request_removal(chosen)
            else:
                self.sim.people.request_death(chosen, cause=mod)
            return len(chosen)*self.scale
        moved = self.move_states(chosen, srcs, dst)
        return len(moved)*self.scale

    def round_agents(self, n):
        """ A number of people as a whole number of agents, rounded at random, so that a fraction of one moves on average what it stands for (e.g. 0.3 people a day) """
        x = n/self.scale
        return int(x) + int(self.rng.random() < x - int(x))

    def add_from_outside(self, dst, k, newborn):
        """ Make `k` agents in a state (`ss.move()` from outside the model), and in each other disease's first state: in places drawn by the place's split, and at the other levels as people born (`newborn`) or arriving are """
        sim = self.sim
        d = sim.contact_rates.space
        counts = [k] if d is None else self.rng.multinomial(k, sim.groups.strats[d].fractions)
        enter = [(place, ((self.mod.name, dst.name),), int(c)) for place,c in enumerate(counts) if c]
        return self.add_people(enter, self.ti, 'added', newborn=newborn)

    @property
    def scale(self):
        """ The number of people each agent stands for """
        return self.sim.current_scale

    @property
    def total_pop(self):
        """ The number of people the agents stand for now: with dynamic rescaling (`ss.solvers.abm(rescale=True)`), each agent starts as one person, so a number of people to seed (init_n=) is a number of agents """
        return self.sim.pars.total_pop*self.scale/self.sim.pop_scale

    def init_post(self):
        """ Sample the agents into the states """
        mod = self.mod
        self.new_round()
        people = self.sim.people
        for name in sorted({name for leaf in self.graph.leaves() if isinstance(leaf, ss.internals.expressions.Prop) for name in leaf.names}): # The properties of people that its rates read (ss.person.<name>)
            if not hasattr(people, name):
                raise sc.KeyNotFoundError(f'"{mod.name}" reads people.{name}, which is not a property of the people{ss.internals.expressions.did_you_mean(name, list(people.states.keys()))}')
        fracs, counts = self.init_fractions()
        if self.graph.equilibrium or self.graph.init_fn is not None: # The shares of each group in each state at the start of the model as an ODE: at its equilibrium (see ss.solvers.Compartmental.equilibrium()), or from init= as a function, laid out as its compartments; rounded to agents below
            ode = ss.solvers.as_ode(self.sim._before_init or self.sim, verbose=0).init().diseases[mod.name].engine # (A copy of the sim as given, since this one is being initialized)
            people = ode.y[ode.people_comps].sum(axis=0)
            fracs = sc.obj({s.name:ode.y[ode.state_comps[s.name]].sum(axis=0)/people for s in self.graph.people_states})
        if self.counter is not None:
            self.counter.update_targets()
            for name,count in counts.items():
                self.counter.y = self.counter.arrive(name, count*self.state_split[name], self.counter.y)
        if fracs and self.sim.pars.branching:
            self.init_branching(fracs)
        elif fracs:
            people = self.sim.people
            uids = people.auids
            unborn = people.unborn_uids() # E.g. the fetuses of pregnancies that ss.Pregnancy starts before the start: they start in the first state, and are not seeded
            if len(unborn):
                uids = uids[people.age.raw[uids] >= 0]
            rvs = self.draw('init', uids)
            names = list(fracs.keys())
            groups = self.groups(uids) if any(np.ndim(frac) for frac in fracs.values()) else np.zeros(len(uids), dtype=int) # Fractions can differ between groups
            wanted, placed = np.zeros(len(names)), np.zeros(len(names))
            plan = {}
            for g in np.unique(groups):
                inds = uids[groups == g]
                inds = inds[np.argsort(rvs[groups == g], kind='stable')] # In a random order
                frac = np.array([np.broadcast_to(fracs[name], self.sim.groups.n_groups)[g] for name in names])
                plan[g] = (inds, frac*len(inds), self.round_random(frac*len(inds), self.draw('init_round', inds[:1])[0])) # The number in each state is exact, rounded at random to whole agents
                wanted += frac*len(inds)
                placed += plan[g][2]
            groups_ = self.sim.groups
            F = np.array([np.broadcast_to(fracs[name], groups_.n_groups) for name in names if name != self.graph.default_state.name]).reshape(-1, groups_.n_groups) # The fractions starting in each state but the first
            if np.ptp(F, axis=1).any(): # Fractions that differ by group: one asked of a group with no agents (e.g. a small town among many people) seeds nobody there
                split = groups_.group_split
                empty = np.flatnonzero((np.bincount(groups, minlength=groups_.n_groups) == 0) & (split > 0) & (F > 0).any(axis=0))
                if len(empty):
                    labels = ['(' + ', '.join(f'{strat.name}={strat.labels[lev]}' for strat,lev in zip(groups_.strats, groups_.group_levels[g]) if lev >= 0) + ')' for g in empty[:3]]
                    need = np.max(1/(split[empty]*np.where(F[:, empty] > 0, F[:, empty], np.inf).min(axis=0))) # For an agent in each group, and in each state asked for
                    ss.note(f'"{mod.name}" starts people at {sc.strjoin(labels)}{f" and {len(empty)-3} more" if len(empty) > 3 else ""}, which {"has" if len(empty) == 1 else "have"} no agents, so nobody starts there; for that, give more agents (about n_agents={sc.sigfig(need, 2, sep=True)})', sim=self.sim)
            for i in np.flatnonzero((wanted > 0) & (placed == 0)): # Rounded to whole agents, a small seed would be nobody at all: one agent instead, in the group that wanted the most, taken from its largest state
                g = max(plan, key=lambda g: plan[g][1][i])
                n = plan[g][2]
                j = np.argmax(n)
                if n[j] > 1 or (n[j] == 1 and names[j] == self.graph.default_state.name): # Not the only agent of another state, but the only one of a group (a place with one agent) can be the seed
                    n[j] -= 1
                    n[i] += 1
            for g,(inds,_,n) in plan.items():
                edges = np.cumsum(np.append(0, n)).astype(int)
                for i,name in enumerate(names):
                    chosen = inds[edges[i]:edges[i+1]]
                    mod[name][chosen] = True
                    self.stamp(name, chosen, self.seed_ti(name))
            rest = self.graph.default_state if self.graph.rest is None else self.graph.rest # Where the people not yet placed are (see init_fractions())
            left = np.ones(self.n_slots) # The fraction of people like each agent who are not yet placed
            own = None # The share of the state the others are drawn from, if it is read for each agent too
            left[uids] = np.broadcast_to(fracs[rest.name], groups_.n_groups)[groups]
            for state in self.graph.people_states: # A fraction given for each person's own properties (e.g. init=dict(I=ss.by(dict(age=[0, 15], value=[0, 0.1])))): drawn for each agent not yet placed
                init = state.init.raw if isinstance(state.init, ss.par) else state.init
                per_person = isinstance(init, ss.internals.expressions.Expr) and ss.internals.expressions.per_person_in(init) # e.g. init=dict(S=1 - (A - age)/(k*age + A))
                if per_person or (isinstance(init, ss.by) and init.on_people(self.sim)):
                    waiting = self.members(rest)
                    frac = self.values_for(init, waiting) if per_person else init.lookup(self.sim, self.convert)[waiting]
                    if state is rest: # The state the others are drawn from keeps who is left, which is its own share if the shares sum to 1: checked below
                        own = np.full(self.n_slots, np.nan)
                        own[waiting] = frac
                        continue
                    chosen = waiting[self.draw(f'init_{state.name}', waiting)*left[waiting] < frac] # A fraction of everyone like them, not only of those not yet placed
                    left[waiting] -= frac
                    mod[rest.name][chosen] = False
                    self.clear_exit(rest.name, chosen)
                    mod[state.name][chosen] = True
                    self.stamp(state.name, chosen, self.seed_ti(state.name))
            if own is not None and self.checking:
                stayed = self.members(rest) # Who was in every draw, so what is left of them is after every state's share
                off = np.abs(left[stayed] - own[stayed])
                if np.max(off, initial=0) > 1e-6:
                    i = stayed[np.argmax(off)]
                    errormsg = f'The initial values of "{mod.name}" read for each agent sum to {1 - left[i] + own[i]:n} for some agents, not 1: give shares that sum to 1 for everyone, or leave {rest.name} without one, to start the rest there'
                    raise ValueError(errormsg)
            seed = self.seed_dist()
            if seed is not None:
                first = self.members(self.graph.default_state)
                # A fraction for each agent: from their own properties (ss.by), or a function of the sim (and the agents)
                p = seed.lookup(self.sim, self.convert)[first] if isinstance(seed, ss.by) else ss.utils.call_fn(seed, self=mod, sim=self.sim, uids=first) # Of any of self, sim, and uids
                p = np.asarray(p.raw if isinstance(p, ss.Arr) else p, dtype=float)
                p = p[first] if np.ndim(p) and len(p) == self.n_slots and len(p) != len(first) else p # One value per agent, by UID
                chosen = first[self.draw('seed_who', first) < p]
                self.seed(chosen, log=False)
            if len(unborn):
                mod[self.graph.default_state.name][unborn] = True
                self.stamp(self.graph.default_state.name, unborn, 0)
            if mod.infection_log is not None: # Whoever starts infected (e.g. in E, or in I with init=dict(I=...)) is a seed
                infected = {state.name for state in self.graph.infected}
                for name in [name for name in names if name in infected]:
                    self.log_infections(self.members(mod[name]), seeds=True)
            final = sum((n for _,_,n in plan.values()), np.zeros(len(names)))
            for name,want,got,now in zip(names, wanted, placed, final): # Rounded to whole agents, a small seed would be none at all
                if want > 0 and got == 0 and now != round(want): # The state's total, not each group's: e.g. 0.1 in each of 10 groups is the 1 placed
                    start = f'starts with one agent in {name} ({self.scale:n} {"person" if self.scale == 1 else "people"})' if now else f'starts with nobody in {name}'
                    where = '' if round(want) == 0 else ' in each of its groups'
                    ss.note(f'"{mod.name}" {start}: its initial number is {want:.2g} agents at {self.scale:n} people per agent, which rounds to 0{where}. For the number given, give more agents (n_agents=), or rescale=True', sim=self.sim)
        self.draw_traits(self.sim.people.auids)
        if self.sim.contact_rates.register is not None and mod is self.sim.declared[-1]: # The events dated at the start, once every module has its people
            self.step_register(0)
            self.sim.people.step_die() # Whoever left is gone before the start is counted
            self.sim.people.remove_dead()
        for name,tf in self.graph.transfers.items(): # Those who can move by a transfer at the start have been there since it, as if they arrived in the step before
            if name in self.tf_dists:
                self.schedule_transfer(name, self.transfer_uids(name, tf)[1], self.dt, -1)
        self.n_seen = self.sim.people.uid.len_used # Agents made after this (e.g. born of ss.Births) are put in the first state: see place_newcomers()
        self.count_stocks() # The results at the first time point are the start
        return

    @staticmethod
    def round_random(y, u):
        """
        Round to whole numbers, keeping the total: each value goes down or up, at random with chances that keep it right on
        average (systematic sampling of the remainders, from one uniform `u`), so a value below 1 is not always rounded to 0
        """
        out = np.floor(y)
        rem = y - out
        extra = int(round(rem.sum()))
        if extra > 0:
            edges = np.cumsum(rem)
            edges *= extra/edges[-1] # (Exactly the number to add, despite rounding error)
            picks = np.searchsorted(edges, u + np.arange(extra), side='right') # Each remainder is less than 1, so it is picked at most once, with a chance equal to it
            out[picks] += 1
        return out

    def seed_dist(self):
        """
        As agents, an init_prev that chooses who starts infected one by one: a function of the sim (and the agents), or `ss.by` over a property of people that is not a dimension
        """
        init_prev = self.graph.init_prev
        if isinstance(init_prev, ss.internals.expressions.par):
            init_prev = init_prev.raw
        trs = self.seed_transmissions() # With no transmission, the acquisition (e.g. the onset of a condition that is not transmitted)
        if not len(trs):
            return None
        elif isinstance(init_prev, ss.by) and init_prev.on_people(self.sim):
            return init_prev
        elif callable(init_prev) and not isinstance(init_prev, (ss.Dist, ss.by)):
            return init_prev
        elif sc.isnumber(init_prev) and init_prev > 0 and len(trs) > 1: # Through several transmissions, each to those it can infect (see seed()): agent by agent
            frac = init_prev/self.total_pop if self.graph.seed_n else init_prev
            return lambda sim: frac
        return None

    def can_infect(self, tr, uids=None):
        """ Whether a transmission can infect each agent (or the people of each group, without `uids`): over its routes, a coefficient above 0 in a direction whose susceptible side is theirs """
        if uids is None:
            return super().can_infect(tr)
        routes = list(self.sim.networks.items())
        if not routes:
            return np.logical_or.reduce([np.broadcast_to(np.asarray(self.eval_for(coef, uids), dtype=float) > 0, len(uids)) for coef in tr.terms.values()])
        out = np.zeros(len(uids), dtype=bool)
        for coef in tr.terms.values():
            for nkey,route in routes:
                if isinstance(route, ss.Network) and route.has_acts: # A value for each direction
                    h = np.atleast_1d(np.asarray(self.route_beta(coef, nkey, route), dtype=float))
                    h = h.reshape(len(h), -1).max(axis=1)
                    if route.sides and not route.one_way:
                        side, names = route.side_raw()[uids], list(route.sides)
                        for d,key in enumerate(route.directions):
                            if h[d] > 0:
                                out |= side == names.index(key.split('2')[1])
                    elif h.max() > 0:
                        out[:] = True
                else:
                    out |= np.broadcast_to(np.asarray(self.route_beta(coef, nkey, route, uids), dtype=float) > 0, len(uids))
        return out

    def varying_dwell(self, name, tr, raw, dw, to_unit):
        """ A dwell time whose distribution has parameters with a value for each group (`ss.by`): the parameters are looked up for each agent, and one draw is made (see `Compartmental.varying_dwell()`) """
        dw.family = type(raw).__name__
        dw.staged = True
        dw.mean = dw.std = None # Each agent's: see agent_dwell_mean()
        dw.dist = ss.internals.transitions.numeric_dist(raw, to_unit, per_agent=self.agent_values)
        return

    def agent_dwell_mean(self, name, uids):
        """ The mean of a dwell time whose distribution has parameters by group (see `varying_dwell()`), for each of some agents: worked out once for each set of values, e.g. each age group """
        trans = ss.internals.transitions
        raw = self.dwells[name].raw
        varying = trans.varying_pars(raw)
        plain = {k:v for k,v in trans.numeric_pars(raw, self.convert, per_agent=lambda val: None).items() if k not in varying}
        vals = np.column_stack([np.broadcast_to(self.by_agent(by, uids), len(uids)) for by in varying.values()])
        rows, which = np.unique(vals, axis=0, return_inverse=True)
        means = [trans.dwell_stats(type(raw)(**plain, **dict(zip(varying.keys(), row))), lambda v: v)[0] for row in rows]
        return np.asarray(means, dtype=float)[which.ravel()]

    def add_dist(self, key, dist):
        """ A distribution the engine draws from, registered on its module so the sim initializes it """
        dist.name = f'rng_{key}'
        self.mod.setattribute(f'rng_{key}', dist)
        self.dists[key] = dist
        return

    def init_dwell_mods(self):
        """ See `Engine.init_dwell_mods()`; and the distributions each set= draws from, before the sim initializes the distributions """
        super().init_dwell_mods()
        for dw in self.dwells.values():
            for new in getattr(dw, 'sets', {}).values():
                self.add_dist(new.key, new.dist)
        return

    def infect_now(self, uids, strain=None):
        """ Infect some agents now, from code (`ss.Disease.infect()`): those in the first state, along its first transmission (with the strain given), counted in its flow, dated as infections are (at the step's end, the next time point), and logged as seeds """
        mod = self.mod
        self.new_round()
        uids = uids[mod[self.graph.default_state.name][uids]]
        tr = next((tr for tr in self.graph.transmissions if not getattr(tr, 'generated', False)), None)
        if tr is None:
            raise ss.CapabilityError(f'"{mod.name}" has no transmission for disease.infect() to infect people along')
        if strain is not None:
            if self.strain is None:
                raise ss.CapabilityError(f'"{mod.name}" has no strains in shared states, so disease.infect() takes no strain=')
            strains = self.sim.groups.strats[self.strain].strains
            self.set_strain(uids, np.full(len(uids), strains.level_of([strains.names.index(getattr(strain, 'name', strain))])))
        which = np.zeros(len(uids), dtype=int)
        if len(tr.dest) > 1: # Where a new infection goes, in its fractions
            with self.evaluating(uids=uids):
                ps = [np.broadcast_to(p, len(uids)) for p in self.branch_probs_for(tr, uids)]
            which = np.minimum((np.cumsum(ps, axis=0) <= self.draw('seed_where', uids)[None, :]).sum(axis=0), len(tr.dest) - 1)
        for i,dst in enumerate(tr.dest):
            self.force(uids[which == i], tr, dst, ti=mod.ti + 1) # Between steps (e.g. after sim.run(until=...)), counted in the next step, as the engine clears its flows at the end of each
        if mod.infection_log is not None:
            self.log_infections(uids, seeds=True)
        return uids

    def seed_ti(self, name):
        """
        The time of entering a state for someone put in it at the start: as if they had entered it in the step before the
        first, so that a seed with a dwell of d steps is a source for d steps, as anyone who enters later is.
        Contacts (a network, a mixing pool, or `beta*I` well mixed) are made after the step's state changes, and a rate
        (`beta*I.n`) reads the people at its start, so a source by contact entered at 0 (in the first step's contacts,
        leaving at the start of the second), and anyone else at -1 if they are where an infection puts people (in the first
        step's rates, then counted at the start only, as under the ODE), else at 0
        """
        state = self.graph.states[name]
        counted = any(s is state for tr in self.graph.transitions.values() if tr.rate is not None
                      for leaf in tr.rate.leaves if isinstance(leaf, ss.internals.expressions.Count) for s in leaf.states) # This module's own state, not another's of the same name (syph.I.n)
        if state.infectious and not counted:
            return 0
        acquired = any(dst.name == name for tr in self.graph.acquisitions for dst in tr.dest)
        return -1 if acquired or counted else 0

    def seed(self, uids, log=True):
        """
        Seed some agents who are in the first state: put them where a new infection puts them, the destinations of the first
        transmission in its fractions, as init_prev does; returns those seeded

        Args:
            uids (uids): the agents; those not in the first state are left where they are
            log (bool): whether to record them as seeds in an `ss.infection_log`
        """
        mod = self.mod
        self.new_round()
        first = self.graph.default_state.name
        uids = ss.uids(uids)
        uids = uids[mod[first][uids]]
        trs = self.seed_transmissions()
        if not trs:
            errormsg = f'"{mod.name}" has no transmission or acquisition to seed through (init_prev=); use init= on a state instead'
            raise ValueError(errormsg)
        if len(trs) == 1 and len(trs[0].dest) == 1:
            dsts = [(trs[0].dest[0], uids)]
        else: # Each seed to a destination of a transmission that can infect them, in the fractions of its destinations
            with self.evaluating(uids=uids):
                ps = [np.broadcast_to(w*p, len(uids)) for tr,w in zip(trs, self.seed_reach(trs, uids)) for p in (self.branch_probs_for(tr, uids) if len(tr.dest) > 1 else [1.0])]
            edges = np.cumsum([np.zeros(len(uids))] + ps, axis=0)
            rvs = self.draw('seed_where', uids)
            dsts = [(dst, uids[(rvs >= edges[i]) & (rvs < edges[i+1])]) for i,dst in enumerate(dst for tr in trs for dst in tr.dest)]
        mod[first][uids] = False
        self.clear_exit(first, uids)
        for dst,inds in dsts:
            mod[dst.name][inds] = True
            self.stamp(dst.name, inds, self.seed_ti(dst.name))
        if log and mod.infection_log is not None:
            self.log_infections(uids, seeds=True)
        return uids

    def put_first(self, uids):
        """ Put some agents in the first state, and in no other (e.g. fetuses made after the start, whose states would otherwise be their arrays' defaults) """
        if not len(uids) or not self.graph.people_states:
            return
        mod = self.mod
        for state in self.graph.people_states:
            mod[state.name][uids] = False
            self.clear_exit(state.name, uids)
        first = self.graph.default_state.name
        mod[first][uids] = True
        self.stamp(first, uids, self.ti)
        return

    def place_newcomers(self):
        """ Put agents made by other modules since the last step (e.g. born of `ss.Births` or `ss.Pregnancy`), who are in no state, in the first state """
        n = self.sim.people.uid.len_used
        if n == self.n_seen or not self.graph.people_states:
            return
        mod = self.mod
        new = ss.uids(np.arange(self.n_seen, n))
        for start,stop in self.sim.people.untraited: # Made by code that set their properties after making them: their traits now (see ss.People.grow())
            later = new[(new >= start) & (new < stop)]
            later = later[self.sim.people.alive.raw[later]]
            if len(later):
                self.draw_traits(later)
        self.n_seen = n
        if self.sim.people.untraited: # Forget the ranges every declared module has seen
            seen = min(getattr(m.engine, 'n_seen', 0) for m in self.sim.declared)
            self.sim.people.untraited = [r for r in self.sim.people.untraited if r[1] > seen]
        placed = np.zeros(len(new), dtype=bool)
        for state in self.graph.people_states:
            placed |= mod[state.name].raw[new]
        new = new[~placed & self.sim.people.alive.raw[new]]
        if len(new):
            if self.sim.groups.n_groups > 1:
                self.sim.groups.groups_changed(new) # Before they enter the state, so they are counted in their groups: see wrote()
            where = np.full(len(new), self.graph.default_state.name, dtype=object)
            born = self.sim.people.parent.raw[new] >= 0
            if self.graph.born_into is not None and born.any():
                where[born] = self.born_where(new[born])
            for name in dict.fromkeys(where):
                uids = new[where == name]
                mod[name][uids] = True
                self.stamp(name, uids, self.ti)
                self.fire(None, uids, -1, self.state_index[name]) # Placement is entering the state
        return

    def born_where(self, uids):
        """ The states that newborns made by code (`ss.Births`, `ss.Pregnancy`) start in: those of the disease's own births, which yield to the sim's (see `ss.solvers.build.init_flows()`), in their proportions """
        births = self.graph.born_into
        names = np.array([dst.name for tr in births for dst in tr.dest], dtype=object)
        if len(names) == 1:
            return names.repeat(len(uids))
        with self.evaluating(by_group=True):
            ws = np.array([np.broadcast_to(self.eval(tr.rate)*p, self.sim.groups.n_groups) for tr in births for p in self.branch_probs(tr)])[:, self.groups(uids)]
        edges = np.cumsum(ws/ws.sum(axis=0), axis=0)
        return names[np.minimum((edges <= self.draw('born_where', uids)[None, :]).sum(axis=0), len(names) - 1)]

    #%% The context used to evaluate expressions

    def stock(self, state):
        if state.people:
            counts = self.counted(state)
            if self.sim.groups.n_groups > 1:
                self.stock_groups[state.name] = counts
            return float(counts.sum())
        counts = self.counter.count([state], total=False)
        if self.sim.groups.n_groups > 1:
            self.stock_groups[state.name] = counts
        return float(counts.sum())

    #%% Counting the agents in each state

    def census(self, want=()):
        """
        Count the agents in each state of people, by group, and list those in some of the states: one pass over the agents (threaded for a large population)

        The counts are then kept up to date as agents enter and leave the states, whatever moves them (see
        `wrote()`), so they are counted again only when their groups change (see `regroup()`).

        Args:
            want (list): the names of the states whose agents to list

        Returns a dict of the agents in each state in `want`.
        """
        sim = self.sim
        names = [state.name for state in self.graph.people_states]
        ng = sim.groups.n_groups
        groups = sim.groups.group_raw() if ng > 1 else np.zeros(0, dtype=np.int64)
        order = {name:k for k,name in enumerate(want)}
        listed = np.array([order.get(name, -1) for name in names], dtype=np.int64)
        members = tuple(self.mod[name].raw for name in names)
        counts, found, offsets = ss.solvers.numba.passes.census(members, sim.people.alive.raw, groups, ng, listed)
        self.live = dict(zip(names, counts[:-1]))
        self.live_total = counts[-1] # Everyone alive
        self.n_counted = sim.people.uid.len_used
        return {name:ss.uids(found[offsets[k]:offsets[k+1]]) for name,k in order.items()}

    def wrote(self, name, entered, left):
        """ Some agents have been put in a state of people, or taken out of it, by anything (see `ss.BoolArr`): keep its count by group (each counted once) """
        if not len(entered) and not len(left):
            return
        unique = lambda u: u if len(u) < 2 or (u[1:] > u[:-1]).all() else np.unique(u)
        entered, left = unique(entered), unique(left)
        if len(entered) and self.unscheduled is not None:
            self.unscheduled.add(name) # Put in it other than by the engine's moves, so perhaps with no exit scheduled: see step_state()
        ng = self.sim.groups.n_groups
        if ng == 1:
            self.live[name] = self.live[name] + (len(entered) - len(left))
        else:
            groups = self.sim.groups.group_raw()
            self.live[name] = self.live[name] + np.bincount(groups[entered], minlength=ng) - np.bincount(groups[left], minlength=ng)
        return

    def regroup(self, uids=None):
        """ The groups of some agents (or of anyone, if uids is None) have changed: if any of them are in a state, the counts by group are taken again when next needed """
        if self.live is None:
            return
        if uids is not None:
            if self.sim.groups.n_groups == 1: # With one group, nobody can change group
                return
            uids = np.asarray(uids, dtype=np.int64)
            if not any(self.mod[state.name].raw[uids].any() for state in self.graph.people_states):
                return # New agents, who are not in a state yet
        self.live = None
        self.unscheduled = None # Writes are not watched while nothing is counted
        self.live_total = None
        return

    def moved_groups(self, uids, before, after):
        """ Some agents' groups have changed by themselves (e.g. they reached the next age group: see `ss.internals.dimensions.Groups.regrouped()`): move them between the counts kept by group """
        if self.live is None:
            return
        ng = self.sim.groups.n_groups
        mod = self.mod
        shift = lambda inside: np.bincount(after[inside], minlength=ng) - np.bincount(before[inside], minlength=ng)
        for state in self.graph.people_states:
            inside = mod[state.name].raw[uids]
            if inside.any():
                self.live[state.name] = self.live[state.name] + shift(inside)
        counted = self.sim.people.alive.raw[uids] & (uids < self.n_counted) # Those made since are counted by alive_counts()
        if counted.any():
            self.live_total = self.live_total + shift(counted)
        return

    def live_counts(self):
        """ The number of agents in each state of people now, by group (not collapsed): kept from the last census (with any changes of group since: see `moved_groups()`), or counted again """
        self.sim.groups.group_raw()
        if self.live is None:
            self.census()
        return self.live

    def alive_counts(self):
        """ The number of agents alive now, by group: kept from the last census, with those made since """
        self.live_counts()
        people = self.sim.people
        n = people.uid.len_used
        if n > self.n_counted:
            new = np.arange(self.n_counted, n)
            new = new[people.alive.raw[new]]
            self.live_total = self.live_total + (np.bincount(self.sim.groups.group_raw()[new], minlength=self.sim.groups.n_groups) if self.sim.groups.n_groups > 1 else len(new))
            self.n_counted = n
        return self.live_total

    def counted(self, state):
        """ The number in a state of people now, by the group it is counted in (see `stock()`) """
        vals = self.live_counts()[state.name]
        if self.sim.groups.n_groups == 1:
            return vals.astype(float)
        return np.bincount(self.collapse[state.name], weights=vals, minlength=self.sim.groups.n_groups)

    def weighted_count(self, state):
        """ As `counted()`, with each agent counted by its weight (`people.scale`) """
        uids = self.mod[state.name].uids
        if self.sim.groups.n_groups == 1:
            return np.array([self.sim.people.scale.raw[uids].sum()], dtype=float)
        return np.bincount(self.groups(uids, state), weights=self.sim.people.scale.raw[uids], minlength=self.sim.groups.n_groups)

    def by_place(self, vals):
        """ Numbers by group as numbers by place, or None if a group does not say where its people are (when it leaves out the dimension of places) """
        sim = self.sim
        if sim.groups.group_fold is not None:
            return None
        return np.bincount(sim.groups.group_coords[:, sim.contact_rates.space], weights=vals, minlength=sim.groups.strats[sim.contact_rates.space].n)

    def count_stocks(self):
        """ As for the other engines (see `Engine.count_stocks()`), with the number in each state of people as it has been kept since the last census (see `census()`) """
        people = self.graph.people_states
        counts = {state.name:(self.counted(state) if not self.sim.people.scale.weighted else self.weighted_count(state)) for state in people}
        if self.held is not None: # The uninfected of a branching process, as counts
            counts.update({name:np.broadcast_to(held, self.sim.groups.n_groups).copy() for name,held in self.held.items()})
        for state in self.graph.states.values():
            if state.name in counts:
                if self.sim.groups.n_groups > 1:
                    self.stock_groups[state.name] = counts[state.name]
                self.stocks[state.name] = float(counts[state.name].sum())
            else:
                self.stocks[state.name] = self.stock(state)
        if self.derived_res and self._started: # Once the people placed at the start have their attributes: see settle_start()
            self.derived_stocks()
        return

    def count(self, states, total=True):
        out = 0.0
        weighted = self.sim.people.scale.weighted # Agents of different weights are each counted by their weight, so a rate means the same whatever the weights
        at_start = self._members is not None # At the start of the step, while its rates are worked out (see step_state()), or now
        if weighted:
            counts = self.start_weighted if at_start else None
        else:
            counts = self.start if at_start else self.live
        for state in states:
            if self.held is not None and state.name in self.held: # The uninfected of a branching process
                out += self.held[state.name].sum() if total else self.held[state.name]
            elif state.people:
                if counts is not None:
                    n = counts[state.name].sum()
                elif weighted:
                    n = self.weighted_count(state).sum()
                else:
                    n = np.count_nonzero(self.mod[state.name])
                out += n*self.scale
            else:
                out += self.counter.count([state], total)
        return out

    def set_count(self, state, value):
        """ Set the number in a state that is not people, keeping its split between groups """
        self.counter.set_count(state, value)
        return

    def n_people(self, total=True):
        return self.count(self.graph.people_states, total=total)

    def exposure(self, state):
        """ Under homogeneous mixing: the infectiousness-weighted fraction of people in the state """
        mod = self.mod
        mixing = self.sim.contact_rates
        people = self.sim.people
        if (self._strain is None or not self.applies[state.name][self.strain]) and not people.scale.weighted and state.rel_trans == 1 and np.ndim(mult := self.mult_raw('rel_trans', None)) == 0 and mult == 1: # The usual case: in one pass over the agents
            places = None if mixing.space is None else self.place_raw()
            n_places = 1 if places is None else self.sim.groups.strats[mixing.space].n
            num = ss.solvers.numba.passes.group_sums(mod[state.name].raw, mod.rel_trans.raw, places, 2, n_places, first=1)[1]
            if places is None:
                n = len(people) if self.held is None else self.held_n().sum()
                return num[0]/n if n > 0 else 0.0
            return self.place_exposure(num, places, n_places)
        uids = self.members(state)
        frac = 1.0
        if self._strain is not None and self.applies[state.name][self.strain]: # Only the people who carry this strain
            frac = self.strain_weights[self.strain_raw()[uids], self._strain]
            uids, frac = uids[frac > 0], frac[frac > 0]
        infectious = mod.rel_trans[uids]*self.mult('rel_trans', None, uids)*state.rel_trans*frac
        weighted = people.scale.weighted
        if weighted: # Each agent counted by its weight, as in count()
            infectious = infectious*people.scale.raw[uids]
        if mixing.space is None:
            if weighted:
                total = people.scale.raw[people.auids].sum()
                return infectious.sum()/total if total > 0 else 0.0
            n = len(people) if self.held is None else self.held_n().sum() # In a branching process, the people a rate divides by are the uninfected
            return infectious.sum()/n if n > 0 else 0.0
        places = self.place_raw() # People mix within their own place, so there is one value per agent
        n_places = self.sim.groups.strats[mixing.space].n
        num = np.bincount(places[uids], weights=infectious, minlength=n_places)
        return self.place_exposure(num, places, n_places)

    def place_exposure(self, num, places, n_places):
        """ The exposure in each place, from the infectiousness there (`num`), as `exposure()` gives it: for each group, or for the agents the rate is being worked out for """
        mixing = self.sim.contact_rates
        people = self.sim.people
        weighted = people.scale.weighted
        if 'place_sizes' not in self.cache:
            sizes = self.by_place(self.alive_counts() if self.held is None else self.held_n()) if not weighted else None
            self.cache['place_sizes'] = sizes if sizes is not None else np.bincount(places[people.auids], weights=people.scale.raw[people.auids] if weighted else None, minlength=n_places).astype(float)
        prev = mixing.by_place(np.arange(n_places), num, self.cache['place_sizes'], n_places)
        return prev[mixing.places] if self._by_group else prev[places[self._uids]]

    def place_raw(self):
        """ The place of each agent, as an array indexed by UID """
        return self.sim.groups.level_raw(self.sim.contact_rates.space)

    def local_count(self, states):
        """ The number in some states as a rate reads it, for each agent (or, for the counts, each group: see `Compartmental._for_counts()`): of people, in the same place; of a count that is not people, at their own level of its dimensions (see `Compartmental.local_count()`) """
        counts = [state for state in states if not state.people]
        if counts:
            out = self.counter.local_count(counts)
            if np.ndim(out) and not self._by_group:
                out = self.for_uids(out[self.sim.groups.group_raw()])
            people = [state for state in states if state.people]
            return out + self.local_count(people) if people else out
        mixing = self.sim.contact_rates
        if mixing.space is None:
            return self.count(states)
        n_places = self.sim.groups.strats[mixing.space].n
        places = self.place_raw()
        out = np.zeros(n_places)
        members = self._members
        counts = self.start if members is not None else self.live_counts() # At the start of the step, while its rates are worked out, or now
        weights = self.sim.people.scale.raw if self.sim.people.scale.weighted else None # Agents of different weights: each counted by its weight, as in count()
        for state in states:
            placed = self.by_place(counts[state.name]) if weights is None else None
            if placed is None: # Counted from the agents themselves (who were all listed by the census, if this is the start of the step; a state that is not listed has had nobody leave it yet)
                uids = members[state.name] if members is not None and state.name in members else self.members(state)
                placed = np.bincount(places[uids], weights=None if weights is None else weights[uids], minlength=n_places)
            out += placed*self.scale
        return out[mixing.places] if self._by_group else self.for_uids(out[places]) # For each group, or for the agents the rate is being worked out for, so it combines with a value by person (e.g. ss.by(patch=...))

    def count_matrices(self):
        """ The contact matrices that act on a count, as agents use them: over the model's own groups (see `ss.solvers.ContactRates.init_pools()`) """
        mixing = self.sim.contact_rates
        nets = [net for net in self.sim.networks.values() if isinstance(net, ss.networks.MixingPools)]
        other = next((net for net in nets if net.name not in mixing.pool_terms), None)
        if other is not None:
            errormsg = f'"{self.mod.name}" has a count in a rate ({self.graph.met_counts[0]}) that the contact matrix "{other.name}" acts on, which as agents it does only over the model\'s own groups, not age groups of its own; stratify by them, e.g. ss.contacts(age=matrix) with sim.stratify(age=[...]), or run as compartments'
            raise ss.CapabilityError(errormsg)
        return mixing.count_terms([mixing.pool_terms[net.name] for net in nets])

    def met_count(self, states, expr):
        """ The number of people in some states met through the contact matrices: from the agents in each group (counted by their weight, and in a weighted count by theirs in it), as for a compartmental run (see `ss.solvers.ContactRates.exposure()`) """
        sim = self.sim
        people = sim.people
        ng = sim.groups.n_groups
        groups = sim.groups.group_raw()
        members = self._members
        num = 0.0
        for state in states:
            uids = members[state.name] if members is not None and state.name in members else self.members(state) # At the start of the step, while its rates are worked out, or now
            num = num + np.bincount(groups[uids], weights=self.count_weights(expr, state, uids), minlength=ng)*self.scale
        n = np.bincount(groups[people.auids], weights=people.scale.raw[people.auids] if people.scale.weighted else None, minlength=ng)*self.scale
        out = sum(sim.contact_rates.term_exposure(term, num, n, counts=True) for term in self.count_matrices())
        return out if self._by_group else self.for_uids(out[groups]) # For each group, or for the agents the rate is being worked out for

    def count_weighted(self, states, expr):
        """ A weighted count (`(ss.by(biting=w)*I).n`, `A.n_infectious`): each agent in the states counted by its weight (and infectiousness), in the same place, as `local_count()` gives it """
        sim = self.sim
        mixing = sim.contact_rates
        places = self.place_raw() if mixing.space is not None else None
        n_places = sim.groups.strats[mixing.space].n if places is not None else 1
        members = self._members
        out = np.zeros(n_places)
        for state in states:
            uids = members[state.name] if members is not None and state.name in members else self.members(state)
            if not len(uids):
                continue
            w = self.count_weights(expr, state, uids)
            out += np.bincount(places[uids], weights=w, minlength=n_places) if places is not None else w.sum()
        out = out*self.scale
        if places is None:
            return float(out[0])
        return out[mixing.places] if self._by_group else self.for_uids(out[places])

    def count_weights(self, expr, state, uids):
        """ What each agent in a state counts as in a count: its own weight, if agents differ, times its weight (and infectiousness) in a weighted count """
        w = np.ones(len(uids))
        if expr.weights is not None and state in expr.weights and len(uids): # Per agent, even while the counts are advanced by group
            with self.evaluating(uids=uids, for_uids=True, by_group=False):
                vals = np.asarray(self.eval(expr.weights[state]), dtype=float)
            w = w*(vals[uids] if vals.ndim and len(vals) != len(uids) else np.broadcast_to(vals, len(uids)))
        if expr.trans: # Infectiousness, as in exposure()
            w = w*self.mod.rel_trans[uids]*self.mult('rel_trans', None, uids)*state.rel_trans
        if self.sim.people.scale.weighted:
            w = w*self.sim.people.scale.raw[uids]
        return w

    def held_frac(self, expr):
        """ The fraction holding a product (`itn.held_frac`): the fraction of the agents in the same place who hold it, each by the protection they have left (or a function of the time since delivery) """
        sim = self.sim
        people = sim.people
        mixing = sim.contact_rates
        product = self.product_of(expr)
        alive = np.asarray(people.alive.raw, dtype=bool)
        held = (np.asarray(people[product.dim].raw) > 0) & alive
        fn = expr.weight if expr.weight is not None else product.waning if callable(product.waning) else None
        w = product.remaining(fn, held, self) if fn is not None else held*1.0
        n = alive*1.0
        if people.scale.weighted:
            w, n = w*people.scale.raw, n*people.scale.raw
        if mixing.space is None:
            return w.sum()/max(n.sum(), 1e-12)
        places = self.place_raw()
        n_places = sim.groups.strats[mixing.space].n
        auids = people.auids
        frac = np.bincount(places[auids], weights=w[auids], minlength=n_places)/np.maximum(np.bincount(places[auids], weights=n[auids], minlength=n_places), 1e-12)
        return frac[mixing.places] if self._by_group else self.for_uids(frac[places])

    def note_counter(self, strat, what):
        """ Agents add to each person's own value, so a counter's levels need not be one apart (see `Compartmental.note_counter()`) """
        return

    def call_uids(self, func, p=None):
        return ss.utils.call_fn(func, self=self.mod, sim=self.sim, uids=self._uids)

    def weighted_events(self, key, weight, integer):
        """ An outcome weighted per person (e.g. years of life lost by each person's age): the weight of each person who went through the transition this step, summed by group """
        if key not in self.graph.transitions:
            return None
        ng = self.sim.groups.n_groups
        uids = self.events.get(key, ss.uids())
        w = np.broadcast_to(np.asarray(self.eval_for(weight, uids), dtype=float), len(uids)) if len(uids) else np.zeros(0)
        if integer and np.all((0 <= w) & (w <= 1)): # A fraction of whole events is a draw, as for a weight by group
            w = (self.rng.random(len(uids)) < w).astype(float)
        people = self.weights(uids)
        if people is not None:
            w = w*people
        return np.array([w.sum()]) if ng == 1 else np.bincount(self.groups(uids), weights=w, minlength=ng).astype(float)

    def call(self, func, p=None):
        """ As `Engine.call()`; a function of the sim may give one value per living agent (as `sim.people.age` does), which is put in place by UID """
        out = super().call(func, p)
        if isinstance(out, ss.Arr):
            out = out.raw
        if np.ndim(out) != 1 or isinstance(out, ss.uids) or isinstance(func, ss.internals.parameters.TimeValue) or self.takes_uids(func):
            return out
        people = self.sim.people
        n, alive = people.uid.len_tot, people.auids
        if len(out) == n or len(out) == self.sim.groups.n_groups:
            return out
        elif len(out) == len(alive):
            key = ('by_uid', id(func))
            if key not in self.cache:
                out = np.asarray(out)
                full = np.full(n, np.nan) if out.dtype.kind == 'f' else np.zeros(n, dtype=out.dtype)
                full[alive] = out
                self.cache[key] = full
            return self.cache[key]
        name = getattr(func, '__name__', 'function')
        errormsg = f'the function "{name}" gave {len(out)} values, but there are {len(alive)} people alive ({n} agents in all, by UID); give one value per person alive (e.g. from sim.people.age), one per agent by UID (from .raw), or one number'
        raise ValueError(errormsg)

    def by_group(self, by):
        """ A value for each level of a dimension becomes a value for each of the agents being evaluated (or for each group, when rates are being worked out by group) """
        if not self._by_group:
            return self.by_agent(by, self._uids)
        return super().by_group(by)

    def by_agent(self, by, uids):
        """ A value for each level of a dimension, for some agents; sex needs no stratification, since it is people.female (the first level is women) """
        sim = self.sim
        strat = self.derived_strat(by)
        if strat is not None: # By the level of an attribute
            raw = by.values
            vals = self.convert(raw) if isinstance(raw, ss.TimePar) else [self.convert(v(sim) if isinstance(v, ss.internals.parameters.TimeValue) else v) for v in sc.tolist(raw)]
            vals = np.asarray(vals, dtype=float).ravel()
            if len(vals) != strat.n:
                raise ValueError(f'ss.by({strat.name}=...) has {len(vals)} values, but "{strat.name}" has {strat.n} levels ({sc.strjoin(strat.labels)}).')
            return vals[self.derived_level(strat, uids)]
        if by.on_people(sim): # Read from each person's own properties, e.g. ss.by(sex=dict(female=..., male=...))
            return self.by_people(by, uids)
        if by.dim in ['sex', 'female'] and by.dim not in [strat.name for strat in sim.groups.strats]:
            vals = [self.convert(v(sim) if isinstance(v, ss.internals.parameters.TimeValue) else v) for v in sc.tolist(by.values)]
            if len(vals) != 2:
                raise ValueError(f'ss.by({by.dim}=...) has {len(vals)} values; sex has two levels, women and then men.')
            return np.where(sim.people.female.raw[uids], vals[0], vals[1])
        return np.asarray(super().by_group(by))[self.groups(slice(None) if uids is None else uids)] # With no agents being evaluated, for everyone, by UID

    def agent_values(self, by):
        """ A parameter of a distribution with a value for each group, as a function the distribution calls for the agents it draws for """
        def values(sim, uids):
            return self.by_agent(by, uids) if len(uids) else np.ones(0) # None, when the distribution is initialized
        values.by = by # So the engine can tell which values it can work out for everyone at once: see agent_pars()
        return values

    def by_people(self, by, uids=None):
        """ A value read from each person's own properties (see `ss.by.lookup()`), for the agents being evaluated (or for `uids`): looked up for those agents alone, since often few are asked for (e.g. those entering a state), or, for a value by sex, from a table kept for the run """
        if self._by_group and uids is None:
            errormsg = f'{by} is read from each person, so cannot be used where a value is worked out for groups rather than agents (a count that is not people, an inflow, or init_prev)'
            raise ValueError(errormsg)
        if uids is not None and not self.sim.people.initialized: # A distribution's parameter, tried when the distribution is made, before there are people
            return np.ones(np.size(uids))
        uids = self._uids if uids is None else uids
        if self.fixed_for_life(by):
            vals = self.lifelong_table(id(by), lambda new: by.lookup(self.sim, self.convert, year=self.year, cache=self.cache, uids=new), uids)
            return vals.copy() if uids is None else vals[uids] # Everyone, or these agents
        return by.lookup(self.sim, self.convert, year=self.year, cache=self.cache, uids=uids)

    def fixed_for_life(self, by):
        """ Whether a value by people's properties is the same for each person for the whole run: by sex alone, with values that do not change in time """
        if by.table is not None or not all(dim in ['sex', 'female'] for dim in by.dims):
            return False
        vals = [v for given in by.given.values() for v in (given.values() if isinstance(given, dict) else sc.tolist(given))]
        return not any(isinstance(v, ss.internals.parameters.TimeValue) or (callable(v) and not isinstance(v, ss.TimePar)) for v in vals)

    def never(self, tr):
        """
        Whether a rate out of a state is 0 for everyone for the whole run (a factor that is a number or a parameter of 0, with no modifiers),
        so it moves nobody: it is not drawn, as for a transition with no driver, and declaring it leaves the draws of the others as they were
        """
        if tr.contact or tr.rate is None or self.sim.modifiers.get((self.mod.name, 'transition', tr.name)):
            return False
        E = ss.internals.expressions
        for f in E.factors(tr.rate)[0]:
            if isinstance(f, E.par) and not self.par_mods(f):
                v = f.value
                v = getattr(v, 'value', v) # A rate of 0 (e.g. ss.peryear(0))
                if sc.isnumber(v) and v == 0:
                    return True
        return False

    def is_fixed(self, x):
        """
        Whether a value (an expression of parameters, or a condition) is the same for each person for the whole run, so it can be worked out for
        everyone once (see fixed_edges()): numbers, parameters with no modifiers whose values are numbers or values by sex (see fixed_for_life()),
        and conditions on sex
        """
        E = ss.internals.expressions
        for part in E.nodes(x):
            if part is None or isinstance(part, (int, float, np.number, E.BinOp, E.Prop)):
                continue
            elif isinstance(part, E.par):
                v = part.value
                if self.par_mods(part):
                    return False
                if isinstance(v, ss.by):
                    if not self.fixed_for_life(v):
                        return False
                elif not isinstance(v, (int, float, np.number, E.Expr, ss.internals.conditions.Cond)):
                    return False
            elif isinstance(part, ss.internals.conditions.Cond):
                if part.op in ss.internals.conditions.leaves and not (part.op == 'people' and tuple(part.args) in [('female',), ('male',)]):
                    return False
            elif not (isinstance(part, ss.by) and self.fixed_for_life(part)):
                return False
        return True

    def check_kept(self):
        """ The values kept for the run (see `is_route_fixed()`) are worked out again once a parameter is set (by an intervention, say, or between `sim.run(until=)` and `sim.run()`) """
        if self._kept_pars is None:
            self._kept_pars = self.graph.all_pars()
        values = [fingerprint(p.raw) for p in self._kept_pars]
        if values != self._kept_values:
            self._route_kept = {}
            self._kept_values = values
        return

    def modules_changed(self):
        """ A module was added during the run (see `ss.Sim.add_module()`): the coefficients kept for the run are worked out again """
        self._route_kept = {}
        return

    def is_route_fixed(self, x):
        """
        Whether a coefficient of a transmission has the same value on each route for the whole run, so `route_beta()` keeps it: as `is_fixed()`,
        with a value by route (a dict by network name) or by direction (`ss.peract`) of such values, and rates and durations of numbers
        """
        E = ss.internals.expressions
        def plain(v):
            if isinstance(v, (int, float, np.number)) or v is None:
                return True
            if isinstance(v, dict):
                return all(plain(u) for u in v.values())
            if isinstance(v, ss.peract):
                return all(plain(u) for u in v.values)
            if isinstance(v, ss.TimePar):
                return isinstance(v.value, (int, float, np.number))
            if isinstance(v, E.Expr):
                return self.is_route_fixed(v)
            return False
        for part in E.nodes(x):
            if part is None or isinstance(part, (int, float, np.number, E.BinOp, E.Prop)):
                continue
            if isinstance(part, E.par):
                if self.par_mods(part):
                    return False
                if not plain(part.value):
                    return False
            elif not self.is_fixed(part):
                return False
        return True

    def fixed_edges(self, key, fixed, edges, uids):
        """
        Cumulative probabilities (one row for each, then each agent: see dest_edges() and branch_edges()) for some agents: if they depend only
        on fixed values (`fixed`, see is_fixed()), from a table for everyone kept for the run, else from `edges(uids)`
        """
        if not fixed:
            return edges(uids)
        return self.lifelong_table(key, lambda new: edges(new).T, uids)[uids].T

    def unmodified(self, kind, name):
        """ Whether a branch (or one destination of a transition) has no modifiers and no multipliers by level of the stratifications """
        return not self.sim.modifiers.get((self.mod.name, kind, name)) and self.branch_adjust.get(name) is None

    def lifelong_table(self, key, values, uids=None):
        """
        Values for everyone, by UID, kept for the run (see fixed_for_life()), from `values(uids)`. The arrays have room for agents not yet made, whose
        values (e.g. their sex) are not known until they are, so those of agents made since are worked out when they are needed: when the table
        is read for them (`uids`, or everyone if None)
        """
        vals = self.lifelong.get(key)
        span = self.lifelong_span(key, vals, uids)
        if span is not None:
            start, stop = span
            new = values(ss.uids(np.arange(start, stop)))
            if vals is not None and stop <= len(vals): # Only agents made since, in the room kept for them (whose rows nothing has read)
                if not vals.flags.writeable: # E.g. a broadcast value
                    vals = self.lifelong[key] = vals.copy()
                vals[start:stop] = new
            else:
                vals = self.lifelong[key] = new if vals is None else np.concatenate([vals[:start], new])
        return vals

    def lifelong_span(self, key, vals, uids=None):
        """ The agents (by UID, as start and stop) whose values in a table kept for the run (see lifelong_table()) are to be worked out, if it is read for `uids` (everyone if None): those made since, and the room for more if the arrays have grown; None if none are """
        uid = self.sim.people.uid
        used = self.lifelong_used.get(key, 0)
        n = len(uid.raw)
        if vals is not None and len(vals) >= n and (used >= uid.len_used or (uids is not None and (not len(uids) or np.max(uids) < used))): # Up to date, or not read for those made since
            return None
        self.lifelong_used[key] = uid.len_used
        start = 0 if vals is None else min(used, len(vals))
        return start, (uid.len_used if vals is not None and len(vals) >= n else n)

    def value(self, p):
        if self._drawing and id(p.raw) in self.attr_dists: # A distribution an attribute is drawn from: see draw_attr()
            return np.asarray(self.draw(self.attr_dists[id(p.raw)], self._uids), dtype=float)
        if isinstance(p.raw, ss.by) and self.derived_strat(p.raw) is not None: # By the level of a derived attribute, for the agents being evaluated
            return self.by_agent(p.raw, self._uids)
        if isinstance(p.raw, ss.by) and self._route is None: # Depends on which agents are being evaluated, so is not cached (on a route, a beta is worked out by group: see Engine.route_value())
            return self.by_people(p.raw) if p.raw.on_people(self.sim) else self.by_group(p.raw)
        if isinstance(p.raw, ss.internals.parameters.by_func) and self._route is None: # From a function of the sim, one value per level: as a value by level
            out = self.by_levels(p.raw)
            return self.by_group(out) if isinstance(out, ss.by) else out
        key = id(p)
        if key in self.spread: # Each agent's own value, as an array indexed by UID
            if key not in self.cache:
                self.cache[key] = self.modified(p, self.mod[self.spread[key]].raw)
            return self.for_uids(self.cache[key])
        return self.for_uids(super().value(p))

    def prop(self, cond):
        """ A property of people or a condition, in a rate (see `ss.internals.expressions.Prop`): its value for each agent being evaluated, as it was when first asked for in the step """
        if self._by_group:
            errormsg = f'{cond} is a property of each person, so cannot be used where a value is worked out for groups rather than agents (a count that is not people, an inflow, or init_prev)'
            raise ValueError(errormsg)
        key = ('prop', id(cond))
        n = self.sim.people.n_uids
        old, n_old = self.cache.get(key, (None, 0))
        if old is None or (np.ndim(old) and n_old < n): # Or people born since, who are added to it
            out = np.asarray(cond.eval(self.selector), dtype=float)
            if np.ndim(old):
                out[:n_old] = old[:n_old]
            self.cache[key] = (out, n)
        out = self.cache[key][0]
        return out if np.ndim(out) == 0 or self._uids is None else out[self._uids] # Everyone, outside eval_for() (the amount of a modifier, e.g. multiply=np.exp(-k*ss.person.age))

    def for_uids(self, val):
        """ Within `eval_for()`, a value for each agent in the population (e.g. a parameter modified for some people) is taken for the agents being evaluated, so it combines with the rest of the expression """
        if not self._for_uids or np.ndim(val) == 0 or len(val) == len(self._uids):
            return val
        return np.asarray(val)[self._uids]

    def eval_for(self, expr, uids):
        """ Evaluate an expression for some agents: a scalar or one value per agent """
        with self.evaluating(uids=uids, for_uids=True):
            out = self.eval(expr)
        if np.ndim(out) and len(out) != len(uids): # One value per agent in the population
            out = np.asarray(out)[uids]
        return out
