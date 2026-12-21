"""
Not for the user: the graph of one module: its states, transitions, and parameters, collected, named, completed with defaults (each guess recorded), and checked

It exists as the one description of a declared model, which every solver runs and `describe()` shows, so that a model can be written once.

Used with: agents and compartments; declared modules
"""
import types
import functools
import itertools
import numpy as np
import sciris as sc
import starsim as ss
from .expressions import as_expr, as_frac, BinOp, Count, dependence, did_you_mean, factors, Expr, Func, is_one, linear, par, per_person, total, unheld
from .parameters import by, TimeValue
from .transitions import FlowSum, outcome, State, Transition

__all__ = ['Graph']


def inner_pars(val):
    """ The parameters inside a value: of a value that varies in time (`ss.seasonal(mean=beta)`), a probability per act (`ss.peract(m2f=b)`), a value by level (`ss.by(sex=dict(female=p_f, male=p_m))`), or a distribution (`ss.constant(dur_inc)`), also within a beta for each route """
    if isinstance(val, (TimeValue, ss.peract)):
        return val.pars
    elif isinstance(val, ss.Dist):
        return [q for v in (val.pars or {}).values() for q in ([v] if isinstance(v, par) else inner_pars(v))]
    elif isinstance(val, ss.by):
        return [q for v in val.items for q in ([v] if isinstance(v, par) else inner_pars(v))]
    elif isinstance(val, dict):
        return [q for v in val.values() for q in inner_pars(v)]
    return []


def delay_pars(oc):
    """ The parameters of an outcome's delay that is a distribution, by key, e.g. the mean of `ss.gamma(mean=ss.par(ss.days(5), bounds=[1, 40]), std=ss.days(3))`; its kernel is worked out again from their values at each start (see `ss.solvers.Engine.delay_kernel()`) """
    return {key:val for key,val in oc.delay.pars.items() if isinstance(val, par)} if isinstance(oc.delay, ss.Dist) else {}


def bad_end(end, side):
    """ The message for a source or destination of a transition that is not a state: what to write instead """
    stay = ss.internals.transitions.stay
    outside = isinstance(end, ss.internals.transitions.Outside)
    if outside and side == 'source':
        return f'{end} cannot be one of several sources of a transition: for an inflow, give it alone, e.g. ss.Transition({end}, S, rate=0.1)'
    elif end is stay and side == 'source':
        return 'ss.stay is a destination, not a source: give it as one destination of a split, e.g. ss.Transition(I, {R: 0.3, ss.stay: None}, dur=10)'
    elif outside or end is stay:
        return f'{end} is one destination of a split, with at least one other, e.g. ss.Transition(I, {{R: 0.9, {end}: 0.1}}, dur=10)'
    if isinstance(end, str):
        return f'the {side} of a transition is a state, not its name "{end}": declare the states and give them, e.g. S, I, R = ss.states(3) and ss.Transition(S, I, rate=beta * I)'
    if isinstance(end, ss.internals.conditions.Cond):
        names = [name for _,name in ss.internals.conditions.leaf_states(end)]
    else:
        names = [leaf.name for leaf in getattr(end, 'leaves', []) if isinstance(leaf, State)]
    names = list(dict.fromkeys(name for name in names if name is not None))
    if not names:
        return f'the {side} of a transition is a state or a list of states, not {end}'
    elif side == 'source':
        return f'the source of a transition is a state or a list of states, not {end}; for people moving out of any of them, write [{", ".join(names)}] or the sum {" + ".join(names)}'
    return f'the destination of a transition is a state, or a dict of states and their probabilities (a split), not {end}; for a split between them, write {{{", ".join(f"{n}: ..." for n in names)}}}'


class TransitionTable(sc.obj):
    """ The transitions of a module; printing it shows one row per transition, and the matrix of sources by destinations """
    def __repr__(self):
        if not len(self):
            return 'No transitions'
        def table(rows): # Each column as wide as its widest cell
            widths = [max(len(row[i]) for row in rows) + 2 for i in range(len(rows[0]))]
            return '\n'.join(''.join(cell.ljust(w) for cell,w in zip(row, widths)).rstrip() for row in rows)
        rows = [['name', 'from', 'to', 'driven by', 'kind']]
        for name,tr in self.items():
            src = ' | '.join(s.name for s in tr.source) or '(outside)'
            dst = ' | '.join(s.name for s in tr.dest) or '(outside)'
            counted = tr.module.graph.counted(tr) if getattr(tr.module, 'graph', None) is not None else []
            kind = f'transmission, from {" + ".join(s.name for s in tr.terms)}' if tr.contact else f'transmission, from {" + ".join(s.name for s in counted)} ({tr.module.graph.dependence(tr)}-dependent)' if counted else 'spontaneous'
            rows.append([name, src, dst, tr._driver_str, kind])

        # The matrix
        names = list(dict.fromkeys(s.name for tr in self.values() for s in tr.source + tr.dest))
        grid = {(a,b):[] for a in names for b in names}
        for name,tr in self.items():
            for a in tr.source:
                for b in tr.dest:
                    grid[(a.name, b.name)].append(name)
        cells = [[''] + names] + [[a] + [', '.join(grid[(a,b)]) or '.' for b in names] for a in names]
        return table(rows) + '\n\n' + table(cells)


def is_zero(rate):
    """ Whether a transition's rate is a 0 written as a number (`I >> R @ 0`), not a parameter, which marks it as moved only by products, deliveries, or code """
    return isinstance(rate, ss.internals.expressions.par) and rate.literal and sc.isnumber(rate.value) and rate.value == 0


def new_exits():
    """ The transitions out of a state, by how they decide who leaves: for `Graph.resolve_exits()` """
    return sc.obj(
        branches = [], # Each with p=, split on entry
        timed = [], # With a dwell time
        hazards = [], # With a rate
        contact = [], # With a rate that reads states (a transmission)
        triggered = [], # Moved when a condition holds or an event happens (ss.on)
        rest = [], # Immediate, before the remainder is chosen from them (then None)
        remainder = None, # The transition that takes what the branches leave over
        held = False, # Whether some people stay with no exit of their own (ss.stay)
    )


def split_hint(name, exits, total):
    """ For branches out of a state whose fractions do not sum to 1: what to write instead """
    undriven = [tr.name for tr in exits.hazards if tr.undriven]
    driven = [tr for tr in exits.hazards if not tr.undriven]
    out = ''
    if undriven:
        out += f' {sc.strjoin(undriven)} {"has" if len(undriven) == 1 else "have"} a rate of 0 (@ 0) and no p=, so {"is" if len(undriven) == 1 else "are"} moved only by products or code, not the remainder; for an immediate split, give the destinations together, e.g. ss.Transition({name}, {{A: {total:n}, B: None}}, dur=0).'
    if total < 1 and driven and not exits.timed:
        out += f' {sc.strjoin(tr.name for tr in driven)} {"has" if len(driven) == 1 else "have"} a rate and no p=, so {"it competes" if len(driven) == 1 else "they compete"} with the branches rather than taking the rest: give it p={1 - total:n}, or a duration (dur=) and p=None, to take the rest.'
    if total < 1 and exits.timed:
        out += f' For {sc.strjoin(tr.name for tr in exits.timed)} to take the rest ({1 - total:n}), give {"it" if len(exits.timed) == 1 else "one of them"} p=None.'
    if total < 1:
        out += f' For the rest to stay in {name}, give the destinations as one split with ss.stay, e.g. [A, ss.stay] with p=[{total:n}, None].'
    return out


def share_error(name, mod, val):
    """ The error for a share of people above 1 given with init=, which is probably a number of people """
    val = np.format_float_positional(np.max(val), trim="-")
    return f'init= of "{name}" in "{mod}" is {val}, but init= is a fraction of people (1.0 is everyone); for a number of people, use init_n=dict({name}={val})'


def parse_init(init, name):
    """ What `init=` of a module says: whether it starts at the equilibrium, the function that gives its start (if any), and the starting value of each state """
    if isinstance(init, str) and init == 'equilibrium':
        return True, None, None
    if callable(init) and not isinstance(init, dict):
        return False, init, None
    if init is not None and not isinstance(init, dict):
        errormsg = f'init= of "{name}" is a dict of the starting value of each state, e.g. init=dict(I=0.01), "equilibrium", or a function of the sim that gives the share of each group in each compartment (laid out as {name}.y), not {init!r}; a fraction of people seeded through the transmission is init_prev={init!r}'
        raise TypeError(errormsg)
    return False, None, init


class Graph:
    """
    The states and transitions of one module

    The graph is built when the module is constructed. It names everything, works out
    which states are people and which transitions are transmissions (from their rates),
    turns inline values into named parameters, and checks the result. Every guess is recorded, in `graph.guessed` and in the `guessed` of each state and transition.

    This class is not usually used directly: see `ss.Disease`.

    Args:
        module (`ss.Module`): the module the graph belongs to
        args (list): transitions and outcomes passed positionally
        members (dict): states, transitions, parameters, results, and functions, by name
        init_prev (float): the initial prevalence, seeded through the transmission (by default 0.01, unless a state is given an initial value)
        init (dict): the fraction of people who start in each state, by name; or "equilibrium", to start at the model's equilibrium
        init_n (dict): the number of people who start in each state, by name
        seed_n (bool): whether `init_prev` is a number of people (given as `init_n=10`) rather than a fraction
        default_state (str): the state people are in unless they are put elsewhere (by default, the one named `S` or `susceptible`, else the first made; see `resolve_default_state()`)
        names (dict): the names of the variables of the code that made the module, by the id of what they hold (see `ss.utils.caller_names()`), which name the states, transitions, and parameters given without one
        given_pars (list): the names of the members that are parameters given by keyword to the module, rather than declared in its class body
    """
    grouped = ['transitions', 'outcomes', 'results'] # The keywords that each take several members, the keyword form of giving them positionally: ss.Disease(transitions=[infection, recovery]) is ss.Disease(infection, recovery)

    def __init__(self, module, args=None, members=None, init_prev=None, init=None, init_n=None, default_state=None, names=None, seed_n=False, given_pars=()):
        self.module = module
        self.given_pars = given_pars
        self.names = names or {}
        self.default_given = default_state # The state people are in unless they are put elsewhere, if given
        self.init_prev = init_prev # A fraction of people seeded through the transmission, or a number of them (init_n=10), if seed_n
        self.seed_n = seed_n
        if isinstance(init_prev, par): # So it can be fitted
            init_prev.name = init_prev.name or ('init_n' if seed_n else 'init_prev')
        name = getattr(module, 'name', None) or type(module).__name__
        self.equilibrium, self.init_fn, init = parse_init(init, name) # Start at the equilibrium (see ss.solvers.Compartmental.equilibrium()), or from a function of the sim
        if init_n is not None and not isinstance(init_n, dict): # A number is a seeding, turned into init_prev before here (see ss.Disease.init_graph())
            errormsg = f'init_n= of "{name}" is a number of people seeded through the transmission, or a dict of the number in each state, e.g. init_n=dict(I=10), not {init_n!r}'
            raise TypeError(errormsg)
        self.init = dict(init or {})
        self.init_n = dict(init_n or {})
        self.states = sc.obj()
        self.transitions = TransitionTable()
        self.pars = sc.obj()
        self.outcomes = sc.obj()
        self.modifiers = sc.obj() # What modifies its quantities: see ss.modify()
        self.exprs = sc.obj() # Results that are sums or ratios of states
        self.funcs = sc.obj() # Custom per-step behavior
        self.attrs = sc.obj() # Values for each person: see ss.attr
        self.derived = [] # Stratifications by a derived attribute, which add no groups: see stratify()
        self.guessed = sc.obj()
        self.strats = [] # Stratifications, filled by stratify()
        self.transfers = sc.obj() # Movement between the levels of a stratification
        self.marked_results = set() # The results in exprs worked out from the infected states (infected, prevalence): see resolve_derived()
        self.born_into = None # Its own births, which yield to the sim's made by code, so say only where newborns start: see ss.solvers.build.init_flows()

        self.collect(list(args or []), dict(members or {}))
        if isinstance(init_prev, par):
            self._add_par(init_prev, name=init_prev.name)
        self.resolve_states()
        self.resolve_transitions()
        self.resolve_init_prev()
        self.resolve_default_state()
        self.resolve_rest()
        self.resolve_people_flows()
        self.check_counts()
        self.resolve_attrs()
        self.resolve_acquisition()
        self.resolve_pars()
        self.set_keywords()
        self.resolve_exits()
        self.resolve_derived()
        self.check()
        return

    @property
    def containers(self):
        """ Where each kind of member is kept, by name """
        return [self.states, self.transitions, self.pars, self.outcomes, self.exprs, self.funcs, self.transfers, self.attrs, self.modifiers]

    def taken(self, name):
        """ Whether a member of the module has this name """
        return any(name in other for other in self.containers)

    def resolve_derived(self):
        """
        Which states are infected: those the model says are (see `marked`), exactly; else those of a force of infection (see `infected`);
        else none (e.g. a cancer). Each state's `infected` is set to match, and the infected states give the results `infected` and
        `prevalence`, unless the module defines its own, or has a state called `infected`
        """
        if self.marked:
            found = {id(s) for s in self.marked if s.people} # As the model says, and nothing else
        elif self.infection_sources:
            found = {id(s) for s in self.infected if s.people} # The states people are infected into and the sources (see infected)
        else:
            found = set() # Not the states a staged condition reaches (see infected): it is not an infection unless the model says so
        for state in self.states.values():
            state.infected = id(state) in found
        marked = [state for state in self.people_states if state.infected]
        if not marked or 'infected' in self.states:
            return
        cls = type(self.module)
        if not self.taken('infected') and not hasattr(cls, 'infected'):
            self.add(self.exprs, 'infected', ss.internals.expressions.as_stocks(total(marked)))
            self.marked_results.add('infected')
        if not self.taken('prevalence') and not hasattr(cls, 'prevalence'):
            self.add(self.exprs, 'prevalence', ss.internals.expressions.as_stocks(total(marked)/total(self.people_states)))
            self.marked_results.add('prevalence')
        return

    def __repr__(self):
        return f'Graph(states={list(self.states.keys())}, transitions={list(self.transitions.keys())})'

    def collect(self, args, members):
        """ Sort the members by what they are, and name them """
        module = self.module
        named = [] # (name, obj) pairs
        for key in self.grouped:
            args = args + sc.tolist(members.pop(key, None))
        for arg in args:
            named.append((None, arg))
        named += list(members.items())

        self._declared = [] # States that were passed in directly
        self._keywords = dict() # Values given as keywords, e.g. ss.Disease(..., beta=0.3)
        unnamed = sc.autolist()
        given = {name for name,_ in named if name is not None}
        for name,obj in named:
            if isinstance(obj, FlowSum): # A sum or a fraction of flows, e.g. recovery + death or 0.5 * infection, is an outcome
                obj = outcome(obj)
            if isinstance(obj, ss.modify): # Part of the model, given to the sim with it (see ss.solvers.build.init_where())
                self.add(self.modifiers, name or self.names.get(id(obj)) or obj.name, obj)
                continue
            if isinstance(obj, ss.Intervention): # e.g. ss.Event(S >> I, ...), which is a module of its own
                raise TypeError(f'{type(obj).__name__}() is an intervention, a module of its own, not part of the disease; give it to the sim, e.g. ss.Sim(disease, interventions=ss.{type(obj).__name__}(...))')
            if isinstance(obj, ss.internals.expressions.attr):
                if name is not None:
                    obj.name = name
                elif obj.name is None or obj.name == '<lambda>':
                    obj.name = self.names.get(id(obj))
                if obj.name is None:
                    errormsg = f'Could not find a name for {obj}; pass it as a keyword, e.g. ss.Disease(..., cd4=ss.attr(...))'
                    raise ValueError(errormsg)
                self.add(self.attrs, obj.name, obj)
                continue
            if isinstance(obj, ss.internals.conditions.Cond) and obj.op == '|' and (name or self.names.get(id(obj))) is not None and ss.internals.conditions.state_objects(obj) is not None: # A named set of states, e.g. infected = E | I, is a result: the number in them, as for E + I
                name = name or self.names.get(id(obj))
                states = ss.internals.conditions.state_objects(obj)
                self.add(self.exprs, name, ss.internals.expressions.as_stocks(total(states)))
                continue
            if isinstance(obj, State) and None not in (name, obj.name) and name != obj.name: # A named state under another name, e.g. n_infected = I, is a result: the number in the state
                self.add(self.exprs, name, ss.internals.expressions.as_stocks(obj))
                continue
            if isinstance(obj, par) and name is not None and obj.name not in (None, name) and (any(p is obj for p in self.pars.values()) or obj.name in given): # Another name for a parameter declared under its own name (which a keyword may give a value), e.g. A = saturation_age in a class body: the same parameter, not a second one
                continue
            if isinstance(obj, (Transition, outcome, par, State)):
                if name is not None:
                    obj.name = name
                elif obj.name is None:
                    obj.name = self.names.get(id(obj))
            if isinstance(obj, ss.internals.dimensions.Transfer):
                obj.name = name or obj.name or self.names.get(id(obj))
                self.add(self.transfers, obj.name, obj)
            elif isinstance(obj, State):
                self._declared.append(obj)
            elif isinstance(obj, Transition):
                unnamed += obj
            elif isinstance(obj, outcome):
                if obj.name is None:
                    errormsg = 'Could not find a name for an outcome; pass it as a keyword, e.g. ss.Disease(..., cases=ss.outcome(...))'
                    raise ValueError(errormsg)
                self.add(self.outcomes, obj.name, obj)
            elif isinstance(obj, par):
                self._add_par(obj, name=obj.name)
            elif isinstance(obj, Expr) and ss.internals.expressions.per_person_in(obj): # A helper with a value for each person, e.g. gain = cd4_potential - cd4_preart, age = ss.person.age/A, or duration = affected.time_in, used through the objects; not a result
                continue
            elif isinstance(obj, Expr): # A sum or ratio of states is a result
                name = name or self.names.get(id(obj))
                if name is None:
                    errormsg = f'Could not find a name for the result "{obj}"; pass it as a keyword, e.g. ss.Disease(..., prevalence=I/N)'
                    raise ValueError(errormsg)
                self.add(self.exprs, name, ss.internals.expressions.as_stocks(obj))
            elif isinstance(obj, ss.Module): # e.g. ss.death(rate='Kenya'), which is the module ss.Deaths, since rates by year, sex, and age need each person's
                kind = ss.internals.simpars.module_kind(obj)
                errormsg = f'"{obj.name}" ({type(obj).__name__}) is a module of its own, not part of a disease: give it to the sim beside the disease, e.g. ss.Sim(disease, {kind}={obj.name})'
                raise TypeError(errormsg)
            elif callable(obj) and not isinstance(obj, (ss.Dist, type, TimeValue)): # A value that varies in time is a value, e.g. beta=ss.seasonal(...)
                if name is not None: # The value of a parameter of that name, if there is one (e.g. ss.SIR(beta=lambda sim: ...)), else a function called each step: see set_keywords()
                    self._keywords[name] = obj
                else:
                    self.add(self.funcs, obj.__name__, obj)
            elif name is not None: # A number, typed quantity, or distribution sets the value of a parameter, once they are known
                self._keywords[name] = obj
            else:
                errormsg = f'Could not understand the argument {obj} of type {type(obj)}; expecting a transition or an outcome'
                raise TypeError(errormsg)

        # Name the transitions: explicit names first, so fallback names cannot take them
        self._unnamed = [tr for tr in unnamed if tr.name is None]
        for tr in unnamed:
            if tr.name is not None:
                self.add(self.transitions, tr.name, tr)
        return

    @functools.cached_property
    def _reserved(self):
        """ The names a member cannot have: the attributes of every module, and (except for a parameter) this module's methods, as (every, methods) """
        every = set(self.grouped) | set(dir(ss.Module)) | {'sim', 'pars', 't', 'dists', 'name', 'label', 'graph', 'engine'}
        methods = {key for cls in type(self.module).__mro__ for key,val in vars(cls).items() if isinstance(val, (types.FunctionType, property, classmethod, staticmethod))}
        return every, methods

    def add(self, container, name, obj):
        """ Add a named member, checking the name """
        every, methods = self._reserved
        if name in every or (name in methods and container is not self.pars): # A transition named "describe" would replace the method (parameters are kept in pars, so may be named "R0")
            raise ValueError(f'"{name}" cannot be used as the name of a state, transition, parameter, or result, since it is an attribute of every module. Please choose another name.')
        for other in self.containers:
            if name in other and other[name] is not obj:
                raise ValueError(f'two members of "{self.module.name}" are both named "{name}"; names must be unique within a module.')
        container[name] = obj
        return

    def _add_par(self, obj, name, define=False):
        """ Register a parameter with the module; with `define`, also in its parameters (for one added after the module is made) """
        obj.name = name
        obj.literal = False
        if obj.module is None: # A parameter shared by several modules belongs to the first, and is registered with each
            obj.module = self.module
        self.add(self.pars, name, obj)
        if define:
            self.module.define_pars(**{name:obj})
        return

    @staticmethod
    def check_read(state):
        """ Refuse a state that an earlier module only read in a rate, so took as a state of its own that nothing fills, e.g. `Rb.frac` in disease `a`, declared before the disease `b` that `Rb` was meant to belong to """
        graph = getattr(state.module, 'graph', None)
        if graph is not None and any(ref is state for ref in getattr(graph, '_refs', [])):
            owner = state.module.name
            errormsg = (f'the state "{state.name}" is read in a rate of "{owner}", which was declared first, so "{owner}" took it as a state of its own, which none of its transitions fill.\n'
                        f'     Declare this disease first, and then "{owner}" with a rate that reads its state, e.g. "beta * I * (1 - 0.5*b.{state.name}.frac)" if this disease is b.')
            raise ValueError(errormsg)
        return

    def resolve_states(self):
        """ Find the states: the ones declared, and those the transitions use """
        trs = list(self.transitions.values()) + self._unnamed
        found = {id(s):s for s in self._declared}
        self._refs = [] # States used only inside a rate
        for tr in trs:
            if tr.rate is not None:
                tr.rate = unheld(tr.rate) # A rate held in a parameter, e.g. ss.par(beta*I), is that rate
            for side,ends in [('source', tr.source or []), ('destination', tr.dest or [])]:
                for end in ends:
                    if not isinstance(end, State):
                        raise TypeError(bad_end(end, side))
                    found[id(end)] = end
            for expr in [tr.rate, tr.dur] + sc.tolist(tr.p):
                if expr is not None:
                    for leaf in expr.leaves:
                        for s in ([leaf] if isinstance(leaf, State) else leaf.states if isinstance(leaf, Count) else []):
                            if id(s) not in found:
                                self._refs.append(s)
        self._refs = [s for s in self._refs if id(s) not in found] # A state read in a rate before the transition that fills it (e.g. the I in S >> E @ beta*I, with E >> I after) is not only read
        for s in self._refs: # A state used only in a rate still belongs to this module unless another module has claimed it
            if s.module is None or s.module is self.module:
                found[id(s)] = s
        statelist = sorted(found.values(), key=lambda s: s.order)

        # Name the states
        for i,state in enumerate(statelist):
            if state.name is None:
                state.name = self.names.get(id(state)) or (state.label if isinstance(state.label, str) and state.label.isidentifier() else None) # Its variable, else its label if no variable holds it (ss.Disease(ss.State('S'), ...))
            if state.name is None:
                used = [tr.name or tr._arrow for tr in trs if any(end is state for end in (tr.source or []) + (tr.dest or []))]
                raise ValueError(f'state number {i+1} of the module has no name. It is used in {used}, and no variable or keyword holding it was found.\n'
                                      f"     Hold it in a variable, or give the names up front: S, I, R = ss.states('S I R').")
        for state in statelist:
            if state.module is not None and state.module is not self.module:
                raise ValueError(f'state "{state.name}" is used by transitions in two modules, "{state.module.name}" and "{self.module.name}"; a state belongs to one module.')
            if state.module is None and state.init_from_module: # A copy of another disease's state (see ss.Disease.reuse()): that disease's init= was its own
                state.init, state.init_n = state.declared_init
                state.init_from_module = False
            state.module = self.module
            self.add(self.states, state.name, state)

        self.apply_init()
        self.people_states = [s for s in statelist if s.people] # Every state, unless it is declared a count (ss.State(people=False), e.g. mosquitoes or bacteria in the water)
        self.count_states = [s for s in statelist if not s.people]
        return

    def apply_init(self):
        """ Put the starting values given on the module (`init=`, `init_n=`, by state or by name) on its states, and check them """
        for key,given in [('init', self.init), ('init_n', self.init_n)]:
            named = {}
            for name,val in given.items():
                name = getattr(name, 'name', name) # A state, e.g. init={I: 0.01}, or its name
                if name not in self.states:
                    raise sc.KeyNotFoundError(f'{key}= names a state "{name}" that "{self.module.name}" does not have. States are {sc.strjoin(self.states.keys())}.')
                setattr(self.states[name], key, val)
                self.states[name].init_from_module = True
                named[name] = val
            setattr(self, key, named)
        for state in self.states.values():
            state.init, state.init_n = [as_expr(v) if isinstance(v, ss.internals.conditions.Cond) else v for v in [state.init, state.init_n]] # A value for each person, e.g. 0.01*(ss.person.age >= 15), as an expression (as ss.par(0.01)*(...) is)
            if state.init is not None and state.init_n is not None:
                raise ValueError(f'"{state.name}" of "{self.module.name}" is given both init= (a fraction of people) and init_n= (a number of people); give one or the other')
            if state.people and sc.isnumber(state.init) and state.init > 1 + 1e-12: # A share of people given as a plain number is checked now; any other value, once it is worked out (see Engine.check_frac()); a count (people=False) is an amount
                raise ValueError(share_error(state.name, self.module.name, state.init))
        if self.init_fn is not None and self.init_n:
            raise ValueError(f'init= of "{self.module.name}" is a function, which gives the start of every state, so it can\'t also be given init_n= for {sc.strjoin(self.init_n)}')
        return

    def set_init(self, init):
        """
        Set the starting values after the module was made (`dis.init = ...`; see `ss.Disease.init`): they replace every state's `init=`
        (`init_n=` is kept), and `init_prev` follows the same rule as when the module was made, the default 1% only if nothing else is given
        """
        states = self.states.values()
        before = (self.equilibrium, self.init_fn, self.init, [(state.init, state.init_from_module) for state in states])
        try:
            self.equilibrium, self.init_fn, init = parse_init(init, self.module.name)
            for state in states:
                state.init = None
            self.init = dict(init or {})
            self.apply_init()
            if self.init_fn is not None or any(state.given_init for state in states):
                self.unset_default_init_prev()
            self.resolve_rest()
        except Exception: # As it was, so a value refused changes nothing
            self.equilibrium, self.init_fn, self.init, inits = before
            for state,(init, from_module) in zip(states, inits):
                state.init, state.init_from_module = init, from_module
            raise
        if self.init_prev is None: # Nothing given now: the default
            self.resolve_init_prev()
            if self.init_prev is not None:
                self.module.define_pars(init_prev=self.init_prev)
        return

    def resolve_transitions(self):
        """ Give every transition a name, a source, and a rate or a dwell time """
        for tr in list(self.transitions.values()) + self._unnamed:
            name = tr.name or tr._arrow # Not named yet: see below
            if tr.dest is None and not (tr._inflow and not tr.state_given): # A birth with no state is into the first state (see resolve_default_state())
                errormsg = f'The transition "{name}" has no destination'
                raise ValueError(errormsg)

            undriven = tr.dur is None and tr.p is None and tr._trigger is None and tr.birth_on is None and not tr.every_state
            if undriven and tr.rate is None and not tr.undriven: # What would it mean? A transition that nothing moves people along is written @ 0
                arrow = tr._arrow.replace(' -> ', ' >> ')
                if not tr.source:
                    raise ValueError(f'the inflow "{name}" ({tr._arrow}) has no rate. Give it one, e.g. {arrow} @ 0.1')
                raise ValueError(f'the transition "{name}" ({arrow}) has no rate, duration, p=, or trigger. Give it one, e.g. {arrow} @ ss.days(10); '
                                 f'or, if only a product (e.g. a treatment\'s cure), a delivery, or code moves people along it, a rate of 0: {arrow} @ 0')
            if tr.undriven or (undriven and is_zero(tr.rate)): # A rate of 0 as written (or built before, in another module): moved only by products, deliveries, or code, at the rate of 0 set again in resolve_exits()
                tr.rate = None
                tr.undriven = True

            # Derive the kind from the rate, written per person (a rate written as the whole flow, e.g. beta*S*I/N, is divided by its source)
            if tr.rate is not None:
                rate = per_person(tr.rate, tr.source, self.people_states)
                if rate is not tr.rate:
                    tr.flow_given, tr.rate = tr.rate, rate
                tr.rate = as_frac(tr.rate, self.people_states) # beta*I/N is beta*I
            tr.const, tr.terms = (None, {}) if tr.rate is None else linear(tr.rate)
            tr.contact = bool(tr.terms)
            for state in tr.terms:
                state.infectious = True

        # Fallback names: the only transmission (by contact, or density-dependent) is the infection (as in ss.SIR), the rest are named after their endpoints
        contacts = [tr for tr in list(self.transitions.values()) + self._unnamed if tr.contact or self.counted(tr)]
        for tr in self._unnamed:
            src = '_'.join([s.name for s in tr.source or []]) or ('outside' if tr.migration else 'unborn') # As written: ss.unborn >> S is unborn_to_S
            dst = '_'.join([s.name for s in tr.dest or []]) or ('outside' if tr.migration else 'dead') # I >> ss.dead is I_to_dead
            if contacts == [tr] and not self.taken('infection'):
                base, why = 'infection', 'given to the only transmission'
            else:
                if tr.dest is None: # A birth with no state given is into the first state, found later
                    base = 'immigration' if tr.migration else 'births'
                elif not tr.source and not tr.dest: # Out of every state (ss.death() with no state), as add_flow() names it
                    base = 'emigration' if tr.migration else 'deaths'
                else:
                    base = f'{src}_to_{dst}'
                why = 'built from its endpoints'
            name = base
            count = 1
            while name in self.transitions:
                count += 1
                name = f'{base}_{count}'
            tr.name = name
            tr.guessed.setdefault('name', why)
            self.add(self.transitions, name, tr)
        return

    def counted(self, tr):
        """
        The states of people of this module whose number or fraction a transition reads in its rate, other than its source, if the rate grows with them:
        `I` in `S >> I @ beta*I.n` (density-dependent transmission) or `S >> I @ beta*I.frac` (frequency-dependent, by the fraction of people in `I`; see
        `dependence()`); none for births at a rate on counts (`ss.unborn >> N @ b*N.n`)
        """
        if tr._inflow or tr.source is None or self.dependence(tr) is None: # No source is everyone (ss.death(rate=...)), so whatever it counts is its source
            return []
        out = {id(st):st for leaf in self.counts_in(tr) for st in leaf.states if st.people and st.module is self.module and not any(st is src for src in tr.source)}
        return list(out.values())

    def counts_in(self, tr):
        """ The counts (`I.n`, `I.frac`) in the rate of a transition, other than those it is divided by, e.g. `I.n` and not `N.n` in `beta*I.n/N.n`: a rate falls with what it is divided by (the living, say, `S + I + R` beside a state of the dead), so it is no source of infection """
        num, den = factors(tr.rate)
        multiplied = {id(leaf) for f in num for leaf in f.leaves} # A count can be in both, e.g. x in x/(1 + k*sqrt(x)), which rises with x
        divisor = {id(leaf) for f in den for leaf in f.leaves} - multiplied
        return [leaf for leaf in tr.rate.leaves if isinstance(leaf, Count) and id(leaf) not in divisor]

    def dependence(self, tr):
        """ How the rate of a transition grows with the people in other states it counts: 'density' (`beta*I.n`), 'frequency' (`beta*I.frac`, or `beta*I.n/N.n`), or None (see `ss.internals.expressions.dependence()`) """
        return dependence(tr.rate, self.people_states)

    def resolve_init_prev(self):
        """ By default, 1% of people start infected, seeded through the transmission (frequency- or density-dependent), unless a state is given a starting value """
        given = self.init_fn is not None or any(state.given_init for state in self.states.values())
        transmitted = any(tr.contact or self.counted(tr) for tr in self.transitions.values())
        if self.init_prev is None and not given and transmitted:
            self.init_prev = par(0.01)
            self._add_par(self.init_prev, name='init_prev')
            self.guessed['init_prev'] = '1%'
        return

    def resolve_starting(self):
        """ Let the starting values (init_prev, and each state's init= and init_n=) leave levels out of an `ss.by` by label, which start at 0 (see `ss.internals.parameters.starting()`); done when the sim is built, after values by name are set and before anything checks or reads them """
        for state in self.states.values():
            state.init, state.init_n = [ss.internals.parameters.starting(v) for v in [state.init, state.init_n]]
        self.init_prev = ss.internals.parameters.starting(self.init_prev)
        raw = self.init_prev.raw if isinstance(self.init_prev, par) else self.init_prev
        if isinstance(raw, ss.bernoulli): # The same as its p, e.g. from a coded disease: each person starts infected with that chance anyway
            if isinstance(self.init_prev, par):
                self.init_prev.value = raw.pars.p
            else:
                self.init_prev = raw.pars.p
        return

    def unset_default_init_prev(self):
        """ Remove the default init_prev, when a starting value is set after the disease was made (e.g. by an importer); see `ss.Disease.init_pre()` """
        if self.guessed.pop('init_prev', None) is not None:
            self.init_prev = None
            self.pars.pop('init_prev')
            self.module.pars.pop('init_prev', None)
        return

    def transmitted_from(self):
        """ The states of people that transmission (by contact, or at a rate on counts of others) takes people from """
        out = {}
        for tr in self.transitions.values():
            if tr.source and not tr._inflow and (tr.contact or self.counted(tr)):
                out.update({id(s):s for s in tr.source if s.people})
        return list(out.values())

    def resolve_default_state(self):
        """
        The first state, where people are unless they are put elsewhere: `default_state=` if given,
        else the state named `S` or `susceptible` (in any case), else the one state transmission infects people from, else the first state of people made (states are kept in the
        order they were created: see `resolve_states()`), which `describe()` shows as a guess. Not the state a birth goes to
        (`ss.birth(NB)` says where births go, not where everyone starts), nor the order of the transitions
        """
        if self.default_given is not None:
            name = self.default_given.name if isinstance(self.default_given, State) else self.default_given
            if name not in self.states:
                raise sc.KeyNotFoundError(f'default_state="{name}" is not a state of "{self.module.name}". Its states are {sc.strjoin(self.states.keys())}{did_you_mean(name, list(self.states.keys()))}')
            self.default_state = self.states[name]
        elif any(s.name.lower() in ['s', 'susceptible'] for s in self.people_states):
            self.default_state = next(s for s in self.people_states if s.name.lower() in ['s', 'susceptible'])
        elif len(sources := self.transmitted_from()) == 1: # The one state transmission infects people from, e.g. Ca in Ca >> P @ beta*P
            self.default_state = sources[0]
            self.guessed['default_state'] = f'{self.default_state.name} is where people start, the state infected from (or give default_state=)'
        elif self.people_states:
            self.default_state = self.people_states[0]
            self.guessed['default_state'] = f'{self.default_state.name} is where people start, the first state made (or give default_state=)'
        else:
            self.default_state = None # Nothing is people (e.g. a model of mosquitoes alone)
        for tr in self.transitions.values(): # A birth or immigration with no state given
            if tr.dest is None and self.default_state is not None:
                tr.dest = [self.default_state]
        return

    def resolve_people_flows(self):
        """ Now that the people are known, fill in what depends on them: each transition's sources and rates per person (see `fill_people()`), and whether it moves people or counts """
        for name,tr in self.transitions.items():
            self.fill_people(tr)
            for state in tr.terms:
                if not state.people:
                    raise ValueError(f'the rate for "{name}" uses the bare state {state.name}, and {state.name} is not people.\n'
                                             f'       rate = {tr.rate}\n'
                                             f'     A bare state means contact with people in that state, and there is no contact with a count.\n'
                                             f'     Write {state.name}.n for the number itself, or leave out people=False if {state.name} is people.')
            ends = (tr.source or []) + (tr.dest or [])
            tr.people = all(s.people for s in ends)
            if not tr.people and any(s.people for s in ends):
                counts = [s.name for s in ends if not s.people]
                raise ValueError(f'"{name}" moves between people ({sc.strjoin(s.name for s in ends if s.people)}) and counts ({sc.strjoin(counts)}, declared with people=False). '
                                         f'If {sc.strjoin(counts)} {"is" if len(counts) == 1 else "are"} people, leave out people=False.')
        return

    def check_counts(self):
        """
        Refuse a forgotten `people=False`: a group of states of people that no transition links to the first state
        and that only an inflow (not a birth) fills, as mosquitoes are, would otherwise silently become agents
        """
        if not any(s is self.default_state for s in self.people_states): # No first state given (sim.init() raises), or not one of people
            return
        group = {id(s) for s in next(g for g in self.linked() if any(s is self.default_state for s in g))} # The states linked to the first
        for tr in self.transitions.values():
            dst = [s for s in tr.dest or [] if id(s) not in group]
            if tr._inflow and tr.people and dst and not tr.per_capita and tr.birth_on is None and not any(s.people_given for s in dst):
                others = [s.name for s in self.people_states if id(s) not in group]
                raise ValueError(f'"{tr.name}" ({tr._arrow}) fills {sc.strjoin(others)}, which no transition links to {self.default_state.name}, where people start, so {"it looks like" if len(others) == 1 else "they look like"} a count of something else (e.g. mosquitoes). '
                                                f'Every state is people unless declared a count: if {"it is" if len(others) == 1 else "they are"} not people, declare {sc.strjoin(others)} with ss.State(people=False) (or ss.states(n, people=False)); if {"it is" if len(others) == 1 else "they are"} people, say so with people=True.')
        return

    def linked(self, people=True):
        """ The groups of states of people that transitions link, in either direction: one, unless the people are in separate chains of states (e.g. a chain for each host species); or (`people=False`) of counts that are not people, e.g. mosquitoes """
        states = self.people_states if people else [s for s in self.states.values() if not s.people]
        links = {id(s):{id(s)} for s in states}
        for tr in self.transitions.values():
            ends = [s for s in (tr.source or []) + (tr.dest or []) if id(s) in links]
            for s in ends:
                links[id(s)].update(id(e) for e in ends)
        groups, seen = [], set()
        for state in states:
            group, todo = set(), [id(state)]
            while todo:
                i = todo.pop()
                if i not in group and i not in seen:
                    group.add(i)
                    todo += links[i]
            if group:
                seen |= group
                groups.append([s for s in states if id(s) in group])
        return groups

    def resolve_rest(self):
        """
        Work out where the people not given an initial state start: the first state, unless it is given an initial value of
        its own, which is then kept (`init=dict(S=0.1, I=1e-4)` starts 10% susceptible). Then it is the one state of people
        with no initial value, with a note in `guessed`; with none or several, there is no such state, and the initial values
        must sum to 1 (see `Engine.init_fractions()`)
        """
        if self.init_fn is not None and self.init_prev is not None:
            raise ValueError(f'"{self.module.name}" is given both init_prev= and init= as a function, which gives the start of every state; give one or the other')
        seeded = {id(st) for tr in self.transitions.values() if tr.contact for st in tr.dest or []} if self.init_prev is not None else set() # Where init_prev puts people
        both = [s for s in self.people_states if id(s) in seeded and s.given_init]
        if both:
            keys = sc.strjoin(sorted({'init_n=' if s.init_n is not None else 'init=' for s in both}), sep=' or ')
            errormsg = f'"{self.module.name}" is given both init_prev= and {keys} for {sc.strjoin(s.name for s in both)}, where init_prev= puts people; give one or the other'
            raise ValueError(errormsg)
        self.rest = self.default_state
        if self.default_state is None or not self.default_state.given_init:
            return
        unset = [s for s in self.people_states if not s.given_init and id(s) not in seeded]
        if len(unset) == 1:
            self.rest = unset[0]
            self.guessed['rest'] = f'{self.rest.name}, the only state with no initial value, since {self.default_state.name} has one'
        else:
            self.rest = None
        return

    def resolve_acquisition(self):
        """
        Work out which transitions are an acquisition of the disease, which `rel_sus`, a product's efficacy against acquisition, and `ss.treat` act on

        A contact-mediated transition is one. So is any other transition of people out of the first state that is not an outflow,
        whatever its rate (a bite rate, an EIR, a count of bacteria), unless a transition out of that state is contact-mediated, which
        is then the acquisition (so `S -> V` alongside `S -> I @ beta * I` is a vaccination). Any transition from a source of a contact-mediated
        transition into one of its destinations is one too (so `S -> E @ import_rate` alongside `S -> E @ beta * I` is an importation).
        `acquisition=` on the transition says it outright.
        """
        first = self.default_state
        out_of_first = [tr for tr in self.transitions.values() if any(src is first for src in tr.source or [])]
        by_contact = [tr.name for tr in out_of_first if tr.contact]
        contacts = [tr for tr in self.transitions.values() if tr.contact]
        def shares(a, b): # Whether two lists of states have one in common
            return any(x is y for x in a or [] for y in b or [])
        def like_contact(tr): # From a source of a contact-mediated transition into one of its destinations, e.g. an importation
            return any(shares(tr.source, c.source) and shares(tr.dest, c.dest) for c in contacts)
        for name,tr in self.transitions.items():
            given = tr.acquisition_given
            if given is not None:
                tr.acquisition = bool(given)
            elif tr.contact:
                tr.acquisition = True
            elif tr.people and not tr._outflow and like_contact(tr):
                tr.acquisition = True
                tr.guessed['acquisition'] = 'into the destination of a contact-mediated transition from its source'
            elif tr in out_of_first and tr.people and not tr._outflow:
                tr.acquisition = not by_contact
                tr.guessed['acquisition'] = f'contact-mediated {sc.strjoin(by_contact)} is' if by_contact else f'out of {first.name}'
            else:
                tr.acquisition = False
        return

    def fill_people(self, tr):
        """ Fill in what depends on which states are people: the sources of the deaths of everyone (`ss.death()` with no state), and the people a birth rate is per person of (`ss.birth()`) """
        if tr.every_state:
            tr.source = list(self.people_states)
        if tr.per_capita:
            tr.per_person = tr.rate # Kept for a rate by level, whose births are from the people at each level (see ss.solvers.Engine.per_level())
            tr.rate = tr.rate * Count(list(self.people_states), kind='n')
            tr.const, tr.terms = linear(tr.rate)
        return

    def set_keywords(self):
        """ A value given as a keyword sets the parameter of that name; there is nothing else for it to be """
        for name,value in self._keywords.items():
            if callable(value) and not isinstance(value, (par, ss.Dist, type, TimeValue)) and name not in self.pars: # A function that is not a parameter's value is called each step
                self.add(self.funcs, name, value)
                continue
            if isinstance(value, par): # With its bounds, say; or a parameter of its own, which only code reads
                if name in self.pars:
                    self.pars[name].merge(value)
                else:
                    self._add_par(value, name=name)
                continue
            if name not in self.pars and name.startswith(('init', 'seed')): # e.g. init_infected=100
                state = self.infectious[0].name if self.infectious else 'I'
                raise sc.KeyNotFoundError(f'"{name}={value}" was given to "{self.module.name}", but it has no parameter called "{name}".\n'
                                          f'     To start with people in a state, use init=dict({state}=0.01) for a fraction of people, or init_n=dict({state}=10) for a number; init_prev= seeds the state a new infection enters (by default 1% of people), as a fraction or a number of people.')
            elif name in ['rel_sus', 'rel_trans'] and name not in self.pars:
                raise TypeError(f'{name}= of "{self.module.name}" is a distribution that each person\'s {name} is drawn from, e.g. {name}=ss.gamma(shape=0.2, scale=5) (a mean of 1); not {value!r}. '
                                f'For a value by group, use ss.levels(..., {name}=[...]) in stratify(); to scale it for everyone, scale the rate (e.g. beta) instead')
            elif name not in self.pars:
                usual = dict(gamma=('dur_inf', 'a rate of recovery is one over the mean time infectious'), sigma=('dur_exp', 'a rate of onset is one over the mean time exposed'), R0=('beta', 'R0 is worked out from the rates and durations, as R0()')).get(name)
                if usual is not None and usual[0] in self.pars:
                    raise sc.KeyNotFoundError(f'"{name}={value}" was given to "{self.module.name}", but it has no parameter called "{name}": give {usual[0]}= instead ({usual[1]}); its parameters are {sc.strjoin(self.pars.keys())}')
                raise sc.KeyNotFoundError(f'"{name}={value}" was given to "{self.module.name}", but it has no parameter called "{name}"; its parameters are {sc.strjoin(self.pars.keys())}.{ss.internals.v3_deprecations.hint(keys=name, call=f"ss.{type(self.module).__name__}")}\n'
                                          f'     To add a parameter, use it in a transition, e.g. infection = S >> I @ {name} * I with {name} = ss.par({value}).\n'
                                          f'     If another module reads it from this disease, add it after making the disease: {self.module.name}.define_pars({name}={value!r}).' +
                                          (f'\n     Condoms (or other protection used in some acts) are an intervention on the transmission instead, e.g. ss.modify({self.module.name}.infection, efficacy={value!r}, frac=0.3, network="sexualnet").' if 'condom' in name else ''))
            ss.internals.parameters.replaced_dist(name, self.pars[name].value, value)
            self.pars[name].value = value
        return

    @staticmethod
    def set_slots(tr, density=False):
        """
        Record the kind of value each parameter of a transition is, as `par.slot` (which describe() uses):
        'rate' or 'dur', or None for a plain number (e.g. a factor of a rate); returns the standard slots it fills, as (slot name, parameter).
        `density` says the transition is a transmission at a rate on the number or fraction of people in a state (`beta*I.n`, `beta*I.frac`), whose coefficient is beta too
        """
        slots = []
        if tr.dur is not None:
            tr.dur.slot = 'dur'
            slots.append(('dur', tr.dur))
        if tr.rate is not None:
            for leaf in tr.rate.leaves:
                if isinstance(leaf, par):
                    leaf.slot = 'rate' if isinstance(leaf.raw, (ss.TimePar, ss.Dist)) else None
            if isinstance(tr.rate, par):
                tr.rate.slot = 'rate'
                slots.append(('rate', tr.rate))
            elif (tr.contact and tr.const is None) or density: # The coefficient of the source of infection is beta, by contact (beta*I), density-dependent (beta*I.n), or frequency-dependent (beta*I.frac)
                coefs = list(tr.terms.values())
                rate = tr.rate
                beta = lambda leaf: isinstance(leaf, par) and (not leaf.literal or isinstance(leaf.raw, (dict, ss.peract)) or ss.internals.expressions.value_dimension(leaf.raw) is not None) # A parameter, a beta for each route, or a typed value
                alone = isinstance(rate, BinOp) and not any(beta(leaf) for leaf in rate.b.leaves) # Only the rate as a whole has a unit, so a factor of a product of parameters (or of a typed beta) is a number: R0 in R0 * (gamma * I), or 0.275 in 0.275*(dict(sexualnet=ss.peract(0.05))*I)
                if isinstance(rate, BinOp) and rate.op == '*' and isinstance(rate.a, par) and alone:
                    rate.a.slot = 'rate'
                    slots.append(('beta', rate.a))
                elif not density and len(coefs) == 1 and isinstance(coefs[0], par) and not is_one(coefs[0]):
                    coefs[0].slot = 'rate'
                    slots.append(('beta', coefs[0]))
                elif density: # The only parameter it is multiplied by, e.g. 0.3 in 0.3*I.n/N.n
                    num, den = factors(rate)
                    pars = [f for f in num if isinstance(f, par)]
                    if len(pars) == 1 and not any(isinstance(leaf, par) for f in den for leaf in f.leaves) and not any(isinstance(leaf, par) for f in num if f is not pars[0] for leaf in f.leaves):
                        pars[0].slot = 'rate'
                        slots.append(('beta', pars[0]))
        for p in tr.p or []:
            if isinstance(p, par) and len(tr.p) == 1:
                slots.append(('p', p))
        if isinstance(tr.noise, par): # Sigma of the noise on the rate, named noise_<transition> if not named
            slots.append(('noise', tr.noise))
        if isinstance(tr.capacity, par): # The most its destination can hold, named capacity_<transition> if not named
            slots.append(('capacity', tr.capacity))
        return slots

    def resolve_pars(self):
        """ Turn inline values in the standard slots into named parameters (beta, dur, rate, p) """
        slots = [(tr, slot, p) for tr in self.transitions.values() for slot,p in self.set_slots(tr, bool(self.counted(tr)))] # (transition, slot name, parameter)
        used = self.exprs_with_pars()
        inside = [
            lambda expr: [leaf.value for leaf in expr.leaves if isinstance(leaf, par) and isinstance(leaf.value, Expr)], # Inside a dwell time given as an expression (of attributes)
            count_weights, # In the weights of a weighted count, e.g. (ss.by(biting=w)*I).n
            lambda expr: [inner for leaf in expr.leaves if isinstance(leaf, par) for inner in inner_pars(leaf.value)], # Inside a value that varies in time, a probability per act, or a beta for each route
        ]
        for find in inside: # Each looks in what those before it found too
            used += [(name, x) for name,expr in list(used) if expr is not None for x in find(expr)]

        # A parameter given by keyword that nothing reads is a value for the one of that name, if there is one, e.g. MySIR(beta=ss.par(0.2, bounds=[0.1, 0.5])), where __init__() declares a beta of its own
        read = {id(leaf) for _,expr in used if expr is not None for leaf in expr.leaves}
        for name in self.given_pars:
            if name in self.pars and id(self.pars[name]) not in read:
                self._keywords[name] = self.pars.pop(name)

        # Name the anonymous ones after their slot: a duration by its state and a rate by its transition, and any other qualified by the transition where two would clash
        anon = [(tr, slot, p) for tr,slot,p in slots if p.literal or getattr(p, 'slot_named', False) or (p.name is None and self.names.get(id(p)) is None)] # Including an ss.par written in the slot itself, e.g. beta=ss.par(0.3, bounds=[0.1, 1]), and one named after its slot before (in a class this one subclasses), which is named again
        anon = [(tr, slot, p) for i,(tr,slot,p) in enumerate(anon) if not any(q is p for _,_,q in anon[:i])] # One used in several transitions (e.g. beta = ss.seasonal(...)) is one parameter, named after the first
        counts = sc.obj()
        for tr,slot,p in anon:
            counts[slot] = counts.get(slot, 0) + 1
        inner = {q.name or self.names.get(id(q)) for tr,slot,p in slots for q in inner_pars(p.value)} # The names of parameters inside values that vary in time, e.g. ss.seasonal(mean=beta), or inside a probability per act, which are registered below
        inner |= {q.name or self.names.get(id(q)) for tr,slot,p in slots if isinstance(p.value, Expr) for q in p.value.leaves if isinstance(q, par) and q is not p} # And inside an expression in a slot, e.g. dur=dur_rec*k
        inner |= {p.name or self.names.get(id(p)) for tr,slot,p in slots if not any(p is q for _,_,q in anon)} # And the explicit ones in the slots, registered below, e.g. dur = ss.par(ss.days(6)) in one transition and a bare ss.days(100) in another
        taken = lambda name: name in self.pars or name in self.states or name in self.transitions or name in inner
        timed = lambda state: sum(tr.dur is not None and any(s is state for s in tr.source or []) for tr in self.transitions.values()) # The number of timed exits from a state
        for tr,slot,p in anon:
            qual = tr.source[0].name if slot == 'dur' and len(tr.source or []) == 1 and timed(tr.source[0]) == 1 else tr.name # A dwell time is the mean time in its state (dur_E), unless the state has several timed exits
            name = f'{slot}_{qual}' if slot in ['dur', 'rate', 'noise', 'capacity', 'p'] or counts[slot] > 1 or taken(slot) else slot
            if qual != tr.name and taken(name):
                name = f'{slot}_{tr.name}'
            if taken(name): # e.g. a parameter of the user's called dur_rec, inside the dwell time of a transition called rec
                name = f'{slot}_of_{tr.name}'
            self._add_par(p, name=name)
            p.slot_named = True
        for tr,slot,p in slots: # A parameter inside a value that varies in time, given without a name or a variable of its own, is named after the parameter and its field, e.g. beta_mean in beta = ss.seasonal(mean=ss.par(...))
            val = p.value
            for field in getattr(val, 'fields', []) if isinstance(val, TimeValue) else []:
                for q in sc.tolist(getattr(val, field, None)):
                    if isinstance(q, par) and not q.literal and q.name is None and self.names.get(id(q)) is None:
                        q.name = f'{p.name}_{field}'

        # Register the explicit ss.par objects used in the module
        for oc in self.outcomes.values(): # A parameter written inside a likelihood, e.g. ss.nbinom(n=ss.par(10, bounds=[1, 100])), or as the delay, is named after the outcome and its keyword
            for key,val in {**oc.likelihood_pars, 'delay': oc.delay, **{f'delay_{k}':v for k,v in delay_pars(oc).items()}}.items():
                if isinstance(val, par) and not val.literal and val.name is None and self.names.get(id(val)) is None:
                    val.name = f'{oc.name}_{key}'
        for name,expr in used:
            if expr is not None:
                for leaf in expr.leaves:
                    if isinstance(leaf, par) and not leaf.literal and not any(p is leaf for p in self.pars.values()):
                        if leaf.name is None:
                            leaf.name = self.names.get(id(leaf))
                        if leaf.name is None:
                            errormsg = f'Could not find a name for the parameter {leaf.value} used in "{name}"; give it one, e.g. ss.par({leaf.value}, name="{name.replace(' ', '_')}_{leaf.slot or "p"}")'
                            raise ValueError(errormsg)
                        self._add_par(leaf, name=leaf.name)
        return

    def exprs_with_pars(self):
        """ Each expression of the module that a parameter can be written in, as (where, expression): for `resolve_pars()` """
        attr_dists = lambda value: [val for p in ss.internals.expressions.dists_in(value) for val in p.value.pars.values() if isinstance(val, Expr)] # The parameters of a distribution, e.g. ss.bernoulli(ss.par(0.6, name='sero')), or expressions of them, e.g. ss.gamma(shape=k, scale=1/k)
        used = []
        for tr in self.transitions.values(): # Including the fractions of ss.dead and ss.stay among the destinations
            used += [(tr.name, expr) for expr in tr.exprs() + [tr.p_die, tr.p_stay]]
        for oc in self.outcomes.values(): # The weights and likelihoods of the outcomes
            used += [(oc.name, weight) for weight in oc.weights]
        for oc in self.outcomes.values():
            used += [(oc.name, val) for val in list(oc.likelihood_pars.values()) + [oc.delay] + list(delay_pars(oc).values()) if isinstance(val, Expr)]
        for state in self.states.values(): # An initial value, so it can be fitted
            used += [(f'init of {state.name}', init) for init in [state.init, state.init_n] if isinstance(init, Expr)]
            used += [(f'init of {state.name}', q) for init in [state.init, state.init_n] if isinstance(init, ss.by) for q in inner_pars(init)] # Inside a value by level, e.g. init=dict(I=ss.by(patch=[I0, 0, 0]))
        for name,tf in self.transfers.items(): # The rate of a transfer
            used += [(name, expr) for expr in [tf.rate, tf.dur] + sc.tolist(tf.p)]
        for name,a in self.attrs.items(): # The value of an attribute, in each case or after each event
            exprs = [e for names,e in a.cases] if a.cases is not None else [e for _,e in a.by_event] if a.by_event is not None else [a.value]
            used += [(name, expr) for expr in exprs if isinstance(expr, Expr) and not isinstance(expr, ss.internals.expressions.attr)]
        for name,a in self.attrs.items(): # The distribution drawn after each event
            used += [(name, val) for _,v in (a.by_event or []) for val in attr_dists(v)]
        for name,a in self.attrs.items(): # The distribution an attribute is drawn from
            if a.kind in ['drawn', 'trait']:
                used += [(name, val) for val in attr_dists(a.value)]
        for name,a in self.attrs.items(): # Its value before any event
            if isinstance(a.init_value, Expr):
                used.append((name, a.init_value))
        for name,a in self.attrs.items():
            if a.init_value is not None:
                used += [(name, val) for val in attr_dists(a.init_value)]
        used += list(self.exprs.items()) # The results, e.g. reported = rho*I.n
        return used

    def resolve_exits(self):
        """ Group the transitions out of each state: those with p= split on entry, the rest compete """
        self.exits = sc.obj({state.name:new_exits() for state in self.states.values()})
        self.inflows = []
        for tr in self.transitions.values():
            if tr.undriven: # To the engines, a rate of 0 that nothing modifies; a delivery moves people along it (see ss.Treatment)
                tr.rate = par.inline(0.0)
                tr.const, tr.terms = linear(tr.rate)
            if tr._inflow:
                self.inflows.append(tr)
            if tr._immediate and tr._who_now is not None and tr._trigger is None and (tr.p is None or tr._split): # dur=0 with who=: as soon as the condition holds, as ss.on() does (a branch with p= waits in its source until who= holds instead)
                tr._trigger = ss.on(tr._who_now)
            for state in tr.source:
                exits = self.exits[state.name]
                if tr.contact:
                    exits.contact.append(tr)
                elif tr._trigger is not None: # Moved as soon as its condition holds, or its event happens: see ss.on
                    exits.triggered.append(tr)
                elif tr.p is not None and not tr._split: # One branch of several out of this state
                    exits.branches.append(tr)
                elif tr.dur is not None and not tr._immediate:
                    exits.timed.append(tr)
                elif tr.rate is None and len(tr.dest) > 1 and not tr._immediate: # Several destinations and no wait: say how to write an immediate split
                    names = [d.name for d in tr.dest]
                    raise ValueError(f'the transition "{tr.name}" ({state.name} -> {sc.strjoin(names)}) has p= but no rate and no duration (dur=), so nothing says when people leave. '
                                                f'For a split as soon as people arrive, give it dur=0, e.g. ss.Transition({state.name}, {{{", ".join(f"{n}: {None if v is None else v.raw if isinstance(v, par) else v}" for n,v in zip(names, tr.p))}}}, dur=0); or give it a duration.')
                elif tr.rate is None: # Immediate: dur=0, one destination and ss.stay, or what the branches leave over
                    exits.rest.append(tr)
                else:
                    exits.hazards.append(tr)
        for name,exits in self.exits.items():
            self.resolve_remainder(name, exits)
            outs = exits.branches + exits.timed + exits.hazards + exits.triggered + sc.tolist(exits.remainder)
            exits.held = any(tr.stays for tr in outs) # Whether some people stay with no exit of their own (ss.stay): see ss.solvers.Compartmental.build_layout()
        return

    def resolve_remainder(self, name, exits):
        """
        What the branches out of a state leave over goes to the transition given p=None (a timed one, or an immediate one), e.g. recovery = I >> R @ dict(dur=ss.days(8), p=None);
        with no branches, an immediate transition takes everyone; one with no driver and no p= is undriven, not the remainder. Check that the branches sum to 1, or leave a remainder
        """
        rest, exits.rest = exits.rest, None
        if len(rest) > 1:
            raise ValueError(f'{sc.strjoin(tr.name for tr in rest)} out of state "{name}" have no p=, rate, or duration; only one transition can take what the branches leave over.')
        elif rest and (rest[0].rest or not exits.branches):
            exits.remainder = rest[0]
        elif rest:
            tr = rest[0]
            raise ValueError(f'"{tr.name}" out of state "{name}" has no wait (dur=0), and the other transitions out of {name} are branches with p=: for it to take what they leave over, give it p=None, e.g. ss.Transition({name}, ..., dur=0, p=None)')
        marked = [tr for tr in exits.timed if tr.rest]
        if exits.branches and marked:
            if len(marked) > 1 or exits.remainder is not None:
                raise ValueError(f'{sc.strjoin(tr.name for tr in marked + sc.tolist(exits.remainder))} out of state "{name}" are each given p=None, but only one transition can take what the branches leave over')
            exits.remainder = marked[0]
            exits.timed.remove(marked[0])
        if not exits.branches:
            return
        ps = [tr.p[0] for tr in exits.branches]
        const = all(isinstance(p, par) and sc.isnumber(p.raw) for p in ps)
        total = sum(p.raw for p in ps) if const else None
        if exits.remainder is not None: # What the branches leave over, for describe()
            exits.remainder.p_rest = f'{1 - total:n}' if const else f'1 - {" - ".join(tr.name for tr in exits.branches)}'
        if not const and exits.remainder is None and exits.timed: # A fraction that is worked out as the sim runs (e.g. a function): the rest needs a transition of its own
            raise ValueError(f'the branches out of state "{name}" ({sc.strjoin(tr.name for tr in exits.branches)}) have fractions worked out as the sim runs, so they may not sum to 1: give the transition that takes the rest p=None (e.g. {exits.timed[0].name}).')
        elif const and (bad := self.bad_splits(exits)):
            group, total = bad[0]
            raise ValueError(f'the branch probabilities out of state "{name}" sum to {total:n}, not 1 '
                             f'({sc.strjoin([f"{tr.name}: p={tr.p[0]}" for tr in group])}).{split_hint(name, exits, total)}')
        return

    @staticmethod
    def bad_splits(exits):
        """ The groups of branches with constant p= whose fractions do not sum to 1: those that apply to the people at each level named by a move= arrow are summed within that level; returns [(branches, total)] """
        bad = []
        dims = sorted({dim for tr in exits.branches for dim in tr.move_from})
        levels = [sorted({lev for tr in exits.branches for lev in tr.move_from.get(dim, [])}) for dim in dims]
        for cell in itertools.product(*levels):
            group = [tr for tr in exits.branches if all(lev in tr.move_from.get(dim, [lev]) for dim,lev in zip(dims, cell))]
            total = sum(tr.p[0].raw for tr in group)
            if group and not np.isclose(total, 1) and not (exits.remainder is not None and total < 1):
                bad.append((group, total))
        return bad

    def check(self):
        """ Checks that do not need the sim """
        for name,tr in self.transitions.items():
            tr._check_dimensions()
            if tr._trigger is not None and (tr.contact or tr._inflow or (tr.p is not None and not tr._split and not tr._trigger.outcome)): # On an outcome, p= is the fraction of its people who move; a split with ss.stay or ss.dead is a split, though neither is a state
                raise ValueError(f'"{name}" is triggered by {tr._trigger}, so it cannot be {"a transmission" if tr.contact else "an inflow" if tr._inflow else "one branch of several with p="}; '
                                        f'give the destinations of a triggered split together, e.g. "{tr._arrow} | B" with p=[...].')
            for inc in [c for c in ss.internals.expressions.nodes([tr.rate, tr.dur] + sc.tolist(tr.p)) if isinstance(c, ss.internals.conditions.Cond) and c.op == 'incidence']: # A flow over a window, in a rate, would be a delay equation
                flow = inc.args[0]
                label = flow.name or getattr(flow, '_arrow', None) or 'a transition'
                dst = (flow.dest or [None])[0]
                raise ss.CapabilityError(f'"{name}" reads the incidence of "{label}" in its rate, which is not supported yet; use a count of a state instead, e.g. {getattr(dst, "name", "X")}.n, which is about the flow into it times the time people spend there')
            for clock in ss.internals.expressions.clocks_in([tr.rate, tr.dur] + sc.tolist(tr.p)): # A clock has a value only inside its states, and progress needs a scheduled dwell
                if clock.module not in [None, self.module] or not all(n in self.states for n in clock.names):
                    continue # Another module's clock: checked when it runs
                outside = [src.name for src in tr.source or [] if src.name not in clock.names]
                if outside:
                    st = clock.names[0]
                    hint = f' For infectiousness by time since infection, split {st} into states, each weighted in the rate, e.g. S >> {st}1 @ beta*({st}1 + 0.2*{st}2), {st}1 >> {st}2 @ ss.weeks(1)' if tr.contact and clock.kind == 'time_in' else ''
                    raise ValueError(f'"{name}" reads {clock}, which has a value only for people in {sc.strjoin(clock.names)}, but moves people from {sc.strjoin(outside)}.{hint}')
                if clock.kind == 'progress':
                    ex = self.exits[clock.names[0]]
                    if not (ex.branches or ex.remainder or ex.timed):
                        raise ValueError(f'"{name}" reads {clock}, but {clock.names[0]} has only rates out of it, so no dwell time is scheduled when people enter it.')
                if len(tr.dest or []) <= 1 and any(c is clock for c in ss.internals.expressions.clocks_in(sc.tolist(tr.p))):
                    raise ss.CapabilityError(f'"{name}" has p= with {clock}, but a branch with p= is decided when people enter {sc.strjoin(clock.names)}, when no time has passed. '
                                             f'Write one transition with several destinations, decided when they leave, e.g. ss.Transition({tr.source[0].name}, {{{tr.dest[0].name}: f({clock}), ...: None}}, dur=...)')
            if tr.stays and not tr.dest and not tr.may_die:
                raise ValueError(f'"{name}" has ss.stay as its only destination; give it with another, e.g. [B, ss.stay] with p=[0.3, None].')
            if tr.p is not None and tr._split:
                ps = tr.p
                if len(ps) == 1 and len(tr.dest) == 2 and not tr.stays: # With two destinations, a single value is the first one's probability
                    ps = tr.p = [ps[0], None]
                ends = ps + [tr.p_stay]*tr.stays + [tr.p_die]*tr.may_die # One entry for each destination, with ss.stay and ss.dead
                if len(ps) != len(tr.dest):
                    raise ValueError(f'"{name}" has {len(tr.dest) + tr.stays + tr.may_die} destinations but {len(ps) + (tr.p_stay is not None) + (tr.p_die is not None)} branch probabilities; give one for each (or None for the one that takes the rest).')
                given = [p for p in ends if p is not None]
                if len(given) < len(ends) - 1:
                    which = [label for label,p in zip([d.name for d in tr.dest] + ['ss.stay']*tr.stays + ['ss.dead']*tr.may_die, ends) if p is None]
                    raise ValueError(f'"{name}" leaves the rest to {sc.strjoin(which)}; only one destination can take the rest, so give the others a p=.')
                if all(isinstance(p, par) and sc.isnumber(p.raw) for p in given):
                    total = sum(p.raw for p in given)
                    if (len(given) == len(ends) and not np.isclose(total, 1)) or total > 1 + 1e-9:
                        raise ValueError(f'the branch probabilities of "{name}" sum to {total:n}, not 1.')
            elif tr.p is None and tr._split:
                raise ValueError(f'"{name}" has {len(tr.dest)} destinations but no branch probabilities; give them with p=[...].')
            if tr.dest is not None and len(tr.dest) > 1: # Each destination's flow is res.<transition>.<state>, so it cannot be named like an attribute of a result
                clash = [d.name for d in tr.dest if d.name in ss.Result.reserved()]
                if clash:
                    raise ValueError(f'the flow of "{name}" to {sc.strjoin(clash)} is a result read as res.{name}.{clash[0]}, which is already an attribute of every result; rename the state {sc.strjoin(clash)}')
        for name,a in self.attrs.items(): # Each case of a derived attribute reads clocks only of states it is for
            for names,expr in (a.cases or []):
                for clock in ss.internals.expressions.clocks_in(expr):
                    if not all(any(c is s for s in self.states.values()) for c in clock.states):
                        continue
                    outside = [n for n in names if n not in [c.name for c in clock.states]]
                    if outside:
                        raise ValueError(f'the attribute "{name}" reads {clock} for people in {sc.strjoin(outside)}, but it has a value only for people in {sc.strjoin(c.name for c in clock.states)}.')
        return

    @property
    def dwell_trs(self):
        """ The names of the transitions split as people leave, by their time in the state (a p= that reads a clock) """
        return {name for name,tr in self.transitions.items() if len(tr.dest or []) > 1 and ss.internals.expressions.clocks_in(sc.tolist(tr.p))}

    def resolve_attrs(self):
        """ Resolve each attribute: another attribute given by name, the cases of a derived one by state (a state, a sum of states, or a | of them), and its events """
        def names_of(key):
            if isinstance(key, State):
                states = [key]
            elif isinstance(key, Expr): # A sum of states, e.g. latent + falling
                states = [leaf for leaf in key.leaves if isinstance(leaf, State)]
            elif isinstance(key, ss.internals.conditions.Cond): # A | B
                states = [s[1] for s in (ss.internals.conditions.set_states(key) or [])]
            else:
                states = sc.tolist(key)
            out = [s if isinstance(s, str) else s.name for s in states]
            for name in out:
                if name not in self.states:
                    raise sc.KeyNotFoundError(f'an attribute of "{self.module.name}" names a state "{name}" that it does not have. Its states are {sc.strjoin(self.states.keys())}.')
            return out
        for tr in self.transitions.values(): # One written in a transition rather than passed to the module, e.g. rate=b*ss.attr(ss.uniform(0.5, 1.5), name='frailty')*I, is the module's
            for expr in [tr.rate, tr.dur] + list(tr.p or []):
                for leaf in (expr.leaves if isinstance(expr, Expr) else []):
                    if isinstance(leaf, ss.internals.expressions.attr) and leaf.module is None and not any(a is leaf for a in self.attrs.values()):
                        if leaf.name is None:
                            raise ValueError(f'Could not find a name for {leaf} in "{tr.name}"; give it one, e.g. ss.attr(..., name="frailty"), or pass it as a keyword, e.g. ss.Disease(..., frailty=ss.attr(...))')
                        self.add(self.attrs, leaf.name, leaf)
        for name,a in self.attrs.items():
            if a.module is not None and a.module is not self.module: # It would be drawn for each module separately, not shared
                raise ValueError(f'the attribute "{name}" is given to two modules, "{a.module.name}" and "{self.module.name}"; an attribute belongs to one module, and each would draw its own values. '
                                                     f'For one value per person read by both, give it to one and read it from the other in a function of the sim.')
            a.module = self.module
            if isinstance(a.value, str):
                if a.value not in self.attrs:
                    errormsg = f'The attribute "{name}" of "{self.module.name}" records "{a.value}", which is not one of its attributes ({sc.strjoin(self.attrs.keys())})'
                    raise ValueError(errormsg)
                a.value = self.attrs[a.value]
            if isinstance(a.value, dict) and all(ss.internals.expressions.is_event(key) for key in a.value): # A value for each event
                a.by_event = [(ss.internals.expressions.events_in(key), val if isinstance(val, ss.Dist) else as_expr(val)) for key,val in a.value.items()]
            elif isinstance(a.value, dict):
                if a.when is not None:
                    errormsg = f'The attribute "{name}" is a dict by state, which is derived (worked out when it is read), so it takes no when='
                    raise ValueError(errormsg)
                a.cases = [(names_of(key), as_expr(val)) for key,val in a.value.items()]
                seen = [n for names,expr in a.cases for n in names]
                if len(seen) != len(set(seen)):
                    errormsg = f'The attribute "{name}" gives more than one value for {sc.strjoin(sorted({n for n in seen if seen.count(n) > 1}))}'
                    raise ValueError(errormsg)
            elif a.kind in ['recorded', 'derived'] and not isinstance(a.value, ss.Dist):
                a.value = as_expr(a.value)
            a.events = [] if a.when is None else ss.internals.expressions.events_in(a.when)
        for obj in self.attrs.values():
            for e in obj.events:
                kind, target, dst = e.args
                if kind in ['tr', 'to'] and target.name not in self.transitions:
                    raise sc.KeyNotFoundError(f'"{obj.name}" of "{self.module.name}" is set on {e.label}, which is not one of its transitions ({sc.strjoin(self.transitions.keys())}).')
                elif kind in ['enter', 'exit']:
                    names_of([s[1] if isinstance(s, tuple) else s for s in target])
        return

    def stratify(self, **kwargs):
        """ Stratify the graph by one or more dimensions; see `ss.Disease.stratify()` """
        by_attr = [key for key in kwargs if key in self.attrs] # By a derived attribute: its level is worked out from the attribute, so it adds no groups
        if by_attr:
            others = [key for key in kwargs if key not in by_attr]
            if others:
                errormsg = f'A stratification by the attribute "{by_attr[0]}" is worked out from it, so is given in a stratify() of its own, not with {sc.strjoin(others)}'
                raise ValueError(errormsg)
            for name in by_attr:
                self.stratify_derived(name, kwargs[name])
            return self.module
        strats, transfers = ss.internals.dimensions.parse_stratify(kwargs, graphs=[self])
        old = {s.name:s for s in self.strats}
        if strats and all(strat.name in old and strat.same_as(old[strat.name]) for strat in strats) and all(name in self.transfers for name in transfers):
            ss.note(f'"{self.module.name}" is already stratified by {sc.strjoin(strat.name for strat in strats)} in the same way, so this stratify() does nothing (stratify() works in place)')
            return self.module
        for strat in strats:
            if strat.name in old:
                hint = ' To split its age groups by a population\'s ages, give the sim the people instead, e.g. ss.Sim(..., people=ss.population("Kenya")) or people=ss.People(1000, age_data=...), under every solver (total_pop= still sets the size).' if old[strat.name].kind == 'age' else ''
                raise ValueError(f'"{self.module.name}" is already stratified by "{strat.name}", in another way. stratify() works in place, so the stratification can be given once; to change it, build the model again.{hint}')
            self.strats.append(strat)
            moves = strat.mobility
            obj, key = (None, None) if moves is None else (moves.model, 'scale') if moves.kind == 'migrate' else (moves, 'away') # The amount of movement, as a parameter of the disease, so it can vary in time (ss.modify('sir.pars.away', ...)): see ss.solvers.ContactRates.varying_amount()
            if getattr(obj, key or '', None) is not None and not isinstance(getattr(obj, key), ss.par):
                setattr(obj, key, ss.par(getattr(obj, key)))
            for key,leaf in ({} if strat.mobility is None else strat.mobility.fitted()).items(): # A parameter of the movement between places, e.g. ss.geo.Mobility(..., away=ss.par(0.1, bounds=[0.01, 0.5])), so it can be fitted
                if not any(p is leaf for p in self.pars.values()):
                    self._add_par(leaf, name=leaf.name or key, define=True)
        for name,tf in transfers.items():
            tf.name = name
            tf.module = self.module
            self.add(self.transfers, name, tf)
            self.module.setattribute(name, tf) # So it can be the target of ss.modify()
            self.register_pars([tf.rate, tf.dur], f'rate_{name}') # Its parameters, as for those of the transitions
        return self.module

    def stratify_derived(self, name, levels):
        """ Stratify by a derived attribute, whose level is worked out from the attribute, so adds no groups: see `stratify()` """
        a = self.attrs[name]
        states = None
        if isinstance(levels, ss.internals.dimensions.levels):
            extra = [key for key,val in levels.options.items() if val is not None and key != 'states']
            if extra:
                errormsg = f'A stratification by the attribute "{name}" is worked out from it, so takes only states=; give a value by level in a rate with ss.by({name}=[...]), not {sc.strjoin(extra)}'
                raise ValueError(errormsg)
            levels, states = levels.levels, levels.options['states']
        if states is not None:
            states = [leaf.name for leaf in states.leaves if isinstance(leaf, State)] if isinstance(states, Expr) and not isinstance(states, State) else [s if isinstance(s, str) else s.name for s in sc.tolist(states)]
        if a.kind != 'derived' or not all(sc.isnumber(v) for v in levels):
            errormsg = f'A stratification by the attribute "{name}" takes bin edges, and the attribute must be derived (worked out when it is read); "{name}" is {a.kind}'
            raise ValueError(errormsg)
        if any(s.name == name for s in self.strats + self.derived):
            raise ValueError(f'"{self.module.name}" is already stratified by "{name}". stratify() works in place, so this is what running the same line (or notebook cell) twice gives.')
        strat = ss.internals.dimensions.Strat(name, levels, kind='derived', states=states or [s.name for s in self.people_states])
        strat.attr_of = a
        self.derived.append(strat)
        return

    def register_pars(self, exprs, fallback, slots=()):
        """
        Register the parameters in some expressions of a member added after the module is made (see `stratify()` and `add_flow()`), as
        `resolve_pars()` does for those of the transitions: each not registered yet, and not a value written in place unless it fills a slot (`slots`, by id)
        """
        for expr in exprs:
            for leaf in [] if expr is None else expr.leaves:
                if not isinstance(leaf, par) or any(p is leaf for p in self.pars.values()):
                    continue
                if leaf.literal and id(leaf) not in slots: # A value inside a rate (e.g. the trend in ss.peryear(0.01) * ts), which stays a number, as in a transition (see resolve_pars())
                    continue
                self._add_par(leaf, name=leaf.name if not leaf.literal and leaf.name else fallback, define=True)
        return

    def add_flow(self, tr):
        """ Add a birth, death, or migration declared for the whole population (`ss.Sim(demographics=[ss.birth(...)])`), after the graph is built; see `ss.solvers.build.init_flows()` """
        name = tr.name or ('births' if tr.per_capita else 'immigration' if tr._inflow else 'emigration' if tr.migration else 'deaths')
        if name in self.transitions:
            old = self.transitions[name]
            if (old._inflow and old.people) or getattr(old, 'every_state', False): # Its own births or deaths of everyone: another name would count people twice
                raise ValueError(f'"{self.module.name}" declares births or deaths of everyone of its own ("{name}"), so "{name}" in demographics= would count people twice. '
                                 f'Give one or the other: leave it out of demographics= to keep those of "{self.module.name}".')
            raise ValueError(f'"{self.module.name}" already has a transition named "{name}"; give the one in demographics= another name, e.g. ss.birth(..., name="{name}2")')
        tr.name = name
        if tr._inflow: # Born into (or arriving in) the states given, or else the state people are in unless they are put elsewhere
            dests = tr.dest if tr.state_given else [self.default_state]
            for dst in dests:
                if not any(s is dst for s in self.people_states):
                    raise sc.KeyNotFoundError(f'"{name}" in demographics= adds people to "{getattr(dst, "name", None)}", which is not a state of people of "{self.module.name}"; its states are {sc.strjoin(s.name for s in self.people_states)}')
            tr.dest = list(dests)
        if tr.rate is None and tr.dur is None:
            raise ValueError(f'"{name}" in demographics= has no rate; give it one, e.g. ss.birth(rate=ss.peryear(0.02))')
        tr.const, tr.terms = linear(tr.rate) if tr.rate is not None else (None, {})
        self.fill_people(tr)
        tr.contact = False
        tr.acquisition = False
        tr.people = True
        tr.module = self.module
        slots = {id(p) for slot,p in self.set_slots(tr)}
        self.add(self.transitions, name, tr)
        self.module.setattribute(name, tr) # e.g. sir.births, so it can be the target of ss.modify()
        self.register_pars([tr.rate, tr.dur], f'rate_{name}', slots=slots) # Its parameters, as for those of the transitions
        self.resolve_exits()
        return tr

    @property
    def infectious(self):
        """ The states that are a source of infection """
        return [s for s in self.states.values() if s.infectious]

    @property
    def count_sources(self):
        """ The states whose numbers or fractions drive an acquisition at a rate on counts of them, which are the sources of infection without a transmission: `I` in `S >> I @ beta*I.n` (density-dependent), or `beta*I.frac` """
        out = {}
        for tr in self.acquisitions:
            if tr.rate is not None and not tr.contact:
                out.update({id(st):st for leaf in self.counts_in(tr) for st in leaf.states # Each of several counted together, e.g. I1 and I2 in beta*(I1 + I2)/N
                            if st.people and st.module is self.module and not any(st is src for src in tr.source or [])})
        return list(out.values())

    @property
    def met_counts(self):
        """
        The counts in a rate that a contact matrix acts on (see `ss.solvers.ContactRates.count_terms()`): in the rate of an acquisition, the number
        (`I.n`, or weighted: `(ss.by(w)*I).n`, `I.n_infectious`) or fraction (`I.frac`) of the people in states of this disease that it does not take
        people from, as `I` in `S >> I @ beta*I.n`; not one inside a function of the rate (e.g. `np.clip(I.n/K, 0, 1)`), which modifies the rate by
        the total rather than being met
        """
        def outside(expr): # The leaves of a rate outside any function in it
            if isinstance(expr, Func):
                return []
            if isinstance(expr, BinOp):
                return outside(expr.a) + outside(expr.b)
            return expr.leaves
        out = {}
        for tr in self.acquisitions:
            for leaf in (outside(tr.rate) if tr.rate is not None else []):
                if isinstance(leaf, Count) and leaf.kind in ['n', 'frac'] and all(s.people and s.module is self.module and not any(s is src for src in tr.source or []) for s in leaf.states):
                    out[id(leaf)] = leaf
        return list(out.values())

    @property
    def transmissions(self):
        return [tr for tr in self.transitions.values() if tr.contact]

    @property
    def acquisitions(self):
        """ The transitions that are an acquisition of the disease: see `resolve_acquisition()` """
        return [tr for tr in self.transitions.values() if tr.acquisition]

    @property
    def uninfected(self):
        """ The names of the states people can be in without ever having been infected: those reached from the first state by transitions that are not an acquisition """
        seen = []
        todo = [self.default_state] if self.default_state is not None else []
        while todo:
            state = todo.pop()
            if state.name not in seen and state.people:
                seen.append(state.name)
                todo += [dst for tr in self.transitions.values() if not tr.acquisition and state in tr.source for dst in tr.dest]
        return seen

    @property
    def infection_sources(self):
        """ The sources of infection: of people by contact (`I` in `beta*I`), density-dependent (`beta*I.n`), or of a count (`Ih` in a bite rate `Ih.n / N` of mosquitoes) """
        sources = {id(s):s for s in self.infectious + self.count_sources}
        for tr in self.transitions.values():
            if not tr.people and tr.rate is not None:
                sources.update({id(leaf.states[0]):leaf.states[0] for leaf in tr.rate.leaves if isinstance(leaf, Count) and len(leaf.states) == 1 and leaf.states[0].people})
        return list(sources.values())

    @property
    def marked(self):
        """ The states the model says are infected: marked (`ss.State(infected=True)`), or in its own result `infected` if that is a sum or set of its states (`infected = E + I`, or `E | I`) """
        out = {id(s):s for s in self.states.values() if s.infected_given}
        if 'infected' not in self.marked_results: # Not the result worked out from the transitions, which leaves out states that are not people (see `resolve_derived()`)
            out.update({id(s):s for s in summed_states(self.exprs.get('infected')) or []})
        return list(out.values())

    @property
    def infected(self):
        """
        The states people carry an infection in, for what needs them (e.g. the states strains are carried in, or the number infected at the start): exactly
        those the model says are infected (see `marked`), if any. Otherwise, as worked out from the transitions: the states people are infected into, the
        sources of infection (see `infection_sources`), and the states on the way from the first to the second (`E2` in `E1 -> E2 -> I`), but not those
        reached only from a source (`R`, even if people can relapse from it; a latent state between bouts has to be marked). The results `infected` and `prevalence`, and each state's `infected`, are these (see `resolve_derived()`)

        In a model where nobody is a source of infection (a staged condition such as a cancer), also every state that people reach
        from those without passing through a state they can be in without having been infected; these are not infected for the results,
        which such a model does not have unless it says which states are infected
        """
        marked = self.marked
        if marked:
            return sorted(marked, key=lambda s: s.order)
        sources = {id(s):s for s in self.infection_sources}
        out = {id(s):s for tr in self.acquisitions for s in tr.dest}
        within = [(tr.source or [], tr.dest or []) for tr in self.transitions.values() if tr.people and not tr.acquisition]
        def reached(starts, back=False, stop=(), ends=()): # The states of people reached from some, along the transitions that are not an acquisition (or back along them), leaving out the states in stop, and going no further than those in ends
            seen = {id(s):s for s in starts}
            todo = [s for s in seen.values() if id(s) not in ends]
            while todo:
                state = todo.pop()
                for src,dst in within:
                    frm, to = (dst, src) if back else (src, dst)
                    for st in (to if any(state is s for s in frm) else []):
                        if st.people and st.name not in stop and id(st) not in seen:
                            seen[id(st)] = st
                            if id(st) not in ends:
                                todo.append(st)
            return seen
        if sources: # The states on the way from infection to infecting others, e.g. E2 in E1 -> E2 -> I, but not those after (R), even if some of them relapse (R >> I)
            before = reached(sources.values(), back=True)
            out.update({key:st for key,st in reached(out.values(), ends=sources).items() if key in before})
        else:
            out.update(reached(out.values(), stop=set(self.uninfected)))
        out.update(sources)
        return sorted(out.values(), key=lambda s: s.order)

    def unit_values(self):
        """ All the typed values (durations and rates) in the graph, used to infer the sim's unit """
        vals = [p.raw for p in self.all_pars()] + [val for oc in self.outcomes.values() for val in [oc.delay, oc.dur]]
        return unit_values(vals)

    def modifier_kind(self, name):
        """ What a modifier on a transition acts on: its probability if it is one branch of several with p= (chosen on entry) or one destination of a transition with several (`'recovery.R'`), and otherwise its rate """
        tr = self.transitions.get(name)
        if tr is not None and tr.p is not None and not tr._split and not tr.contact:
            return 'branch'
        if self.destination(name) is not None:
            return 'branch'
        return 'transition'

    def dwell_not_branch(self, name, how, modname):
        """ For a multiplier (`how`, e.g. 'the modifier "m"') on a transition with several destinations chosen with p= and a dwell time: a note that it changes the dwell, not a branch, naming the destinations that would; otherwise None """
        tr = self.transitions.get(name)
        if tr is None or tr.p is None or tr.dest is None or len(tr.dest) < 2 or tr.dur is None:
            return None
        dsts = sc.strjoin([f"'{modname}.{name}.{dst.name}'" for dst in tr.dest])
        return f'{how} on "{name}" changes how long people take to leave {sc.strjoin(s.name for s in tr.source)}, not which destination they go to; to change the probability of one destination, name it instead: {dsts}'

    def destination(self, name):
        """ For the name of one destination of a transition with several, `'<transition>.<state>'` (e.g. `'progression.C'`, or `'outcome.dead'` and `'outcome.stay'` for ss.dead and ss.stay): the transition; otherwise None """
        trname, _, dst = name.rpartition('.')
        tr = self.transitions.get(trname)
        if tr is None or not tr._split or dst not in [d.name for d in tr.dest] + ['dead']*tr.may_die + ['stay']*tr.stays:
            return None
        return tr

    def destinations(self):
        """ The names of the destinations of the transitions with several, as `destination()` takes them """
        return [f'{name}.{end}' for name,tr in self.transitions.items() for end in tr._ends]

    def leaves(self):
        """ The leaves of the rates and branch probabilities of its transitions """
        exprs = [expr for tr in self.transitions.values() for expr in [tr.rate] + sc.tolist(tr.p)]
        return [leaf for expr in exprs if isinstance(expr, Expr) for leaf in expr.leaves]

    def own_dists(self):
        """
        The distributions the graph holds of its own, not as parameters, by their paths in it, for the sim to seed (see `ss.internals.dists.sim_dists()`):
        each outcome's likelihood, the distributions in each attribute's value, and the delay of each transition's trigger (a distribution,
        or a parameter, `ss.par`, whose value is one)
        """
        out = {}
        def add(path, val):
            if isinstance(val, ss.Dist):
                out[path] = val
            elif isinstance(getattr(val, 'value', None), ss.Dist):
                out[path + ('value',)] = val.value
        for name,oc in self.outcomes.items():
            add(('outcomes', name, 'likelihood'), oc.likelihood)
        for name,a in self.attrs.items(): # A value can be a distribution, a parameter, values by key, or an expression of distributions (e.g. ss.uniform()*ss.bernoulli()): small, so searched
            if isinstance(a.value, ss.Dist):
                out[('attrs', name, 'value')] = a.value
            else:
                found = sc.search(a.value, type=ss.Dist, skip=dict(keys=ss.utils.skipkeys(['module', 'owner', 'sim']), subclasses=(ss.Module, ss.Sim)))
                out.update({('attrs', name, 'value') + tuple(path):dist for path,dist in found.items()})
        for name,tr in self.transitions.items():
            add(('transitions', name, '_trigger', 'delay'), getattr(getattr(tr, '_trigger', None), 'delay', None))
        return out

    def all_pars(self):
        """ Every parameter in the graph, named or inline """
        out = {id(p):p for p in self.pars.values()}
        exprs = [expr for tr in self.transitions.values() for expr in tr.exprs()]
        exprs += [w for expr in exprs if expr is not None for w in count_weights(expr)]
        for expr in exprs:
            if expr is not None:
                out.update({id(leaf):leaf for leaf in expr.leaves if isinstance(leaf, par)})
        return list(out.values())

    def spread_pars(self):
        """ The parameters whose value is a distribution across people (e.g. `beta=ss.lognormal(0.3, 0.1)`), other than dwell times, which are stages or are sampled on entry """
        dwells = [tr.dur for tr in self.transitions.values()]
        dwells += [scaled[0] for tr in self.transitions.values() if tr.dur is not None and isinstance(tr.dur.raw, Expr) and (scaled := ss.internals.transitions.scaled_dist(tr.dur.raw)) is not None] # A distribution times a factor, e.g. dur=d*ss.weeks(1), is drawn on entry too
        return [p for p in self.all_pars() if isinstance(p.raw, ss.Dist) and not any(p is dur for dur in dwells)]


def summed_states(expr):
    """ The states a result is the number in (`E + I`, or `E | I`, as a result), or None if it is anything else """
    if isinstance(expr, ss.internals.expressions.Stock):
        return [expr.state]
    if isinstance(expr, BinOp) and expr.op == '+':
        a, b = summed_states(expr.a), summed_states(expr.b)
        return None if a is None or b is None else a + b
    return None


def count_weights(expr):
    """ The weights of the weighted counts in an expression (`w` in `(w*I).n`), whose parameters are the module's too """
    return [w for leaf in expr.leaves if isinstance(leaf, ss.internals.expressions.Count) and leaf.weights for w in leaf.weights.values()]


def unit_values(vals):
    """ The units of the typed values (durations and rates) among some values, including those inside distributions and values by level or in time """
    out = []
    def check(val):
        if isinstance(val, ss.Duration) and not isinstance(val, ss.internals.dates.datedur):
            out.append(type(val).base)
        elif isinstance(val, ss.Rate) and val.unit is not None:
            out.append(type(val.unit).base)
        elif isinstance(val, ss.Dist):
            if val.unit is not None:
                out.append(val.unit.base)
            for v in val.pars.values():
                check(v)
        elif isinstance(val, TimeValue):
            for v in val.typed:
                check(v)
        elif isinstance(val, by):
            for v in val.items:
                check(v)
    for val in vals:
        check(val)
    return out
