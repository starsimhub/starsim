"""
States, transitions, and the expressions that drive them.

A model is a set of `ss.State` objects and the `ss.Transition` objects between
them. A transition can be written with operators or in full, which build the same object:

    S >> I @ 0.3 * I                                # Operators
    ss.Transition(S, I, rate=0.3 * I)               # In full

The `ss.internals.graph.Graph` class (in `internals/graph.py`) collects the states and transitions of one module, names
them, fills in defaults (recording each guess), and checks them. The expressions are in `ss.internals.expressions`,
the values that vary (`ss.by`, `ss.timeseries`, `ss.seasonal`) in `ss.internals.parameters`, how a model is shown in
`ss.internals.display`, and its stratifications in `ss.internals.dimensions`.

Used with: agents and compartments; declared modules
"""
import re
import copy
import math
import inspect
import itertools
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from .expressions import as_expr, BinOp, dists_in, did_you_mean, dimension, Expr, Flow, format_expr, is_one, linear, Nameable, par, Shared, total, value_str
from .parameters import by, TimeValue

__all__ = ['pars', 'State', 'states', 'unborn', 'dead', 'outside', 'stay',
           'Transition', 'on', 'move', 'birth', 'death', 'lifetable', 'immigration', 'emigration', 'migration', 'outcome']


#%% States

class Endpoint:
    """ A source or destination of a transition, which the operators build transitions from (a state, or outside the model) """
    def __rshift__(self, other):
        """ S >> I, or S >> (a transition into I) """
        if isinstance(other, Transition):
            return other.copy()._set_source(self)
        return Transition(source=self, dest=other)

    def __matmul__(self, driver):
        """ I @ rate: a transition into I, with no source yet """
        return Transition(dest=self) @ driver


class State(Nameable, Endpoint, Expr):
    """
    Something a person can be in, or a count of something that is not people

    A state is a compartment when the model runs as an ODE and a boolean array
    over agents when it runs as agents; the declaration is the same.

    Args:
        label (str): a human-readable name, for plots (e.g. `S = ss.State('Susceptible')`)
        init (float): the fraction of people who start in the state (1.0 is everyone); for a state that is not people, its starting amount
        init_n (int): instead, the number of people who start in the state
        people (bool): whether this state holds people (the default), or is a count of something else (`people=False`: bacteria in the water, mosquitoes); `people=True` says so explicitly, for a group of people that only an inflow fills. A count changes as its expected value (an ODE) under every solver: only people are whole and random, so the chance that a small count (a few mosquitoes) dies out is not modeled
        rel_sus (float): susceptibility multiplier while in this state (one value; for a value by group, `ss.modify(dis.rel_sus, multiply=ss.by(risk=[...]))`)
        rel_trans (float): infectiousness multiplier while in this state (likewise)
        infected (bool): whether the people in it are infected, which the disease otherwise works out from its force of infection (the states people are infected into, and those that infect them: `E` and `I` in `S >> E @ beta*I`); once any state is said to be, the infected states are exactly those said to be. The disease's infected states give the results `infected`, the number in them, and `prevalence`, their fraction of everyone in its states (unless it defines its own); `infected = E + I`, given to the disease, says the same for several states
        keep_time (bool): as agents, keep the time each person entered the state (`ti_<name>`) for code to read, e.g. the years since onset; by default it is kept only if the model reads it (a clock, a scheduled exit), to save memory
        name (str): the name, if it is not the variable or keyword the state is given as (which it is taken from); a state that no variable holds takes its label as its name, if that is one word (`ss.Disease(ss.State('S'), ...)`)

    Examples:
        ```python
        S, R = ss.states(2)
        I = ss.State(init=0.01)     # 1% of people
        E = ss.State(init_n=10)     # 10 people
        V = ss.State('Vaccinated', rel_sus=0.2)
        A = ss.State(keep_time=True) # Code reads mod.ti_A
        H = ss.State('Hospitalized', infected=True) # Counted in the results infected and prevalence, though it does not transmit
        ```
    """
    _counter = itertools.count() # States are ordered by when they were created

    def __init__(self, label=None, init=None, init_n=None, people=None, rel_sus=1.0, rel_trans=1.0, infected=False, keep_time=False, name=None, **kwargs):
        if kwargs:
            key = list(kwargs)[0]
            raise TypeError(f'ss.State() got unexpected arguments: {sc.strjoin(kwargs)}; for a flag on some states, name the group of them in the disease instead, e.g. {key} = Sa | Ia, given to ss.Disease(..., {key}={key})')
        self.name = name
        self.init = init
        self.init_n = init_n
        self.declared_init = (init, init_n) # As declared, before a disease's init= or init_n= (see ss.internals.graph.Graph), so a copy for another disease starts from these
        self.init_from_module = False # Whether init= or init_n= was given on the module, not the state (see ss.internals.graph.Graph.resolve_states())
        self.people = people is not False
        self.people_given = people is not None # Said explicitly, so not checked (see ss.internals.graph.Graph.check_counts())
        self.infected_given = bool(infected) # Whether the model says the people in it are infected
        self.infected = self.infected_given # Whether they are, as the disease works out (see ss.internals.graph.Graph.resolve_derived()): the states counted in the results infected and prevalence
        self.infectious = False # Whether it is a source of infection: in the rate of a transmission (see ss.internals.graph.Graph.resolve_transitions())
        for key,val in dict(rel_sus=rel_sus, rel_trans=rel_trans).items():
            if isinstance(val.raw if isinstance(val, par) else val, by): # The engines take one number for everyone in a state
                errormsg = f'{key}= of a state is one value for everyone in it, not {val}; for a value for each group, modify the disease\'s, e.g. ss.modify(disease.{key}, multiply=ss.by(risk=[2.0, 0.5]))'
                raise ValueError(errormsg)
        self.rel_sus = rel_sus
        self.rel_trans = rel_trans
        self.keep_time = keep_time
        self.label = label
        self.order = next(State._counter)
        self.module = None # Set by the graph
        self.guessed = sc.obj() # Which fields were guessed (people), and why
        return

    __hash__ = object.__hash__

    @property
    def label_name(self):
        return self.name or '<unnamed state>'

    @property
    def given_init(self):
        """ Whether a starting value is given (`init=` or `init_n=`) """
        return self.init is not None or self.init_n is not None

    @property
    def time_in(self):
        """ Time since this person last entered the state, in the sim's unit (NaN outside it) """
        return ss.internals.expressions.Clock([self])

    @property
    def progress(self):
        """ The fraction of the scheduled dwell time in this state that has elapsed, from 0 to 1 (NaN outside it) """
        return ss.internals.expressions.Clock([self], kind='progress')

    @property
    def enter(self):
        """ The event of entering this state: for `when=` (or `ss.on()`), or `.uids` """
        return ss.internals.conditions.Event('enter', [self])

    @property
    def exit(self):
        """ The event of leaving this state """
        return ss.internals.conditions.Event('exit', [self])

    def __or__(self, other): # As a condition: the people in either state, e.g. who=sir.I | sir.R; as sources, the same as a sum: (S | I) >> D is S + I >> D
        return ss.internals.conditions.as_cond(self) | other

    def __ror__(self, other):
        return other | ss.internals.conditions.as_cond(self)

    def __and__(self, other): # As a condition: the people in this state, e.g. who=sir.I & ~sir.diagnosed
        return ss.internals.conditions.as_cond(self) & other

    def __rand__(self, other):
        return other & ss.internals.conditions.as_cond(self)

    def __invert__(self):
        return ~ss.internals.conditions.as_cond(self)


def states(arg=None, infected=False, include_sum=False, **kwargs):
    """
    Create several states at once

    Args:
        arg (int/str): the number of states, which take their names from the variables they
            are assigned to; or a string of names (e.g. `'S I R'`), which are used directly
        infected (bool/str/list): which of them are infected (see `ss.State`): all of them (`True`); some, by name, with names given
            up front (`'E I'`); or some, by position, with a number of states (`[1, 2]`, or `range(1, 6)`)
        include_sum (bool): also return the sum of the states, after them: the total of the people in them, often called `N`,
            for rates written with it: `beta*I/N`, the fraction of people in `I`, which is `beta*I.frac`; or the whole flow, `beta*S*I/N`, the same
        kwargs (dict): instead of `arg`, the states by name, with the fraction of people who start in each (`S=0.9, I=0.1, R=0`); and
            any of the arguments of `ss.State`, passed to each, e.g. `people=False`

    Examples:
        ```python
        S, I, R = ss.states(3)
        S, I, R = ss.states('S I R') # The same, with the names given up front
        S, I, R = ss.states(S=0.99, I=0.01, R=0) # With the fraction of people who start in each
        Sv, Ev, Iv = ss.states(3, people=False) # Mosquitoes: counts, not people
        S, E, I, H, R = ss.states('S E I H R', infected='E I H') # H does not transmit, so is not infected unless said
        S, E, I, H, R = ss.states(5, infected=range(1, 4)) # The same, by position
        S, I, R, N = ss.states('S I R', include_sum=True) # N = S + I + R, the total, e.g. for S >> I @ beta*I/N
        ```
    """
    inits = {k:kwargs.pop(k) for k in list(kwargs) if k not in state_args} # The states by name, with their starting fractions
    if inits:
        if arg is not None:
            errormsg = f'ss.states() takes the states as a number or names ({arg!r}), or by name with the fraction of people who start in each ({sc.strjoin(inits)}), not both'
            raise TypeError(errormsg)
        bad = {k:v for k,v in inits.items() if not (isinstance(v, par) or (sc.isnumber(v) and 0 <= v <= 1))}
        if bad:
            errormsg = f'ss.states() takes each state given by name with the fraction of people who start in it, from 0 to 1 (e.g. ss.states(S=0.99, I=0.01, R=0)); not {sc.strjoin(f"{k}={v!r}" for k,v in bad.items())}.\n     The arguments of ss.State are {sc.strjoin(state_args)}'
            raise ValueError(errormsg)
        arg = ' '.join(inits)
    elif arg is None:
        errormsg = 'ss.states() takes the states: their number (ss.states(3)), their names (ss.states(\'S I R\')), or their names with the fraction of people who start in each (ss.states(S=0.99, I=0.01, R=0))'
        raise TypeError(errormsg)
    if isinstance(arg, str):
        names = arg.replace(',', ' ').split()
        n = len(names)
    else:
        names = [None]*arg
        n = arg
    flags = infected_flags(infected, arg, names, n)
    out = [State(name=name, infected=flag, **(kwargs | ({'init':inits[name]} if name in inits else {}))) for name,flag in zip(names, flags)]
    if include_sum:
        out.append(total(out))
    return out

state_args = [k for k in inspect.signature(State.__init__).parameters if k not in ['self', 'kwargs']] # What ss.states() passes to each state, rather than taking as a state's name


def infected_flags(infected, arg, names, n):
    """ Whether each of the states `ss.states()` makes is infected, from its `infected=`: all of them (a bool), some by name (a string), or some by position """
    if isinstance(infected, (bool, np.bool_)):
        return [bool(infected)]*n
    elif isinstance(infected, str):
        if not isinstance(arg, str):
            raise TypeError(f'infected={infected!r} names states, so the states need names too, e.g. ss.states(\'S E I R\', infected=\'E I\'); with a number of states, give their positions, e.g. infected=[1, 2]')
        chosen = infected.replace(',', ' ').split()
        unknown = [name for name in chosen if name not in names]
        if unknown:
            raise ValueError(f'infected= names {sc.strjoin(unknown)}, which {"is not one" if len(unknown) == 1 else "are not"} of the states {sc.strjoin(names)}')
        return [name in chosen for name in names]
    else:
        if isinstance(arg, str):
            raise TypeError(f'with the states named ({arg!r}), name the infected ones too, e.g. infected=\'E I\', not {infected!r}')
        chosen = [int(i) for i in (infected if np.iterable(infected) else [infected])]
        bad = [i for i in chosen if not 0 <= i < n]
        if bad:
            raise ValueError(f'infected= gives the positions {bad} of states, but there are {n} (positions 0 to {n-1})')
        return [i in chosen for i in range(n)]


def pars(defaults, **kwargs):
    """
    Create several parameters at once, from defaults and the values given, as a class's declared parameters are made

    For a disease whose states and transitions depend on its options, and so are made in `__init__()`
    rather than declared on the class (e.g. `beta = ss.par(...)`, as `ss.SIR` does). Each parameter is an
    `ss.par` named after its key, so it can be fitted or set by name (`ss.Sim(pars=...)`). A value given
    takes the default's bounds and description unless it has its own; a bare number for a typed default
    keeps its unit (e.g. 2 for a default of `ss.peryear(1)` is 2 per year); a default of None is an
    optional parameter, None unless given. A name that is not a default is an error.

    Args:
        defaults (dict): the default of each parameter: a value, or an `ss.par` (with bounds, say)
        kwargs (dict): the values given, e.g. the keywords of the disease's `__init__()`

    Returns an `sc.obj` of the parameters, by name.

    Examples:
        ```python
        defaults = dict(beta=ss.par(ss.peryear(2), bounds=[ss.peryear(0.5), ss.peryear(5)]), dur=ss.years(2), relapse=None)
        p = ss.pars(defaults, beta=3) # beta is 3 per year, with the default's bounds
        S, I, R = ss.states('S I R')
        transitions = [S >> I @ p.beta*I, I >> R @ p.dur] + ([R >> I @ p.relapse] if p.relapse is not None else [])
        ```
    """
    unknown = [key for key in kwargs if key not in defaults]
    if unknown:
        errormsg = f'Unknown parameter(s) {sc.strjoin(unknown)}; the parameters are {sc.strjoin(defaults.keys())}{did_you_mean(unknown[0], list(defaults))}'
        raise sc.KeyNotFoundError(errormsg)
    out = sc.obj()
    for key,default in defaults.items():
        given = kwargs.get(key)
        default = sc.dcp(default) if isinstance(default, par) else par(sc.dcp(default)) if default is not None else None
        if default is None or default.raw is None:
            out[key] = None if given is None else given if isinstance(given, par) else par(given)
        elif isinstance(given, par):
            out[key] = default.merge(given)
        elif given is not None: # As a declared parameter takes a value (a bare number keeps the default's unit)
            values = ss.Pars({key:default.raw})
            values.update({key:given})
            default.value = values[key]
            out[key] = default
        else:
            out[key] = default
        if out[key] is not None:
            out[key].name = out[key].name or key
    return out


class Outside(Endpoint, Shared):
    """
    Outside the model, as a source or destination of a transition: where births come from (`ss.unborn >> S`), where deaths go (`I >> ss.dead`),
    and where people arrive from and leave to without being born or dying (`ss.outside >> S`, `S >> ss.outside`: migration)

    For a state that is not people (e.g. bacteria in the water, or mosquitoes), the same three are where its amount comes from and goes to:
    mosquitoes emerge from `ss.unborn` and die to `ss.dead`, and bacteria are shed from `ss.outside`.

    It exists so that what a flow into or out of the model means (a birth, a death, or a move) is said where it is written, and counted as such.
    """
    sources = ('unborn', 'outside')
    dests = ('dead', 'outside')

    def __init__(self, kind):
        self.kind = kind

    def __repr__(self):
        return f'ss.{self.kind}'


unborn = Outside('unborn')
""" Where births come from: `ss.unborn >> S` """
dead = Outside('dead')
""" Where deaths go: `I >> ss.dead` """
outside = Outside('outside')
""" Where people arrive from and leave to (migration), or an amount comes from or goes to: `ss.outside >> S`, `S >> ss.outside` """


def split_at(dests, driver):
    """ A transition with several destinations and no source yet, from a dict of each and its probability and a driver after @ (a duration or a rate), e.g. `I >> {ss.dead: p_death, R: None} @ ss.days(8)`; any other value is not something @ applies to """
    if isinstance(dests, dict):
        return Transition(dest=dests) @ driver
    return NotImplemented


def check_outside(end, side):
    """ Raise an error for ss.dead as a source, or ss.unborn as a destination """
    if side == 'source' and end.kind not in Outside.sources:
        raise ValueError(f'{end} is where deaths go, not a source: births come from ss.unborn (ss.unborn >> S), and arrivals from ss.outside (ss.outside >> S)')
    if side == 'dest' and end.kind not in Outside.dests:
        raise ValueError(f'{end} is where births come from, not a destination: deaths go to ss.dead (I >> ss.dead), and people leave to ss.outside (S >> ss.outside)')
    return end


class Stay(Shared):
    """ A destination that cancels the move: in a split, the people who take it stay where they are, and never take this transition again in this stay """
    def __repr__(self):
        return 'ss.stay'

stay = Stay()
""" A destination that cancels the move, in a split: see `Stay` """


#%% Transitions

class NotGiven:
    """ The default of `p=` of a transition, so that `p=None` (it takes the rest of what the branches out of its source leave over) differs from no `p=` at all """
    def __repr__(self):
        return 'not given'

notgiven = NotGiven()


def parse_increment(increment, what):
    """ The `increment=` of a transition, delivery, or transfer, as {counter: amount}: a name adds 1 (`'parity'`), as does a list of names; a dict gives the amounts (`dict(parity=2)`) """
    if increment is None:
        return None
    if isinstance(increment, str) or (isinstance(increment, (list, tuple)) and all(isinstance(v, str) for v in increment)):
        increment = {name:1 for name in sc.tolist(increment)}
    if not isinstance(increment, dict) or not increment:
        errormsg = f'increment= of {what} is the name of a counter (increment="parity", which adds 1) or a dict of the amount to add to each (increment=dict(parity=2)), not {increment!r}'
        raise TypeError(errormsg)
    out = sc.obj()
    for dim,k in increment.items():
        if not sc.isnumber(k) or isinstance(k, bool) or k != int(k) or k == 0:
            errormsg = f'increment= of {what} adds a whole number of levels to a counter, so "{dim}" needs a whole number other than 0 (e.g. 1, 2, or -1), not {k!r}; a level to go to is move=dict({dim}=...)'
            raise ValueError(errormsg)
        out[dim] = int(k)
    return out


def level_pair(value, what):
    """
    A move between the levels of a dimension, given as a pair `(from, to)` (in `move=` and `ss.transfer()`): returns the levels people move from (a list), and the level (or list of levels) they move to

    Either end can be a list: several levels moved from (`(['a', 'b'], 'c')`), or one of several moved to (`('none', ['pill', 'iud'])`, with `p=`).
    """
    if isinstance(value, str) and re.search(r'->|>>', value):
        src, _, dst = re.split(r'(-->|->|>>)', value, maxsplit=1)
        errormsg = f'{what} gives a move between levels as a pair (from, to), e.g. ("{src.strip()}", "{dst.strip()}"), not an arrow string "{value}"'
        raise ValueError(errormsg)
    if not isinstance(value, tuple):
        return None, value
    if len(value) != 2:
        errormsg = f'{what} gives a move between levels as a pair (from, to), e.g. ("low", "high"); not {value!r}'
        raise ValueError(errormsg)
    src, dst = value
    return sc.tolist(src), (dst[0] if isinstance(dst, list) and len(dst) == 1 else dst)


def check_who(who, what):
    """ who= says who something applies to, so an event (which triggers) goes in when= instead; a string is a path, as ss.ref() """
    who = ss.ref(who) if isinstance(who, str) else who
    ss.internals.conditions.check_not_time(who, what)
    if ss.internals.conditions.has_event(ss.internals.conditions.as_cond(who)):
        errormsg = f'who= of {what} says who it applies to, a condition (e.g. who=ss.person.age > 30); {who} is an event (or has one), which triggers it, so give the event as when=, and any condition in who= (e.g. when=preg.delivery, who=ss.person.age < 20)'
        raise TypeError(errormsg)
    ss.internals.conditions.check_who_people(who, what)
    return who


def check_kwargs(kwargs, what, takes, renamed=None):
    """ An error for an unknown keyword of `what`: one that is now something else (`renamed`: the keyword, and the message), or any other, with the keywords it takes (`takes`; 'state' is its first argument) """
    for key,msg in (renamed or {}).items():
        if key in kwargs:
            raise TypeError(msg)
    if kwargs:
        key = next(iter(kwargs))
        words = ['a state' if k == 'state' else f'{k}=' for k in takes]
        raise TypeError(f'{what} takes {sc.strjoin(words)}, not {key}={did_you_mean(key, takes)}')
    return


class on(Shared):
    """
    A trigger, as the driver of a transition: people move as soon as a condition holds, or when an event happens to them

    `S >> I @ ss.on(x)` is the shorthand for `ss.Transition(S, I, when=x)`. A condition (lazy, a state, or a function of the sim) is level-triggered: anyone in the source it holds for
    moves, in the step it first holds, including on entry. An event (a transition, `tr.to(B)`, `X.enter`, `X.exit`)
    is edge-triggered: the people it happened to move. Either way, in the same step as whatever caused it. As agents
    only, for now.

    Args:
        x (Cond/Event/Transition/State/func): the condition or event
        delay (dur/Dist): for an event, the time from it to the move (as the `when=` of an `ss.Transition`), or to the event's action (as the `when=` of an `ss.Event`), drawn per person if a distribution (agents only)

    Examples:
        ```python
        debut = U >> CST1 @ ss.on(ss.person.female & (ss.person.age >= 15))
        followup = ss.screen(dx, when=ss.on(screening.positive, delay=ss.months(3))) # Three months after a positive test
        canceled = (S + P + C) >> Z @ ss.on(ss.ref('hpv18.X') | ss.ref('hpv31.X'))
        ```
    """
    def __init__(self, x, delay=None):
        if isinstance(x, on):
            delay = x.delay if delay is None else delay
            x = x.x
        elif isinstance(x, Transition):
            x = ss.internals.conditions.Event('tr', x)
        elif isinstance(x, (State, ss.Arr)):
            x = ss.internals.conditions.as_cond(x)
        elif not (isinstance(x, (ss.internals.conditions.Cond, Expr)) or callable(x)):
            errormsg = f'ss.on() takes a condition, an event, or a function of the sim, not {x} ({type(x).__name__})'
            raise TypeError(errormsg)
        self.x = x
        self.delay = delay # For an event: the time after it (see ss.Transition, and ss.Event's when=)
        return

    def __deepcopy__(self, memo):
        """ Shared, unless its delay holds a parameter, which goes with the copy (e.g. a sim's copy of the module whose parameter it is), so that setting the parameter sets the delay """
        if not any(isinstance(part, ss.par) for part in ss.internals.expressions.nodes(self.delay)):
            return self
        return on(self.x, delay=copy.deepcopy(self.delay, memo))

    @property
    def event(self):
        """ Whether it is an event (edge-triggered) rather than a condition (level-triggered) """
        return isinstance(self.x, ss.internals.conditions.Event)

    @property
    def outcome(self):
        """ Whether it is an outcome of a delivery or a product (e.g. `drug.failed`), which moves the people it happened to as it happens (see `ss.solvers.deliveries.trigger_moves()`) """
        x = self.x
        return isinstance(x, ss.internals.conditions.Cond) and any(leaf.op == 'event' and isinstance(leaf.args[0], ss.products.EventSource) for leaf in ss.internals.conditions.event_leaves(x))

    def __and__(self, other):
        """ Joined to a condition with &, the same as joining it inside: `ss.on(screening.positive, delay=ss.months(3)) & (sir.I.n > 1000)` is `ss.on(screening.positive & (sir.I.n > 1000), delay=ss.months(3))` """
        if isinstance(other, ss.schedule):
            return other & self # Which raises: a schedule is joined to an event with | (either), not & (an event within a window is start= and stop=)
        if isinstance(other, on):
            errormsg = f'{self!r} cannot be joined to {other!r}; join events and conditions inside one ss.on(), e.g. ss.on(screening.positive & (sir.I.n > 1000), delay=ss.months(3))'
            raise TypeError(errormsg)
        return on(ss.internals.conditions.as_cond(self.x) & other, delay=self.delay)

    __rand__ = __and__

    def __or__(self, other):
        """ Joined to another event or a condition with |, the same as joining it inside: `ss.on(screening.positive, delay=ss.months(3)) | (sir.I.n > 1000)` is `ss.on(screening.positive | (sir.I.n > 1000), delay=ss.months(3))`; as the when= of an event, the condition on the population acts at once, at each step it holds (the delay is the event's) """
        if isinstance(other, ss.schedule):
            return other | self
        if isinstance(other, on):
            errormsg = f'{self!r} cannot be joined to {other!r}; join events and conditions inside one ss.on(), e.g. ss.on(a.positive | b.positive, delay=ss.months(3))'
            raise TypeError(errormsg)
        if self.delay is not None and ss.internals.conditions.has_event(ss.internals.conditions.as_cond(other)): # Joined inside, the other event would wait for this one's delay too
            errormsg = (f'{self!r} cannot be joined to the event {other!r} with |, since the other event would wait for the delay too; if both wait for it, put them in one ss.on() '
                        f'(e.g. ss.on(a.positive | b.positive, delay=...)); if only one does, give each its own event or delivery')
            raise TypeError(errormsg)
        return on(ss.internals.conditions.as_cond(self.x) | other, delay=self.delay)

    __ror__ = __or__

    def __repr__(self):
        return f'ss.on({getattr(self.x, "__name__", self.x)}' + (f', delay={getattr(self.delay, "raw", self.delay)!r}' if self.delay is not None else '') + ')'


class Transition(Nameable):
    """
    A movement between states

    Usually built with the operators (`S >> I @ rate`); `ss.birth()` and `ss.death()` also
    return an `ss.Transition`.

    Args:
        source (State/list): the source state, several states (a list, or a sum `I + R`), or `ss.unborn` (births) or `ss.outside` (arrivals) for an inflow
        dest (State/dict): the destination state; several (a split), as a dict of each and its probability (`{D: p_death, R: None}`, None for the rest); or `ss.dead` (deaths) or `ss.outside` (leaving) for an outflow
        rate (any): a hazard: a number, `ss.per`, `ss.prob`, an expression of states and parameters, or a function; a transmission is a rate with the source of infection in it (`rate=beta * I`)
        dur (any): a dwell time: a duration or a distribution of durations (instead of `rate`)
        p (float/None): the probability of taking it, for those it applies to (e.g. on an event); a split gives each destination's in `dest`. With several transitions out of a state, each a branch with its own `p=`, `p=None` marks the one that takes the rest
        stages (int): the number of stages a dwell time is split into, in a row (an Erlang distribution), under every solver: more stages make the times in the state vary less around the mean
        who (Cond/func/str): who it applies to: a condition on people (e.g. `ss.person.age > 30`, or a state by its path, `'sir.I'`), as for `ss.Event(who=)`; for everyone else its rate is 0. A condition on the population (a count, `Q.n < 20`) says when, so goes in `when=`
        when (Event/on/Cond/func/str): what triggers it, instead of a rate (the same as `@ ss.on(...)`): an event moves the people it happens to (`when=preg.delivery`),
            or `ss.on(event, delay=...)` for a time after it (drawn for each person), as agents; joined to a condition with `&`, those who meet it; a condition moves people as soon as it holds
            (see `ss.on`); a path (`when='preg.delivery'`, as `ss.ref('preg.delivery')`) stands for whatever is there, found when the sim is initialized.
            With `rate=` or `dur=`, a condition on the population (`when=Q.n < 20`) is instead when the rate applies: it is 0 while the condition does not hold
        move (dict/StrainMove): a change of level in a dimension as well as of state: the dimension, and the level people move to, or a pair of
            levels (e.g. `move=dict(risk=('low', 'high'))`, which applies only to people at the first); or a change of strains (`move=DS >> (DS, RIF)`, which applies to everyone who takes it, and changes the strains only of those carrying DS; see `ss.strains.Strain`)
        increment (str/dict): a counter that goes up as well: its name, which adds 1 (`increment='parity'`), or a dict of the amount for each
            (`increment=dict(parity=2)` for twins, `dict(doses=-1)`); a counter is a dimension with integer levels, whose last level is open-ended
        min_stay (dur): a minimum stay: nobody leaves by this transition until they have been in its source state this long (a rate applies from then on, and a dwell time starts then)
        noise (float/par): random variation of the rate from step to step (see below), for data that vary more than chance alone explains; sigma, which can be fitted (`noise=ss.par(0.1, bounds=[0, 0.3])`)
        capacity (float/par): the most people its destination can hold, e.g. hospital beds: it moves people only while there is room, so it never takes the number in the destination past it, under every solver (those it cannot take stay where they are, and its rate applies to them again at the next step; if the capacity falls, those already there stay); a number, a parameter, or a time series (`ss.timeseries`), for a transition at a rate into one state. It is a total over the whole population; `when=H.n < 30` instead only stops the transition while the destination is full, which one step's flow can overshoot
        acquisition (bool): whether it is an acquisition of the disease, which `rel_sus`, a product's efficacy against acquisition, and `ss.treat` act on. If not given: a
            contact-mediated transition is, and so is one from a source of a contact-mediated transition into one of its destinations (an importation, `S >> I @ import_rate`), and
            any other transition out of the disease's first state if none out of it is contact-mediated (an infection by a bite rate or an EIR)
        per_strain (str): for a disease with strains (`ss.Strains`) in a state they share, an outcome for each strain carried: `'each'` or `'first'` (see below)
        name (str): the name; if not given, taken from the keyword or the variable it is assigned to
        label (str): a human-readable name

    **Noise.** `noise=` is sigma of gamma white noise (Bretó et al. 2009; pomp's `rgammawn`): the chain binomial multiplies the rate, in each
    substep of length h, by a gamma draw with mean 1 and variance sigma²/h, for each group (and each particle of a filter). Sigma is in the
    square root of the sim's unit (0.0878 in He et al.'s model, in years). Tau-leaping draws it for each leap (h its length), and agents once
    a step for each group (h the step); the ODE leaves it out (its mean), and the exact solver (`'gillespie'`) refuses it. A transition of
    counts that are not people leaves it out under every solver, since a count changes as its expected value, with a note.

    **Strains.** With `per_strain=`:

    - `'each'`: with a split, each strain carried takes the first destination with its own probability (the first destination's probability times
      the strain's value for the transition, or `'<value>'`, the strains' values of that name, with their values for the transition then multiplying
      its rate), and anyone left with a strain takes the second (or stays), carrying those left; e.g. cure by treatment
    - `'first'`: with a rate, each strain carried has its own rate (the rate times its value), and the first to happen moves on as the only strain
      carried (the others are dropped); e.g. one of two strains progressing

    Examples:
        ```python
        S, I, R = ss.states(3)
        infection = ss.Transition(S, I, rate=0.05 * I)
        cure      = ss.Transition(I, S, rate=0) # A rate of 0: only treatment moves people along it
        recovery  = ss.Transition(I, R, dur=ss.days(10))
        maturing  = ss.Transition(J, A, rate=ss.perday(1), who=ss.person.age > 1) # Only adults
        admission = ss.Transition(I, H, rate=ss.perday(0.1), capacity=20) # Only while there are beds: H never holds more than 20
        failure   = ss.Transition(Tx, I, rate=ss.peryear(0.1), move=DS >> (DS, RIF)) # Treatment fails, and in people carrying DS, it acquires resistance (DS, RIF = strains)
        twins     = ss.Transition(P, PP, dur=ss.months(9), p=0.02, increment=dict(parity=2)) # Parity goes up by 2
        weaning   = ss.Transition(NB, W, rate=ss.perday(0.5), min_stay=ss.days(21)) # At least 21 days old first, as EMULSION's duration
        infection = ss.Transition(S, E, rate=beta*I, noise=0.0878) # Infection whose rate varies at random from step to step (He et al. 2010)
        postpartum = ss.Transition(PP, NP, when=ss.on(preg.delivery, delay=ss.months(6))) # Six months after each woman's own delivery
        importation = ss.Transition(S, I, rate=ss.perday(1e-4)) # An infection from outside, alongside one by contact (into its destination, so also an acquisition)
        ```
    """
    def __init__(self, source=None, dest=None, rate=None, dur=None, p=notgiven, stages=None, name=None, label=None, who=None, when=None, move=None, increment=None, min_stay=None, noise=None, capacity=None, acquisition=None, per_strain=False):

        # The fields, as given and as worked out when the module is built (see ss.internals.graph.Graph)
        self.name = name
        self.label = label
        self.module = None # The module it is part of, once built
        self.source = None
        self.dest = None
        self.rest = p is None # Whether it takes the rest of what the branches out of its source leave over (p=None, as given)
        self.p_rest = None # What the rest is, once its module is built (see ss.internals.graph.Graph.resolve_transitions())
        self._given = (source, dest) # As given, for a transition made again with the keywords after @ (I >> R @ dict(dur=ss.days(8), p=None))
        self.flow_given = None # A rate written as the whole flow (e.g. beta*S*I/N), which the graph divides by the source (see ss.internals.expressions.per_person())
        self.const = None # The rate as a constant and a term for each state it reads (see ss.internals.expressions.linear()), set with the rate when the module is built
        self.terms = None
        self.contact = False # Whether the rate reads states (contact-mediated), once built
        self.people = True # Whether it moves people, rather than counts, once built (see ss.internals.graph.Graph.resolve_people_flows())
        self.per_person = None # For a rate per person by level, the rate as written (see ss.solvers.Engine.per_level())
        self.by_level = None
        self.undriven = False # A rate of 0 as written (@ 0), and no duration or p=: only products, deliveries, or code move people along it (see Graph.resolve_transitions())
        self.stays = False # Whether ss.stay is one of the destinations, kept out of dest: what the other branches leave over stays (see split)
        self.p_stay = None # Its probability, if given (otherwise the rest)
        self.may_die = False # Whether ss.dead is one of several destinations (some who take it die), kept out of dest: those who take that branch die, as by an outflow; for whether anyone dies by it, use tr.dies or tr.may_die
        self.p_die = None # Its probability, if given (otherwise the rest)
        self._ends_at = {} # Where ss.stay and ss.dead were among the destinations given, so their entries of p= can be taken out
        self.guessed = sc.obj() # Which fields were guessed, and why

        # Demographic fields: see ss.birth(), ss.death(), ss.immigration(), and ss.emigration()
        self.per_capita = False # For ss.birth(): the rate is per person, so is multiplied by the population
        self.birth_on = None # For ss.birth(when=): the transition whose flow drives the inflow, and the children each time
        self.n_born = 1
        self.p_female = None # For ss.birth(): the chance a child is female
        self.mother_ages = None # For ss.birth() at a rate: as agents, the ages of the women who are mothers, (min_age, max_age)
        self.of_population = False # Declared for the population (ss.Sim(demographics=[...])), so its deaths are of its own cause, its name, as ss.Deaths' are of the module's (see ss.solvers.init_flows())
        self.every_state = False # For ss.death() with no state: applies to every state that is people
        self.migration = False # For ss.immigration() and ss.emigration(): people arrive at any age, or leave without dying
        self.state_given = True # For ss.birth() and ss.immigration(): whether the state people arrive in was given (if not, the first state)
        self.rate_note = None # For a rate given as a bare number, what it was taken as (see ss.demographics.say_bare())
        self.lifetable = None # For ss.death(lifetable=)

        # Strain fields: see ss.strains.prepare()
        self.per_given = {}
        self.level_mult = None # A multiplier of its rate for each level of the strains (see ss.strains.prepare())
        self.generated = False # Made from the strains, not given

        # What drives it
        p = None if p is notgiven else p
        if isinstance(who, ss.interventions.at_age):
            errormsg = f'who= of a transition is who it applies to, a condition on people (e.g. who=ss.person.age >= 5); {who} reaches people as they reach an age, which is an event: use ss.Event(S >> I, who={who})'
            raise TypeError(errormsg)
        self.who = None if who is None else check_who(who, 'a transition') # As given (a path as ss.ref())
        if isinstance(rate, on): # rate=ss.on(x), as S >> I @ ss.on(x): what moves people, which is when=
            if when is not None:
                raise ValueError(f'rate={rate} is a trigger, which is what when= gives; give one of them')
            when, rate = rate, None
        trigger, delay, where = self._parse_when(when, rate, dur)
        self._check_driver(rate, dur, noise, stages, trigger)
        self._trigger = None if trigger is None else ss.on(trigger)
        if delay is not None:
            self._trigger.delay = as_expr(delay) # A time drawn for each person when the event happens to them: see ss.solvers.Agents.triggered()
        self.p = None # The branch probabilities, one for each destination (or None)
        self.rate = None if rate is None else as_expr(by_route(rate))
        self.dur = as_dur(dur) # The dwell time, as a parameter (or None, if the transition has a rate)
        self.stages = stages
        self._who_now = where # Who it applies to: the sim adds a modifier that sets the rate to 0 for everyone else
        self.acquisition_given = acquisition # Whether it is an acquisition of the disease, if given
        self.acquisition = acquisition # Whether it is, as worked out when the module is built: see ss.internals.graph.Graph.resolve_acquisition()
        self.min_stay = min_stay # A minimum stay in the source state before this transition can happen
        self.noise = None if noise is None else as_expr(noise) # Sigma of gamma white noise on the rate, drawn each step by the chain binomial (see ss.solvers.Compartmental.flatten_rates())
        if self.noise is not None and not isinstance(self.noise, ss.par): # The kernels take sigma as one value (see ss.solvers.numba.compartmental.NOISE)
            errormsg = f'noise= takes sigma as a number or a parameter (e.g. noise=ss.par(0.1, bounds=[0, 0.3])), not an expression ({self.noise}); to fit a function of sigma, fit sigma itself'
            raise ValueError(errormsg)
        self.capacity = None if capacity is None else as_expr(capacity) # The most people its destination can hold, which the kernels (and agents) hold it to at each step (see ss.solvers.numba.compartmental.cap_flows())
        if self.capacity is not None and (not isinstance(self.capacity, ss.par) or rate is None):
            errormsg = f'capacity= is the most people the destination of a transition at a rate can hold, as a number, a parameter, or a time series (e.g. capacity=30, or capacity=ss.par(30, name="beds")); not {"an expression" if rate is not None else "for a transition with no rate (" + ("dur=" if dur is not None else "when=") + ")"}'
            raise ValueError(errormsg)

        # Changes of level and of strains
        self._parse_move(move)
        if per_strain is True:
            errormsg = "per_strain=True of a transition is per_strain='each' (an outcome for each strain carried), or per_strain='first' (each strain its own rate, the first to happen moving on alone)"
            raise TypeError(errormsg)
        if per_strain not in [False, None, 'each', 'first']:
            errormsg = f"per_strain= of a transition is 'each' (an outcome for each strain carried) or 'first' (each strain its own rate, the first to happen moving on alone), not {per_strain!r}"
            raise ValueError(errormsg)
        self.per_strain = bool(per_strain) # An outcome for each strain carried: see ss.strains.prepare()
        self.single_strain = per_strain == 'first'
        self.increment = parse_increment(increment, 'a transition') # A relative move along some counters: {dim: amount}
        both = [dim for dim in (self.increment or {}) if dim in (self.move or {})]
        if both:
            errormsg = f'"{both[0]}" is given in both move= (a level to go to) and increment= (an amount to add); give one'
            raise ValueError(errormsg)

        # Where it goes
        self._set_ends(source, dest, p)
        self._check_dimensions()
        return

    def exprs(self):
        """ Its expressions that the engines evaluate: the rate, dwell, noise, capacity, and branch chances. Not `p_die` and `p_stay` (the chances of the `ss.dead` and `ss.stay` branches, kept apart from `p`), which the two callers that need every expression (`Graph.exprs_with_pars()` and `ss.internals.declaring.rebind_member()`) add themselves """
        return [self.rate, self.dur, self.noise, self.capacity] + sc.tolist(self.p)

    def _parse_when(self, when, rate, dur):
        """ What when= decides, as (trigger, delay, where): the event or condition that moves people, the time after an event, and who it applies to (who=, and any condition joined to the event or on the population) """
        where = self.who
        trigger, delay = None, None
        if when is not None and not isinstance(when, on) and (rate is not None or dur is not None) and ss.internals.conditions.on_population(when): # With a rate or dwell time, a condition on the population says when it applies (sir.I.n > 1000): the rate is 0 while it does not hold
            return None, None, ss.internals.conditions.join('&', [where, ss.internals.conditions.as_cond(when)])
        if when is None:
            return trigger, delay, where
        if isinstance(when, on):
            trigger, delay = when.x, when.delay
        else:
            trigger = ss.ref(when) if isinstance(when, str) else when # A path stands for whatever is there: see ss.solvers.resolve_paths()
        trigger = ss.internals.conditions.path_events(trigger) # A path is taken for a transition until the sim says otherwise
        if ss.internals.conditions.has_event(ss.internals.conditions.as_cond(trigger)):
            trigger, cond = ss.internals.conditions.split_where(trigger) # An event, among those who meet a condition joined to it with &
            if cond is not None:
                where = cond if where is None else ss.internals.conditions.as_cond(where) & ss.internals.conditions.as_cond(cond)
            if dur is not None:
                errormsg = f'when= of a transition is what moves people, so it takes no dur=; for a time after the event, use when=ss.on({trigger}, delay={dur})'
                raise ValueError(errormsg)
        elif dur is not None or delay is not None:
            errormsg = f'when= of a transition is a condition here ({trigger}), which moves people as soon as it holds, so it takes no {"dur=" if dur is not None else "delay"} (a delay is the time after an event, as when=ss.on(event, delay=...))'
            raise ValueError(errormsg)
        return trigger, delay, where

    @staticmethod
    def _check_driver(rate, dur, noise, stages, trigger):
        """ Check that what drives a transition goes together: one of rate=, dur=, or when=; noise= with a rate; stages= with a dwell time """
        if rate is not None and trigger is not None:
            errormsg = 'when= is what moves people, so a transition with it takes no rate= (for a time after an event, use when=ss.on(event, delay=...))'
            raise ValueError(errormsg)
        if rate is not None and dur is not None:
            errormsg = 'A transition takes one of rate= or dur='
            raise ValueError(errormsg)
        if noise is not None and rate is None:
            errormsg = f'noise= is noise on a transition\'s rate, so it goes with rate= (a dwell time dur=ss.days(10) is rate=ss.perday(0.1)), not {"dur=" if dur is not None else "when=" if trigger is not None else "no rate"}'
            raise ValueError(errormsg)
        if stages is not None and (isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 1):
            errormsg = f'stages= is the number of sub-stages a dwell time is split into, a whole number of at least 1, not {stages!r}'
            raise ValueError(errormsg)
        if stages is not None and rate is not None:
            errormsg = 'stages= splits a dwell time, so it goes with dur=, not rate=; e.g. dur=10, stages=3 for a rate of 0.1'
            raise ValueError(errormsg)
        return

    def _parse_move(self, move):
        """ Set the change of level in some dimensions (move=), and who it applies to: only people at a level they move from, if given as a pair; a change of strains applies to everyone who takes it, and changes the strains only of those who carry the ones it changes """
        self.move = None # A change of level in some dimensions: {dim: level}
        if move is not None and not isinstance(move, dict) and isinstance(move, ss.strains.StrainMove): # A change of the strains people carry, e.g. move=DS >> (DS, RIF)
            move = {move.strains.name: move}
        self.move_given = dict(move) if move else None # As given
        self.move_from = {} # The levels it applies to, from a pair (from, to) in move=: {dim: [levels]}
        if not move:
            return
        self.move = sc.obj()
        for dim,level in move.items():
            if isinstance(level, ss.strains.StrainMove): # Each level that carries the strains it changes, to the level that carries them changed; the others stay
                srcs = None
                level = ('map', tuple(level.mapping().tolist())) # Hashable, as a move is a key of the engines' maps
            else:
                srcs, level = level_pair(level, f'move= of a transition ({dim}=...)')
            if srcs is not None:
                self.move_from[dim] = srcs
                at = ss.internals.conditions.Cond('dim', dim) == srcs[0] if len(srcs) == 1 else ss.internals.conditions.Cond('dim', dim).isin(srcs) # Only people at a level they move from
                self._who_now = at if self._who_now is None else ss.internals.conditions.as_cond(self._who_now) & at
            self.move[dim] = level
        return

    def _set_ends(self, source, dest, p):
        """ Set the source, the destinations, and their probabilities (a dict of destinations is a split, each with its own) """
        if isinstance(dest, (list, tuple)) and len(dest) > 1:
            names = [getattr(d, 'name', None) or repr(d) for d in dest]
            fracs = sc.tolist(p) if p is not None else [None]*len(dest)
            example = '{' + ', '.join(f'{n}: {v}' for n,v in zip(names, fracs + [None]*(len(names) - len(fracs)))) + '}'
            errormsg = f'several destinations of a transition are a dict of each and its probability (None for the rest), e.g. ss.Transition(source, {example}, ...); not a list{" with p=" if p is not None else ""}'
            raise TypeError(errormsg)
        if isinstance(dest, dict): # A split, each destination with its probability: {D: p_death, R: None}
            if p is not None:
                raise ValueError(f'the destinations of a transition were given as a dict, with each one\'s probability ({dest}), so p= is not given too')
            dest, p = list(dest.keys()), list(dest.values())
        if source is not None:
            self._set_source(source)
        if dest is not None:
            self._set_dest(dest)
        if p is None:
            return
        self.p = [None if v is None else as_expr(v) for v in sc.tolist(p)]
        if self.may_die and len(self.p) == 1 and len(self.dest) + len(self._ends_at) == 2: # With two destinations, a single value is the first one's probability
            self.p = [self.p[0], None]
        if self._ends_at and len(self.p) == len(self.dest) + len(self._ends_at):
            popped = {key:self.p.pop(i) for key,i in sorted(self._ends_at.items(), key=lambda item: -item[1])} # From the last, so the earlier positions still hold
            self.p_stay = popped.get('stay')
            self.p_die = popped.get('die')
        given = sc.tolist(p)
        if isinstance(dest, (list, tuple)) and not self._split and len(given) == 1 and (given[0] is None or (sc.isnumber(given[0]) and given[0] == 1)): # A split to one destination, e.g. ss.Transition(I, [F], p=[1.0], rate=r), is a plain transition, not a branch
            self.p = None
        return

    def incidence(self, over=None, by=None):
        """
        A condition on how many go through the transition: the number over the last `over`, as a fraction of the people at the same level of `by`

        Args:
            over (dur): the window (default, one step); a bare number is in the sim's unit
            by (str): a stratification, e.g. `'patch'`, so that each place is compared on its own (default: the whole population)

        Examples:
            ```python
            npi = ss.modify(sir.pars.beta, multiply=0.6, who=sir.infection.incidence(over=ss.days(7), by='patch') > 200e-5, until=ss.days(14))
            ```
        """
        return ss.internals.conditions.Cond('incidence', self, over, by) # The transition itself, since it may be named and given its module later

    def hazard(self, uids):
        """
        In a running sim, as agents: the current rate of the transition for some agents, with its modifiers (e.g. a treatment's
        efficacy, `ss.modify()`), per unit of the sim's time, e.g. to weight a death requested from code (`people.request_death(uids, hazard=...)`)

        It is the rate those agents would face if they were in its source state now (0 for a transition with no rate).

        Args:
            uids (array): the agents

        Example:
            ```python
            h = tb.death.hazard(uids) # The hazard of death from TB for each of these agents
            ```
        """
        engine = getattr(self.module, 'engine', None)
        if engine is None or not engine.agents:
            raise ss.CapabilityError(f'{self.name or self._arrow}.hazard() is a rate for each agent, in a sim initialized with solver="abm"')
        uids = ss.uids(uids)
        if self.rate is None:
            return np.zeros(len(uids))
        out = engine.eval_for(self.rate, uids)*engine.adjusted(self.name, uids)
        return np.broadcast_to(np.maximum(np.asarray(out, dtype=float), 0), len(uids)).copy()

    def to(self, dst):
        """ The event of taking one branch of this transition, e.g. `precin.to(S)`: for `when=` (or `ss.on()`), or `.uids`

        Args:
            dst (State): the state the branch leads to
        """
        return ss.internals.conditions.Event('to', self, dst)

    @property
    def uids(self):
        """ The agents who went through this transition, from the moment they moved until the same point in the next step """
        return ss.internals.conditions.Event('tr', self).uids

    @property
    def ever(self):
        """ Whether each person has gone through this transition, as a condition (agents only), e.g. `who=~tb.diagnosis.ever` """
        return ss.internals.conditions.Event('tr', self).ever

    @property
    def n_times(self):
        """ How many times each person has gone through this transition (agents only), e.g. `who=tb.relapse.n_times >= 2` """
        return ss.internals.conditions.Event('tr', self).n_times

    @property
    def since(self):
        """ The time since each person last went through this transition (infinite if never; agents only), e.g. `who=tb.diagnosis.since <= ss.years(2)` """
        return ss.internals.conditions.Event('tr', self).since

    @property
    def _split(self):
        """ Whether it splits between several destinations when it is taken (ss.stay and ss.dead count as one each) """
        return self.dest is not None and (len(self.dest) > 1 or self.stays or self.may_die)

    @property
    def _ends(self):
        """ The names of the destinations whose flows are recorded apart, as res.<transition>.<name>: its states, and 'dead' for ss.dead, if there are two or more """
        names = [d.name for d in self.dest or []] + ['dead']*self.may_die
        return names if len(names) > 1 else []

    @property
    def dies(self):
        """ Whether everyone who takes it dies (`ss.death()`, `I >> ss.dead`); False for a split with `ss.dead` (see `tr.may_die`) and for people leaving alive (`ss.emigration()`) """
        return bool(self._outflow and not self.migration)

    @property
    def _deaths(self):
        """ The name of the flow that counts the people who die by this transition: the transition's own, or its flow to ss.dead in a split with a state; None if nobody dies by it """
        if not (self.dies or self.may_die):
            return None
        return f'{self.name}.dead' if self.dest else self.name

    @property
    def _immediate(self):
        """ Whether it has no wait (`dur=0`, or `ss.constant(0)`): people go through it in the step they arrive in its source, or, with `who=`, in the step the condition first holds for them """
        raw = getattr(self.dur, 'raw', None)
        if isinstance(raw, ss.constant): # Under the compartmental solvers, a conveyor of no steps would wait one
            raw = raw.pars.get('value')
        raw = raw.value if isinstance(raw, ss.Duration) else raw
        return sc.isnumber(raw) and raw == 0

    def _set_source(self, src):
        self._given = (src, self._given[1])
        if isinstance(src, Outside):
            check_outside(src, 'source')
            self.migration = self.migration or src.kind == 'outside' # Arrivals, at any age (as ss.immigration())
        self.source = [] if isinstance(src, Outside) else src._sum_states() if isinstance(src, BinOp) else [s for s in sc.tolist(src)] # Several sources as a sum, e.g. ss.Transition(I + R, D)
        return self

    def _set_dest(self, dst):
        if isinstance(dst, Expr) and not isinstance(dst, State):
            errormsg = f'The destination "{dst}" is not a state; several destinations are a dict of each and its fraction, e.g. ss.Transition(I, {{R: 0.9, D: 0.1}}, dur=10)'
            raise TypeError(errormsg)
        dsts = sc.tolist(dst)
        for d in dsts:
            if isinstance(d, Outside):
                check_outside(d, 'dest')
                if d.kind == 'outside' and len(dsts) > 1:
                    raise ss.CapabilityError(f'ss.outside as one destination of a split ({dsts}) is not supported yet; give each branch its share and the same duration instead, e.g. ss.Transition(I, R, dur=ss.days(10), p=0.9) and ss.Transition(I, ss.outside, dur=ss.days(10), p=0.1)')
        self.migration = self.migration or any(isinstance(d, Outside) and d.kind == 'outside' for d in dsts) # Leaving, without dying (as ss.emigration())
        if len(dsts) > 1: # ss.stay and ss.dead are kept out of the destinations, so they are all states
            self._ends_at = {key:i for i,d in enumerate(dsts) for key,end in [('stay', stay), ('die', dead)] if d is end}
            self.may_die = 'die' in self._ends_at
        self.stays = any(d is stay for d in dsts) # Alone, an error once the module is built (see Graph.check())
        self.dest = [d for d in dsts if d is not stay and not isinstance(d, Outside)] # Alone, ss.dead and ss.outside are an outflow
        if self.may_die and any(getattr(d, 'name', None) == 'dead' for d in self.dest):
            raise ValueError('a transition splits between ss.dead and a state called "dead", whose flows would have the same name (res.<transition>.dead); rename the state, e.g. "D"')
        return self

    def __matmul__(self, driver):
        """ What follows "@": a duration or a distribution is a dwell time, a dict of the transition's keywords is those (`@ dict(dur=ss.days(8), p=0.002)`), and anything else is a rate """
        if self.rate is not None or self.dur is not None or self._trigger is not None:
            errormsg = f'The transition {self} already has what drives it, so cannot take a second "@ {driver}"'
            raise TypeError(errormsg)
        if isinstance(driver, on): # People move as soon as it holds, or when it happens
            new = self.copy()
            new._trigger = driver if driver.delay is None else on(driver.x, delay=as_expr(driver.delay)) # As when= has it
            return new
        value = driver.value if isinstance(driver, par) else driver
        if isinstance(value, dict) and value and all(isinstance(key, str) for key in value):
            keywords = [key for key in inspect.signature(Transition).parameters if key not in ('source', 'dest')]
            known = [key for key in value if key in keywords]
            if len(known) == len(value): # The keywords of the transition, e.g. I >> R @ dict(dur=ss.days(8), p=None)
                return Transition(*self._given, **value)
            elif known:
                unknown = [key for key in value if key not in keywords]
                errormsg = f'"@ dict(...)" gives the keywords of a transition ({sc.strjoin(keywords)}), but {sc.strjoin(unknown)} {"is" if len(unknown) == 1 else "are"} not one{did_you_mean(unknown[0], keywords)}'
                raise TypeError(errormsg)
        if by_route(value) is not value:
            driver = value = by_route(value)
        if isinstance(value, ss.bernoulli):
            errormsg = f'"@ {value}" is a probability, not a rate or a duration; a fraction that goes one way is the fraction of its destination, e.g. ss.Transition(I, {{R: None, D: 0.1}}, dur=10)'
            raise TypeError(errormsg)
        typed = value.typed if isinstance(value, TimeValue) else value.items if isinstance(value, by) else []
        new = self.copy()
        if isinstance(value, (ss.Duration, ss.Dist)) or any(isinstance(v, (ss.Duration, ss.Dist)) for v in typed) or (isinstance(value, Expr) and dimension(value) == 1): # Including ss.by(sex=[dist, dist]), and a duration times or divided by a number (dur_imm/2)
            new.dur = as_dur(driver)
        else:
            new.rate = as_expr(driver)
        new._check_dimensions()
        return new

    def _check_dimensions(self):
        """
        Check the typed values in the rate and the dwell time: the rate must be per unit time, and
        the dwell time a duration; otherwise raise a `TypeError`, e.g. for rate=ss.peryear(0.1) * ss.days(3)
        """
        words = {-1:'a rate', 1:'a duration', 0:'a plain number (a rate times a duration)'}
        hints = {
            ('rate', 0): 'A rate times a duration is a probability over that duration, not a rate; give the rate itself, e.g. rate=ss.peryear(0.1).',
            ('rate', 1): 'A duration on its own is a dwell time, given with dur= (or after "@" on its own); a rate is one over a duration, e.g. 1/ss.days(10).',
            ('dur', -1): 'A dwell time is a duration, e.g. dur=ss.days(10); a rate is given with rate= (and 1/ss.perday(0.1) is ss.days(10)).',
            ('dur', 0): 'A dwell time is a duration, e.g. dur=ss.days(10).',
        }
        for slot,expr,want in [('rate', self.rate, -1), ('dur', self.dur, 1)]:
            dim = None if expr is None else dimension(expr)
            if dim is None or dim == want:
                continue
            raw = expr.raw if isinstance(expr, par) else None
            given = f'{raw.src[0]!r} * {raw.src[1]!r} = {raw:n}' if isinstance(raw, ss.internals.time.dimless) and raw.src else format_expr(expr, values=True)
            word = words.get(dim, 'a sum of values with different time dimensions' if np.isnan(dim) else f'in units of time to the power {dim:n}')
            label = self.name or (self._arrow if self.source is not None else f'... {self._arrow}') # Before its source is known, e.g. R @ rate in I >> R @ rate
            raise TypeError(f'the {slot} of the transition "{label}" is {word}, not {words[want]}:\n       {slot} = {given}\n     {hints.get((slot, dim), "")}'.rstrip())
        raw = self.rate.raw if isinstance(self.rate, par) else None
        if isinstance(raw, ss.Rate) and sc.isnumber(raw.value) and raw.value < 0: # Only net migration has a sign, and ss.migration() splits it into arrivals and departures
            label = self.name or (self._arrow if self.source is not None else f'... {self._arrow}')
            raise ValueError(f'the rate of the transition "{label}" is {raw!r}, but a rate must be >= 0; for net migration of either sign, use ss.migration(rate=ss.{raw!r})')
        return

    def copy(self):
        """
        A copy of the transition, e.g. to declare one like it with another rate

        The copy is shallow: its rate refers to the same parameters and states, so it stays part of the
        same disease. Changing the copy's rate (`tr2.rate *= 2`) makes a new rate, so the original is unchanged.

        **Example**:

            tr2 = self.infection.copy() # In the __init__() of a declared disease, before it is built
            tr2.rate *= 2
            self.define_transitions(tr2, overwrite=True) # Replaces the infection, by name
        """
        new = sc.cp(self)
        new.guessed = sc.obj(self.guessed)
        return new

    def _arith(self, op, other, reverse=False):
        """ Arithmetic on a transition that is being written applies to its rate (`I @ beta * I`); on a finished one it is its flow: divided by something, in a result (`infection / S`), and times something, a fraction of it (`0.5 * infection`, an outcome) """
        if op == '/' and self.source is not None and not reverse:
            return BinOp('/', Flow(self), Flow(other) if isinstance(other, Transition) else as_expr(other))
        if op == '*' and self.source is not None and not isinstance(other, (Transition, Destination, outcome, FlowSum)): # A fraction of the flow, never a change of rate (which is written in the rate, or with ss.modify)
            return FlowSum([self]) * other
        if isinstance(other, (Transition, Destination, outcome, FlowSum)):
            if op == '+': # A sum of flows, e.g. for an outcome: 0.1*mild + 0.5*severe
                return FlowSum([self]) + other
            errormsg = f'Cannot apply "{op}" to two transitions'
            raise TypeError(errormsg)
        new = sc.cp(self)
        new.guessed = sc.obj()
        if self.rate is not None:
            new.rate = BinOp(op, other, self.rate) if reverse else BinOp(op, self.rate, other)
        elif self.dur is not None and self.source is None: # e.g. R @ ss.days(10) * 2, which would otherwise be dropped
            raw = self.dur.raw if isinstance(self.dur, par) else None
            if isinstance(raw, ss.Dist) and isinstance(other, Expr) and op == '*': # e.g. S >> I @ ss.gamma(...)*I: a distribution in a rate, as with rate=ss.gamma(...)*I
                new.dur = None
                new.rate = as_expr(other*raw if reverse else raw*other)
                new._check_dimensions() # e.g. a distribution of durations times I is still a duration in a rate
                return new
            plain = sc.isnumber(other) or (isinstance(other, Expr) and all(isinstance(leaf, par) for leaf in other.leaves)) # A number, or an expression of parameters
            if plain and not isinstance(raw, ss.Dist) and (op == '*' or (op == '/' and not reverse)): # e.g. R >> W @ dur_imm/2, read as (R >> W @ dur_imm)/2: still a duration
                new.dur = as_dur(BinOp(op, other, self.dur) if reverse else BinOp(op, self.dur, as_expr(other)))
                new._check_dimensions()
                return new
            if isinstance(other, Expr): # e.g. S >> I @ ss.days(3) * I, a duration in a rate
                raise TypeError(f'"@ {value_str(self.dur.raw)} {op} {other}" puts a duration in a rate. A duration after "@" is a dwell time on its own; in a rate, divide by it instead, e.g. @ {other} / {value_str(self.dur.raw)}.')
            errormsg = f'Cannot apply "{op}" to the transition {self}, which is driven by a duration; write the duration itself, e.g. @ ss.days(20)'
            raise TypeError(errormsg)
        elif op != '*':
            errormsg = f'Cannot apply "{op}" to the transition {self}, since it has no rate'
            raise TypeError(errormsg)
        return new

    def __mul__(self, other):      return self._arith('*', other)
    def __rmul__(self, other):     return self._arith('*', other, reverse=True)
    def __truediv__(self, other):  return self._arith('/', other)
    def __add__(self, other):      return self._arith('+', other)
    def __radd__(self, other):     return self._arith('+', other, reverse=True)
    def __sub__(self, other):      return self._arith('-', other)

    def __or__(self, other):
        if self.source is not None and not isinstance(other, State): # As events: the people who went through either, e.g. when=a.infection | b.infection
            return ss.internals.conditions.as_cond(self) | other
        errormsg = 'Several sources are a set of states: write (S | I | R) >> D @ rate, or S + I + R >> D @ rate'
        raise TypeError(errormsg)

    def __ror__(self, other):
        if self.source is not None and not isinstance(other, State):
            return other | ss.internals.conditions.as_cond(self)
        return self.__or__(other)

    def __and__(self, other): # As an event: the people who went through it, among those meeting a condition (or in another event too)
        return ss.internals.conditions.as_cond(self) & other

    def __rand__(self, other):
        return other & ss.internals.conditions.as_cond(self)

    def __getattr__(self, attr):
        """ The flow to one destination of a transition with several, e.g. `cin.X` for `cin = ss.Transition(C, [X, R], ...)`, in an outcome or a result """
        dst = self.__dict__.get('dest') if not attr.startswith('_') else None
        names = [end.name for end in dst or [] if end.name]
        if attr in names and len(names) > 1:
            return Destination(self, attr)
        elif attr in names:
            raise AttributeError(f'"{self.name or self._arrow}" has one destination, {attr}, so its flow is the transition itself; a flow by destination is for a transition with several')
        raise AttributeError(attr)

    @property
    def _inflow(self):
        return self.source is not None and len(self.source) == 0

    @property
    def _outflow(self):
        return self.dest is not None and len(self.dest) == 0 and not self._split

    @property
    def _arrow(self):
        """ Its source and destinations, for messages, e.g. 'S -> I', 'I -> (removed)', '(added) -> S', or '(everyone) -> (removed)' for ss.death() """
        def names(items, null):
            return ' | '.join([getattr(s, 'label_name', repr(s)) for s in items or []] + [null]*(not items)) # Not yet checked, for messages about one being made
        src = '(everyone)' if self.every_state and not self.source else names(self.source, '(added)')
        dst = names(self.dest, '(removed)') + ' | (removed)'*bool(self.dest and self.may_die)
        return f'{src} -> {dst}'

    @property
    def _driver_str(self):
        if self._trigger is not None:
            return repr(self._trigger)
        elif self.dur is not None:
            return f'dur = {value_str(self.dur.raw)}'
        elif self.rate is not None:
            return format_expr(self.rate)
        return ''

    def __repr__(self):
        for side,ends in [('source', self.source), ('destination', self.dest)]:
            for end in ends or []:
                if not hasattr(end, 'label_name'): # Not built yet, so printing it is the first anyone hears of it
                    return f'Transition(invalid: {ss.internals.graph.bad_end(end, side)})'
        name = f'{self.name}: ' if self.name else ''
        driver = f' @ {self._driver_str}' if self._driver_str else ''
        return f'Transition({name}{self._arrow}{driver})'


def move(src, dst, p=None, n=None, uids=None, who=None):
    """
    Move people between states of a declared disease from code, the same way under every solver

    A one-off move along no transition (as `ss.Event(I >> R)` is for a declared one). People can also be moved
    into the model and out of it: to `ss.dead` (they die) or `ss.outside` (they leave), and from `ss.unborn` (they
    are born) or `ss.outside` (they arrive), with `n=`. Every disease has the same people, so people who die or leave
    leave every disease, and people added are in each other disease's first state, under every solver: as agents,
    they are agents who die or are made (a death happens at the end of the step, as `people.request_death()` does);
    in a compartmental run, the diseases tracked jointly lose and gain the same people, and a disease run apart
    loses them from its states in proportion, in each group, as it has them (it runs apart since its states do not
    depend on the others'). People added are placed in groups as declared births (`ss.unborn`) or arrivals
    (`ss.outside`) are. A count that is not people (`ss.State(people=False)`, e.g. mosquitoes) moves the same way.

    As agents, particular agents can also be moved by setting their states, e.g. `sir.R[uids] = True`, which
    takes them out of the state they were in, and is the same move (see `ss.Disease.move()`).

    Args:
        src (State/list): the state (or a list of states) to move people from, as the code sees it at run time (`sir.I`), or `ss.unborn` or `ss.outside`
        dst (State): the state to move them to, or `ss.dead` or `ss.outside`
        p (float): the fraction of the people in the source to move, in each group (by default, everyone)
        n (float): instead, the number of people to move, shared among the groups and states in proportion to who is in them
        uids (uids): only these agents (those of them in the source), which needs agents; with `p=` or `n=`, a fraction or number of them
        who (Cond/State/func/str): only the people for whom a condition holds (e.g. `ss.person.age < 15`, a group, or a state by its path, `'sir.I'`), under every solver; with `p=` or `n=`, a fraction or number of them

    Returns:
        The number of people moved

    Examples:
        ```python
        ss.move(sir.I, sir.R, p=0.5) # Cure half of those infectious
        ss.move(sir.S, sir.I, n=5) # Five susceptible people become infectious
        ss.move(sir.S, sir.R, p=0.8, who=ss.person.age < 5) # Protect 80% of the susceptible children under 5
        ss.move(sir.I, sir.R, uids=uids) # These agents, if they are infectious
        ss.move(sir.I, ss.dead, p=0.1) # A tenth of those infectious die
        ss.move(ss.outside, sir.I, n=20) # Twenty people arrive infectious
        ss.move(mosq.Sv, ss.dead, p=0.1) # A tenth of the mosquitoes die
        ```
    """
    where = None if who is None else check_who(who, 'ss.move()')
    if p is not None and n is not None:
        raise ValueError('ss.move() moves a fraction of the people (p=) or a number of them (n=), not both')
    if isinstance(src, Outside) and isinstance(dst, Outside):
        raise ValueError(f'ss.move() moves people into or out of a state, not from {src} to {dst}')
    srcs = [] if isinstance(src, Outside) else [run_state(x) for x in sc.tolist(src)]
    to = None if isinstance(dst, Outside) else run_state(dst)
    pairs = srcs + ([] if to is None else [to])
    mods = {id(mod):mod for mod,_ in pairs}
    if len(mods) != 1:
        raise ValueError(f'ss.move() moves people between the states of one disease, not {len(mods) or "none"}')
    mod = next(iter(mods.values()))
    if mod.engine is None:
        raise RuntimeError(f'"{mod.name}" moves people once the sim is initialized (sim.init())')

    # Check that the move keeps the people, then make it
    states = [state for _,state in pairs]
    people = [state.name for state in states if state.people]
    if people and len(people) < len(states):
        counts = [state.name for state in states if not state.people]
        raise ValueError(f'ss.move() would move between people ({sc.strjoin(people)}) and counts ({sc.strjoin(counts)}, declared with people=False) of "{mod.name}"')
    if people and isinstance(dst, Outside) and dst.kind not in Outside.dests:
        raise ValueError(f'ss.move() cannot move people to {dst}, which is where they come from: to remove them, move them to ss.dead (they die) or ss.outside (they leave)')
    if people and isinstance(src, Outside) and src.kind not in Outside.sources:
        raise ValueError(f'ss.move() cannot move people from {src}, which is where they go: to add them, move them from ss.unborn (they are born) or ss.outside (they arrive)')
    if not srcs and n is None:
        raise ValueError('ss.move() from outside the model adds a number: give n=')
    if not srcs and (where is not None or uids is not None):
        raise ValueError(f'ss.move() from outside the model adds people, so there is nobody to pick with {"who=" if where is not None else "uids="}')
    if where is not None and not people:
        raise ValueError(f'ss.move() with who= picks people, but it moves a count of "{mod.name}" (declared with people=False), which has none to pick')
    if uids is not None and (not isinstance(mod.sim.solver, ss.solvers.abm) or not people):
        raise ss.CapabilityError(f'ss.move() of particular agents (uids) needs agents, but ' + (f'"{mod.name}" is run with solver="{mod.sim.solver}", which has none.\n     Move a fraction (p=) or a number (n=) of the people in a state instead, or run with solver="abm"' if people else 'a count has none'))
    if n is None and p is None:
        p = 1.0
    kw = dict(uids=ss.uids(uids)) if uids is not None else dict()
    if where is not None:
        kw['where'] = where
    outside = next((x.kind for x in (src, dst) if isinstance(x, Outside)), None) # Where people come from or go to outside the model, if they do
    if people and outside is not None:
        kw['outside'] = outside
    return mod.engine.move_some([state for _,state in srcs], None if to is None else to[1], p=p, n=n, **kw)


def run_state(x):
    """ The disease and the declared state of a state as code sees it at run time (`sir.I`), or as declared """
    if isinstance(x, State):
        return x.module, x
    mod = getattr(x, 'mod', None) or getattr(getattr(x, 'engine', None), 'mod', None) # Agents in a state (an ss.BoolArr), or a count (ss.solvers.CountState)
    graph = getattr(mod, 'graph', None)
    if graph is None or getattr(x, 'name', None) not in graph.states:
        raise TypeError(f'ss.move() moves people between the states of a declared disease (e.g. sir.I), not {type(x).__name__}')
    return mod, graph.states[x.name]


class BirthOn:
    """ The transition that drives a birth (`ss.birth(when=)`), kept by reference when its module is copied, since it may be another module's """
    def __init__(self, tr):
        self.tr = tr

    @property
    def name(self):
        return self.tr.name

    @property
    def module(self):
        return self.tr.module

    def __repr__(self):
        return f'on({self.tr.name})'

    def __copy__(self): return self

    def __deepcopy__(self, memo):
        """ Its transition goes with it when it is copied in the same copy (a class's members, or a sim's modules), and is otherwise kept by reference, as another module's """
        tr = self.tr
        mod = tr.module
        if id(tr) in memo or mod is None or id(mod) in memo:
            return BirthOn(copy.deepcopy(tr, memo))
        return self


def birth(state=None, rate=None, when=None, children=1, p_female=None, rate_per=None, rel_birth=None, mothers=False, min_age=None, max_age=None, columns=None, name=None, label=None, **kwargs):
    """
    An inflow of people: at a crude (per-person) birth rate, e.g. `ss.birth(S, rate=ss.peryear(0.02))`; or driven by a
    flow, e.g. `ss.birth(NP, when=preg.delivery, children=2)`, `children` for each person who goes through the transition

    Births of the whole population go in `ss.Sim(demographics=[...])`, where they are declared once
    for every disease's people and run under every solver; births into one disease's state go in
    the disease. As agents, with `mothers=True`, each child born at a crude rate has a mother (`people.parent`), a
    woman alive aged `min_age` to `max_age` (in the same place, if the model has places), as `ss.Births` gives, and
    modules' `on_birth()` is called for them; without it, children have no parent, which saves an array of parents.
    However they are given, the sim's `birth` counts the births (see `ss.solvers.population_flows()`).

    With `when=`, as agents the children are made by the module that owns the transition, with `parent` set to the
    person who went through it, and placed in each declared module's state given by its own `ss.birth(when=...)` of
    the same transition, or else its first state. As compartments, the children are born in their parents' place, into the youngest age group.

    Args:
        state (State): the state people are born into (default: the disease's first state; in `demographics=`, each disease's)
        rate (any): the birth rate per person per unit time, e.g. `ss.peryear(0.03)`; it can differ by person, e.g. age-specific fertility rates `ss.peryear(ss.by(dict(age=..., sex=..., value=...)))`, when the births are the sum of everyone's rates; for the births of everyone (no `state`), it is read as `ss.Births` reads a rate: a bare number is per year (`0.03` is `ss.peryear(0.03)`), whatever the sim's `unit=`, and a rate (or a time series of rates) is per person unless `rate_per` says otherwise; also a table of crude birth rates by year (a dataframe with columns `Year` and `CBR`, each rate holding until the next year), or a place by name, for its UN crude birth rates (e.g. `rate='Kenya'`), which are per year whatever the sim's `unit=`; into a state, a bare number is in the model's unit, as any bare number in a disease
        when (Transition): instead of a rate, the transition whose flow drives the births
        children (int/Dist): the number of children each time: a number, or a distribution (drawn for each parent)
        p_female (float/Dist): the chance a child is female (default: as for anyone added)
        rate_per (float): for the births of everyone, how many people the rate is per, e.g. 1000 for per 1,000; by default 1 (per person), with a warning if the rate is above 1 per year (see `ss.demographics.rate_per_of()`); not needed for a place
        rel_birth (float): a multiplier on the birth rate (e.g. on a place's rates)
        mothers (bool): as agents, give each child born at a crude rate a mother (default false): for a rate that differs by person, a woman chosen in proportion to her rate
        min_age (float): with `mothers=True`, the youngest age of a mother (default 15, or none for a rate that differs by person)
        max_age (float): with `mothers=True`, the age that mothers are younger than (default 50, or none for a rate that differs by person)
        columns (dict): for a table, its column for each standard key, where they differ from the defaults (`year='Year'`, which may also be `Time`, and `value='CBR'`)
        name (str): the name of the transition
        label (str): a human-readable name

    Examples:
        ```python
        ss.Sim(sir, demographics=[ss.birth(rate=ss.peryear(0.02)), ss.death(rate=ss.peryear(0.01))])
        ss.Sim(sir, demographics=[ss.birth(rate=20, rate_per=1000), ss.death(rate=10, rate_per=1000)]) # The same, per 1,000 people per year
        ss.Sim(sir, demographics=[ss.birth(rate='Kenya'), ss.death(rate='Kenya')]) # Kenya's UN rates (deaths by age and sex, as agents)
        ss.birth(rate=pd.read_csv('cbr.csv'), rate_per=1000) # Crude birth rates per 1,000 by year, columns Year and CBR
        ss.birth(rate=0.03, mothers=True, min_age=18) # As agents, each child has a mother aged 18 to 50
        ```
    """
    check_kwargs(kwargs, 'ss.birth()', ['state', 'rate', 'when', 'children', 'p_female', 'rate_per', 'rel_birth', 'mothers', 'min_age', 'max_age', 'columns', 'name', 'label'], renamed=dict(
        n='ss.birth() takes children= for the number of children each time (e.g. children=2 for twins), not n=; n= is a number of people',
        birth_rate='ss.birth() takes rate=, not birth_rate= (which is the keyword of the class ss.Births)'))
    trigger = when.x if isinstance(when, ss.on) and when.delay is None else when
    data = isinstance(rate, (str, pd.DataFrame, pd.Series))
    if data: # A place by name, or a table of rates by year: crude birth rates by year, per year whatever the sim's unit= (see ss.solvers.build.bare_units())
        if state is not None or trigger is not None:
            errormsg = f'ss.birth(rate={rate if isinstance(rate, str) else "<table>"!r}) is the births of everyone, at crude birth rates by year; it takes no state or when='
            raise ValueError(errormsg)
        rate, rate_per = ss.demographics.birth_series(rate, columns, rate_per)
    elif columns is not None:
        errormsg = f'columns= of ss.birth() names the columns of a table of rates, but the rate is not a table: {rate!r}'
        raise ValueError(errormsg)
    if (rate_per is not None or mothers or min_age is not None or max_age is not None) and (state is not None or trigger is not None):
        errormsg = 'rate_per=, mothers=, min_age=, and max_age= of ss.birth() are for a crude birth rate of everyone (with no state or when=); a rate of births into a state is per person, and children born by a flow have their parent as mother'
        raise ValueError(errormsg)
    if (min_age is not None or max_age is not None) and not mothers:
        errormsg = 'min_age= and max_age= of ss.birth() are the ages of mothers, who are given only with mothers=True, e.g. ss.birth(rate=0.03, mothers=True, min_age=18)'
        raise ValueError(errormsg)
    if trigger is not None and rate is not None:
        errormsg = 'ss.birth() takes either rate= (a crude birth rate) or when= (a transition that drives the births), not both'
        raise ValueError(errormsg)
    note = None
    if state is None: # The births of everyone, a crude birth rate (as for ss.death(): births into a disease's state are in the model's unit)
        rate, note = ss.demographics.bare_rate(rate, 'rate of ss.birth()', rate_per)
    if rel_birth is not None:
        rate = scale_rate(rate, rel_birth, 'rel_birth of ss.birth()')
    out = Transition(unborn, state, rate=rate, name=name, label=label)
    out.rate_note = None if data else note
    out.per_capita = trigger is None
    out.birth_on = None if trigger is None else BirthOn(trigger)
    out.n_born = children
    out.p_female = p_female
    out.state_given = state is not None
    out.mother_ages = (min_age, max_age) if mothers else None # As agents, the ages of the women who are mothers, as given; 15 to 50 for a rate the same for everyone (see ss.solvers.agents_stepping.give_mothers())
    return out


def scale_rate(rate, rel, name):
    """ A rate of births or deaths (a number, a typed rate, or a time series of either) times a multiplier, e.g. `rel_birth` """
    if rate is None:
        errormsg = f'{name} multiplies a rate, but none was given'
        raise ValueError(errormsg)
    if not sc.isnumber(rel) or rel < 0:
        errormsg = f'{name} is a multiplier on the rate, a number that is not negative, not {rel!r}'
        raise ValueError(errormsg)
    if isinstance(rate, ss.timeseries):
        return rate.map(lambda v: v*rel)
    return rate*rel


class lifetable:
    """
    A life table: how many die at each age, which `ss.death(lifetable=)` and `ss.Deaths(lifetable=)` take as a death rate for each age band (see `hazards()`);
    as agents, `ss.death(lifetable=)` draws each person's age at death once from those rates (see `draw()`), which is the same model

    Args:
        ages (list): the start of each age band, in years (the last band is open: from its start, people die at a constant rate, with on average half the width of the band before to live, as in a band as wide)
        deaths (list): the number, or fraction, of a cohort who die in each band (a life table's d(x))

    Examples:
        ```python
        table = ss.lifetable(ages=np.arange(101), deaths=dx) # dx from a national life table
        deaths = ss.death(lifetable=table)
        ```
    """
    def __init__(self, ages, deaths):
        ages = np.asarray(ages, dtype=float)
        deaths = np.asarray(deaths, dtype=float)
        if ages.ndim != 1 or len(ages) != len(deaths) or len(ages) < 2 or np.any(np.diff(ages) <= 0) or np.any(deaths < 0) or deaths.sum() <= 0:
            errormsg = f'ss.lifetable() takes increasing ages (the start of each band) and as many numbers dying, which are not negative and not all zero; not {len(ages)} ages and {len(deaths)} deaths'
            raise ValueError(errormsg)
        self.edges = np.append(ages, ages[-1] + (ages[-1] - ages[-2]))
        self.survival = np.append(1.0, 1 - np.cumsum(deaths)/deaths.sum()) # The fraction of a cohort alive at each edge
        self.survival[-1] = 0.0
        self.open_rate = 2/(self.edges[-1] - self.edges[-2]) # The death rate of the open last band: one over the mean time left, half its width as survival falls linearly to 0 across it
        lo = self.edges[:-1] # The death rate of each band (the last is open), and the deaths faced from the first age to the start of each, for draw()
        rates = self.hazards(lo)
        self._cumulative = (lo, rates, np.r_[0.0, np.cumsum(rates[:-1]*np.diff(lo))])
        return

    def __repr__(self):
        return f'lifetable(ages {self.edges[0]:n} to {self.edges[-1]:n})'

    def survive(self, age):
        """ The fraction of a cohort alive at each age: past the start of the last band, falling at its constant rate, as agents die (see `draw()`)

        Args:
            age (float/array): the age or ages
        """
        age = np.asarray(age, dtype=float)
        last = self.edges[-2]
        return np.where(age > last, self.survival[-2]*np.exp(-self.open_rate*np.maximum(age - last, 0)), np.interp(age, self.edges, self.survival, left=1.0))

    def draw(self, age, u):
        """ The age at death of people of some ages, from uniform random numbers, at the death rate of each age band (see `hazards()`): the age at
        which the deaths they face from their age on add up to -log(1 - u)

        Args:
            age (array): the ages of the people
            u (array): uniform random numbers, one for each person
        """
        lo, rates, cum = self._cumulative
        age = np.asarray(age, dtype=float)
        faced = np.where(age > lo[-1], cum[-1] + rates[-1]*(age - lo[-1]), np.interp(age, lo, cum, left=0.0)) # None before the first age
        target = faced - np.log1p(-np.asarray(u, dtype=float))
        keep = np.r_[np.diff(cum) > 0, True] # A band where nobody dies is flat, so it is inverted at its end
        out = np.where(target > cum[-1], lo[-1] + (target - cum[-1])/rates[-1], np.interp(target, cum[keep], lo[keep]))
        return np.maximum(out, age)

    def hazards(self, edges, ages=None, counts=None):
        """ The death rate per year in each of some age groups (given by their lower edges; the last is open), as a compartmental run takes it

        With no ages given, each group's rate is that of the people who survive through it by the table (a stationary population);
        given the people's ages (as counts by age group, e.g. 5-year groups), it is the rate at which as many of the group die in a year
        as of agents of those ages, each at the table's rate for their age (about the mean of those rates, weighted by the people at each
        age, when they are small). A growing population is young within each group, so in a wide group this is lower.

        Args:
            edges (array): the lower edge of each age group
            ages (array): the lower edge of each group of `counts`, with people uniform within each (the last taken to end 5 years on; see `ss.data.younger_than()`)
            counts (array): the number of people in each
        """
        edges = np.asarray(edges, dtype=float)
        if ages is not None:
            cuts = np.unique(np.r_[edges, self.edges, np.asarray(ages, dtype=float)]) # Within each piece, the table's rate is constant
            cuts = cuts[cuts >= edges[0]]
            people = np.diff(ss.data.younger_than(ages, counts)(np.append(cuts, np.inf)))
            lo, band_rates, _ = self._cumulative # The rate of each band of the table, the last open, as agents die at (see draw())
            rates = band_rates[np.clip(np.searchsorted(lo, cuts, side='right') - 1, 0, None)]
            group = np.searchsorted(edges, cuts, side='right') - 1
            total = np.bincount(group, weights=people, minlength=len(edges))
            alive = np.bincount(group, weights=people*np.exp(-rates), minlength=len(edges)) # Still alive after a year
            return np.divide(-np.log(np.divide(alive, total, out=np.ones_like(total), where=total > 0)), 1, out=self.hazards(edges), where=total > 0) # A group with nobody in it, by the table alone
        out = []
        for k,lo in enumerate(edges):
            s_lo = self.survive(lo)
            if s_lo <= 0:
                out.append(1e3) # Nobody is alive at this age in the table, so they leave at once
            elif k + 1 < len(edges):
                hi = edges[k+1]
                out.append(-np.log(max(self.survive(hi), 1e-300)/s_lo)/(hi - lo))
            else: # Open-ended: the rate whose mean is the life expectancy at its start, to the start of the table's last band and then at its rate
                ages = np.unique(np.r_[lo, self.edges[(self.edges > lo) & (self.edges <= self.edges[-2])]])
                remaining = (np.trapezoid(self.survive(ages), ages) + self.survive(ages[-1])/self.open_rate)/s_lo
                out.append(1/max(remaining, 1e-9))
        return np.array(out)


def death(state=None, rate=None, dur=None, lifetable=None, rate_per=None, rel_death=None, columns=None, name=None, label=None, **kwargs):
    """
    An outflow of people, e.g. `ss.death(I, rate=ss.peryear(0.1))`

    With no state, the deaths of everyone, in `ss.Sim(demographics=[...])`: at a crude death rate (a number, a typed rate, or a time
    series of either), or from a life table, these are declared, and run under every solver. Death rates that differ by year, sex,
    and age (a table, a place by name, or a life table for each sex or year) need each person's sex and age, so they make the
    module `ss.Deaths`, which runs as agents (with its own results, `deaths.death` and `deaths.cmr`). Either way, the sim's `death` counts them.

    Args:
        state (State/list): the state people die from, or several (`[E, I]`); if not given, every state that is people
        rate (any): the death rate per person per unit time; with no state (the deaths of everyone), it is read as `ss.Deaths` reads a rate: a bare number is per year (`0.01` is `ss.peryear(0.01)`), whatever the sim's `unit=`, and a rate (or a time series of rates) is per person unless `rate_per` says otherwise; also a table of death rates by year, sex, and age (columns `Time`, `Sex`, `AgeGrpStart`, and `mx`, as UN data; see `columns`), or a place by name, for its UN rates (e.g. `rate='Kenya'`), both as `ss.Deaths`
        dur (any): the mean time to death (instead of `rate`)
        lifetable (`ss.lifetable`/dict): instead of a rate, a life table, as a death rate for each of its age bands, by each person's age; as agents, each person's age at death is drawn once from those rates, so they cannot be modified during a run (for that, give the rates by age: `rate=ss.by(age=...)`); in a compartmental run, which needs a stratification by age, it is a death rate for each age group of the model. A life table for each sex (`dict(female=..., male=...)`) or year (`{2000: ..., 2010: ...}`), or one with `rel_death`, is `ss.Deaths(lifetable=...)`, as agents
        rate_per (float): for the deaths of everyone, how many people the rate is per, e.g. 1000 for per 1,000; by default 1 (per person), with a warning if the rate is above 1 per year (see `ss.demographics.rate_per_of()`); not needed for a place
        rel_death (float): a multiplier on the death rate (e.g. on a place's rates)
        columns (dict): for a table, its column for each standard key, where they differ from the defaults (see `ss.Deaths`)
        name (str): the name of the transition (or of the `ss.Deaths` it makes)
        label (str): a human-readable name

    Examples:
        ```python
        ss.death(rate=ss.peryear(0.01)) # 10 deaths per 1,000 people a year
        ss.death(I, rate=ss.perday(0.002)) # Deaths of the infectious, in a disease
        ss.death(rate='Kenya') # Kenya's UN death rates by year, sex, and age (as ss.Deaths)
        ss.death(lifetable=ss.lifetable(ages=ages, deaths=dx)) # From a life table
        ```
    """
    check_kwargs(kwargs, 'ss.death()', ['state', 'rate', 'dur', 'lifetable', 'rate_per', 'rel_death', 'columns', 'name', 'label'], renamed=dict( # A fraction who die is a branch of the way out of a state, not a death rate
        p=f'ss.death() takes a rate (rate= or dur=), not p=. For a fraction of the people leaving a state who die, make it a branch of that exit, e.g. ss.Transition(I, {{R: None, ss.dead: {kwargs.get("p")}}}, dur=ss.days(10))',
        death_rate='ss.death() takes rate=, not death_rate= (which is the keyword of the class ss.Deaths)'))
    if (rate_per is not None or rel_death is not None or columns is not None) and (state is not None or dur is not None):
        errormsg = 'rate_per=, rel_death=, and columns= of ss.death() are for a death rate of everyone (rate= or lifetable=, with no state); a rate of deaths from a state, or a duration, is per person'
        raise ValueError(errormsg)
    table = isinstance(rate, (str, dict, pd.DataFrame, pd.Series))
    by_module = lifetable is not None and (isinstance(lifetable, dict) or rel_death is not None) # Life tables by sex or year, or scaled: as ss.Deaths reads them
    if table or by_module: # Death rates by year, sex, and age, which need each person's: as agents, by ss.Deaths
        if state is not None or dur is not None or (table and lifetable is not None):
            errormsg = f'ss.death(rate={rate if isinstance(rate, str) else "<table>"!r}) is the deaths of everyone, at rates by year, sex, and age (as ss.Deaths); it takes no state, dur=, or lifetable=' if table else 'ss.death(lifetable=) is the deaths of everyone, from a life table; it takes no state, rate=, or dur='
            raise ValueError(errormsg)
        kw = dict(death_rate=rate) if table else dict(lifetable=lifetable)
        return ss.Deaths(**kw, rate_per=rate_per, rel_death=sc.ifelse(rel_death, 1), columns=columns, **({} if name is None else dict(name=name)))
    if columns is not None:
        errormsg = f'columns= of ss.death() names the columns of a table of rates, but the rate is not a table: {rate!r}'
        raise ValueError(errormsg)
    if rate_per is not None and lifetable is not None:
        errormsg = 'rate_per= of ss.death() is for a crude death rate of everyone; a life table is per person'
        raise ValueError(errormsg)
    if lifetable is not None:
        if rate is not None or dur is not None or state is not None:
            errormsg = 'ss.death(lifetable=) is the deaths of everyone, from a life table; it takes no state, rate=, or dur='
            raise ValueError(errormsg)
        if not isinstance(lifetable, ss.lifetable):
            errormsg = f'lifetable= of ss.death() is an ss.lifetable(ages, deaths), not {type(lifetable).__name__}'
            raise TypeError(errormsg)
        out = Transition(None, dead, rate=par(ss.peryear(0.0), name=f'mortality_{name}' if name else 'mortality', doc='The death rate from the life table'), name=name, label=label)
        out.every_state = True
        out.lifetable = lifetable
        return out
    note = None
    if state is None: # The deaths of everyone, a crude death rate (a disease's deaths, from one state, can be faster)
        rate, note = ss.demographics.bare_rate(rate, 'rate of ss.death()', rate_per)
    if rel_death is not None:
        rate = scale_rate(rate, rel_death, 'rel_death of ss.death()')
    out = Transition(state, dead, rate=rate, dur=dur, name=name, label=label)
    out.rate_note = note
    out.every_state = state is None
    return out


def immigration(state=None, n=None, name=None, label=None, **kwargs):
    """
    People arriving from outside the population, e.g. `ss.immigration(S, n=ss.peryear(100))`: a number of people per unit time

    As agents they arrive at ages drawn from the population's age distribution rather than as newborns.
    For arrivals at a rate per person (or net migration of either sign), use `ss.migration(rate=)`.

    Args:
        state (State): the state people arrive in (default: the disease's first state; in `demographics=`, each disease's)
        n (any): the number arriving per unit time, e.g. `ss.peryear(100)`
        name (str): the name of the transition
        label (str): a human-readable name
    """
    check_kwargs(kwargs, 'ss.immigration()', ['state', 'n', 'name', 'label'], renamed=dict(
        rate='ss.immigration() takes n=, the number of people arriving per unit time (e.g. n=ss.peryear(100)), not rate=; for a rate per person, or net migration of either sign, use ss.migration(rate=...)'))
    out = Transition(outside, state, rate=n, name=name, label=label)
    out.migration = True
    out.state_given = state is not None
    return out


def migration(rate=None, rate_per=None, name=None):
    """
    Net migration of everyone, at a rate per person of either sign: arrivals less departures, as the UN gives it, e.g. `ss.migration(rate='Albania')`

    A positive rate is arrivals, in proportion to the population (as agents, at the population's ages: `ss.immigration()`);
    a negative one is departures (`ss.emigration()`). Both go in `ss.Sim(demographics=[...])`, and run under every solver.
    Since the rates are net, they say nothing about who migrates: as agents, those who leave are chosen at random.

    The rates are read as those of `ss.Births` and `ss.Deaths` are (see `ss.demographics.rate_per_of()`): a bare number is per
    year (whatever the sim's `unit=`), and a rate is per person unless `rate_per=` says otherwise (e.g. `rate_per=1000`), with a warning if it is above 1 per
    year (the median, for a time series) and `rate_per=` is not given. A place's UN rates are per 1,000, which is known.

    Args:
        rate (str/float/rate/timeseries): a place by name, for its UN crude net migration rates (by year, every ten years, linearly
            interpolated); a bare number per year or a typed rate (e.g. `-0.005` or `ss.peryear(-0.005)` per person, or `-5` with `rate_per=1000`),
            or a time series of either
        rate_per (float): how many people the rates are per, e.g. 1000 for per 1,000; by default 1 (per person)
        name (str): the name of the transitions (by default `immigration` and `emigration`)

    Returns:
        A list of the transitions: the arrivals, the departures, or both (if the rate changes sign)

    Examples:
        ```python
        ss.Sim(demographics=[ss.Births(birth_rate='Albania'), ss.Deaths(death_rate='Albania'), ss.migration(rate='Albania')])
        ss.Sim(demographics=[ss.birth(rate=0.02), ss.death(rate=0.01), ss.migration(rate=0.003)]) # 3 more people per 1,000 a year
        ss.migration(rate=-0.5, rate_per=1000) # 0.5 fewer per 1,000 a year
        ```
    """
    named = isinstance(rate, str)
    if named: # The UN's crude net migration rates, per 1,000 people a year
        data = ss.data.rates(rate, 'migration')
        rate = ss.timeseries(dict(zip(data.Time.values.tolist(), data.CNMR.values.tolist())), interpolation='linear')
        rate_per = ss.demographics.named_rate_per(rate_per, 1000, 'The UN net migration rates of a place')
    per_year = lambda v: float(v) if sc.isnumber(v) else v.to('year').value if isinstance(v, ss.Rate) and np.ndim(v.value) == 0 else None # A bare number is per year
    series = isinstance(rate, ss.timeseries)
    values = [per_year(v) for v in rate.values] if series else [per_year(rate)]
    if not len(values) or any(v is None for v in values):
        errormsg = f'ss.migration() takes a place by name, a bare number per year or a typed rate (e.g. -0.005 or ss.peryear(-0.005) per person, or -5 with rate_per=1000), or a time series of either; not {rate!r}'
        raise TypeError(errormsg)
    per = ss.demographics.rate_per_of(rate_per, values, 'rate of ss.migration()')
    values = [v/per for v in values]
    if series:
        make = lambda sign: ss.timeseries(rate.times, [ss.peryear(max(sign*v, 0.0)) for v in values], interpolation=rate.interpolation, period=rate.period) # The positive or negative part: linear between the times, the two still sum to the net rate
    else:
        make = lambda sign: ss.peryear(max(sign*values[0], 0.0))
    bare = not named and any(sc.isnumber(v) for v in sc.tolist(getattr(rate, 'values', rate)))
    note = f'the rate of ss.migration() is a bare number, so taken as per {"person" if per == 1 else f"{per:n} people"} per year' if bare else None
    out = []
    if max(values) > 0:
        arrive = immigration(n=make(1), name=f'{name}_in' if name else 'immigration')
        arrive.per_capita = True # Per person, so multiplied by the population (as ss.birth())
        out.append(arrive)
    if min(values) < 0:
        out.append(emigration(rate=make(-1), name=f'{name}_out' if name else 'emigration'))
    for tr in out:
        tr.rate_note = note
    return out


def emigration(state=None, rate=None, dur=None, rate_per=None, name=None, label=None):
    """
    People leaving the population, e.g. `ss.emigration(rate=ss.peryear(0.01))`

    As `ss.death()`, but as agents they are recorded as having left (`results.emigration`)
    rather than as having died.

    Args:
        state (State/list): the state people leave from, or several; if not given, every state that is people
        rate (any): the rate of leaving per person per unit time
        dur (any): the mean time until leaving (instead of `rate`)
        rate_per (float): with no state (everyone), how many people the rate is per, as for `ss.death()`; give `rate_per=1` for a rate above 1 per person per year, e.g. short stays: `ss.emigration(rate=ss.perday(0.25), rate_per=1)`
        name (str): the name of the transition
        label (str): a human-readable name
    """
    note = None
    if state is None and rate is not None: # Checked here, so that its messages name ss.emigration()
        rate, note = ss.demographics.bare_rate(rate, 'rate of ss.emigration()', rate_per)
        rate_per = 1 # Per person now
    out = death(state, rate=rate, dur=dur, rate_per=rate_per, name=name, label=label)
    out.rate_note = note
    out.migration = True # Leaving (ss.outside), not dying
    return out


class outcome(Nameable):
    """
    A reported quantity: a flow worked out from other flows, which moves nobody

    Args:
        source (Transition/outcome/list): a transition, one branch of one (`cin.to(CA)`), another outcome, or a weighted sum of them, e.g. `0.5 * infection`
        delay (any): the time from the source event to this one: a duration (the mean of an exponential, as any duration is) or a distribution (e.g. `ss.constant(ss.days(5))` for a fixed delay); to fit it, a parameter (`ss.par(ss.days(5), bounds=[1, 40])`) or a distribution with one (`ss.gamma(mean=ss.par(ss.days(5), bounds=[1, 40]), std=ss.days(3))`)
        dur (any): how long each event counted stays in the outcome (e.g. a hospital stay), as a duration or a distribution; if given, also produces `n_<name>`: the number currently in it
        likelihood (`ss.Dist`/func): optional likelihood, for calibration: a distribution, or a function `fn(observed, model)` returning the log-likelihood of each value (see `ss.fitting.logpdf()`)
        name (str): the name; if not given, taken from the keyword or the variable it is assigned to
        label (str): a human-readable name

    Examples:
        ```python
        cases = ss.outcome(0.5 * infection, delay=ss.days(5))
        hosp  = ss.outcome(0.05 * infection, delay=ss.days(7), dur=ss.days(10))
        ```

    Data reported by week (or any period) is compared with the outcome's total over each
    period automatically; to see the weekly series, use `res.cases.resample('week')`.
    """
    def __init__(self, source, delay=None, dur=None, likelihood=None, name=None, label=None, **kwargs):
        if kwargs:
            errormsg = f'ss.outcome() got unexpected keywords {sc.strjoin(kwargs)}; it takes source, delay, dur, likelihood, name, and label'
            raise TypeError(errormsg)
        self.source = source
        self.delay = delay
        self.dur = dur
        self.likelihood = likelihood
        self.name = name
        self.label = label
        return

    def __rmul__(self, other):
        """ A fraction of an outcome, e.g. 0.2 * hosp """
        return FlowSum([self]) * other
    __mul__ = __rmul__

    def __add__(self, other):
        return FlowSum([self]) + other

    def __repr__(self):
        return f'outcome({self.name})'

    @property
    def flows(self):
        """ The flows it is worked out from, each with its weight: (transition, outcome, or name; weight) """
        return FlowSum(sc.tolist(self.source)).items

    @property
    def weights(self):
        """ The weights of its sources that are expressions, e.g. the rho in rho * infection """
        return [weight for base,weight in self.flows if isinstance(weight, Expr)]

    def source_str(self):
        """ The flows it is worked out from, as text, e.g. "rho * infection" """
        def flow_str(base, weight):
            if isinstance(base, ss.internals.conditions.Event) and base.args[0] == 'to': # One branch, written as it is given
                kind, tr, dst = base.args
                name = f'{tr.name}.to({getattr(dst, "name", dst)})'
            else:
                name = flow_key(base)
            if isinstance(weight, BinOp) and is_one(weight.a): # From 1 * rho
                weight = weight.b
            if isinstance(weight, Expr):
                weight = format_expr(weight, exact=True)
            return name if sc.isnumber(weight) and weight == 1 else f'{weight} * {name}'
        return ' + '.join(flow_str(base, weight) for base,weight in self.flows)

    @property
    def likelihood_pars(self):
        """ The parameters of its likelihood: a distribution's, or none for a function or no likelihood """
        return self.likelihood.pars if isinstance(self.likelihood, ss.Dist) else {}


class Destination:
    """ The flow to one destination of a transition with several, e.g. `cin.X`: its name is `'cin.X'`, and it is used in outcomes and results as a transition is

    Args:
        tr (Transition): the transition
        state (State): the destination
    """
    def __init__(self, tr, state):
        self.tr = tr
        self.state = state
        return

    @property
    def name(self):
        return f'{self.tr.name}.{self.state}'

    @property
    def people(self):
        return self.tr.people

    def __mul__(self, other):
        return FlowSum([self]) * other
    __rmul__ = __mul__

    def __add__(self, other):
        return FlowSum([self]) + other
    __radd__ = __add__

    def __truediv__(self, other):
        return BinOp('/', Flow(self), Flow(other) if isinstance(other, (Transition, Destination)) else as_expr(other))

    def __repr__(self):
        return f'Destination({self.name})'


def flow_key(base):
    """ The name of a flow an outcome is counted from: a transition or outcome by its name, a name as given, and one branch of a transition (`tr.to(B)`) as its flow to that destination, `'<transition>.<state>'` """
    if isinstance(base, str):
        return base
    if isinstance(base, ss.internals.conditions.Event):
        kind, tr, dst = base.args
        if kind == 'to':
            dst = getattr(dst, 'name', dst)
            return f'{tr.name}.{dst}' if len(tr.dest) > 1 or tr.stays else tr.name # One destination, with nobody staying, is the whole transition
        elif kind == 'tr':
            return tr.name
    if isinstance(base, ss.internals.conditions.Cond): # E.g. 0.5*cin.to(CA), which is arithmetic on a condition
        errormsg = f'An outcome is counted from transitions, their branches (tr.to(B)), and other outcomes, not from the condition {base}; for a fraction of a branch, use an outcome of it, e.g. 0.5*ss.outcome(cin.to(CA))'
        raise TypeError(errormsg)
    return base.name


def by_route(rate):
    """ A rate, as one expression if it is a dict of a rate for each route with its own sources (see `route_rate()`); any other as it is """
    own = isinstance(rate, dict) and any(isinstance(leaf, State) for val in rate.values() if isinstance(val, Expr) for leaf in val.leaves)
    return route_rate(rate) if own else rate


def route_rate(rates):
    """
    A rate written for each route with its sources, e.g. `dict(random=b*(A + 0.5*B), prenatalnet=b2*(A + B))`, as a beta for each
    route for each source state: `{'random':b, 'prenatalnet':b2}*A + {'random':0.5*b, 'prenatalnet':b2}*B`
    """
    split = {route:linear(as_expr(val)) for route,val in rates.items()}
    if any(const is not None for const,terms in split.values()):
        errormsg = f'A rate for each route ({sc.strjoin(rates.keys())}) has to be a beta times the source states on every route, e.g. dict(random=b*(A + 0.5*B), prenatalnet=b2*A)'
        raise TypeError(errormsg)
    states = list(dict.fromkeys(state for const,terms in split.values() for state in terms))
    parts = [BinOp('*', par.inline({route:terms.get(state, 0.0) for route,(const,terms) in split.items()}), state) for state in states]
    return total(parts)


def as_dur(value):
    """ A dwell time as a parameter: an expression (e.g. of attributes, or a distribution times a factor) is held as one, as the other values in the slot are """
    if value is None:
        return None
    value = as_expr(value)
    return value if isinstance(value, par) else par.inline(value)


def check_values(sim):
    """
    Check the values of each declared model once its parameters are set (with `pars=`), before a run: a parameter that is not a number
    (NaN), or a negative factor of a rate or a dwell time (`-0.3*I`, `ss.days(-10)`), would otherwise give a wrong answer, different for each solver.
    Also called when a run fails on a value that is not finite, to name the likely cause (see `ss.Sim._check_finite()`)
    """
    for mod in sim.declared:
        for name,p in mod.graph.pars.items():
            if np.isnan(ss.internals.parameters.numbers_in(p, f'the parameter "{name}" of "{mod.name}"')).any():
                raise ValueError(f'the parameter "{name}" of "{mod.name}" is {value_str(p.raw)}, which is not a number; give it a value')
        for tr in mod.graph.transitions.values():
            for slot,word in [('rate', 'a rate'), ('dur', 'a dwell time')]:
                num, den = ss.internals.expressions.factors(getattr(tr, slot))
                if not all(isinstance(f, (par, State, ss.internals.expressions.Count)) for f in num + den): # A factor whose sign is unknown, e.g. -1*np.log(1 - p)
                    continue
                negative = [f for f in num + den if isinstance(f, par) and (ss.internals.parameters.numbers_in(f, f'the parameter "{f.name}" of "{mod.name}"') < 0).any()]
                if len(negative) % 2:
                    f = negative[0]
                    raise ValueError(f'the {slot} of the transition "{tr.name}" of "{mod.name}" has {f.name} = {value_str(f.raw)} as a factor, which is negative; {word} must be >= 0')
    return


def is_declaration(obj):
    """ Whether something given to a sim is a piece of a model to build a disease from (a transition, an outcome, or a sum of them), rather than a module; a module that is declared is one with a graph, whichever way it was written """
    return isinstance(obj, (Transition, outcome, FlowSum))


class FlowSum:
    """ A weighted sum of flows (transitions and outcomes), or a fraction of one, used as the source of an outcome: 0.1*mild + 0.5*severe, or 0.5*infection

    Args:
        items (list): the flows and their weights
    """
    def __init__(self, items):
        self.items = [] # Each flow, with its weight
        for item in items:
            self.items += item.items if isinstance(item, FlowSum) else [item if isinstance(item, tuple) else (item, 1)]
        return

    def __add__(self, other):
        return FlowSum(self.items + [other])
    __radd__ = __add__

    def __mul__(self, other):
        return FlowSum([(base, weight*other if sc.isnumber(weight) and sc.isnumber(other) else BinOp('*', weight, other)) for base,weight in self.items])
    __rmul__ = __mul__

    def __truediv__(self, other):
        """ Divided by something, in a result, e.g. 1e5*cancer/N """
        flows = [BinOp('*', weight, Flow(base)) for base,weight in self.items]
        return BinOp('/', total(flows), Flow(other) if isinstance(other, (Transition, Destination)) else as_expr(other))

    def __repr__(self):
        return f'FlowSum({self.items})'


#%% Dwell times

def scaled_dist(expr):
    """
    A dwell time written as a distribution times a factor (e.g. `dur_cin*ramp`, or `ss.lognormal(...)*(1 - sev)`), as
    (the parameter holding the distribution, the factor); or None. A product with one distribution, which may be divided
    by something that is not one; each draw is scaled by the factor, so the distribution keeps its shape
    """
    def split(e):
        if isinstance(e, par) and isinstance(e.raw, ss.Dist):
            return e, None # None: a factor of 1
        if isinstance(e, BinOp) and e.op == '*':
            for d,other in [(e.a, e.b), (e.b, e.a)]:
                found = split(d)
                if found is not None and not dists_in(other):
                    return found[0], other if found[1] is None else BinOp('*', found[1], other)
        if isinstance(e, BinOp) and e.op == '/':
            found = split(e.a)
            if found is not None and not dists_in(e.b):
                return found[0], BinOp('/', 1 if found[1] is None else found[1], e.b)
        return None
    out = split(expr) if isinstance(expr, BinOp) else None
    return out if out is not None and out[1] is not None else None


def dwell_cdf(dist, convert):
    """
    The cumulative distribution function of a distribution of durations, in the sim's unit, as a function of an array of times;
    None for a distribution it is not known for (whose dwell time `ss.solvers.ode(dwells='exact')` then takes as Erlang stages)

    Args:
        dist (`ss.Dist`): the distribution
        convert (func): converts a parameter of the distribution to a number in the sim's unit
    """
    import scipy.stats as sps
    pars = numeric_pars(dist, convert)
    name = type(dist).__name__
    if any(callable(val) for val in pars.values()):
        return None
    elif name == 'expon':
        return sps.expon(scale=pars['mean']).cdf
    elif name == 'gamma':
        return sps.gamma(a=pars['shape'], scale=pars['scale'], loc=pars.get('loc', 0)).cdf
    elif name == 'weibull':
        return sps.weibull_min(c=pars['shape'], scale=pars['scale'], loc=pars.get('loc', 0)).cdf
    elif name == 'lognormal':
        log_mean, log_std = (pars['log_mean'], pars['log_std']) if dist.log_form else ss.lognormal.log_moments(pars['mean'], pars['std'])
        return sps.lognorm(s=log_std, scale=np.exp(log_mean)).cdf
    elif name == 'normal':
        return sps.norm(loc=pars['mean'], scale=pars['std']).cdf
    elif name == 'constant':
        return lambda x: (np.asarray(x) >= pars['value']).astype(float)
    elif name == 'uniform':
        return sps.uniform(loc=pars['low'], scale=pars['high'] - pars['low']).cdf
    elif name == 'choice': # A step for each value, e.g. a whole number of days
        a = np.asarray(pars['a'], dtype=float)
        a = np.arange(a) if a.ndim == 0 else a
        p = np.full(len(a), 1/len(a)) if pars.get('p') is None else np.asarray(pars['p'], dtype=float)/np.sum(pars['p'])
        order = np.argsort(a)
        a, F = a[order], np.cumsum(p[order])
        return lambda x: np.concatenate([[0.0], F])[np.searchsorted(a, np.asarray(x), side='right')]
    return None


def dwell_stats(dist, convert):
    """
    The mean and standard deviation of a distribution of durations, in the sim's unit

    Args:
        dist (`ss.Dist`): the distribution
        convert (func): converts a parameter of the distribution to a number in the sim's unit
    """
    pars = numeric_pars(dist, convert)
    name = type(dist).__name__
    if any(callable(val) for val in pars.values()): # A function of the agents: known only per agent, when it is drawn
        return np.nan, np.nan
    elif name == 'by_family': # For one group (see ss.internals.dists.by_family), whose parts are plain numbers by now
        return dwell_stats(pars['parts'][int(pars['group'])], lambda val: val)
    elif name == 'expon':
        mean = std = pars['mean']
    elif name == 'gamma' and 'mean' in pars: # Given by its mean and standard deviation as parameters (see ss.gamma)
        mean, std = pars['mean'], pars['std']
    elif name == 'gamma':
        mean = pars['shape']*pars['scale'] + pars.get('loc', 0)
        std = np.sqrt(pars['shape'])*pars['scale']
    elif name == 'weibull':
        g1 = math.gamma(1 + 1/pars['shape'])
        g2 = math.gamma(1 + 2/pars['shape'])
        mean = pars['scale']*g1 + pars.get('loc', 0)
        std = pars['scale']*np.sqrt(g2 - g1**2)
    elif name == 'lognormal' and dist.log_form:
        s2 = pars['log_std']**2
        mean = np.exp(pars['log_mean'] + s2/2)
        std = mean*np.sqrt(np.expm1(s2))
    elif name in ['lognormal', 'normal']:
        mean = pars['mean']
        std = pars['std']
    elif name == 'constant':
        mean = pars['value']
        std = 0.0
    elif name == 'uniform':
        mean = (pars['low'] + pars['high'])/2
        std = (pars['high'] - pars['low'])/np.sqrt(12)
    else: # Fall back to sampling
        rvs = numeric_dist(dist, convert).init(force=True).rvs(10_000)
        mean, std = rvs.mean(), rvs.std()
    return float(mean), float(std)


def numeric_pars(dist, convert, per_agent=None):
    """
    The parameters of a distribution as plain numbers in the sim's unit; shape parameters are left alone

    A function is called by the distribution, for the agents drawn for; a value for each group (`ss.by`) becomes
    such a function, made by `per_agent`.
    """
    shape_pars = ['a', 'shape', 'n', 'p', 'dtype']
    unitless = [key for key in dist.pars if dist.unit is not None and key in (dist.unitless_pars or ()) and key not in shape_pars] # e.g. the log_mean of ss.lognormal(), which is of the log of the value, so is not converted as if it were a duration
    if unitless:
        if not hasattr(dist, 'scaled_pars'):
            errormsg = f'The parameter "{unitless[0]}" of {dist} has no unit, so unit= cannot convert it; give the distribution with no unit, times a unit, e.g. dur=ss.{type(dist).__name__}(...)*ss.days(1)'
            raise ValueError(errormsg)
        bare = type(dist)(**dist.pars) # Its numbers as they are, then its draws scaled from its unit to the sim's
        return dist.scaled_pars(numeric_pars(bare, convert, per_agent), float(convert(dist.unit(1))))
    pars = dict()
    for key,val in dist.pars.items():
        if isinstance(val, Expr) and all(isinstance(leaf, par) for leaf in val.leaves): # A named parameter, e.g. ss.bernoulli(ss.par(0.6, name='sero')), or an expression of them (scale=1/k): its current value, which the sim's pars= or a calibration sets
            val = ss.internals.parameters.const_value(val)
        if isinstance(val, by):
            if per_agent is None:
                errormsg = f'The parameter "{key}" of {dist} has a value for each group ({val}), so has no single value here'
                raise ValueError(errormsg)
            unit = dist.unit if key not in shape_pars else None
            pars[key] = per_agent(val if unit is None else val.map(lambda v: unit(v) if sc.isnumber(v) else v))
        elif key == 'a' and isinstance(dist, ss.choice) and dist.unit is not None and not isinstance(val, ss.TimePar) and np.issubdtype(np.asarray(val).dtype, np.number): # The values a choice is drawn from, e.g. durations in weeks
            pars[key] = np.asarray(convert(dist.unit(np.asarray(val, dtype=float))), dtype=float)
        elif key in shape_pars and not isinstance(val, ss.TimePar):
            pars[key] = val
        elif key == 'parts' and isinstance(dist, ss.internals.dists.by_family): # A distribution for each group, each with plain numbers
            pars[key] = [numeric_dist(part, convert) for part in val]
        elif callable(val) and not isinstance(val, (ss.TimePar, ss.Dist)): # A function of the agents (as agents only), e.g. lambda self, sim, uids: sim.people.age[uids]/10, whose values are converted as they are drawn
            pars[key] = converted_func(val, dist.unit, convert)
        elif isinstance(val, ss.internals.conditions.Cond) or (isinstance(val, Expr) and not isinstance(val, par)): # A property of people, or an expression of them, e.g. mean=2*ss.person.age: read for each agent as it is drawn (as agents only)
            pars[key] = converted_func(person_func(as_expr(val)), dist.unit, convert)
        else:
            if dist.unit is not None and sc.isnumber(val):
                val = dist.unit(val)
            pars[key] = convert(val)
    return pars


def converted_func(func, unit, convert):
    """ A function parameter of a distribution whose values are converted to the sim's unit, called as the original is (see `ss.Dist`) """
    def wrapped(*args):
        out = func(*args)
        return convert(unit(out) if unit is not None else out)
    wrapped.__signature__ = inspect.signature(func) # The distribution passes arguments by their names
    return wrapped


def person_func(expr):
    """ An expression of people's properties as a function of the agents, as a distribution's parameter takes one """
    def func(module, sim, uids):
        if not sim.people.initialized: # Tried when the distribution is made, before there are people
            return np.ones(len(uids))
        return module.engine.eval_for(expr, uids)
    func.__name__ = format_expr(expr)
    return func


def numeric_dist(dist, convert, per_agent=None):
    """ A copy of a distribution with its parameters as plain numbers in the sim's unit, so it samples durations in that unit """
    if isinstance(dist, ss.histogram): # Its values and bins are not parameters
        values, bins, density = dist.hist
        bins = bins if dist.unit is None else np.asarray(convert(dist.unit(np.asarray(bins, dtype=float))), dtype=float)
        return ss.histogram(values=values, bins=bins, density=density)
    pars = numeric_pars(dist, convert, per_agent)
    if type(dist) is ss.Dist: # A SciPy distribution given as ss.Dist(dist=...), which its parameters alone don't rebuild
        return ss.Dist(dist=dist.dist, distname=dist.distname, **pars)
    return type(dist)(**pars)


def varying_pars(dist):
    """ The parameters of a distribution that differ between people: values by group (`ss.by`, also as a named parameter, `ss.par(ss.by(...))`), and functions """
    raw = {key:val.raw if isinstance(val, par) else val for key,val in dist.pars.items()}
    return {key:val for key,val in raw.items() if isinstance(val, by) or (callable(val) and not isinstance(val, (type, ss.Dist, ss.TimePar)))}


def by_dist(raw):
    """ A value for each group that is a distribution (`ss.by(sex=[ss.lognormal(...), ss.lognormal(...)])`) as one distribution with values for each group as its parameters """
    if not (isinstance(raw, by) and raw.items and all(isinstance(v, ss.Dist) for v in raw.items)):
        return raw
    dists = raw.items
    if raw.dim is None:
        raise ss.CapabilityError(f'{raw} has distributions by several dimensions, which is not supported yet; give one family with its parameters by level instead, e.g. ss.lognormal(mean=ss.by(age=[...], sex=[...]), std=...)')
    unit = lambda d,v: d.unit(v) if (d.unit is not None and sc.isnumber(v)) else v
    given = raw.given.get(raw.dim)
    index = {k:i for i,k in enumerate(given)} if isinstance(given, dict) else list(range(len(dists))) # Each group's distribution, by its place in the list
    if len({type(d) for d in dists}) > 1 or type(dists[0]) in [ss.Dist, ss.histogram]: # Of several families, SciPy's, or histograms (whose values and bins are not parameters): each drawn as it is, see ss.internals.dists.by_family
        return ss.internals.dists.by_family(list(given.values()) if isinstance(given, dict) else dists, by(**{raw.dim:index}))
    if isinstance(given, dict): # By name, e.g. ss.by(sex=dict(female=..., male=...)), which is read from each person
        pars = {key:by(**{raw.dim:{k:unit(d, d.pars[key]) for k,d in given.items()}}) for key in dists[0].pars.keys()}
    else:
        pars = {key:by(**{raw.dim:[unit(d, d.pars[key]) for d in dists]}) for key in dists[0].pars.keys()}
    return type(dists[0])(**pars)


max_stages = 50 # The most Erlang stages a dwell time that is not exactly Erlang is approximated by


def exact_stages(dist):
    """
    The number of Erlang stages a dwell time is exactly: the shape of a gamma distribution, if it is a whole number; else None. A shape
    worked out from a mean and standard deviation (`ss.gamma(mean=, std=)`) is exact only up to `max_stages`, since a whole number above
    it is chance (e.g. a std of 0.5 days on a mean of 7, 196 stages), and many stages slow a run; a shape given as such is always exact
    """
    shape = dist.pars.get('shape')
    if not (isinstance(dist, ss.gamma) and sc.isnumber(shape) and shape == int(shape)):
        return None
    elif shape > max_stages and dist.given is not None and dist.given[0] == 'gamma': # Given by mean and std: limited as any other, with a note (see erlang_stages())
        return None
    return int(shape)


def erlang_stages(mean, std, max_stages=max_stages):
    """ The number of Erlang stages that best matches a mean and standard deviation: k = round((mean/std)²), at least 1 """
    if std <= 0:
        return max_stages
    return int(np.clip(round((mean/std)**2), 1, max_stages))


def class_members(cls):
    """ Collect the states, transitions, parameters, outcomes, results, and modifiers declared in a class body, in definition order; an expression whose name starts with an underscore is a private intermediate, used by the others but not a member """
    members = dict()
    for base in reversed(cls.__mro__):
        for key,val in base.__dict__.items():
            declared = isinstance(val, (Expr, Transition, outcome, FlowSum, ss.modify)) # Including results that are sums or ratios of states, attributes, and modifiers
            if declared and key.startswith('_'): # A private intermediate (e.g. _h = g*(1 - np.exp(-C*I.frac))), which its transitions use but which is not a result or an attribute
                if isinstance(val, Expr) and not isinstance(val, (State, ss.internals.expressions.par, ss.internals.expressions.attr)):
                    members.pop(key, None)
                    continue
                errormsg = (f'{cls.__name__} declares "{key}", a {type(val).__name__}, with a leading underscore, which marks a private intermediate expression; '
                            f'a state, parameter, attribute, transition, outcome, or modifier is part of the model, and each instance needs its own: remove the underscore')
                raise ValueError(errormsg)
            if declared:
                members[key] = val
            elif key in members: # Rebound to something else in a subclass
                del members[key]
    return members

