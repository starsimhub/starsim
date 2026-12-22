"""
Dimensions: how a model is divided into groups by the properties of people (age, sex, place, ...)

A stratification is declared once and read by every module and solver, as levels held by each agent or as groups of compartments.

Used with: agents and compartments; declared and coded modules
"""
import numpy as np
import sciris as sc
import starsim as ss
from .expressions import as_expr, did_you_mean
from .parameters import by
from ..geo import geography, gravity, radiation, Mobility
from .transitions import level_pair, parse_increment

__all__ = ['Strat', 'Transfer', 'transfer', 'levels', 'Groups']


def delivery_moves(mod, attr='move'):
    """ A delivery's move= or increment= ({dim: level or step}), or {} for any other module (e.g. a declared module given as an intervention, whose move() is a method) """
    return (getattr(mod, attr) or {}) if isinstance(mod, ss.Event) else {}


def delivery_dims(mod):
    """ The dimensions a delivery moves people along, by move= or increment= """
    return list(delivery_moves(mod)) + list(delivery_moves(mod, 'increment'))


female_labels = ['female', 'females', 'f', 'women', 'woman'] # The labels of the level for women of a dimension called sex (see Strat, and ss.by.position_plan())


def level_dtype(n):
    """ The integers that levels or groups are kept as, n of them: 16-bit if they fit, to save memory """
    return np.int16 if n < 2**15 else np.int32


#%% Stratifications

class Strat:
    """
    One stratification: a property of people, and the levels it is split into

    Args:
        name (str): the dimension, e.g. 'age'
        levels (list/dict): bin edges (for a continuous property such as age) or labels; or a dict of the fraction of the population in each, e.g. `{0: 0.3, 15: 0.6, 65: 0.1}`
        fractions (list): the fraction of the population in each level (if not given: from an `ss.geo.geography`'s populations; for age groups, the world's ages; for a boolean dimension, everyone at the first level; otherwise equal)
        adjust (dict): multipliers on named transitions, one per level: on its rate (a duration is divided), or on its probability for a branch chosen with p=
        kind (str): 'age', 'space', or 'plain'; if not given, 'space' for an `ss.geo.geography` or with `mobility=`, 'age' for a dimension called age, and otherwise 'plain'
            (a strain dimension, kind 'strain', is made by `ss.Strains`: see `strains`)
        states (list): the names of the states it applies to (default: every state that is people)
        who (Cond/dict): the groups it applies to: a condition on other dimensions, e.g. `ss.person.female` or `ss.person.age >= 15` (see `ss.levels()`), or a dict of a dimension and the positions or labels of its levels; people in other groups have no level of it (default: every group)
        mobility (gravity/radiation/Mobility/register/array): for a spatial stratification, the movement between its levels
    """
    strains = None # For a strain dimension: the ss.Strains it is made from

    # Set from outside, for some stratifications only (None otherwise)
    dim = None # Its position among the dimensions of the sim's groups: set by Groups.init()
    owner = None # The name of the module whose stratification it is, if part of the scenario (an intervention's) or of a transfer's stages, not of the model
    stages_of = None # For the Erlang stages of a transfer: (module name, transfer name); see transfer_stages()
    dwell = None # For the stages of a transfer: the dwell time they match (see transfer_stages())
    sim_coords = None # The level of each group in each dimension, so a result can look up which group is which: set by Groups.init()
    fractions_from = None # 'people' if its split is taken from the people (a named population, or the ages given): set by Groups.init()
    base = None # For a strain dimension with sets of strains: the levels of a single strain (see init_carriage())
    adds = None # For a strain dimension with sets of strains: the level reached by adding a strain to each level (see init_carriage())

    def __init__(self, name, levels, fractions=None, adjust=None, kind=None, states=None, who=None, mobility=None):
        self.name = name
        self.geo = levels if isinstance(levels, geography) else None
        self.kind = kind or ('space' if (self.geo is not None or mobility is not None) else 'age' if name == 'age' else 'plain')
        self.guessed = sc.obj()
        self.states = states
        if who is not None and self.kind in ['space', 'strain']:
            errormsg = f'who= is for a property of people such as age or risk, but "{name}" is of kind "{self.kind}"; a {"place" if self.kind == "space" else "strain"} is one that everyone (or every infection) has'
            raise ValueError(errormsg)
        self.who_given = None if who is None else ', '.join(f'{k}={sc.strjoin(sc.tolist(v))}' for k,v in who.items()) if isinstance(who, dict) else repr(who) # As given, for what the sim says
        self.who = who_dims(who, name) if who is not None else None
        if self.geo is not None:
            levels = self.geo.names
            if fractions is None and self.geo.populations is not None:
                fractions = self.geo.populations/self.geo.populations.sum()
        if isinstance(levels, dict): # Each level with its fraction, e.g. age={0: 0.3, 15: 0.6, 65: 0.1}
            if fractions is not None:
                errormsg = f'"{name}" was given the fraction in each level twice, as a dict and as fractions=; give one'
                raise ValueError(errormsg)
            levels, fractions = list(levels.keys()), list(levels.values())
        if isinstance(mobility, (list, tuple)) and any(isinstance(m, (Mobility, gravity, radiation)) for m in mobility):
            errormsg = (f'mobility= takes one movement for "{name}", not {len(mobility)}; add those of one kind (ss.geo.Mobility(M1 + M2)), and give migration as a transfer, e.g. sir.stratify({name}=ss.levels(towns, mobility=ss.geo.Mobility(C)), a_to_b=ss.transfer(dict({name}=("A", "B")), rate=ss.peryear(0.01)))')
            raise TypeError(errormsg)
        if mobility is not None and not isinstance(mobility, Mobility): # A movement model, or a matrix on its own, which is commuting
            given = getattr(mobility, 'kind', None)
            mobility = Mobility.from_model(mobility) if isinstance(mobility, (gravity, radiation)) else Mobility(matrix=mobility)
            if given is None:
                self.guessed['mobility'] = 'commuting, since kind= was not given'
        if mobility is not None and mobility.guessed:
            self.guessed['mobility'] = sc.strjoin([self.guessed['mobility'], mobility.guessed]) if 'mobility' in self.guessed else mobility.guessed
        if mobility is not None and self.kind != 'space':
            errormsg = f'mobility= is for a spatial stratification, but "{name}" is of kind "{self.kind}"; pass kind="space" if it is a place'
            raise ValueError(errormsg)
        self.mobility = mobility
        levels = [ss.years(v).value if isinstance(v, ss.TimePar) else v for v in levels] # Ages given as durations (e.g. ss.weeks(6)) are edges in years, as people's ages are
        numeric = all(sc.isnumber(v) and not isinstance(v, bool) for v in levels)
        self.edges = None
        if numeric: # Bin edges; the last bin is open-ended
            self.edges = np.array(levels, dtype=float)
            if not np.all(np.diff(self.edges) > 0):
                errormsg = f'the levels of "{name}", {levels}, are the lower edges of its groups, so must increase, e.g. {sorted(set(levels))}'
                raise ValueError(errormsg)
            ends = list(levels[1:]) + [None]
            self.labels = [f'{lo:n}+' if hi is None else f'{lo:n}' if hi - lo <= 1 else f'{lo:n}-{hi-1:n}' for lo,hi in zip(levels, ends)] # e.g. 0, 1-4, 5+
        else:
            self.labels = levels
        self.n = len(self.labels)
        self.female = None # For a dimension called sex, which is people.female: the position of the level for women
        if name == 'sex' and kind is None: # kind= says it is something else, e.g. a place
            women = [i for i,label in enumerate(self.labels) if str(label).lower() in female_labels]
            if self.n != 2 or len(women) != 1:
                errormsg = f'A dimension called "sex" is people.female, so it has two levels, one of them "female" (e.g. sex=["female", "male"]), not {sc.strjoin(self.labels)}; give another name for any other property'
                raise ValueError(errormsg)
            self.female = women[0]
        self.carries = None # For a strain with levels for people who carry several strains at once ('A+B'): see init_carriage()
        self.carried = None # For a strain: the states people carry it in as an infection, so a new infection adds to it (see ss.Strains._carriers()); in its other states (e.g. R, for its protection), a new infection replaces it
        if self.kind == 'age' and self.edges is None and kind is None: # Age groups given as labels have no ages, so nobody ages between them
            self.kind = 'plain'
            self.guessed['kind'] = 'plain, since the age groups are labels and not ages'
        self.like_places = kind is None and self.kind == 'plain' and name in place_names # Named as places, but given only names: see Groups.init()
        if self.like_places:
            self.guessed['kind'] = 'plain (groups that mix as one population), since it was given only names'
        self.adjust = sc.obj()
        for key,vals in (adjust or {}).items():
            vals = np.array(vals, dtype=float)
            if len(vals) != self.n:
                raise ValueError(f'the adjustment of "{key}" has {len(vals)} values, but "{name}" has {self.n} levels ({sc.strjoin(self.labels)}).')
            if np.any(vals < 0):
                raise ValueError(f'the adjustment of "{key}" by "{name}" has a negative multiplier ({vals}).')
            self.adjust[key] = vals
        self.joint = None # Fractions over several dimensions at once, as an ss.by; resolved by the sim
        self.cond = None # For a dimension of some states only, fractions given the levels of other dimensions: their positions, and the fraction in each level of this one (summing to 1 over it)
        if isinstance(fractions, by):
            self.joint = fractions
            fractions = None
        self.fractions_given = fractions is not None or self.joint is not None
        if fractions is not None:
            pars = [val for val in sc.tolist(fractions) if isinstance(val, ss.internals.expressions.Expr)]
            if pars:
                errormsg = f'the split of "{name}" is laid out when the sim is built, so it is numbers, not parameters ({pars[0]!r}); for another split, build the sim with it (e.g. from a function that makes the sim). To go on from where a run got to, pause it with sim.run(until=) and continue it'
                raise TypeError(errormsg)
            fractions = np.array(fractions, dtype=float)
            if len(fractions) != self.n:
                raise ValueError(f'the fractions of "{name}" have {len(fractions)} entries, but it has {self.n} levels ({sc.strjoin(self.labels)}).')
            if not np.isclose(fractions.sum(), 1):
                self.guessed['fractions'] = f'normalized, since it summed to {fractions.sum():n}'
                fractions = fractions/fractions.sum()
        elif self.kind == 'age' and self.edges is not None: # As the people of a declared model, unless the sim has a named population
            world = ss.data.world
            fractions = ss.data.age_split(self.edges, world.ages, world.counts)
            self.guessed['fractions'] = world.guess
        elif all(isinstance(v, (bool, np.bool_)) for v in self.labels): # e.g. vaccinated=[False, True]
            fractions = self.first()
            self.guessed['fractions'] = f'everyone at {self.labels[0]}, the first level'
        else:
            fractions = np.ones(self.n)/self.n
            self.guessed['fractions'] = 'equal across levels'
        self.fractions = fractions
        return

    def worth(self):
        """ The value of the property for each level, as a compartmental run takes it in an expression: the lower edge for whole numbers (a counter), and otherwise the middle of the bin """
        if self.edges is not None and np.allclose(self.edges, np.round(self.edges)):
            return self.edges.copy()
        return self.mids

    def first(self):
        """ A split with everyone at the first level """
        out = np.zeros(self.n)
        out[0] = 1
        return out

    def init_carriage(self, strains):
        """
        For a strain dimension whose levels are sets of strains carried at once ('A+B', from `ss.Strains(max_strains=)`): which strains each level carries, and where carrying one more leads

        The first levels are the strains alone. Someone who carries several strains passes on one of them
        (see `ss.Strains(transmit=)`), and someone infected with a strain they do not carry moves to the
        level that adds it (once full, the level that replaces the oldest: see `ss.Strains._adds()`).
        """
        n = len(strains.names)
        self.base = np.arange(n) # The levels of a single strain
        self.carries = np.zeros((self.n, self.n), dtype=bool) # carries[l, j]: people at level l carry strain j
        for l,s in enumerate(strains.sets):
            self.carries[l, list(s)] = True
        self.adds = strains._adds() # adds[l, j]: the level of people at level l once infected with strain j as well (l itself if they carry it already)
        return

    def __repr__(self):
        return f'Strat({self.name}: {sc.strjoin(self.labels)})'

    def draw(self, sim, uids, rvs):
        """ A level for each of some agents, from uniform random numbers: in proportion to the split, or to its row for each agent's levels of the other dimensions """
        if self.cond is None:
            return np.minimum(np.searchsorted(np.cumsum(self.fractions), rvs, side='right'), self.n - 1)
        coords = sim.groups.group_coords[sim.groups.group_raw()[uids]]
        cdf = np.cumsum(np.stack([self.fracs(coords, np.full(len(uids), level)) for level in range(self.n)], axis=1), axis=1)
        return np.minimum((cdf <= rvs[:, None]).sum(axis=1), self.n - 1)

    def fracs(self, coords, levels=None):
        """
        The fraction of each group in its level of this dimension (or in `levels`, if given): from the split, or, for a split given the levels of other dimensions, from the row of that split for the group

        Args:
            coords (array): the level of each group in every dimension of the sim, by row
            levels (array): the levels of this dimension to give the fraction of (by default, each group's own)
        """
        d = self.dim
        levels = coords[:, d] if levels is None else levels
        if self.cond is None:
            return self.fractions[levels]
        ds, grid = self.cond
        return grid[tuple(levels if dd == d else coords[:, dd] for dd in ds)]

    @property
    def attr(self):
        """ The name of the property of people that holds each agent's level; a dimension with labels that is named like something people already have (age) is kept apart from it """
        return f'{self.name}_group' if (self.name == 'age' and self.edges is None) else self.name

    def value(self, index):
        """ The value people hold for a level, given its position: the level's lower edge for a numeric dimension (people hold values, which are binned into levels), the position itself otherwise """
        if self.edges is None:
            return index
        return self.edges[np.asarray(index, dtype=int)]

    def moved(self, vals, level):
        """ As agents: the values of people moved along this dimension: to a level (its position), up a counter (`('+', k)`), or from each level to another (`('map', levels)`, a change of strains) """
        if isinstance(level, tuple):
            op, x = level
            if op == 'map':
                return self.target(level)[np.asarray(vals, dtype=int)]
            return self.add(vals, x)
        return self.value(level)

    def target(self, level):
        """ Where people at each level go when moved along this dimension: as `moved()`, a level for each level """
        if isinstance(level, tuple):
            op, x = level
            if op == 'map': # Those at a level it does not apply to stay
                return np.where(np.asarray(x) >= 0, x, np.arange(self.n))
            return self.shifted(x)
        return np.full(self.n, level)

    def move_level(self, level):
        """ A level that people are moved to, as given in `move=`: its position """
        return self.index(level)

    def level_of(self, raw):
        """ The level of each of some values of the property, as 16-bit integers if they fit, to save memory """
        levels = np.clip(np.digitize(raw, self.edges) - 1, 0, self.n - 1) if self.edges is not None else ss.solvers.numba.passes.levels(raw)
        return levels.astype(level_dtype(self.n), copy=False)

    def people_arr(self):
        """ The property of people that holds each agent's level, when they do not have it already: for a dimension with labels, the level itself, as 16-bit integers (so with one dimension it is also the group: see `Groups.group_raw()`); for a binned one, floats """
        if self.edges is None:
            return ss.Arr(self.attr, dtype=level_dtype(self.n), default=0, nan=-1, label=self.name)
        return ss.FloatArr(self.attr, default=0, label=self.name)

    @property
    def mids(self):
        """ The middle of each bin, for a binned property """
        if self.edges is None:
            return np.arange(self.n, dtype=float)
        ends = np.append(self.edges[1:], max(100, self.edges[-1] + 10) if self.kind == 'age' else self.edges[-1] + 1)
        return (self.edges + ends)/2

    def shifted(self, k):
        """ For a counter (`increment=`): the level that people at each level reach when it goes up by k (or down, for k < 0), staying in the last (open-ended) level or the first """
        if self.edges is None:
            return np.clip(np.arange(self.n) + k, 0, self.n - 1)
        return np.clip(np.digitize(self.edges + k, self.edges) - 1, 0, self.n - 1)

    def add(self, vals, k):
        """ As agents: the values of a counter after it goes up by k: a value past the last edge stays in the last level, and none goes below the first """
        if self.edges is None: # The property is the level
            return np.clip(vals + k, 0, self.n - 1)
        return np.maximum(vals + k, self.edges[0])

    def index(self, level):
        """ The position of a level, given by its label; or by a number: its lower edge, if the levels are numbers (`age=15`), else its position """
        if isinstance(level, str) or isinstance(level, bool) or level in self.labels:
            if level not in self.labels:
                errormsg = f'"{level}" is not a level of "{self.name}"; the levels are {sc.strjoin(self.labels)}'
                raise KeyError(errormsg)
            return self.labels.index(level)
        if self.edges is not None:
            found = np.flatnonzero(np.isclose(self.edges, level))
            if not len(found): # Within a level, or a position: which was meant is not known
                errormsg = f'{level} is not the lower edge of a level of "{self.name}", which start at {sc.strjoin([f"{edge:n}" for edge in self.edges])}; a level is given by its lower edge or its label ({sc.strjoin(self.labels)})'
                raise IndexError(errormsg)
            return int(found[0])
        if level != int(level) or not 0 <= level < self.n: # Not a position, so it would select no one
            errormsg = f'{level} is not the position of a level of "{self.name}", from 0 to {self.n - 1}; its levels are {sc.strjoin(self.labels)}, which can also be given by label'
            raise IndexError(errormsg)
        return int(level)

    def same_levels(self, other):
        return list(self.labels) == list(other.labels)

    def same_as(self, other):
        """ Whether another stratification is this one given again: the same levels, kind, split, adjustments, and states """
        same = self.same_levels(other) and self.kind == other.kind and self.states == other.states and repr(self.who) == repr(other.who)
        same = same and np.allclose(self.fractions, other.fractions) and list(self.adjust.keys()) == list(other.adjust.keys())
        return same and all(np.allclose(self.adjust[key], other.adjust[key]) for key in self.adjust)


class Transfer:
    """
    Movement between the levels of a stratification, without a change of disease state: see `ss.transfer()`, which makes it

    It exists so that movement such as aging or moving between risk groups is declared beside the disease, not as one transition per state.
    """
    def __init__(self, move=None, rate=None, dur=None, p=None, states=None, name=None, label=None, increment=None):
        increment = parse_increment(increment, 'ss.transfer()')
        move = dict(move or {})
        if len(move) + len(increment or {}) != 1:
            errormsg = f'ss.transfer() takes one dimension, e.g. ss.transfer(dict(risk=("low", "high")), rate=0.1) or ss.transfer(increment="doses", rate=0.1), not {list(move.keys()) + list(increment or {})}'
            raise ValueError(errormsg)
        if (rate is None) == (dur is None):
            errormsg = 'ss.transfer() takes exactly one of rate= or dur='
            raise ValueError(errormsg)
        self.increment = None # For a counter: the amount people move up it
        if increment:
            self.dim, self.increment = list(increment.items())[0]
            target = None
        else:
            self.dim, target = list(move.items())[0]
        src, self.dst = level_pair(target, 'ss.transfer()') # From a level, or from every other level
        if src is not None and len(src) != 1:
            errormsg = f'ss.transfer() moves people from one level (or from every other level, if only the level they move to is given), not from {src}; give one transfer for each'
            raise ValueError(errormsg)
        self.src = None if src is None else src[0]
        self.dsts = self.dst if isinstance(self.dst, list) else [self.dst] # The levels it moves people to
        if len(self.dsts) > 1 and self.src is None:
            errormsg = f'A transfer to one of several levels names the level people move from, as a pair, e.g. ss.transfer(dict({self.dim}=("a", ["b", "c"])), p=[0.6, 0.4], dur=...), not {self.dim}={target!r}'
            raise ValueError(errormsg)
        self.p = None # With several, the probability of each, as people move
        if len(self.dsts) > 1 or p is not None:
            p = sc.tolist(p)
            p = p + [None] if len(p) == len(self.dsts) - 1 else p # With two levels, one value is the first one's probability
            if len(self.dsts) == 1 or len(p) != len(self.dsts) or sum(v is None for v in p) > 1:
                what = f'{len(self.dsts)} levels to move to' if len(self.dsts) > 1 else 'one level to move to'
                errormsg = (f'p= of ss.transfer() gives the probability of each level it moves people to, one each (or None for the rest), as people move, e.g. ss.transfer(dict(method=("none", ["pill", "iud"])), p=[0.6, 0.4], dur=...); '
                            f'it has {what} and p={p}. For only some people to move, give a rate (rate=), or who= on the stratification (ss.levels([...], who=...))')
                raise ValueError(errormsg)
            self.p = [None if v is None else as_expr(v) for v in p]
        self.rate = None if rate is None else as_expr(rate)
        self.dur = None if dur is None else as_expr(dur)
        self.states = states
        self.name = name
        self.label = label
        return

    @property
    def states(self):
        """ The names of the states it applies to, read when used, so that a state given before the disease names it (e.g. `W = ss.State(people=False)`) has its name by then """
        if self._states is None:
            return None
        names = [s if isinstance(s, str) else s.name for s in self._states]
        if None in names:
            errormsg = f'A state given to ss.transfer(states=){f" ({self.name})" if self.name else ""} has no name, since no disease declares it; give it to a disease, or name it, e.g. ss.State(name="W") or states=["W"]'
            raise ValueError(errormsg)
        return names

    @states.setter
    def states(self, states):
        self._states = None if states is None else sc.tolist(states)

    def __repr__(self):
        if self.increment is not None:
            return f'transfer({self.name}: {self.dim} {self.increment:+d})'
        return f'transfer({self.name}: {self.dim} {self.src or "*"} -> {" | ".join(map(str, self.dsts))})'

    def __or__(self, other): return ss.internals.conditions.as_cond(self) | other # As an event: the people who moved this step
    def __ror__(self, other): return other | ss.internals.conditions.as_cond(self)
    def __and__(self, other): return ss.internals.conditions.as_cond(self) & other
    def __rand__(self, other): return other & ss.internals.conditions.as_cond(self)


def transfer(move=None, rate=None, dur=None, p=None, states=None, name=None, label=None, increment=None, **kwargs):
    """
    Movement between the levels of a stratification, without a change of disease state

    People move all the time, at a rate or after a duration, and the transfer is part of the
    model: pass it to `ss.Disease()` or `stratify()`. A move delivered to some people, at some
    times, is a delivery: `ss.Delivery(dict(vaccinated=True), coverage=0.7, when=2021)`.

    Args:
        move (dict): the dimension, and a pair of its levels, from and to (e.g. `dict(risk=('low', 'high'))`), or the level people
            move to, from every other level (e.g. `dict(vaccinated=True)`), as for `ss.Event(dict(...))` and `ss.Transition(move=...)`
        rate (any): the per-person hazard
        dur (any): the time before moving (instead of `rate`): a scalar is the mean of an exponential, and a distribution is drawn for each person when they reach a level it moves them from
        p (list): with several levels to move to (`dict(method=('none', ['pill', 'iud']))`), the probability of each, decided as people move; one may be None, for the rest
        states (list): the disease states it applies to (default: every state)
        name (str): the name; if not given, taken from the keyword or variable it is assigned to
        increment (str/dict): instead of a level, a counter that goes up by one (its name), or by an amount (`dict(schooling=1)`, `dict(immunity=-1)`)

    Examples:
        ```python
        ss.transfer(dict(risk=('low', 'high')), rate=ss.peryear(0.1))
        ss.transfer(dict(vaccinated=True), rate=ss.peryear(0.2))
        ss.transfer(increment=dict(immunity=-1), rate=ss.peryear(0.5)) # A counter, down a level at a time
        ss.transfer(dict(method=('none', ['pill', 'iud'])), p=[0.6, 0.4], dur=ss.lognormal(ss.years(2), ss.years(1))) # To one of two levels, after a time drawn for each person
        ```
    """
    opts = [key for key in kwargs if key in ss.interventions.delivery_keys + ['disease']]
    if opts:
        dim = next((key for key in kwargs if key not in opts), 'vaccinated')
        errormsg = (f'ss.transfer() is movement that happens all the time, at a rate (rate= or dur=); {sc.strjoin(f"{key}=" for key in opts)} {"is" if len(opts) == 1 else "are"} for a delivery. '
                    f'A move delivered to some people is ss.Event(dict({dim}=...), ...), e.g. ss.Delivery(dict(vaccinated=True), coverage=0.7, when=2021)')
        raise TypeError(errormsg)
    if kwargs: # A dimension as a keyword
        dims = ', '.join(f'{k}={v!r}' for k,v in kwargs.items())
        errormsg = f'ss.transfer() takes the dimension and its levels as a dict, as ss.Event() does: ss.transfer(dict({dims}), ...), not as keywords'
        raise TypeError(errormsg)
    return Transfer(move=move, rate=rate, dur=dur, p=p, states=states, name=name, label=label, increment=increment)


def transfer_stages(sim, mod, tf, strat):
    """
    For a compartmental run: the Erlang stages of a transfer whose dur= is a distribution, as a dimension of the people at the levels it moves from (None if it needs none)

    People enter its first stage when they reach a level the transfer moves them from (or one of its states), go up a stage at k
    over its mean, and move from the last; the k stages match its mean and standard deviation, as for a dwell time (see `ss.solvers.Engine.init_dwells()`).
    """
    trans = ss.internals.transitions
    raw = trans.by_dist(getattr(tf.dur, 'raw', None))
    if not isinstance(raw, ss.Dist) or isinstance(raw, ss.expon) or trans.varying_pars(raw): # Values by group stay at the rate of their mean, with a note
        return None
    mean, std = trans.dwell_stats(raw, lambda val: ss.solvers.engine.convert(val, sim.unit_base))
    k = trans.exact_stages(raw) or trans.erlang_stages(mean, std)
    if k == 1:
        return None
    if tf.increment is not None:
        levels = [i for i,j in enumerate(strat.shifted(tf.increment)) if i != j]
    else:
        levels = [strat.index(tf.src)] if tf.src is not None else [i for i in range(strat.n) if i != strat.index(tf.dst)]
    out = Strat(f'{tf.name}_stage', [f'stage {i+1}' for i in range(k)], fractions=[1.0] + [0.0]*(k - 1), states=tf.states, who={tf.dim:levels})
    out.owner = mod.name
    out.stages_of = (mod.name, tf.name)
    out.dwell = sc.obj(mean=mean, std=std, k=k, family=type(raw).__name__, exact=trans.exact_stages(raw) is not None) # For the note on how close the stages are: see ss.solvers.Engine.note_stages()
    return out


class levels(sc.prettyobj):
    """
    The levels of a stratification, with the options that are needed less often; for `stratify()`

    A dimension is usually given by its levels alone, e.g. `sir.stratify(age={0: 0.3, 15: 0.6, 65: 0.1}, risk=['low', 'high'])`
    (a dict gives the fraction of the population in each level; a list, levels whose fractions are guessed). `ss.levels()` adds the rest.

    Args:
        levels (list/dict/geography): bin edges (for a continuous property such as age) or labels, a dict of the fraction of the population in each, or an `ss.geo.geography`
        states (list): the states the dimension applies to (default: every state that is people)
        who (Cond): the groups the dimension applies to, as a condition on other dimensions, e.g. `ss.person.female`, `ss.person.age >= 15`, `ss.person.risk == 'high'`, `ss.person.region.isin(['north', 'east'])`, or several joined with `&`; people in other groups have no level of it, so selecting a level of it leaves them out (default: every group)
        kind (str): 'age', 'space', or 'plain'; if not given, from the levels: 'space' for an `ss.geo.geography` or with `mobility=`, 'age' for `age=`, and otherwise 'plain' (whatever the name); strains are `strains=ss.Strains(...)` on the disease
        mobility (gravity/radiation/Mobility/array): for a place (e.g. `patch=`), the movement between its levels: `ss.geo.gravity()`, `ss.geo.radiation()`, `ss.geo.Mobility()`, or a matrix
        fractions (`ss.by`): for fractions that depend on other dimensions, the fraction of people at each combination of their levels and this dimension's, as a table over all of them, e.g. `risk=ss.levels(['low', 'high'], fractions=ss.by(np.array([[0.45, 0.05], [0.2, 0.3]]), dims=['age', 'risk']))`, a row for each level of age and a column for each level of risk (the fractions in each level, if they do not depend on anything else, are the levels as a dict)
        rel_sus (list): the susceptibility of the people at each level, relative to the disease's own (`rel_sus`), one multiplier per level, e.g. `rel_sus=[1, 0.03]` for a vaccinated level 3% as susceptible; the same as `ss.modify(sir.rel_sus, multiply=ss.by(vaccinated=[1, 0.03]))` given to the sim. On the sim's stratification, it applies to every disease with a transmission
        rel_trans (list): likewise, the infectiousness of the people at each level, one multiplier per level

    Examples:
        ```python
        sir.stratify(severity=ss.levels({'mild': 0.9, 'severe': 0.1}, states=[I]))
        sir.stratify(sex=['female', 'male'], parity=ss.levels(['0', '1-2', '3+'], who=ss.person.female)) # Only women have a parity
        sir.stratify(patch=ss.levels(geo, mobility=ss.geo.gravity(away=0.1)))
        measles.stratify(vaccinated=ss.levels({False: 0.1, True: 0.9}, states=[S], rel_sus=[1, 0.03])) # 90% vaccinated, each 3% as susceptible
        ```
    """
    def __init__(self, levels, states=None, who=None, kind=None, mobility=None, fractions=None, rel_sus=None, rel_trans=None):
        if isinstance(levels, type(self)):
            errormsg = 'ss.levels() takes the levels themselves (a list, a dict of fractions, or a geography), not another ss.levels()'
            raise TypeError(errormsg)
        if fractions is not None and not isinstance(fractions, by):
            errormsg = f'ss.levels(fractions=) is for fractions that depend on other dimensions, as an ss.by(); fractions of their own are the levels as a dict, e.g. ss.levels({{"low": 0.8, "high": 0.2}}), not fractions={fractions!r}'
            raise TypeError(errormsg)
        check_kind(kind)
        if isinstance(who, dict):
            dim, level = next(iter(who.items()), ('sex', 'female'))
            errormsg = f'who= is a condition on other dimensions, e.g. who=ss.person.{dim} == {level!r}, not a dict'
            raise TypeError(errormsg)
        adjust = {key:val for key,val in dict(rel_sus=rel_sus, rel_trans=rel_trans).items() if val is not None} # A multiplier for each level (see Strat)
        for key,val in adjust.items():
            if not (isinstance(val, (list, tuple, np.ndarray)) and all(sc.isnumber(v) for v in val)):
                errormsg = f'ss.levels({key}=) is one multiplier for each level, e.g. {key}=[1, 0.03]; not {val!r}. For one that varies over time or by another dimension, use ss.modify(<disease>.{key}, multiply=...)'
                raise TypeError(errormsg)
        self.levels = levels
        self.options = dict(states=states, who=who, kind=kind, mobility=mobility, fractions=fractions, adjust=adjust or None)
        return

    def __repr__(self):
        opts = {key:val for key,val in self.options.items() if key != 'adjust'} | (self.options['adjust'] or {})
        return f'ss.levels({self.levels!r}' + ''.join(f', {key}={val!r}' for key,val in opts.items() if val is not None) + ')'


def who_dims(who, name=None):
    """
    The groups a dimension applies to (`ss.levels(who=)`), as a dict of each dimension it reads and a list of comparisons
    `(op, value)` on its levels, all of which hold (see `who_levels()`); a dict of positions or labels is `('isin', levels)`

    Args:
        who (Cond/dict): a condition on other dimensions, joined with `&` (e.g. `ss.person.female & (ss.person.age >= 15)`), or a dict
        name (str): the dimension it is for, for messages
    """
    if isinstance(who, dict): # Positions or labels by dimension, as made inside Starsim (e.g. for the stages of a transfer)
        return {dim:[('isin', tuple(sc.tolist(spec)))] for dim,spec in who.items()}
    Cond = ss.internals.conditions.Cond
    out = {}
    example = 'e.g. ss.person.female, ss.person.age >= 15, ss.person.risk == "high", or ss.person.region.isin(["north", "east"]), joined with &'
    def prop(x):
        """ The dimension a leaf names (ss.person.<name>, or a disease's own dimension), or None """
        return x.args[0] if isinstance(x, Cond) and x.op in ['people', 'dim'] else None
    def walk(cond, negate=False):
        if isinstance(cond, Cond) and cond.op == '&' and not negate:
            walk(cond.args[0])
            walk(cond.args[1])
            return
        if isinstance(cond, Cond) and cond.op == '~':
            return walk(cond.args[0], negate=not negate)
        dim = prop(cond)
        if dim is not None: # On its own: true for every level but the first (for people.female, the level of women)
            out.setdefault(dim, []).append(('==', not negate))
            return
        if isinstance(cond, Cond) and cond.op == 'isin' and prop(cond.args[0]) is not None and not negate:
            out.setdefault(prop(cond.args[0]), []).append(('isin', tuple(cond.args[1])))
            return
        if isinstance(cond, Cond) and cond.op in ss.internals.conditions.comparisons and not negate:
            a, b = cond.args
            flip = {'<':'>', '>':'<', '<=':'>=', '>=':'<=', '==':'==', '!=':'!='}
            if prop(a) is not None and not isinstance(b, Cond):
                out.setdefault(prop(a), []).append((cond.op, b))
                return
            elif prop(b) is not None and not isinstance(a, Cond):
                out.setdefault(prop(b), []).append((flip[cond.op], a))
                return
        errormsg = f'who= of "{name}" is a condition on the levels of other dimensions, {example}; {cond!r} is not one'
        raise TypeError(errormsg)
    walk(who)
    if name in out:
        errormsg = f'The who= of "{name}" refers to "{name}" itself'
        raise ValueError(errormsg)
    return out


def who_levels(strat, spec, owner):
    """
    The positions of the levels of a dimension that a `who=` selects

    Args:
        strat (`Strat`): the dimension the condition reads
        spec (list): what `who_dims()` gives for it: comparisons `(op, value)`, all of which hold
        owner (str): the dimension with the `who=`, for messages
    """
    mask = np.ones(strat.n, dtype=bool)
    for op,value in spec:
        if op == 'isin':
            mask &= np.isin(np.arange(strat.n), [strat.index(v) for v in value])
        elif isinstance(value, (bool, np.bool_)) and strat.female is not None: # people.female, of a dimension called sex
            mask &= (np.arange(strat.n) == strat.female) == value
        elif isinstance(value, (bool, np.bool_)) and value not in strat.labels: # A dimension on its own: every level but the first
            mask &= (np.arange(strat.n) > 0) == value
        elif strat.edges is not None and sc.isnumber(value) and not isinstance(value, (bool, np.bool_)): # A binned dimension, compared with one of its edges
            edge = ss.internals.conditions.on_edge(strat, value)
            if edge is None or op in ['==', '!=']:
                errormsg = f'The who= of "{owner}" compares "{strat.name}" with {value:n}, which {"is not an edge of its bins" if edge is None else "is a number, not a bin"} ({sc.strjoin(strat.labels)}); use an edge (e.g. ss.person.{strat.name} >= {strat.edges[-1]:n}) or a bin by its label'
                raise ValueError(errormsg)
            k = int(np.flatnonzero(strat.edges == edge)[0])
            mask &= (np.arange(strat.n) < k) if op in ['<', '<='] else (np.arange(strat.n) >= k)
        else: # A level by its label (or position)
            k = strat.index(value)
            if op not in ['==', '!=']:
                errormsg = f'The who= of "{owner}" compares the levels of "{strat.name}" ({sc.strjoin(strat.labels)}) with {op}; give levels by label, e.g. ss.person.{strat.name} == {strat.labels[0]!r}, or several with .isin([...])'
                raise ValueError(errormsg)
            mask &= (np.arange(strat.n) == k) == (op == '==')
    return list(np.flatnonzero(mask))


replaced_options = dict( # The options that stratify() took beside the dimensions and that are now spelled differently, and how to tell the old use from a dimension of that name
    adjust = lambda v: isinstance(v, dict) and any(isinstance(x, (list, tuple, np.ndarray)) for x in v.values()),
    where = lambda v: isinstance(v, dict) and not all(sc.isnumber(x) for x in v.values()),
)
level_options = ['states', 'who', 'kind', 'mobility', 'fractions', 'rel_sus', 'rel_trans'] # The options of ss.levels(), which stratify() also takes beside a single dimension; never names of dimensions


def fold_options(kwargs):
    """
    The arguments of `stratify()`, with the options of `ss.levels()` given beside a single dimension moved into it, so that
    `stratify(patch=towns, mobility=ss.geo.gravity())` is `stratify(patch=ss.levels(towns, mobility=ss.geo.gravity()))`

    Args:
        kwargs (dict): the arguments of `stratify()`
    """
    for key,old in replaced_options.items():
        if key in kwargs and old(kwargs[key]):
            dim = next((k for k in kwargs if k not in replaced_options), 'risk')
            fix = f'a value by level, ss.by({dim}=[...]), in the rate (S >> I @ beta*ss.by({dim}=[1, 3])*I), or ss.modify(sir.infection, multiply=ss.by({dim}=[1, 3])) for a disease already written' if key == 'adjust' else f'{dim}=ss.levels([...], who=<a condition on other dimensions>), e.g. who=ss.person.female'
            errormsg = f'stratify() takes no {key}=; it is given as {fix}'
            raise TypeError(errormsg)
    opts = {key:val for key,val in kwargs.items() if key in level_options}
    if not opts:
        return kwargs
    dims = [key for key,val in kwargs.items() if key not in opts and not isinstance(val, Transfer)]
    if len(dims) != 1: # An option's name can also be a dimension's (stratify(states=['low', 'high'])): levels as a list or a dict make one, and anything else is an option given where it cannot go (as rel_sus= and rel_trans= always are, being a list of values)
        opts = {key:val for key,val in opts.items() if key in ['rel_sus', 'rel_trans'] or not isinstance(val, (list, tuple, dict, np.ndarray, range, levels, geography))}
        if not opts:
            return kwargs
    example = f'{dims[0] if dims else "patch"}=ss.levels([...], {next(iter(opts))}=...)'
    if len(dims) != 1:
        errormsg = f'{sc.strjoin(opts)}= is an option of a single dimension, but this stratify() has {len(dims)} ({sc.strjoin(dims) or "none"}); give it in the ss.levels() of the dimension it is for, e.g. {example}'
        raise ValueError(errormsg)
    if isinstance(kwargs[dims[0]], levels):
        errormsg = f'{sc.strjoin(opts)}= is given beside "{dims[0]}", which is already an ss.levels(); give every option in one place, e.g. {example}'
        raise ValueError(errormsg)
    out = {key:val for key,val in kwargs.items() if key not in opts}
    out[dims[0]] = levels(kwargs[dims[0]], **opts)
    return out


place_names = ['patch', 'region', 'district', 'county', 'province', 'place', 'location'] # Names that suggest places, which a list of names alone does not make (see Strat)
strat_kinds = ['age', 'space', 'plain'] # The kinds stratify() takes (a strain dimension is made by ss.Strains, and a disease one by the solvers)


def check_kind(kind):
    """ Check the kind= given to ss.levels() """
    if kind is not None and kind not in strat_kinds:
        errormsg = f'kind="{kind}" is not a kind of stratification; the kinds are {sc.strjoin([repr(k) for k in strat_kinds], sep=", ")} (or leave it out to have it guessed)'
        raise ValueError(errormsg)
    return


def adjusts(graph, key):
    """ What an adjustment by level names in a module's graph, without its module's name: `rel_trans` or `rel_sus`, a transition (`'infection'`), or one destination of a transition with several (`'outcome.dead'`); the name may begin with the module's (`'flu.infection'`); None if neither """
    found = lambda name: name in ['rel_trans', 'rel_sus'] or name in graph.transitions or graph.destination(name) is not None
    if found(key):
        return key
    modname, _, rest = key.partition('.')
    return rest if modname == graph.module.name and found(rest) else None


def parse_stratify(kwargs, graphs, sim=False):
    """
    The one parser of the arguments of `stratify()`, for a module, a sim, or `ss.Sim(stratify=...)`: returns the new
    stratifications and (for a module) the transfers

    Every keyword is a dimension, with its levels (or an `ss.levels()` with its options), or for a module a transfer. A sim's
    stratification applies to the graphs of all its declared modules, which `states=` is checked against.

    Args:
        kwargs (dict): the arguments
        graphs (list): the graphs of the modules it applies to (for a sim, all of them; it can be empty before they are known)
        sim (bool): whether it is the sim's stratification
    """
    kwargs = fold_options(kwargs)
    misplaced = [key for key in kwargs if key in ['inplace', 'frame']]
    if misplaced:
        errormsg = f'{sc.strjoin(misplaced)} is not an option of {"sim.stratify() or ss.Sim(stratify=...)" if sim else "stratify() here"}, and cannot be the name of a dimension'
        raise ValueError(errormsg)
    dims = {k:v for k,v in kwargs.items() if not isinstance(v, Transfer)}
    transfers = {k:v for k,v in kwargs.items() if isinstance(v, Transfer)}
    for key,val in dims.items():
        vals = getattr(val, 'levels', val)
        if any(isinstance(v, Transfer) for v in (vals.values() if isinstance(vals, dict) else vals if isinstance(vals, (list, tuple)) else [])):
            errormsg = f'stratify() takes each ss.transfer as a keyword of its own, named for the transfer, e.g. stratify(patch=["A", "B"], a_to_b=ss.transfer(...), b_to_a=ss.transfer(...)), not a list of them under "{key}"'
            raise ValueError(errormsg)
    if not dims and not transfers:
        errormsg = 'stratify() needs a dimension and its levels, e.g. stratify(age=[0, 15, 65])'
        raise ValueError(errormsg)
    if transfers and sim:
        errormsg = f'A transfer ({sc.strjoin(transfers)}) belongs to a disease: pass it to that disease\'s stratify()'
        raise ValueError(errormsg)
    names = lambda key: {name for g in graphs for name in getattr(g, key)}
    strats = []
    for name,given in dims.items():
        opts = dict(given.options) if isinstance(given, levels) else {}
        values = given.levels if isinstance(given, levels) else given
        if opts.get('kind') == 'strain':
            errormsg = 'strains are part of the disease, not a stratification: ss.Disease(..., strains=ss.Strains(["A", "B"], ...)), which takes the split, the values of each strain, and the protection between them (immunity=)'
            raise ValueError(errormsg)
        check_kind(opts.get('kind'))
        if opts.get('states') is not None:
            opts['states'] = [st if isinstance(st, str) else st.name for st in sc.tolist(opts['states'])]
            for state in opts['states']:
                if graphs and state not in names('states'):
                    where = f'"{graphs[0].module.name}" does not have. Its states are' if not sim else 'no module in the sim has. The states are'
                    raise sc.KeyNotFoundError(f'states= of "{name}" names a state "{state}" that {where} {sc.strjoin(names("states"))}{did_you_mean(state, names("states"))}')
        strat = Strat(name, values, **{k:v for k,v in opts.items() if v is not None})
        sets = [str(label).split('+') for label in strat.labels]
        if any(len(parts) > 1 and all(part.strip() in strat.labels for part in parts) for parts in sets): # A level that is other levels carried together
            errormsg = f'"{name}" has a level that joins others with "+" ({sc.strjoin(strat.labels)}): sets of strains carried together are made by ss.Strains, e.g. ss.Disease(..., strains=ss.Strains({[label for label,parts in zip(strat.labels, sets) if len(parts) == 1]}, max_strains=2))'
            raise ValueError(errormsg)
        strats.append(strat)
    return strats, transfers


#%% The groups of a sim

class Groups(sc.prettyobj):
    """
    The groups of a sim: its stratifications (`ss.internals.dimensions.Strat`), and how their levels combine into groups

    In a compartmental run, each group is a row of every compartment; as agents, each agent is in one group,
    which is worked out from their properties when needed (see `group_raw()`). Made when the sim is initialized,
    as `sim.groups`.

    Args:
        sim (`ss.Sim`): the sim
    """
    def __init__(self, sim):
        self.sim = sim
        self.strats = [] # The stratifications, in the order of the dimensions of the groups: see init()
        self.sim_strats = [] # The ones given to the sim, which apply to every module
        self.joint_strats = [] # The dimensions for diseases whose states are tracked jointly: see ss.solvers.init_joint_states()
        self.dim_moves = [] # Movement between levels that belongs to no one module, e.g. the protection of a product waning
        self.joint = None # A split over several dimensions at once, as (their positions, the fractions): see resolve_joint()
        self.joint_from_people = False # Whether it is a named population's by age and sex, which agents take from their people instead (see sex_by_age())
        self.version = 0 # How many times the groups were worked out, so a layout knows whether it holds for them (see ss.solvers.Compartmental.current())
        self.kept = set() # The properties the people came with, which are kept and binned rather than drawn: set by ss.Sim.init_people()
        self.vals_set = False # Whether the agents' levels have been assigned (see init_vals()), after which agents added are placed as they are made
        self._group_cache = None # As agents: (ti, the group of every agent, the level of every agent in each dimension), as group_raw() last worked them out
        self._group_dirty = None # The agents whose levels changed since (see groups_changed()): None for none known, False for everyone, or a list of arrays of UIDs
        self._level_cache = None # By the name of each dimension: (the values the levels were worked out from, the levels); and under '', the groups
        return

    def rng(self, strat):
        """ The distribution that draws the levels of a stratification for agents (made in init()) """
        return getattr(self.sim, f'rng_strat_{strat.name}') # Kept on the sim, where the search for distributions finds it, which sets its seed

    def init(self):
        """ Collect the stratifications of the sim and its modules, and work out the groups they give """
        sim = self.sim
        self.version += 1
        strats = self.collect_strats()
        self.first_level_if_moved(strats)
        for strat in self.joint_strats:
            if strat.name in strats:
                raise ValueError(f'the sim has a dimension called "{strat.name}", which is also the name of a disease whose states are tracked jointly with another\'s; rename one of them.')
            strats[strat.name] = strat
        self.strats = list(strats.values())
        self.note_strats()
        self.split_from_people()
        self.make_grid()
        split = self.make_splits()
        self.resolve_conditional()
        self.init_ragged()
        self.group_split = self.fold(split)
        for strat in self.strats:
            strat.sim_coords = self.group_levels # So a result can look up which group is which
        for strat in self.strats: # Each property that people do not already have gets a distribution to assign it
            if strat.kind != 'age':
                setattr(sim, f'rng_strat_{strat.name}', ss.random(name=f'rng_strat_{strat.name}'))
        if 'aging' not in sim.given: # People age if and only if they are born or die, unless told otherwise (said in ss.Sim.init(), once the length of the run is known)
            sim.pars.aging = sim._has_demography()
        return

    def collect_strats(self):
        """ For init(): the stratifications of the sim, its declared modules, and its interventions (and, in a compartmental run, the stages of transfers), by name """
        sim = self.sim
        strats = sc.obj()
        self.sim_strats = [] # The ones given to the sim, which apply to every module
        if sim.pars.stratify:
            for strat in parse_stratify(ss.diseases.check_stratify(sim.pars.stratify, 'ss.Sim'), graphs=[mod.graph for mod in sim.declared], sim=True)[0]:
                strats[strat.name] = strat
                self.sim_strats.append(strat)
        for strat in strats.values(): # An age group nobody is in: the edges are lower edges, so [0, 15, 120] has a group 120+
            if strat.kind == 'age' and strat.edges is not None and strat.edges[-1] >= 100:
                ss.note(f'the age group {strat.labels[-1]} of "{strat.name}" is empty, since ages run to 100; the edges are the lower edges of each group, so the last is open-ended', sim=sim)
        for mod in sim.declared:
            for strat in mod.graph.strats:
                if strat.name in strats:
                    other = strats[strat.name]
                    if not strat.same_levels(other):
                        raise ValueError(f'"{mod.name}" is stratified by "{strat.name}" with levels {strat.labels}, but another module or the sim uses {other.labels}.\n'
                                                       f'     A property of people has the same groups for every module; stratify the sim instead: sim.stratify({strat.name}=[...]).')
                    elif 'fractions' not in strat.guessed and strat.joint is None and not np.allclose(strat.fractions, other.fractions): # An explicit split is used, whichever stratification it is on
                        if 'fractions' not in other.guessed:
                            raise ValueError(f'"{mod.name}" is stratified by "{strat.name}" with split {strat.fractions.tolist()}, but another module or the sim gives it the split {other.fractions.tolist()}; give it once.')
                        other.fractions = strat.fractions
                        other.guessed.pop('fractions')
                else:
                    strats[strat.name] = strat
            for tf in mod.graph.transfers.values(): # A boolean coordinate that does not exist yet is created, with everyone starting False
                if tf.dim not in strats:
                    if isinstance(tf.dst, bool):
                        strats[tf.dim] = Strat(tf.dim, [False, True], fractions=[1.0, 0.0])
                        mod.graph.strats.append(strats[tf.dim])
                    else:
                        raise sc.KeyNotFoundError(f'the transfer "{tf.name}" moves people along "{tf.dim}", but the model is not stratified by it. Add e.g. {mod.name}.stratify({tf.dim}=[...]).')
        self.dim_moves = [] # Movement between levels that belongs to no one module, e.g. the protection of a product waning
        for mod in sim.pars.interventions.values(): # Properties of people that the interventions need, e.g. holding a product
            if hasattr(mod, 'dims'):
                for strat in mod.dims(sim):
                    strat.owner = mod.name # Part of the scenario, not of the model
                    strats.setdefault(strat.name, strat)
                self.dim_moves += [move for move in mod.dim_moves(sim) if move.dim not in [m.dim for m in self.dim_moves]]
                for dim in delivery_dims(mod):
                    if dim not in strats:
                        raise sc.KeyNotFoundError(f'the transfer "{mod.name}" moves people along "{dim}", but the model is not stratified by it. Add e.g. sim.stratify({dim}=[...]).')
        if sim.solver is not None and not sim.solver.agents: # In a compartmental run, a transfer whose dur= is a distribution passes people through Erlang stages: a dimension of the people at the levels it moves from (see ss.solvers.Compartmental.init_movers())
            for mod in sim.declared:
                for tf in mod.graph.transfers.values():
                    strat = transfer_stages(sim, mod, tf, strats[tf.dim])
                    if strat is not None:
                        strats[strat.name] = strat
        return strats

    def first_level_if_moved(self, strats):
        """ For init(): a dimension that people are moved along, with no split of its own, starts with everyone at its first level """
        sim = self.sim
        moved = [tf.dim for mod in sim.declared for tf in mod.graph.transfers.values()]
        moved += [dim for mod in sim.declared for tr in mod.graph.transitions.values() for dim in list(getattr(tr, 'move', None) or {}) + list(getattr(tr, 'increment', None) or {})]
        moved += [dim for mod in sim.pars.interventions.values() for dim in delivery_dims(mod)]
        for name in moved:
            strat = strats.get(name)
            if strat is not None and strat.guessed.get('fractions') == 'equal across levels':
                strat.fractions = strat.first()
                strat.guessed['fractions'] = f'everyone at {strat.labels[0]}, the first level, since people are moved between its levels'
        return

    def note_strats(self):
        """ For init(): give a contact matrix given by position alone its dimension, and say when a dimension named like places is not places """
        sim = self.sim
        for net in sim.pars.networks.values(): # A contact matrix given by position alone is over the stratification with as many levels
            if getattr(net, 'bare', None) is not None:
                ss.networks.bare_contacts(net, [strat for strat in self.strats if strat not in self.joint_strats and strat.stages_of is None])
        mixed = {dim for net in sim.pars.networks.values() for dim in (getattr(net, 'dims', None) or (getattr(net, 'full', None) or {}).get('dims') or [])} # Dimensions with contacts of their own (a matrix over several together keeps them in net.full)
        for strat in self.strats: # A name like patch= does not make places: say so, since people at its levels mix as one population (unless contacts say otherwise)
            if strat.like_places and strat.name not in mixed:
                ss.note(f'"{strat.name}" is given only names, so its levels are groups whose people mix as one population, not places; to make them places, give kind="space" or a geography, e.g. stratify({strat.name}=ss.geo.geography(names=[...], populations=[...]))', sim=sim)
        return

    def split_from_people(self):
        """ For init(): age groups with no split of their own take that of a named population (or of the people given to a compartmental run), and places with populations give the population size """
        sim = self.sim
        named = ss.data.metadata_of(sim)
        given = getattr(sim, 'given_pyramid', None)
        for strat in self.strats: # Age groups with no split of their own take that of a named population, or of the people given to a compartmental run
            if (named is not None or given is not None) and strat.kind == 'age' and strat.edges is not None and strat.guessed.get('fractions') == ss.data.world.guess:
                ages, counts = (named.ages, named.counts) if named is not None else given
                strat.fractions = ss.data.age_split(strat.edges, ages, counts)
                strat.fractions_from = 'people'
                strat.guessed.pop('fractions')
        pops = [strat for strat in self.strats if strat.geo is not None and strat.geo.populations is not None]
        if len(pops) == 1 and 'total_pop' not in sim.given and sim.pop_from is None: # Places with populations, and no other population size: their total
            sim.pars.total_pop = float(pops[0].geo.populations.sum())
            sim.pop_from = f'the places of "{pops[0].name}"'
        return

    def make_grid(self):
        """ For init(): the groups, as a grid over the levels of every dimension """
        self.group_shape = tuple(strat.n for strat in self.strats)
        self.group_mults = np.cumprod((self.group_shape + (1,))[::-1])[::-1][1:] # How far apart adjacent levels of each dimension are, in groups
        self.n_groups = int(np.prod(self.group_shape)) if self.strats else 1
        self.group_coords = np.indices(self.group_shape).reshape(len(self.strats), -1).T if self.strats else np.zeros((1, 0), dtype=int) # The level of each group in each dimension
        for d,strat in enumerate(self.strats):
            strat.dim = d
        return

    def make_splits(self):
        """ For init(): the fraction of people in each group (before folding: see `fold()`) """
        split = np.ones(self.n_groups)
        self.resolve_joint()
        if self.joint is not None:
            ds, grid = self.joint
            split *= grid[tuple(self.group_coords[:, d] for d in ds)]
        for d,strat in enumerate(self.strats):
            if self.joint is None or d not in self.joint[0]:
                split *= strat.fractions[self.group_coords[:, d]]
        return split

    def resolve_joint(self):
        """ For init(): a split over several dimensions at once (`ss.levels(fractions=ss.by(...))`), as `self.joint`, with each dimension's own split the total over the others """
        sim = self.sim
        joints = [strat for strat in self.strats if strat.joint is not None and strat.states is None] # A split over several dimensions of some states only is the fraction entering each level: see below
        if len(joints) > 1:
            errormsg = 'Only one ss.levels(fractions=) can cover several dimensions at once'
            raise ValueError(errormsg)
        self.joint = None # For a split over several dimensions at once: their positions, and the fraction of people at each combination of their levels
        for strat in [strat for strat in self.strats if strat.joint is not None and strat.name not in strat.joint.dims]: # E.g. fractions=ss.by(sex=dict(female=[...], male=[...]))
            others = sc.strjoin(strat.joint.dims)
            errormsg = (f'The split of "{strat.name}" is given by {others} only; a split over several dimensions is over all of them, including "{strat.name}" itself: '
                        f'ss.by(table, dims=[{", ".join(repr(d) for d in strat.joint.dims)}, {strat.name!r}]), whose table has one row for each level of {others} and one column for each level of "{strat.name}", '
                        f'and is the fraction of people at each combination (e.g. the fraction in each level of "{strat.name}" within each row, times the fraction of the row)')
            raise ValueError(errormsg)
        self.joint_from_people = False # Whether the split over several dimensions is a named population's by age and sex (see sex_by_age()), which agents take from their people instead
        if joints:
            ds, grid = joints[0].joint.grid(sim)
        else:
            found = self.sex_by_age()
            if found is None:
                return
            ds, grid = found
            self.joint_from_people = True
        ages = [i for i,d in enumerate(ds) if self.strats[d].kind == 'age']
        within = [] # A split over age and other dimensions whose rows each sum to 1 is the fraction at each level of the others within each age group, so people keep their ages (otherwise it is the fraction at each combination, and sets the ages)
        if ages:
            a = ages[0]
            totals = grid.sum(axis=tuple(j for j in range(len(ds)) if j != a), keepdims=True)
            if np.allclose(totals, 1):
                within = ages
                grid = grid*self.strats[ds[a]].fractions.reshape([-1 if j == a else 1 for j in range(len(ds))])
        grid = grid/grid.sum()
        for i,d in enumerate(ds): # Each dimension's own split is the total over the others
            if i not in within:
                strat, total = self.strats[d], grid.sum(axis=tuple(j for j in range(len(ds)) if j != i))
                if strat.joint is None and strat.fractions_given and 'fractions' not in strat.guessed and not np.allclose(strat.fractions, total, atol=1e-6): # The given split would otherwise be replaced
                    others = [self.strats[dd].name for dd in ds if dd != d]
                    raise ValueError(f'"{strat.name}" is given the split {np.round(strat.fractions, 4).tolist()}, but the split over {sc.strjoin(self.strats[dd].name for dd in ds)} gives it {np.round(total, 4).tolist()}: '
                                                   f'a split over several dimensions is the fraction at each combination of their levels. For rows that are the fractions of {sc.strjoin(others)} given "{strat.name}", '
                                                   f'multiply them by the fraction at each level of "{strat.name}" ({np.round(strat.fractions, 4).tolist()}) first, or leave out one of the two splits.')
                strat.fractions = total
                self.strats[d].guessed.pop('fractions', None)
                if within:
                    self.strats[d].guessed['fractions'] = 'within each age group (the ages are kept), since the split over age has rows that each sum to 1'
                if self.joint_from_people:
                    self.strats[d].guessed['fractions'] = "the named population's at each age"
        self.joint = (ds, grid)
        return

    def sex_by_age(self):
        """
        For `resolve_joint()`: the fraction female in each age group of a named population (`ss.population()`), as a split
        over age and sex (each age group's row summing to 1), for a sim split by both with no split of sex given, so that
        a compartmental run starts with the population's sexes at each age, as agents do; None otherwise
        """
        named = ss.data.metadata_of(self.sim)
        if named is None or getattr(named, 'female', None) is None:
            return None
        plain = lambda strat: strat.states is None and strat.cond is None and strat.joint is None
        age = next((d for d,strat in enumerate(self.strats) if strat.kind == 'age' and strat.edges is not None and plain(strat)), None)
        sex = next((d for d,strat in enumerate(self.strats) if strat.female is not None and strat.n == 2 and plain(strat)), None)
        if age is None or sex is None or (self.strats[sex].fractions_given and 'fractions' not in self.strats[sex].guessed):
            return None
        edges = np.append(self.strats[age].edges, np.inf)
        count = lambda counts: np.diff(ss.data.younger_than(named.ages, counts)(edges))*np.sum(counts)
        female, total = count(named.female), count(named.counts)
        share = np.divide(female, total, out=np.full(len(total), 0.5), where=total > 0)
        grid = np.zeros((len(share), 2))
        grid[:, self.strats[sex].female] = share
        grid[:, 1 - self.strats[sex].female] = 1 - share
        return [age, sex], grid

    def resolve_conditional(self):
        """ For init(): a split of a dimension of some states only, given the levels of others (e.g. clinical severity by age), normalized over this dimension """
        sim = self.sim
        for d,strat in enumerate(self.strats):
            if strat.joint is not None and strat.states is not None:
                ds, grid = strat.joint.grid(sim)
                if d not in ds:
                    errormsg = f'The split of "{strat.name}" is given over {sc.strjoin(strat.joint.dims)}, which does not include "{strat.name}"'
                    raise ValueError(errormsg)
                axis = ds.index(d)
                totals = grid.sum(axis=axis, keepdims=True)
                grid = np.divide(grid, totals, out=np.full(grid.shape, 1/strat.n), where=totals>0)
                strat.cond = (ds, grid)
                weights = np.prod([self.strats[dd].fractions[self.group_coords[:, dd]] for dd in ds if dd != d], axis=0) # The split overall, for anything that has no group to go by
                split_all = np.bincount(self.group_coords[:, d], weights=weights*strat.fracs(self.group_coords), minlength=strat.n)
                strat.fractions = split_all/split_all.sum()
                strat.guessed.pop('fractions', None)
        return

    def check_used(self):
        """ That a sim with only modules written as code, once they are initialized, uses each stratification it is given: in a module's values, or in results it keeps by group (`ss.Result(..., groups=True)`) """
        sim = self.sim
        if not self.sim_strats or sim.declared:
            return
        mods = [mod for key in ss.internals.modules.module_types() + ['custom'] for mod in sim.pars[key].values() if isinstance(mod, ss.Module)]
        if any(getattr(res, 'strata', None) is not None for mod in sim.modules for res in mod.results.values()):
            return
        byvals = [val for mod in mods for val in [*mod.pars.values(), *vars(mod).values()] if isinstance(val, ss.by)] # Its parameters, and options such as a delivery's coverage
        unused = [strat.name for strat in self.sim_strats if not any(strat.name in val.dims for val in byvals)]
        if unused:
            raise ValueError(f'the sim is stratified by {sc.strjoin(unused)}, but none of its modules is declared, has values by it, or keeps results by group, so nothing would use it. '
                             f'Declare a disease (ss.Disease) to have results by group, keep a result by group in a module written as code (ss.Result(..., groups=True)), or leave the stratification out.')
        return

    def moved_by(self, strat):
        """ For describe(): what moves people along a dimension, e.g. '; counter: +1 by delivery; +2 by twins' """
        sim = self.sim
        events = [] # (what, amount or level)
        for mod in getattr(sim, 'declared', []):
            for name,tr in mod.graph.transitions.items():
                if strat.name in (getattr(tr, 'increment', None) or {}):
                    events.append((name, f'{tr.increment[strat.name]:+d}'))
                elif strat.name in (getattr(tr, 'move_given', None) or {}):
                    events.append((name, str(tr.move_given[strat.name])))
            for name,tf in mod.graph.transfers.items():
                if tf.dim == strat.name:
                    events.append((name, f'{tf.increment:+d}' if tf.increment is not None else ' | '.join(map(str, tf.dsts))))
        for mod in sim.pars.interventions.values():
            if strat.name in delivery_moves(mod, 'increment'):
                events.append((mod.name, f'{mod.increment[strat.name]:+d}'))
            elif strat.name in delivery_moves(mod):
                events.append((mod.name, str(mod.move[strat.name])))
        if not events:
            return ''
        amounts = {}
        for name,amount in events:
            amounts.setdefault(amount, []).append(name)
        verb = lambda amount: amount if amount[0] in '+-' else f'to {amount}'
        what = 'counter' if any(amount[0] in '+-' for amount in amounts) else 'moved'
        return f'; {what}: ' + '; '.join(f'{verb(amount)} by {sc.strjoin(names)}' for amount,names in amounts.items())

    def init_ragged(self):
        """
        For a dimension with `who=` (e.g. age groups for women only): which groups have a level of it

        The groups stay a grid. People in a group outside a dimension's `who=` are all counted at its first level (the "fold"
        of their group), and the groups at its other levels stay empty.
        """
        coords = self.group_coords.copy()
        inside = np.ones(coords.shape, dtype=bool) # Whether each group (rows) has a level of each dimension (columns)
        pending = [d for d,strat in enumerate(self.strats) if strat.who]
        names = [strat.name for strat in self.strats]
        sexes = [strat.name for strat in self.strats if strat.female is not None] # people.female is the level of women of a dimension called sex
        for d in pending:
            strat = self.strats[d]
            if 'female' in strat.who and 'female' not in names and sexes: # Read from the dimension called sex
                strat.who = {(sexes[0] if dim == 'female' else dim):spec for dim,spec in strat.who.items()}
            for dim in strat.who:
                if dim not in names:
                    example = "sex=['female', 'male']" if dim == 'female' else f'{dim}=[...]'
                    raise sc.KeyNotFoundError(f'"{strat.name}" is stratified for the people where {strat.who_given or dim} holds, but the model is not stratified by "{"sex" if dim == "female" else dim}". Add e.g. sim.stratify({example}).')
                if dim == strat.name:
                    errormsg = f'The who= of "{dim}" refers to "{dim}" itself'
                    raise ValueError(errormsg)
        while pending: # A dimension whose who= refers to another with a who= is worked out after it
            ready = [d for d in pending if not any(names.index(dim) in pending for dim in self.strats[d].who)]
            if not ready:
                errormsg = f'The who= of {sc.strjoin(names[d] for d in pending)} refer to each other'
                raise ValueError(errormsg)
            for d in ready:
                strat = self.strats[d]
                mask = np.ones(self.n_groups, dtype=bool)
                for dim,spec in strat.who.items():
                    dd = names.index(dim)
                    inds = who_levels(self.strats[dd], spec, strat.name)
                    mask &= np.isin(coords[:, dd], inds) & inside[:, dd]
                inside[:, d] = mask
                coords[~mask, d] = 0
                pending.remove(d)
        ragged = not inside.all()
        self.group_inside = inside
        self.group_fold = np.ravel_multi_index(coords.T, self.group_shape) if ragged else None # The group that each group's people are counted in
        self.group_levels = np.where(inside, self.group_coords, -1) if ragged else self.group_coords # The level of each group in each dimension, or -1 for none
        return

    def fold(self, vals):
        """ Move values for each group (e.g. a split) to the groups their people are counted in: see `init_ragged()` """
        if self.group_fold is None:
            return vals
        return np.bincount(self.group_fold, weights=np.broadcast_to(vals, (self.n_groups,)), minlength=self.n_groups)

    def fold_matrix(self, matrix):
        """ The same, for a matrix from each group (rows) to each group (columns) """
        if self.group_fold is None or matrix is None:
            return matrix
        out = np.zeros_like(matrix)
        np.add.at(out.T, self.group_fold, matrix.T)
        return out

    def group_vals(self, d, vals, outside=1.0):
        """ A value for each level of a dimension (by position), as a value for each group; a group with no level of it gets `outside` """
        out = vals[self.group_coords[:, d]]
        if self.group_fold is not None:
            out = np.where(self.group_inside[:, d], out, outside)
        return out

    def grid_index(self, ds, grid, count=False):
        """
        Index a grid of values over some dimensions (by position) by group: returns the grid and the index, so `grid[index]` is the value for each group

        A group with no level of a dimension (outside its `who=`) takes the mean over its
        levels, weighted by the split; or, for a number of people at each level, none.
        """
        index = []
        for i,d in enumerate(ds):
            levels = self.group_coords[:, d]
            if self.group_fold is not None and not self.group_inside[:, d].all():
                strat = self.strats[d]
                extra = np.zeros_like(np.take(grid, [0], axis=i)) if count else np.average(grid, axis=i, weights=strat.fractions, keepdims=True)
                grid = np.concatenate([grid, extra], axis=i)
                levels = np.where(self.group_inside[:, d], levels, strat.n)
            index.append(levels)
        return grid, tuple(index)

    def dim_index(self, name):
        """ The position of a stratification dimension """
        names = [strat.name for strat in self.strats]
        if name not in names:
            example = "sex=['female', 'male']" if name == 'sex' else f'{name}=[...]'
            errormsg = f'The model is not stratified by "{name}"; its dimensions are {names}. Add e.g. sim.stratify({example}), which as agents adds no compartments'
            raise KeyError(errormsg)
        return names.index(name)

    def count(self, where=None):
        """
        As agents: the number of people alive in each group for whom a condition holds, in one pass (each agent counted by its weight, `people.scale`, if they differ; not scaled by the population)

        For a module written as code that keeps its results by group (`ss.Result(..., groups=True)`; see `ss.Result.set_groups()`).

        Args:
            where (BoolArr/uids/array): who to count: a boolean array of people (e.g. `sis.infected`, or one by UID), or some UIDs (default: everyone alive)

        Examples:
            ```python
            sim.stratify(sex=['female', 'male'], age=[0, 15, 25, 50])
            infected = sim.groups.count(sim.diseases.sis.infected) # One number for each of the 8 groups
            ```
        """
        people = self.sim.people
        mask = people.alive.raw.copy()
        if where is not None:
            if isinstance(where, ss.uids):
                keep = np.zeros(len(mask), dtype=bool)
                keep[where] = True
            else:
                keep = np.asarray(where.raw if isinstance(where, ss.Arr) else where, dtype=bool)
                if len(keep) == len(people.auids) and len(keep) != len(mask): # Of the people alive, in order
                    full = np.zeros(len(mask), dtype=bool)
                    full[people.auids] = keep
                    keep = full
            mask &= keep[:len(mask)]
        inds = np.flatnonzero(mask)
        groups = self.group_raw()[inds] if self.n_groups > 1 else np.zeros(len(inds), dtype=np.int64)
        weights = ss.results.agent_weights(self.sim)
        return np.bincount(groups, weights=None if weights is None else weights[inds], minlength=self.n_groups).astype(float)

    def groups_changed(self, uids=None):
        """
        Say that the level of some agents in a dimension has changed (or of any agent, if uids is None), so their groups are
        worked out again: called by code that changes a property of people that a dimension is made from (e.g. `people.patch`)
        """
        self._group_cache = None
        for engine in self.agent_engines(): # See ss.solvers.Agents.regroup()
            engine.regroup(uids)
        dirty = self._group_dirty
        if uids is None or dirty is False:
            self._group_dirty = False # Everyone
        else:
            self._group_dirty = (dirty or []) + [np.asarray(uids, dtype=np.int64)]
        return

    def group_raw(self):
        """
        In an agent-based run: the group of every agent, as an array indexed by UID

        Kept until `groups_changed()` says it has changed, and then only the groups of the agents named are worked out again;
        a dimension binned from a property that changes on its own, such as age, is checked on every step.
        """
        sim = self.sim
        cache = self._group_cache
        n = sim.people.uid.len_tot
        if cache is not None and cache[0] == sim.ti and len(cache[1]) == n: # The usual case, first, since this is called at every change of a state that is counted
            return cache[1]
        binned = any(strat.edges is not None for strat in self.strats)
        if cache is not None and not binned and len(cache[1]) == n:
            return cache[1]
        dirty = self._group_dirty
        self._group_dirty = None
        if len(self.strats) == 1 and not binned and self.group_fold is None and sim.people[self.strats[0].attr].raw.dtype.kind in 'iu': # One dimension, whose property is the level (see Strat.people_arr()): it is the group too, so nothing is kept
            raw = sim.people[self.strats[0].attr].raw
            self._group_cache = (sim.ti, raw, [raw])
            return raw
        shared = len(self.strats) == 1 # With one dimension, the groups are its levels: one array is kept for both
        kept = self._level_cache
        if isinstance(dirty, list) and not binned and kept is not None and '' in kept and len(kept['']) == n: # Only some agents have changed, and we know which: work out their groups alone
            return self.regroup_known(np.unique(np.concatenate(dirty)), shared)
        people = sim.people
        kept = self._level_cache # The values each level was worked out from: most properties change rarely, and checking is much cheaper than working the levels out again
        if kept is None:
            kept = self._level_cache = dict()
        levels = []
        dtype = level_dtype(self.n_groups)
        mults = self.group_mults
        n = people.uid.len_tot
        rebuild = '' not in kept or len(kept['']) > n
        n0 = n if rebuild else len(kept['']) # Fewer than n if the people have grown since: the new agents' levels are added to what is kept, rather than all worked out again
        updates = [] # For each dimension whose values changed for some agents: who, their old level, and their new one
        for strat,mult in zip(self.strats, mults):
            raw = people[strat.attr].raw
            old = kept.get(strat.name)
            if old is not None and n0 < n and len(old[0]) == n0:
                old = kept[strat.name] = (np.concatenate([old[0], raw[n0:]]), np.concatenate([old[1], strat.level_of(raw[n0:])]))
            if old is None or len(old[0]) != len(raw):
                old = kept[strat.name] = (raw.copy(), strat.level_of(raw))
                rebuild = True
            else:
                if strat.edges is not None: # A binned property (e.g. age) changes for nearly everyone at each step, but only those who crossed an edge (or have no value) change level
                    inner = strat.edges[1:strat.n]
                    lo, hi = np.append(-np.inf, inner), np.append(inner, np.inf) # The bounds of each level, as digitize() bins them
                    idx = ss.solvers.numba.passes.crossed(raw, old[1], lo, hi)
                else:
                    idx = np.flatnonzero(old[0] != raw) # Usually few: those born, or who moved, since it was last worked out
                if len(idx):
                    before = old[1][idx]
                    levels_new = old[1] # In place, as above
                    levels_new[idx] = strat.level_of(raw[idx])
                    old[0][idx] = raw[idx]
                    old = kept[strat.name] = (old[0], levels_new)
                    updates.append((idx, before, levels_new[idx], int(mult)))
            levels.append(old[1])
        moved = None # The agents whose group changed, and their groups before and after
        if shared:
            kept[''] = levels[0] # Already up to date
            if updates and not rebuild:
                moved = updates[0][:3]
        elif rebuild:
            out = np.zeros(n, dtype=dtype)
            for level,mult in zip(levels, mults):
                out += level.astype(dtype)*int(mult) # Widened first: a level times its stride may not fit in the level's integers
            kept[''] = out
        else:
            out = kept['']
            if n0 < n:
                tail = np.zeros(n - n0, dtype=dtype)
                for level,mult in zip(levels, mults):
                    tail += level[n0:].astype(dtype)*int(mult)
                out = np.concatenate([out, tail])
            if updates:
                idx = updates[0][0] if len(updates) == 1 else np.unique(np.concatenate([u[0] for u in updates]))
                before = out[idx].copy()
            for idx_,before_,after,mult in updates:
                out[idx_] += (after.astype(dtype) - before_)*mult
            if updates:
                moved = (idx, before, out[idx])
            kept[''] = out
        self._group_cache = (sim.ti, self.folded(kept['']), levels)
        if moved is not None:
            self.regrouped(*moved)
        elif rebuild and cache is not None: # Worked out again from scratch: whatever keeps counts by group counts again
            for engine in self.agent_engines():
                engine.regroup()
        return self._group_cache[1]

    def regroup_known(self, uids, shared):
        """
        For group_raw(): the groups, once only some agents' levels have changed and we know which (see `groups_changed()`): theirs
        alone are worked out again. The agent engines were told already (by `groups_changed()`), so they are not told here.
        """
        sim = self.sim
        n = sim.people.uid.len_tot
        kept = self._level_cache
        levels = []
        out = kept[''] # Changed in place: the groups are only ever used straight away, so nothing holds the old ones
        for strat,mult in zip(self.strats, self.group_mults):
            raw = sim.people[strat.attr].raw
            old_raw, old_level = kept[strat.name]
            if len(old_raw) != n: # The arrays have grown since: work everything out
                self._group_dirty = False
                return self.group_raw()
            if len(uids):
                before = old_level[uids]
                after = strat.level_of(raw[uids])
                old_level[uids] = after
                old_raw[uids] = raw[uids]
                if not shared:
                    out[uids] += (after.astype(out.dtype) - before)*int(mult) # In the groups' integers, which may be wider than the levels'
            levels.append(old_level)
        self._group_cache = (sim.ti, self.folded(out), levels)
        return self._group_cache[1]

    def agent_engines(self):
        """ The engines of the declared modules run as agents, which keep counts by group """
        return [mod.engine for mod in getattr(self.sim, 'declared', []) if mod.engine.agents]

    def regrouped(self, uids, before, after):
        """ Some agents' groups have changed by themselves (e.g. they reached the next age group): the agent engines move them between the counts they keep by group (see `ss.solvers.Agents.moved_groups()`) """
        before, after = self.folded(before), self.folded(after)
        changed = before != after
        if not changed.any():
            return
        uids, before, after = uids[changed], before[changed], after[changed]
        for engine in self.agent_engines():
            engine.moved_groups(uids, before, after)
        return

    def folded(self, groups):
        """ The groups that agents are counted in: see `init_ragged()` """
        return groups if self.group_fold is None else self.group_fold[groups]

    def level_raw(self, d):
        """ In an agent-based run: the level of every agent in one dimension (by its position), as an array indexed by UID; people outside the dimension's `who=` have a level too, which counts nothing (see `level()`) """
        self.group_raw()
        return self._group_cache[2][d]

    def level(self, dim):
        """
        In an agent-based run: the level of every agent in one dimension, as an array indexed by UID, with -1 for people outside its `who=`, or outside the states it applies to (e.g. for a strain, people who are not infected)

        Args:
            dim (str/int): the dimension, by name or position

        Example:
            ```python
            sim.groups.level('risk') # 0, 1, 2 for each risk group; -1 for people the risk groups don't apply to
            sim.groups.level('resistance') # The set of strains each person carries; -1 for people outside the states of the infection
            ```
        """
        d = self.dim_index(dim) if isinstance(dim, str) else dim
        levels = self.level_raw(d)
        outside = self.outside_states(d)
        if outside is not None:
            levels = np.where(outside, -1, levels)
        if self.group_fold is None or self.group_inside[:, d].all():
            return levels
        inside = self.group_inside[self.group_raw(), d]
        return np.where(inside, levels, -1)

    def outside_states(self, d):
        """ In an agent-based run: whether each agent is outside the states a dimension applies to (`states=`, e.g. the states of an infection, for a strain), by UID, who have no level of it; None if it applies in every state """
        strat = self.strats[d]
        mod = next((mod for mod in self.sim.declared if any(s is strat for s in mod.graph.strats)), None) if strat.states is not None else None
        if mod is None:
            return None
        inside = np.zeros(self.sim.people.uid.len_tot, dtype=bool)
        for name in strat.states:
            inside |= mod[name].raw
        return ~inside

    def init_vals(self):
        """ In an agent-based run: assign each agent a level of every property they do not already have """
        sim = self.sim
        people = sim.people
        uids = people.auids
        joint = self.joint[0] if self.joint is not None and not self.joint_from_people else [] # A named population's sexes by age are the agents' own
        for d,strat in enumerate(self.strats):
            if strat.name in self.kept: # Properties the people came with, which are kept and binned (see ss.Sim.init_people())
                continue
            if strat.female is not None and d not in joint and strat.cond is None: # A sex dimension is people.female, whose fraction is the split: see init_people()
                self.set_sex(uids)
            elif strat.kind != 'age' and d not in joint and strat.cond is None: # Exactly the split, rounded to whole agents, in a random order
                order = np.argsort(self.rng(strat).rvs(uids), kind='stable')
                counts = ss.solvers.Compartmental.round_preserving(strat.fractions*len(uids)).astype(int)
                levels = np.repeat(np.arange(strat.n, dtype=level_dtype(strat.n)), counts) # As they are kept, to save memory
                people[strat.attr][uids[order]] = strat.value(levels)
        if joint:
            self.draw_joint(uids)
        for strat in self.strats: # A split given the levels of other dimensions, once those are known
            if strat.cond is not None:
                self.groups_changed()
                people[strat.attr][uids] = strat.value(strat.draw(sim, uids, self.rng(strat).rvs(uids)))
        if joint or any(strat.cond is not None for strat in self.strats): # A sex drawn with other dimensions sets people.female
            self.set_sex(uids, from_level=True)
        self.groups_changed()
        self.vals_set = True # Agents added from now on are placed as they are made: see place_new()
        return

    def draw_given(self, d, uids, rvs, known):
        """
        In an agent-based run: a level of dimension `d` (of the split over several dimensions, `self.joint`) for each of some agents, from uniform
        random numbers, given their levels of the others in it that are `known` (positions), summed over the rest; so drawing them one at a time draws them together
        """
        people = self.sim.people
        ds, grid = self.joint
        others = [dd for dd in ds if dd != d]
        grid = np.moveaxis(grid, ds.index(d), -1).sum(axis=tuple(k for k,dd in enumerate(others) if dd not in known))
        def levels(dd): # Each agent's level of a known dimension
            strat = self.strats[dd]
            if strat.female is not None:
                return np.where(people.female.raw[uids], strat.female, 1 - strat.female)
            return strat.level_of(people[strat.attr].raw[uids])
        rows = np.broadcast_to(grid[tuple(levels(dd) for dd in others if dd in known)], (len(uids), grid.shape[-1]))
        cdf = np.cumsum(rows, axis=1)
        cdf = cdf/np.maximum(cdf[:, -1:], 1e-300)
        return np.minimum((cdf <= rvs[:, None]).sum(axis=1), grid.shape[-1] - 1)

    def draw_joint(self, uids):
        """ In an agent-based run: the levels of a split over several dimensions at once, together, for some agents, given their age group if age is one of them """
        sim = self.sim
        people = sim.people
        ds, grid = self.joint
        ages = [i for i,d in enumerate(ds) if self.strats[d].kind == 'age']
        others = [i for i in range(len(ds)) if i not in ages]
        age = self.strats[ds[ages[0]]] if ages else None
        grid = np.moveaxis(grid, ages + others, list(range(len(ds)))).reshape(age.n if age else 1, -1) # Rows: the age group (one row if no age); columns: the other levels together
        row = age.level_of(people.age[uids]) if age else np.zeros(len(uids), dtype=int)
        cdf = np.cumsum(grid, axis=1)
        cdf = cdf/np.maximum(cdf[:, -1:], 1e-300)
        rvs = self.rng(self.strats[ds[others[0]]]).rvs(uids)
        cell = np.minimum((cdf[row] <= rvs[:, None]).sum(axis=1), grid.shape[1] - 1)
        for i,level in zip(others, np.unravel_index(cell, [self.strats[ds[i]].n for i in others])):
            people[self.strats[ds[i]].attr][uids] = self.strats[ds[i]].value(level)
        return

    def added(self, uids, placed=False, age_given=False):
        """
        In an agent-based run: what agents made by `people.grow()` need: their sex dimension, their levels (unless `placed`), and their traits

        Args:
            uids (uids): the new agents
            placed (bool): whether they were placed already (e.g. by a declared module: see `ss.solvers.Agents.add_people()`), which gives them their levels and traits
            age_given (bool): whether they were made with their ages; if not, the code that made them sets their properties afterwards, so their traits are drawn at the next step, from what it set (rather than, say, a fetus's trait by age from a default adult age)
        """
        sim = self.sim
        self.set_sex(uids) # A dimension called sex is people.female
        if placed:
            return
        if self.vals_set and self.strats: # E.g. newborns from ss.Births (or ss.Pregnancy's before the start), who would otherwise all be at the first level
            self.place_new(uids)
        if not age_given:
            sim.people.untraited.append((int(uids[0]), int(uids[-1]) + 1))
        else: # Their traits (ss.attr(dist)), as states get their defaults
            for mod in sim.declared:
                if getattr(mod.engine, '_started', False):
                    mod.engine.draw_traits(uids)
        return

    def place_new(self, uids):
        """
        In an agent-based run: the levels of agents added by a module written as code (e.g. `ss.Births`), drawn from each dimension's split, as the declared births draw them (see `ss.solvers.Agents.add_people()`)

        A newborn with a parent (`people.parent`) is in the parent's place (a dimension of kind "space"), and the others' places are
        drawn; a split over age and other dimensions is drawn from the newborn's age group.
        """
        sim = self.sim
        people = sim.people
        joint = self.joint[0] if self.joint is not None and not self.joint_from_people else [] # A named population's sexes by age are the agents' own
        if len(joint):
            self.draw_joint(uids)
        parent = people.parent.raw[uids]
        has_parent = parent >= 0
        for d,strat in enumerate(self.strats):
            if strat.kind in ['age', 'strain', 'disease'] or strat.female is not None or d in joint: # Ages are their own, a sex dimension is people.female (see set_sex()), newborns have no strain, and a joint split is drawn above
                continue
            drawn = uids
            if strat.kind == 'space' and strat.cond is None: # Born where the parent is; any without a parent are drawn
                people[strat.attr][uids[has_parent]] = people[strat.attr].raw[parent[has_parent].astype(int)]
                drawn = uids[~has_parent]
                if not len(drawn):
                    continue
            people[strat.attr][drawn] = strat.value(strat.draw(sim, drawn, self.rng(strat).rvs(drawn)))
        self.groups_changed(uids)
        return

    def set_sex(self, uids, from_level=False):
        """ In an agent-based run with a dimension called sex: its level for some agents from people.female (or, if from_level, the other way round) """
        sim = self.sim
        strat = next((strat for strat in self.strats if strat.female is not None), None)
        if strat is None:
            return
        people = sim.people
        if from_level:
            people.female[uids] = people.sex[uids] == strat.female
        else:
            people.sex[uids] = np.where(people.female[uids], strat.female, 1 - strat.female)
        return
