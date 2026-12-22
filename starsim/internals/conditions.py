"""
Conditions: who something applies to

A condition is written against the attributes of the people and modules in the
sim, e.g. `(ppl.age > 65) & ~sir.vaccinated`. Written before the sim exists, it
is lazy: an expression that is evaluated each time it is needed during a run, on
agents in an agent-based run and on groups in a compartmental one. A function of
the sim does the same job, for anything the operators cannot say.

Used with: agents and compartments; declared and coded modules
"""
import operator
import numpy as np
import sciris as sc
import starsim as ss
from .expressions import Shared

__all__ = ['Cond', 'Event', 'ref']

ops = {
    '>':operator.gt, '<':operator.lt, '>=':operator.ge, '<=':operator.le, '==':operator.eq, '!=':operator.ne,
    '&':operator.and_, '|':operator.or_, '+':operator.add, '-':operator.sub, '*':operator.mul, '/':operator.truediv,
}
comparisons = ['>', '<', '>=', '<=', '==', '!=']
ufunc_ops = dict(add='+', subtract='-', multiply='*', divide='/', true_divide='/', greater='>', less='<', greater_equal='>=', less_equal='<=', equal='==', not_equal='!=', bitwise_and='&', bitwise_or='|') # NumPy's names for the operators, as when a NumPy number comes first (np.float64(65) < ss.person.age)
leaves = ['people', 'state', 'dim', 'kind', 'array', 'incidence', 'event', 'memory', 'move']
memory_kinds = ['ever', 'n_times', 'since']


def in_years(a, b):
    """ Age is in years, so a duration beside it is read in years: `ss.person.age/ss.years(50)` is `age/50`, and `ss.person.age >= ss.months(18)` is `age >= 1.5` """
    if any(isinstance(x, Cond) and x.op == 'people' and x.args == ('age',) for x in (a, b)):
        return [x.years if isinstance(x, ss.Duration) else x for x in (a, b)]
    return a, b


class Cond(Shared): # A condition is never changed once made, and refers to modules by name, so is shared between copies of a sim
    """
    A lazy condition: an unevaluated expression over the arrays of the people and modules in a sim

    Conditions are not usually created directly: they are what comparisons and logical
    operators give when used on arrays that have not been initialized yet, on declared
    states, and on stratifications.

    Args:
        op (str): the operation: a leaf ('people', 'state', 'dim', 'kind', 'array', 'incidence', 'event', 'memory', 'move'), an operator, '~', or 'isin'
        args (list): the operands

    Examples:
        ```python
        ppl = ss.People(n_agents=10_000)
        S, I, R = ss.states(3)
        sir = ss.Disease(infection=S >> I @ 0.3*I, recovery=ss.Transition(I, R, dur=10))
        eligible = (ppl.age > 65) & sir.S
        ```
    """
    _is_cond = True
    state = None # For a declared state: the state itself, for a count of it in a rate ((I | R).n; see as_cond())
    path = None # For an event given by its path: the path, checked when the sim is initialized (see path_events())
    owner = None # For a dimension of a disease's own: the disease (see ss.Disease.stratify())

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """ A NumPy function of a condition (np.exp(b*ss.person.age), expit(...)) is an expression, for a rate; arithmetic and comparisons with NumPy numbers stay conditions """
        name = ufunc.__name__
        if method != '__call__' or kwargs:
            return NotImplemented
        elif name in ufunc_ops:
            return Cond(ufunc_ops[name], *[x.item() if isinstance(x, np.ndarray) and x.ndim == 0 else x for x in inputs])
        return ufunc(*[ss.internals.expressions.as_expr(x) if isinstance(x, Cond) else x for x in inputs])

    def __array_function__(self, func, types, args, kwargs):
        """ np.where() of a condition is an expression, for a rate (`np.where((ss.now > 2) & (ss.now < 3), 0.1, 0)`), as of an expression (see `ss.Expr.__array_function__()`) """
        return ss.internals.expressions.Expr.__array_function__(self, func, types, args, kwargs)

    def clip(self, min=None, max=None, out=None):
        """ The value kept between two values, as an expression for a rate (`np.clip(0.5*ss.person.age, 0, 1)` calls this; see `ss.Expr.clip()`) """
        return ss.internals.expressions.as_expr(self).clip(min, max)

    def __init__(self, op, *args):
        self.op = op
        self._args = args if op in leaves else tuple(as_cond(arg) for arg in args) # So e.g. a declared state can be an operand
        return

    @property
    def args(self):
        """ The operands; a dimension given as a product (`vx.held`) is named when it is read, since a product can be named after the condition is written """
        if self.op == 'dim' and not isinstance(self._args[0], str):
            return (self._args[0].dim,)
        return self._args

    def __repr__(self):
        op, args = self.op, self.args
        if op == 'people': return f'people.{args[0]}' if len(args) == 1 else f'people.get({args[0]!r}, {args[1]!r})'
        elif op in ['state', 'array']: return f'{modname(args[0])}.{args[1]}' if args[0] is not None else f'{args[1]}'
        elif op == 'dim':  return f'{args[0]}'
        elif op == 'kind': return f'{args[0].__name__}.held'
        elif op == 'move': return self.label
        elif op == 'incidence': return f'{args[0].name}.incidence(over={args[1]}, by={args[2]!r})'
        elif op == 'event': return modname(args[0]) + (f'.{args[1]}' if args[1] is not None else '')
        elif op == 'memory': return f'{args[0]!r}.{args[1]}'
        inner = lambda x: f'({x!r})' if ss.internals.expressions.op_of(x) is not None else repr(x)
        if op == '~':      return f'~{inner(args[0])}'
        elif op == 'isin': return f'{inner(args[0])}.isin({list(args[1])})'
        return ss.internals.expressions.join_binop(self, repr, a=args[0], b=args[1])

    def __bool__(self):
        errormsg = f'The condition {self} has no single truth value: it is evaluated when the sim runs. Use &, |, and ~ instead of "and", "or", and "not"; anything else can be written as a function of the sim.'
        raise TypeError(errormsg)

    def __gt__(self, other): return self.compare('>', other)
    def __lt__(self, other): return self.compare('<', other)
    def __ge__(self, other): return self.compare('>=', other)
    def __le__(self, other): return self.compare('<=', other)

    def compare(self, op, other):
        """ A comparison: with an expression (e.g. a fitted ss.par), an expression that is 1 or 0, for a rate; otherwise a condition """
        if isinstance(other, ss.internals.expressions.Expr):
            a = ss.internals.expressions.as_expr(self)
            return {'>':a.__gt__, '<':a.__lt__, '>=':a.__ge__, '<=':a.__le__}[op](other)
        return Cond(op, *in_years(self, other))

    def __eq__(self, other): return Cond('==', self, other)
    def __ne__(self, other): return Cond('!=', self, other)
    def __and__(self, other): return NotImplemented if defers(other) else Cond('&', self, other)
    def __or__(self, other):  return NotImplemented if defers(other) else Cond('|', self, unbracketed(self, other))
    def __rand__(self, other): return NotImplemented if defers(other) else Cond('&', other, self)
    def __ror__(self, other):  return NotImplemented if defers(other) else Cond('|', unbracketed(self, other), self)
    def __invert__(self):     return Cond('~', self)
    __hash__ = object.__hash__

    def __rshift__(self, other):
        """ (I | R) >> D: a set of states as the sources of a transition, the same as I + R >> D """
        states = state_objects(self)
        if states is None:
            errormsg = f'Only a set of states can be the sources of a transition, e.g. (I | R) >> D or I + R >> D, not the condition {self!r}'
            raise TypeError(errormsg)
        return ss.internals.expressions.total(states) >> other
    def __add__(self, other): return self.arith('+', self, other)
    def __sub__(self, other): return self.arith('-', self, other)
    def __mul__(self, other): return self.arith('*', self, other)
    def __truediv__(self, other): return self.arith('/', self, other)
    def __pow__(self, other): return self.arith('**', self, other)
    def __rpow__(self, other): return self.arith('**', other, self)
    def __radd__(self, other): return self.arith('+', other, self)
    def __rsub__(self, other): return self.arith('-', other, self)
    def __rmul__(self, other): return self.arith('*', other, self)
    def __rtruediv__(self, other): return self.arith('/', other, self)
    def __neg__(self): return self.arith('*', -1, self)

    @staticmethod
    def arith(op, a, b):
        """ Arithmetic on a condition: with an expression (a parameter, a state's count), a typed value (ss.peryear(0.02)), or a value by level or in time (ss.by, ss.timeseries), it is an expression for a rate, e.g. b*ss.person.age; otherwise a condition. A set of states (Ia | Is) is their sum, so 0.3*(Ia | Is) is 0.3*(Ia + Is) """
        a, b = in_years(*[ss.internals.expressions.as_expr(x) if ss.internals.expressions.states_of(x) is not None else x for x in (a, b)])
        if any(isinstance(x, (ss.internals.expressions.Expr, ss.TimePar, ss.by, ss.internals.parameters.TimeValue)) for x in (a, b)):
            return ss.internals.expressions.BinOp(op, a, b) # A value by level or in time is a parameter in it, as when it is the whole rate
        elif op == '**':
            return ss.internals.expressions.BinOp(op, a, b) # A power has no condition of its own
        return Cond(op, a, b)

    @property
    def time_in(self):
        """ For a set of states (`A | B`): the time since entering it from outside it, in the sim's unit (moves within the set do not reset it; NaN outside it) """
        return ss.internals.expressions.Clock(self.as_states('time_in'))

    @property
    def enter(self):
        """ For a set of states (`A | B`): the event of entering it from outside it (moves within the set are not entering it) """
        return Event('enter', self.as_states('enter'))

    @property
    def exit(self):
        """ For a set of states (`A | B`): the event of leaving it for a state outside it """
        return Event('exit', self.as_states('exit'))

    @property
    def ever(self):
        """ For an event (e.g. `screening.positive`): whether it has happened to each person, as a condition """
        return self.memory('ever')

    @property
    def n_times(self):
        """ For an event: how many times it has happened to each person, e.g. `screening.n_times >= 2` """
        return self.memory('n_times')

    @property
    def since(self):
        """ For an event: the time since it last happened to each person (infinite if never), e.g. `cytology.since >= ss.years(5)` """
        return self.memory('since')

    @property
    def n(self):
        """
        The number of people the condition holds for: in a rate, for a set of states (`(hiv.L | hiv.A).n`, the same as `(hiv.L + hiv.A).n`);
        in code, in a sim that has been initialized, the number now, under every solver (as agents, each counted by their weight and the
        sim's scale), e.g. `capacity=lambda sim: max(0.3*hiv.infected.n - (hiv.care == 'art').n, 0)`
        """
        mod = find_module(self)
        sim = getattr(mod, 'sim', None)
        if sim is not None and sim.initialized:
            return count_now(sim, self, mod)
        return ss.internals.expressions.Count(self.as_states('n'), kind='n')

    @property
    def frac(self):
        """
        For a set of states (`(E | I).frac`, the same as `(E + I).frac`), the fraction of the module's people in them: in a rate, as an
        expression; in code, in a sim that has been initialized, the fraction now, under every solver (as `n`)
        """
        states = self.as_states('frac')
        mod = find_module(self)
        sim = getattr(mod, 'sim', None)
        engine = getattr(mod, 'engine', None)
        if sim is not None and sim.initialized and engine is not None:
            return float(engine.frac([engine.graph.states[state.name] for state in states]))
        return ss.internals.expressions.Count(states, kind='frac')

    @property
    def total(self):
        """ For a set of states (`(E | I).total`, the same as `(E + I).total`), the number in them in the whole population """
        return ss.internals.expressions.Count(self.as_states('total'), kind='total')

    def as_states(self, kind):
        """ The states a condition is a set of, for `kind` (e.g. `n`, `time_in`, or `enter`) """
        states = state_objects(self)
        if states is None:
            more = '; in code, .n is the number now once the sim is initialized' if kind == 'n' else ''
            raise TypeError(f'{self!r}.{kind} is known only for a set of states (e.g. (sir.I | sir.R).{kind}){more}')
        return states

    @property
    def uids(self):
        """ The agents the condition holds for now, in a sim that is running or has run (agents only): e.g. `sim.interventions.screening.ever.uids`, everyone ever screened (the sim's copy of the delivery, not the one given, which the sim copies) """
        sim, mod = self.running_sim()
        auids = sim.people.auids
        return auids[np.asarray(self.evaluate_in(sim, mod), dtype=bool)[auids]]

    def memory(self, kind):
        if self.op != 'event' and not isinstance(self, Event):
            errormsg = f'.{kind} is the memory of an event (a delivery, an outcome of one such as screening.positive, a product, a declared transition such as tb.diagnosis, one branch of it, tr.to(B), or entering or leaving a state, sir.I.enter), not of {self!r}'
            raise TypeError(errormsg)
        return Cond('memory', self, kind)

    def isin(self, values):
        """
        Whether the value is one of some values, as a condition, e.g. `ppl.age.isin([1, 2])`

        Args:
            values (list): the values
        """
        return Cond('isin', self, tuple(values))

    def __getitem__(self, uids):
        """
        In a running sim, as agents: the condition's value for some agents (by UID), as code reads an array, so code and
        declarations share the names (e.g. `preg.since_birth[uids]`, `(preg.P & preg.lactating)[uids]`, `tb.diagnosis.n_times[uids]`)
        """
        return self.evaluate_in()[uids]

    @property
    def values(self):
        """ In a running sim, as agents: the condition's value for each agent alive, in the order of `sim.people.auids` (as `ss.Arr.values`) """
        sim, mod = self.running_sim()
        return self.evaluate_in(sim, mod)[sim.people.auids]

    def running_sim(self):
        """ For `cond[uids]`, `cond.values`, and `cond.uids`: the sim of a module the condition reads, and the module, as (sim, mod), once the sim is initialized and as agents """
        mod = find_module(self)
        sim = getattr(mod, 'sim', None)
        if sim is None and getattr(mod, '_given', False) and mod._copy:
            errormsg = (f'{self!r} has no values: "{mod.name}" was given to a sim, which runs a copy of each module it is given (so it can be given to other sims). '
                        f'Read the one that ran from the sim, e.g. sim.{mod.name}, or make the module with copy=False for the sim to run it itself')
            raise ValueError(errormsg)
        if sim is None or not sim.initialized:
            errormsg = f'{self!r} has no values yet: cond[uids] and cond.values are for a condition on a module in a sim that has been initialized'
            raise ValueError(errormsg)
        if not isinstance(sim.solver, ss.solvers.abm):
            raise ss.CapabilityError(f'{self!r}[uids] is a value for each agent, which exist only with solver="abm"; with solver="{sim.solver}", read the counts in its results')
        return sim, mod

    def evaluate_in(self, sim=None, mod=None):
        """ For `cond[uids]` and `cond.values`: the value for each agent (by UID), in the sim of a module the condition reads (see `running_sim()`) """
        if sim is None:
            sim, mod = self.running_sim()
        selector = Selector(sim, mod if getattr(mod, 'graph', None) is not None else None)
        try:
            out = self.eval(selector)
        except (KeyError, AttributeError) as e: # E.g. the memory of a declared transition that nothing in the model reads (tb.diagnosis.since), which is not kept
            raise ss.CapabilityError(f'{self!r} cannot be read: "{mod.name}" keeps it only when something in the model reads it (a condition, rate, or result), and nothing does ({e}); make the sim with ss.Sim(..., solver=ss.solvers.abm(keep_times=True)) to keep it') from e
        out = np.asarray(out)
        if out.ndim == 0:
            out = np.full(sim.people.uid.len_tot, out[()])
        return out

    def eval(self, ctx):
        """ Evaluate the condition; `ctx` supplies the value of each leaf (see `Selector`) """
        op, args = self.op, self.args
        if op in leaves:
            return ctx.leaf(self)
        elif op == '~':
            return ~as_bool(evaluate(args[0], ctx))
        elif op == 'isin':
            vals = [ctx.level(args[0], v) for v in args[1]]
            return np.isin(evaluate(args[0], ctx), vals)
        a, b = args
        if op in comparisons: # A level of a stratification can be given by its label, and an age must fall on a bin edge
            op, a, b = ctx.bands(op, a, b)
            a_val, b_val = ctx.level(b, a), ctx.level(a, b)
            a, b = ctx.check_edge(b, a_val), ctx.check_edge(a, b_val)
        a, b = evaluate(a, ctx), evaluate(b, ctx)
        if op in ['&', '|']:
            if not getattr(ctx, 'abm', True) and (has_event(args[0]) or has_event(args[1])): # In a compartmental run, the people an event happened to are a fraction of each state and group, and the other side is a condition, which holds for all of a group or none (two events together are agents only: see group_reasons())
                a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
                return np.clip(a*b if op == '&' else a + b - a*b, 0, 1)
            a, b = as_bool(a), as_bool(b)
        return ops[op](a, b)


def edge_list(edges):
    """ Bin edges as a list for a message, whole numbers without a decimal point, e.g. [0, 5, 0.5] """
    return [int(e) if e == int(e) else e for e in edges]


def on_edge(strat, value):
    """
    The edge of a binned dimension that a number falls on, or None: to within rounding, so that an age in weeks or days
    (`ss.weeks(6)`, 0.11506849... years) is on the edge written as printed (0.115068)
    """
    match = np.flatnonzero(np.isclose(strat.edges, value, rtol=0, atol=1e-6))
    return strat.edges[match[0]] if len(match) else None


def count_now(sim, cond=None, mod=None, by=None):
    """
    The number of people now for whom a condition holds, under every solver (as agents, each counted by their weight and the sim's scale);
    see `Cond.n`

    Args:
        sim (`ss.Sim`): the sim, initialized
        cond (Cond/State/Arr): the condition (default: everyone)
        mod (`ss.Module`): the module its states are looked up in (default: the one it reads)
        by (str/bool): instead, the number in each level of a dimension the model is stratified by (its name), or in each group (`True`), as an array
    """
    engine = getattr(mod, 'engine', None)
    selector = engine.selector if engine is not None else Selector(sim, mod)
    sel = selector.select(cond)
    if selector.abm:
        sel = np.asarray(sel, dtype=bool) & sim.people.alive.raw
        if sim.people.has_unborn: # Agents not yet born are not people yet (as in the result alive)
            sel[sim.people.unborn_uids()] = False
        if by is not None:
            return by_level(sim, sim.groups.count(sel)*sim.current_scale, by)
        weights = ss.results.agent_weights(sim)
        n = np.sum(weights[sel]) if weights is not None else np.count_nonzero(sel)
        return float(n*sim.current_scale)
    if engine is None:
        errormsg = f'the number now of {cond!r} needs a declared disease to count people in with solver="{sim.solver}"; run with solver="abm" to count agents'
        raise ss.CapabilityError(errormsg)
    if by is not None:
        return by_level(sim, np.sum(sel*engine.state_counts(), axis=0), by)
    return float(np.sum(sel*engine.state_counts()))


def by_level(sim, vals, by):
    """ Numbers by group (see `count_now()`) as numbers by level of a dimension (`by`, its name), or by group (`by=True`) """
    groups = sim.groups
    vals = np.broadcast_to(np.asarray(vals, dtype=float), (groups.n_groups,)).copy()
    if by is True:
        return vals
    d = groups.dim_index(by)
    if groups.group_fold is not None and not groups.group_inside[:, d].all():
        raise ss.CapabilityError(f'a count by "{by}" leaves out the people outside its who=, who are counted in groups with no level of it; count by group (by=True) instead')
    return np.bincount(groups.group_coords[:, d], weights=vals, minlength=groups.strats[d].n)


def find_module(cond):
    """ The first module (as an object, with its sim) that a condition reads, or None """
    stack = [cond]
    seen = set()
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, ss.Module):
            return x
        if isinstance(x, Cond):
            stack.extend(reversed(x._args))
        elif isinstance(x, (tuple, list)):
            stack.extend(reversed(x))
        elif isinstance(getattr(x, 'module', None), ss.Module): # A state or transition of a declared module
            return x.module
    return None


class Event(Cond):
    """
    Something that happens to people at a moment: going through a transition (`tr`), one branch of it
    (`tr.to(B)`), or entering or leaving a state or a set of states (`X.enter`, `(A | B).exit`), where
    entering a set means arriving from outside it

    An event is a condition, true for the agents it happened to from the moment they moved until the
    same point in the next step; it can be given to `when=` or `ss.on()`; it remembers, per person, whether (`.ever`), how often (`.n_times`),
    and how long ago (`.since`) it happened (agents only); and in a running sim, `.uids` are those agents.

    Args:
        kind (str): 'tr', 'to', 'enter', or 'exit'
        obj (Transition/list): the transition; or the states, as `ss.State`s or (module, name) pairs
        dst (State): for 'to', the destination
    """
    def __init__(self, kind, obj, dst=None):
        if kind == 'to' and not any(dst is d or getattr(dst, 'name', dst) == d.name for d in (obj.dest or [])):
            errormsg = f'{getattr(dst, "name", dst)} is not a destination of {obj.name} ({obj._arrow})'
            raise ValueError(errormsg)
        super().__init__('move', kind, obj, dst)
        return

    __hash__ = Cond.__hash__

    @property
    def kind(self):
        """ 'tr', 'to', 'enter', or 'exit' """
        return self.args[0]

    @property
    def obj(self):
        """ The transition, or the states entered or left """
        return self.args[1]

    @property
    def dst(self):
        """ For 'to', the destination """
        return self.args[2]

    @property
    def names(self):
        """ For entering or leaving: the names of the states """
        return [s.name if isinstance(s, ss.State) else s[1] for s in self.obj]

    @property
    def module(self):
        if self.kind in ['tr', 'to']:
            return getattr(self.obj, 'module', None) # None for a transition not yet part of a module (e.g. in an error message as it is declared)
        mods = [s.module if isinstance(s, ss.State) else s[0] for s in self.obj]
        return next((m for m in mods if m is not None), None)

    @property
    def dst_name(self):
        """ For 'to', the name of the destination """
        return getattr(self.dst, 'name', self.dst)

    @property
    def label(self):
        mod = modname(self.module)
        prefix = f'{mod}.' if mod else ''
        if self.kind in ['tr', 'to']:
            out = f'{prefix}{self.obj.name or f"({self.obj._arrow})"}' # By its source and destinations before it has a name
            return out if self.kind == 'tr' else f'{out}.to({self.dst_name})'
        names = self.names
        return f'{prefix}{names[0] if len(names) == 1 else "(" + " | ".join(names) + ")"}.{self.kind}'

    def spec(self):
        """ What the engine is asked for: see `ss.solvers.Agents.event_uids()` """
        if self.kind == 'tr':
            return dict(tr=self.obj.name)
        elif self.kind == 'to':
            return dict(tr=self.obj.name, to=self.dst_name)
        return {self.kind: self.names}

    @property
    def memory_key(self):
        """ The name its memory is kept under in its module (see `ss.solvers.Agents.record()`): the transition's, or e.g. `infection_to_I`, `I_enter` """
        if self.kind == 'tr':
            return self.obj.name
        elif self.kind == 'to':
            return f'{self.obj.name}_to_{self.dst_name}'
        return f'{"_".join(self.names)}_{self.kind}'

    @property
    def uids(self):
        """ The agents the event happened to, in a running sim """
        engine = getattr(self.module, 'engine', None)
        if engine is None:
            how = ' (a module given by name, as in ss.ref(), is found by the sim: use the event in when=)' if isinstance(self.module, str) else ''
            errormsg = f'{self.label} has no agents yet: .uids is for a module in a sim that has been initialized{how}'
            raise ValueError(errormsg)
        if not engine.agents:
            raise ss.CapabilityError(f'{self.label}.uids is a list of agents, which exist only with solver="abm".')
        return engine.event_uids(**self.spec())


class Named(Shared):
    """
    An event a module records that is not one of its transitions (e.g. `preg.live_birth`), or several events (a tuple of names), for `ss.internals.conditions.Event`

    It exists so that such events can be used wherever a transition can, e.g. in `when=`.

    Args:
        module (Module/str): the module that records it
        name (str/tuple): the name of the event, or of several
    """
    def __init__(self, module, name):
        self.module = module
        self.name = name
        self.dst = None
        return

    def __repr__(self):
        return f'{modname(self.module)}.{self.name}'


def unbracketed(cond, other):
    """ Raise an error for states and a transition joined by |, as in I | R >> D, which Python reads as I | (R >> D): the sources need brackets """
    if isinstance(other, ss.Transition) and state_objects(cond) is not None:
        errormsg = f'In "A | B >> C", Python applies >> before |, so it reads as A | (B >> C). Put brackets around the sources: (A | B) >> C, or write A + B >> C (here: | {other})'
        raise TypeError(errormsg)
    return other


def state_objects(cond):
    """ The declared states a condition is a set of (`I | R`, or one state), for a count of them in a rate; None if it is anything else """
    if not isinstance(cond, Cond): # E.g. ss.now > 3 in (ss.now < 2) | (ss.now > 3)
        return None
    elif cond.op == 'state':
        return None if cond.state is None else [cond.state]
    if cond.op == '|':
        parts = [state_objects(as_cond(arg)) for arg in cond.args]
        return None if any(p is None for p in parts) else list({id(s):s for p in parts for s in p}.values())
    return None


def set_states(cond):
    """ The states a condition is a set of (`A | B`, or one state), as (module, name) pairs; None if it is anything else """
    if cond.op == 'state':
        return [(cond.args[0], cond.args[1])]
    if cond.op == '|':
        parts = [set_states(as_cond(arg)) for arg in cond.args]
        return None if any(p is None for p in parts) else [s for p in parts for s in p]
    return None


class StatePath(Cond):
    """ `ss.ref('mod.X')`: a condition, with the events of entering and leaving the state """
    __hash__ = Cond.__hash__

    @property
    def enter(self):
        """ The event of entering the state, e.g. `when=ss.ref('ng.C').enter` """
        return Event('enter', [tuple(self.args)])

    @property
    def exit(self):
        """ The event of leaving the state """
        return Event('exit', [tuple(self.args)])


def ref(path):
    """
    A reference to a state or transition of a module by its path, resolved when the sim is initialized: for a module made before the others exist

    It stands for whatever is at the path: a state is a condition (the people in it), with `.enter` and `.exit` its events, as for a declared
    state; a transition (`'ng.cure'`) is its event, the people who went through it. A path as a string, wherever a keyword takes a condition
    or an event (`who='sir.I'`, `when='sir.infection'`), is the same as `ss.ref()` of it.

    Args:
        path (str): the module and the state or transition, e.g. `'hpv18.X'`

    Examples:
        ```python
        canceled = (S + P + C + L) >> Z @ ss.on(ss.ref('hpv18.X') | ss.ref('hpv31.X'))
        seek = ss.treat(drug, when=ss.ref('ng.C').enter) # For a module made from a string
        test = ss.screen(dx, when=ss.ref('ng.infection')) # The same as when='ng.infection'
        ```
    """
    parts = path.split('.') if isinstance(path, str) else []
    if len(parts) != 2 or not all(parts):
        errormsg = f'A path is "module.name", of a state or a transition, e.g. "hpv18.X" or "sir.infection"; not {path!r}'
        raise ValueError(errormsg)
    return StatePath('state', *parts)


def module_refs(cond):
    """ The names of the modules whose states, arrays, or events a condition reads (not those of a function of the sim) """
    out = {modname(c.module) if isinstance(c, Event) else modname(c.args[0]) for c in ss.internals.expressions.nodes(cond) if isinstance(c, Event) or (isinstance(c, Cond) and c.op in ['state', 'array'])}
    return out - {None}


def bounding_states(cond):
    """ The states a condition selects people from, as names (a superset of who it selects), or None if it can select anyone """
    if isinstance(cond, ss.State):
        cond = as_cond(cond)
    if not isinstance(cond, Cond):
        return None
    op, args = cond.op, cond.args
    if op == 'state':
        return {args[1]}
    a, b = [bounding_states(arg) for arg in args] if op in ['&', '|'] else (None, None)
    if op == '|':
        return None if a is None or b is None else a | b
    elif op == '&':
        return a if b is None else b if a is None else a & b
    return None


def check_clocks(amount, where, what):
    """ A modifier whose amount reads a clock needs a who= inside the clock's states, where the clock has a value """
    if where is not None and callable(where) and not isinstance(where, Cond): # Checked when it runs instead: see ss.modify.apply()
        return
    for clock in ss.internals.expressions.clocks_in(amount):
        names = set(clock.names)
        inside = bounding_states(where)
        if inside is None or not inside <= names:
            raise ValueError(f'{what} reads {clock}, which has a value only for people in {sc.strjoin(sorted(names))}, but applies to {"everyone" if where is None else where}.\n'
                                        f'     Add who={clock.to_str().rsplit(".", 1)[0]} (or a condition inside it).')
    return


def check_when(when):
    """ A function in when= is of the date alone; a condition on people (e.g. sir.I) goes in who=, and one on the population (d.I.n > 1000) is when= itself """
    if when is not None and (isinstance(when, (Cond, ss.internals.expressions.Expr, ss.State, ss.Arr)) or not callable(when)):
        errormsg = f'when= as a function is of the date of each step, true on the steps it happens (e.g. when=lambda now: now.month == 1); for {when}, a condition on people, use who='
        raise TypeError(errormsg)
    return when


def holds_now(when, sim):
    """ Whether a when= holds on this step: a function of the timeline, which reads only the time (see `ss.internals.timeline.of_date()`); who= is for functions of the sim """
    return bool(when(sim.t))


def on_people(cond):
    """ Whether a condition chooses among people or compartments: not one on the whole population (a count, a parameter), which applies to everyone or to nobody """
    if isinstance(cond, Cond):
        if cond.op == 'incidence':
            return cond.args[2] is not None # By group (see ss.Transition.incidence()), or else one number
        return cond.op in leaves or any(on_people(arg) for arg in cond.args)
    return isinstance(cond, ss.internals.expressions.Expr) and any(isinstance(leaf, (ss.State, ss.internals.expressions.Prop, ss.internals.expressions.Clock, ss.internals.expressions.attr, ss.internals.expressions.mother)) for leaf in cond.leaves)


def on_population(cond):
    """ Whether a condition is on the population as a whole (a count, a fraction, or a parameter, e.g. `sir.I.n > 1000`), and not on people or an event: it says when, not who """
    cond = as_cond(cond)
    return isinstance(cond, (Cond, ss.internals.expressions.Expr)) and not has_event(cond) and not on_people(cond)


def split_population(cond):
    """ A condition joined with & split into its part on people and its part on the population, as (people, population), either None if it has none """
    cond = as_cond(cond)
    if isinstance(cond, Cond) and cond.op == '&':
        parts = [split_population(arg) for arg in cond.args]
        return join('&', [p[0] for p in parts]), join('&', [p[1] for p in parts])
    return (None, cond) if on_population(cond) else (cond, None)


def has_population(cond):
    """ Whether a condition has a part on the population anywhere in it (e.g. `(ss.person.age < 5) | (sir.I.n > 10)`) """
    cond = as_cond(cond)
    if on_population(cond):
        return True
    return isinstance(cond, Cond) and cond.op in ['&', '|', '~'] and any(has_population(arg) for arg in cond.args)


def check_who_people(who, what):
    """
    who= says who something applies to, a condition on people; a condition on the population (a count, e.g. `sir.I.n > 1000`) says
    when, decided for everyone at once, so it goes in when=. One in who= raises, as does one joined to a condition on people, showing the split
    """
    if not isinstance(who, (Cond, ss.internals.expressions.Expr, ss.State)) or has_event(as_cond(who)): # An event in who= has its own error
        return who
    if on_population(who):
        errormsg = f'who= of {what} is who it applies to, a condition on people; {who!r} is a condition on the population, which says when, decided for everyone at once: give it as when={who!r} (joined with & to anything else in when=)'
        raise TypeError(errormsg)
    people, population = split_population(who)
    if population is not None:
        errormsg = f'who= of {what} joins a condition on people to one on the population, {population!r}, which says when, decided for everyone at once: split them, as who={people!r}, when={population!r}'
        raise TypeError(errormsg)
    if has_population(who):
        errormsg = f'who= of {what} is a condition on people, but {who!r} has a condition on the population joined with | or ~, which cannot be split into who= and when=: give who= as a function of the sim instead (e.g. who=lambda sim: ...)'
        raise TypeError(errormsg)
    return who


def holds(cond, sim, selector=None):
    """ Whether a condition on the population holds now, in a running sim (as agents or compartments) """
    selector = Selector(sim) if selector is None else selector
    return bool(np.any(np.asarray(selector.select(resolve_paths(cond, sim))) > 0))


def disjuncts(cond):
    """ The parts of a condition joined with | at its top level """
    cond = as_cond(cond)
    if isinstance(cond, Cond) and cond.op == '|':
        return disjuncts(cond.args[0]) + disjuncts(cond.args[1])
    return [cond]


def split_either(cond):
    """
    A when= of events joined with | to conditions on the population (`screening.positive | (sir.I.n > 1000)`), as (events, population,
    gate): what acts on the people an event happened to, what acts on everyone while it holds, and a condition on the population joined
    to the whole with & (`(screening.positive | (sir.I.n > 1000)) & (sir.I.n < 5000)`), which all of it needs; (cond, None, None) for
    anything else, which is read as before
    """
    cond = as_cond(cond)
    gate, rest = None, cond
    if isinstance(cond, Cond) and cond.op == '&': # A condition on the population joined to the whole with &
        parts = [cond.args[0], cond.args[1]]
        pops = [p for p in parts if on_population(p)]
        if len(pops) == 1:
            gate, rest = pops[0], next(p for p in parts if p is not pops[0])
    parts = disjuncts(rest)
    events = [p for p in parts if has_event(as_cond(p))]
    pops = [p for p in parts if on_population(p)]
    if not events or not pops or len(events) + len(pops) < len(parts): # Not an event or a condition on the population on either side: as before (an error, if a condition on people)
        return cond, None, None
    for ev in events:
        _, inner = split_events(as_cond(ev))
        if inner is not None and on_population(inner):
            errormsg = f'{cond} joins an event that has a condition on the population of its own ({inner}) to something else with |, so it is not clear what that condition is for. Give the condition to the whole, ((event | other) & condition), or make two events'
            raise TypeError(errormsg)
    return join('|', events), join('|', pops), gate


def defers(other):
    """ For Cond & other: whether `other` is a when= that takes a condition (`ss.schedule()`, `ss.on()`), which makes the join; times joined to a condition are an error, since they need ss.schedule() """
    if isinstance(other, (ss.schedule, ss.on)):
        return True
    if isinstance(other, (list, tuple, ss.date, ss.Duration)) or (isinstance(other, str) and other[:1].isdigit()):
        errormsg = f'{other!r} is a time (or times), which cannot be joined to a condition with & or |; for times while a condition on the population holds, use ss.schedule(): e.g. when=ss.schedule({other!r}) & (sir.I.n > 1000)'
        raise TypeError(errormsg)
    return False


def modname(mod):
    """ The name of a module that a condition refers to: kept as the module until it is needed, since a module can be named after the condition is written """
    return mod if (mod is None or isinstance(mod, str)) else mod.name


def leaf_states(cond):
    """ The state leaves of a condition, as (module, state name), with the module as given (an object, a name, or None) """
    return [(c.args[0], c.args[1]) for c in ss.internals.expressions.nodes(cond) if isinstance(c, Cond) and c.op == 'state']


def state_refs(obj):
    """ The states of named modules that the conditions of a module (e.g. an `ss.modify()` or a delivery, and its product) refer to, as (module name, state name), and the dimensions of a disease's own (e.g. `measles.age`), as (module name, dimension name) """
    out = []
    def walk(cond):
        for c in ss.internals.expressions.nodes(cond):
            if not isinstance(c, Cond):
                continue
            elif c.op == 'state':
                if modname(c.args[0]) is not None:
                    out.append((modname(c.args[0]), c.args[1]))
            elif c.op == 'dim':
                if c.owner is not None: # See ss.Disease.stratify()
                    out.append((modname(c.owner), c.args[0]))
            elif isinstance(c, Event): # The transition, or the states entered or left
                name = modname(c.module)
                if name is not None:
                    out.extend([(name, c.obj.name)] if c.kind in ['tr', 'to'] else [(name, n) for n in c.names])
        return
    for holder in [obj, getattr(obj, 'product', None)]:
        for val in (vars(holder).values() if holder is not None else []):
            if isinstance(val, (Cond, ss.State)):
                walk(as_cond(val))
            elif isinstance(val, ss.internals.expressions.Expr): # e.g. a modifier's amount, multiply=1 - 0.9*m.on
                for leaf in val.leaves:
                    if isinstance(leaf, ss.State):
                        walk(as_cond(leaf))
        if hasattr(type(holder), 'refs'): # On the class, since a miss on a delivery or product builds a message. The sources of the transitions a treatment moves people along, and the states a test is keyed by
            out += holder.refs()
    return out


def is_static(cond, sim):
    """ Whether a condition selects the same people in a compartmental run at every step: one on states and stratifications only (not on transitions, other arrays, counts, or a function of the sim) """
    if cond is None:
        return True
    if callable(cond) and not isinstance(cond, Cond):
        return False
    cond = as_cond(cond)
    if not isinstance(cond, Cond):
        return not isinstance(cond, ss.internals.expressions.Expr) # An expression (e.g. d.I.n > 1000) has a value that changes
    op, args = cond.op, cond.args
    dims = [strat.name for strat in sim.groups.strats]
    if op in ['dim', 'kind']:
        return True
    elif op == 'people':
        return args[0] in dims or (args[0] in ['female', 'male'] and any(getattr(strat, 'female', None) is not None for strat in sim.groups.strats)) # people.female and people.male are the levels of a sex stratification
    elif op == 'state':
        name = args[1]
        mods = [m for m in sim.declared if modname(args[0]) in [None, m.name]]
        return any(name in m.graph.states for m in mods) and not any(name in m.graph.transitions for m in mods)
    elif op == 'memory': # Whether an event of a delivery or product happened is a level (see ss.solvers.memory_layout())
        return args[1] == 'ever' and not isinstance(args[0], Event)
    elif op in ['array', 'incidence', 'event', 'move']:
        return False
    elif op == 'isin':
        return is_static(args[0], sim)
    return all(is_static(arg, sim) for arg in args)


def evaluate(obj, ctx):
    """ The value of one operand of a condition in `ctx` (a `Selector`), for `Cond.eval()`: a condition, an expression, a function of the sim, or a plain value """
    if isinstance(obj, Cond):
        return obj.eval(ctx)
    elif isinstance(obj, ss.internals.expressions.Expr) and not isinstance(obj, ss.State): # E.g. a clock compared with a duration
        return ctx.expr(obj)
    elif callable(obj) and not isinstance(obj, (ss.Arr, ss.Dist)): # A function of the sim, combined with a condition
        return ctx.select(obj)
    return obj


def person_cond(expr):
    """ Arithmetic on people's properties and states as a condition, which gives each person's value (1 or 0 for a state) """
    if isinstance(expr, ss.internals.expressions.BinOp) and expr.op in ops:
        return Cond(expr.op, person_cond(expr.a), person_cond(expr.b))
    elif isinstance(expr, ss.internals.expressions.Prop):
        return expr.cond
    elif isinstance(expr, ss.State):
        return as_cond(expr)
    elif isinstance(expr, ss.internals.expressions.par) and expr.literal and sc.isnumber(expr.raw):
        return expr.raw
    return expr


def as_bool(val):
    """ A stratification on its own is a condition: true for every level but the first (so for True, of False and True) """
    val = np.asarray(val)
    return val if val.dtype == bool else val > 0


def as_cond(obj):
    """ Convert the things that can stand for a condition (a declared state, an uninitialized array) to one """
    if isinstance(obj, Cond):
        return obj
    elif isinstance(obj, (ss.Event, ss.Product)): # A delivery (or product) as an event: the people who received it this step
        return Cond('event', obj, None)
    elif isinstance(obj, ss.strains.Strain): # The people who carry it, whichever side of & or | it is on
        return obj.cond
    elif isinstance(obj, ss.solvers.CountState): # A declared state after a compartmental run (e.g. sir.S once sir has run): the state it counts
        return as_cond(obj.state)
    elif isinstance(obj, ss.State): # Looked up by name when the sim runs, since the sim works on copies
        out = Cond('state', getattr(obj, 'module', None), obj.name)
        out.state = obj # The declared state itself, for a count of it in a rate ((I | R).n)
        return out
    elif isinstance(obj, (ss.Transition, ss.internals.dimensions.Transfer)): # An event, since people go through it
        return Event('tr', obj)
    elif isinstance(obj, ss.Arr):
        return from_arr(obj)
    elif isinstance(obj, ss.internals.expressions.Expr) and not isinstance(obj, ss.internals.expressions.par): # A declared sum of states (infected = P + A + C): being in any of them
        split = ss.internals.expressions.linear(obj, die=False)
        if split is None:
            return obj
        const, terms = split
        states = list(terms)
        if const is None and states and all(isinstance(s, ss.State) and s.people and ss.internals.expressions.is_one(c) for s,c in terms.items()):
            return join('|', [as_cond(s) for s in states])
    return obj


def is_event(cond):
    """ Whether a condition is an event (or events combined): the people something happened to on this step """
    if not isinstance(cond, Cond):
        return False
    if cond.op in leaves:
        return cond.op in ['event', 'move']
    return all(is_event(arg) for arg in cond.args)


def has_event(cond):
    """ Whether a condition has an event in it """
    return isinstance(cond, Cond) and any(isinstance(c, Cond) and c.op in ['event', 'move'] for c in ss.internals.expressions.nodes(cond))


def group_reasons(cond, sim):
    """
    What in a condition only agents can evaluate, found from its structure without evaluating it: a mother's
    state, a function of uids, events combined (`a.positive | b.positive`), a property of people that is not a
    dimension (`people.age` with no age groups), or a binned property compared with a number inside a bin
    """
    if isinstance(cond, ss.internals.expressions.mother):
        return [f'{cond} reads each person\'s mother, which only agents know']
    if callable(cond) and not isinstance(cond, (Cond, ss.internals.expressions.Expr)):
        return [f'the function "{getattr(cond, "__name__", "function")}" takes uids'] if ss.utils.takes_uids(cond) else []
    if isinstance(cond, Cond) and cond.op == 'people' and not is_static(cond, sim):
        prop = cond.args[0]
        if prop in ['female', 'male']:
            example = "sex=['female', 'male']"
        else:
            example = f'{prop}=[...]'
        return [f'a condition uses people.{prop}, which is not a dimension; stratify by it (sim.stratify({example})) to run as compartments']
    if not isinstance(cond, Cond) or cond.op in leaves:
        return []
    out = []
    if cond.op in ['&', '|'] and has_event(cond.args[0]) and has_event(cond.args[1]):
        out.append(f'{cond} combines events, whose shared people only agents follow')
    if cond.op in comparisons:
        for x,v in [cond.args, cond.args[::-1]]:
            if isinstance(x, Cond) and x.op == 'people' and sc.isnumber(v) and not isinstance(v, (bool, np.bool_)):
                strat = next((strat for strat in sim.groups.strats if strat.name == x.args[0]), None)
                if strat is not None and strat.edges is not None and on_edge(strat, v) is None and strat.edges[0] < v:
                    out.append(f'a condition uses people.{x.args[0]} and {v:n}, which falls inside a bin of {x.args[0]} (as compartments, add {v:n} as a bin edge: stratify({x.args[0]}={edge_list(sorted(set(strat.edges.tolist() + [v])))}))')
    for arg in cond.args:
        out += group_reasons(arg, sim)
    return out


def rebind(cond, memo):
    """ The condition with the transitions of its events replaced by their copies in `memo`, as `ss.internals.expressions.rebind()` for an expression: e.g. `vax = ss.Transition(R, V, when=recovery)` in a class is of each instance's copy of `recovery`; a condition is not copied (see `Cond.__copy__()`), so this is a new one if anything changed """
    if isinstance(cond, Event):
        if cond.kind in ['tr', 'to'] and id(cond.obj) in memo:
            return Event(cond.kind, memo[id(cond.obj)], memo.get(id(cond.dst), cond.dst))
        elif cond.kind in ['enter', 'exit'] and any(id(st) in memo for st in cond.obj):
            return Event(cond.kind, [memo.get(id(st), st) for st in cond.obj])
        return cond
    return ss.internals.expressions.rebind(cond, memo) if isinstance(cond, Cond) else cond


def event_leaves(cond, memory=True):
    """ The event leaves of a condition, including those that its memory is read from (or, with `memory=False`, only those that select people on the step they happen) """
    if isinstance(cond, ss.internals.expressions.mother): # Read on the mother
        return event_leaves(cond.x, memory)
    if not isinstance(cond, Cond):
        return []
    if cond.op == 'memory':
        return [cond.args[0]] if memory else []
    elif cond.op in leaves:
        return [cond] if is_event(cond) else []
    return [leaf for arg in cond.args for leaf in event_leaves(arg, memory)]


def event_key(leaf):
    """ A leaf of a condition as (module name, name): of the transition for going through one (`Event('tr')`), otherwise its first two operands, e.g. (delivery, outcome) """
    if isinstance(leaf, Event) and leaf.args[0] == 'tr':
        return (modname(leaf.module), leaf.args[1].name)
    return (modname(leaf.args[0]), leaf.args[1])


def join(op, conds):
    """ Several conditions joined by an operator, or None if there are none """
    conds = [c for c in conds if c is not None]
    out = None
    for c in conds:
        out = c if out is None else Cond(op, out, c)
    return out


def path_events(cond):
    """ A path made an event (see `split_where()`) is the event of going through that transition, of a module made before that one exists """
    def fn(c):
        if not isinstance(c, StatePath):
            return c
        event = Event('tr', Named(*c.args))
        event.path = c # Checked when the sim is initialized: see check_path_events()
        return event
    return ss.internals.expressions.transform(cond, fn) if isinstance(cond, Cond) else cond


def path_module(sim, path):
    """ The module's name, the name, and the declared module (or None) of a path `'mod.name'`; a module may be given by its default name, e.g. 'sir' for an ss.SIR called measles """
    modname, name = path.args
    modname = ss.utils.own_name(sim._named_modules(), modname)
    return modname, name, next((m for m in sim.declared if m.name == modname), None)


def check_path_events(sim, cond, owner):
    """ Check that each path an event's when= gives (see `split_where()`) is a transition of a module in the sim """
    for leaf in event_leaves(cond) if isinstance(cond, Cond) else []:
        path = leaf.path
        if path is None:
            continue
        modname, name, mod = path_module(sim, path)
        if mod is not None and name in mod.graph.states:
            errormsg = f'when="{modname}.{name}" of "{owner}" is a state, a condition on people, which says who it reaches: give it as who="{modname}.{name}", or for entering it, when=ss.ref("{modname}.{name}").enter'
            raise TypeError(errormsg)
        if mod is None or name not in mod.graph.transitions:
            what = f'"{modname}" is not a declared module in the sim' if mod is None else f'"{name}" is neither a state nor a transition of "{modname}"; its transitions are {sc.strjoin(mod.graph.transitions.keys())}'
            errormsg = f'when="{modname}.{name}" of "{owner}" is a path to an event, but {what}'
            raise ValueError(errormsg)
    return


def resolve_paths(cond, sim):
    """
    A condition (or trigger) with each path in it (`ss.ref('mod.name')`, or a string) made whatever is at the path, once the sim is initialized:
    the event of a transition (or transfer), or the condition of being in a state; anything else (e.g. an array of a module written as code) stays a path
    """
    def fn(c):
        if not (isinstance(c, StatePath) or (isinstance(c, Cond) and c.path is not None)):
            return c
        path = c if isinstance(c, StatePath) else c.path
        modname, name, mod = path_module(sim, path)
        graph = getattr(mod, 'graph', None)
        if graph is not None and (name in graph.transitions or name in graph.transfers):
            if isinstance(c, StatePath):
                event = Event('tr', Named(modname, name))
                event.path = path
                return event
            return c
        elif graph is not None and name in graph.states:
            return path
        return c
    return ss.internals.expressions.transform(cond, fn) if isinstance(cond, Cond) else cond


def split_events(cond):
    """ Split a condition into its events and the rest, as (events, rest), either of which may be None """
    if not has_event(cond):
        return None, cond
    elif is_event(cond):
        return cond, None
    elif cond.op == '&':
        (ta, ca), (tb, cb) = split_events(cond.args[0]), split_events(cond.args[1])
        return join('&', [ta, tb]), join('&', [ca, cb])
    elif cond.op == '|':
        errormsg = (f'{cond} joins an event and a condition with |. A condition on people says who, so give the event as when= and the condition as who= '
                    f'(e.g. when=screening.positive, who=ss.person.female); an event or delivery also takes an event joined with | to a condition on the population, '
                    f'acting on either (when=screening.positive | (sir.I.n > 1000)), but a transition\'s when= takes only &')
        raise TypeError(errormsg)
    errormsg = f'{cond} applies "{cond.op}" to an event; an event is the people something happened to on this step, so it can be joined to others with | and &, and narrowed with & a condition, but not negated or compared'
    raise TypeError(errormsg)


def split_where(where):
    """ Split a trigger (a when=) into its events and the rest, as (trigger, condition); a path (`'measles.births'`, as `ss.ref('measles.births')`) is taken for a transition, and found when the sim is initialized (see `ss.solvers.resolve_paths()`) """
    if isinstance(where, str):
        return path_events(ref(where)), None
    trigger, rest = split_events(as_cond(where))
    return (None, where) if trigger is None else (trigger, rest) # As given if it has no event, since a state may not have its name yet


time_names = {'ti', 't', 'now', 'year', 'month', 'day', 'date', 'dt', 'dt_year', 'timevec', 'tvec', 'yearvec', 'datevec'} # What a function reads when it depends on time alone


def check_not_time(who, what):
    """ who= says who something applies to: a bare True, False, or number says nobody in particular, and a function that reads only the time (`lambda sim: sim.ti > 20`) says when, so each is an error """
    if isinstance(who, (bool, int, float, np.bool_, np.number)):
        errormsg = f'who= of {what} says who it applies to (a condition, a state, agents, or a function of the sim), not {who!r}; leave it out for everyone'
        raise TypeError(errormsg)
    names = None if isinstance(who, ss.Arr) else getattr(getattr(who, '__code__', None), 'co_names', None) # An array forwards attributes to its values, so is not asked
    if callable(who) and names and set(names) <= time_names:
        errormsg = f'who= of {what} says who it applies to, but {getattr(who, "__name__", "the function")} reads only the time ({sc.strjoin(sorted(set(names)))}), which says when it applies: give the window as start= and stop= (which go with any when=, e.g. when=screening.positive, start=2001), or when= as a function of the date, e.g. when=lambda now: now.month == 1'
        raise TypeError(errormsg)
    return who


def split_delivery(trigger=None, who=None, gate=None):
    """
    The trigger and the condition of a delivery, either of which may be None

    trigger (from when=) is what triggers it: an event (the people it happened to on this step), or events joined with | and &, or a
    transition by its path (`when='sir.infection'`). who chooses people or compartments: a condition on them (who is
    eligible). gate (from who=) is anything else that decides it: a condition on the population, a function of the sim, or a
    condition on people too. who and gate are joined with &, and neither takes an event.
    """
    when, where = trigger, gate # As given to the delivery: when= and who=
    for val in [who, where]:
        check_not_time(val, 'an event')
    for key,val in dict(when=when, who=who, where=where).items():
        if isinstance(val, (list, tuple)):
            errormsg = f'{"when" if key == "when" else "who"}= of an event takes one condition or event, not a list; join them with | (any of them) or & (all of them), e.g. when=a.positive | b.positive'
            raise TypeError(errormsg)
    trigger = None
    if when is not None:
        if isinstance(when, str):
            trigger, rest = split_where(when)
        else:
            cond = path_events(as_cond(when)) # A path (ss.ref('sir.infection')) is taken for a transition, as a string is (see split_where())
            if not isinstance(cond, (Cond, ss.internals.expressions.Expr)):
                errormsg = f'when= of an event, as a trigger, is another event (e.g. when=screening.positive, when=sir.infection, or a transition by its path, when="sir.infection"), not {when!r}'
                raise TypeError(errormsg)
            trigger, rest = split_events(cond)
        if trigger is None or rest is not None:
            what = 'a condition' if trigger is None else f'an event joined to a condition ({rest})'
            if trigger is None or on_people(as_cond(rest)):
                errormsg = f'when= of an event, as a trigger, is another event (e.g. when=screening.positive); {when!r} has {what}, which says who is eligible, so give it as who='
                raise TypeError(errormsg)
            where = join('&', [where, rest]) # An event joined to a condition on the population (when=screening.positive & (sir.I.n > 1000)): while it holds
    for key,val in [('who', who), ('where', where)]:
        if isinstance(val, str) and (len(val.split('.')) != 2 or not all(val.split('.'))):
            errormsg = f'{key}= of a delivery as a string is a state by its path, "module.state", e.g. {key}="sir.I" (as ss.ref("sir.I")), or the state itself ({key}=sir.I); not {val!r}'
            raise ValueError(errormsg)
    who, where = [ref(val) if isinstance(val, str) else val for val in [who, where]] # A state by its path, e.g. who='sir.I', as ss.ref('sir.I')
    for key,val in [('who', who), ('where', where)]:
        if val is not None and has_event(as_cond(val)):
            errormsg = f'who= of an event is a condition, who is eligible; {val} is an event (or has one), which triggers it, so give the event as when=, and any condition in who= (e.g. when=screening.positive, who=ss.person.age > 15)'
            raise TypeError(errormsg)
    if who is not None and not on_people(as_cond(who)):
        errormsg = f'who= chooses people or compartments, with a condition on them (e.g. who=sir.I, who=ss.person.age < 5); {who!r} does not, which is for a condition on people (a condition on the population, or a function of the sim, is joined to it with &)'
        raise TypeError(errormsg)
    if where is not None:
        cond = as_cond(where)
        if not isinstance(cond, (Cond, ss.internals.expressions.Expr)) and not callable(cond):
            errormsg = f'who= of an event takes a condition on people or a function of the sim, and when= a condition on the population (e.g. when=d.I.n > 1000); not {where!r}'
            raise TypeError(errormsg)
    return trigger, join('&', [who, where])


def from_arr(arr):
    """ The leaf for an array that has not been initialized: one of the people's own arrays, or a module's """
    if arr.name is None: # E.g. sim.people.role == 1, a result computed now, which a condition (read by name when the sim runs) cannot refer to
        errormsg = 'An unnamed array (e.g. sim.people.role == 1) cannot be part of a condition; write it on people instead, e.g. ss.person.role == 1'
        raise TypeError(errormsg)
    people = getattr(arr, 'people', None)
    if people is not None and people.states.get(arr.name) is arr:
        return Cond('people', arr.name)
    mod = getattr(arr, 'mod', None)
    return Cond('array', mod, arr.name)


def lazy(op, arr, other=None):
    """ The lazy condition for an operation on an array that has not been initialized """
    if op == '~':
        return Cond('~', from_arr(arr))
    return Cond(op, from_arr(arr), as_cond(other))


class Selector(sc.prettyobj):
    """
    Evaluates conditions for one module's engine, and holds the arithmetic for selecting people

    It exists so that one set of rules turns a condition into people as agents, or into fractions of groups as compartments.

    In an agent-based run, a selection is a boolean per agent (indexed by UID). In a
    compartmental run it is the fraction selected of each state in each group, an
    array of states by groups.

    Args:
        sim (`ss.Sim`): the sim
        mod (`ss.Module`): the module that states are looked up in, declared or written as code (if None, the first declared disease)
    """
    def __init__(self, sim, mod=None):
        self.sim = sim
        self.abm = isinstance(sim.solver, ss.solvers.abm)
        self.mod = mod if mod is not None else (sim.declared[0] if len(sim.declared) else None)
        graph = getattr(self.mod, 'graph', None) # A module written as code has no declared states
        self.states = [s.name for s in graph.people_states] if graph is not None else []
        return

    @property
    def shape(self):
        """ The shape of a selection: agents, or states by groups """
        return (self.sim.people.uid.len_tot,) if self.abm else (max(len(self.states), 1), self.sim.groups.n_groups)

    def everyone(self):
        return np.ones(self.shape, dtype=bool if self.abm else float)

    def nobody(self):
        return np.zeros(self.shape, dtype=bool if self.abm else float)

    def of_uids(self, uids):
        """ As agents: a selection of these agents """
        out = self.nobody()
        out[uids] = True
        return out

    #%% Leaves

    def module(self, name):
        sim = self.sim
        if name is None:
            return self.mod
        mods = sim.__dict__.setdefault('_modules_by_name', {}) # Kept on the sim (each leaf of each condition asks, every step)
        if name not in mods: # By its name, else its default name (see ss.utils.find_module())
            mods[name] = ss.utils.find_module(sim.modules, name, error=sc.KeyNotFoundError)
        return mods[name]

    def in_states(self, names):
        """ Whether each agent is in any of some states; or which rows those states are """
        if self.abm:
            out = np.zeros(self.shape, dtype=bool)
            for name in names:
                out |= self.mod[name].raw
            return out
        return np.array([name in names for name in self.states], dtype=bool)[:, None]

    def dim(self, name):
        """ The level of each agent or group in a stratification, as a position """
        sim = self.sim
        d = sim.groups.dim_index(name)
        if self.abm:
            strat = sim.groups.strats[d]
            raw = sim.people[strat.attr].raw
            if strat.edges is not None:
                out = np.clip(np.digitize(raw, strat.edges) - 1, 0, strat.n - 1)
            else:
                out = np.nan_to_num(raw).astype(int)
            if sim.groups.group_fold is not None and not sim.groups.group_inside[:, d].all(): # People outside the dimension's who= have no level of it
                out = np.where(sim.groups.group_inside[sim.groups.group_raw(), d], out, -1)
            outside = sim.groups.outside_states(d) # Nor do people outside the states it applies to, e.g. the uninfected for a strain
            if outside is not None:
                out = np.where(outside, -1, out)
            return out
        return sim.groups.group_levels[:, d][None, :]

    def leaf(self, cond):
        sim = self.sim
        op, args = cond.op, cond.args
        dims = [strat.name for strat in sim.groups.strats]
        if op == 'dim':
            return self.dim(args[0])
        elif op == 'kind': # Holds any product of this kind (`ss.Vaccine.held`)
            out = self.nobody()
            for product in sim.products():
                if isinstance(product, args[0]) and product.holds:
                    out = np.logical_or(out, self.dim(product.dim) > 0)
            return out
        elif op == 'incidence':
            return self.incidence(cond)
        elif op == 'event':
            return ss.solvers.deliveries.fired(self, cond)
        elif op == 'memory':
            return ss.solvers.deliveries.remembered(self, cond)
        elif op == 'move':
            reading = self.__dict__.get('reading') # A delayed delivery reading the events of the step before, which this reads only in this step (see ss.Event._delayed_arrivals())
            return self.nobody() if reading is not None and reading[0] != sim.ti else self.event_of(cond)
        elif op == 'people':
            name = args[0]
            if name in dims and not self.is_binned(name):
                return self.dim(name)
            elif name in dims and not self.abm and name != 'age': # A binned property, in a compartmental run: each group's worth (see ss.internals.dimensions.Strat.worth())
                d = dims.index(name)
                strat = sim.groups.strats[d]
                return sim.groups.group_vals(d, strat.worth(), outside=strat.worth() @ strat.fractions)[None, :]
            if len(args) > 1 and name not in sim.people: # ss.person.get(name, default), and nothing added the property
                return np.full(self.shape if self.abm else (1, sim.groups.n_groups), args[1])
            arr = sim.people[name] # In a compartmental run this is one value per group, and stops with a message if people are not stratified by it
            return arr.raw if self.abm else np.asarray(arr.raw)[None, :sim.groups.n_groups]
        name = args[1]
        mod = self.module(modname(args[0]))
        if args[0] is None: # A state or transition given without its module: look in this module first, then the others
            for other in [self.mod] + [m for m in sim.declared if m is not self.mod]:
                if getattr(other, 'graph', None) is not None and (name in other.graph.states or name in other.graph.transitions):
                    mod = other
                    break
        graph = getattr(mod, 'graph', None)
        if graph is not None and mod is self.mod and name in graph.states:
            if not graph.states[name].people:
                errormsg = f'The condition {cond} is on "{name}", which is a count, not a state of people'
                raise ValueError(errormsg)
            return self.in_states([name])
        elif graph is not None and (name in graph.transitions or name in graph.transfers): # A path to a transition (ss.ref('ng.cure')): the people who went through it this step
            return self.event(mod, name)
        elif not self.abm and graph is not None and name in graph.states and self.mod.name in getattr(self.dim_strat(mod.name), 'holders', []): # A state of a disease tracked jointly with this one: see ss.solvers.JointStates
            return np.isin(self.dim(mod.name), self.dim_strat(mod.name).state_levels[name])
        elif name in dims:
            return self.dim(name)
        elif not self.abm and graph is not None and name in graph.states: # Read person by person in a rate of another disease, which compartments do not track jointly
            raise ss.CapabilityError(f'the condition {cond} cannot run with solver="{sim.solver}".\n'
                                     f'     "{name}" is a state of another disease, "{mod.name}", which "{self.mod.name}" can read person by person only as agents. Run with solver="abm"; '
                                     f'or, for the fraction of people in it, use {mod.name}.{name}.frac.')
        elif not self.abm:
            raise ss.CapabilityError(f'the condition {cond} cannot run with solver="{sim.solver}".\n'
                                     f'     "{name}" is a per-agent attribute of "{mod.name}", not one of its states or a stratification. Run with solver="abm".')
        return mod[name].raw

    def incidence(self, cond):
        """ The number who went through a transition over a window, as a fraction of the people at the same level of a stratification, for each agent or group (see `ss.Transition.incidence()`) """
        sim = self.sim
        tr, over, by = cond.args
        mod = self.mod if tr.module is None else self.module(modname(tr.module))
        name = tr.name
        res = mod.results
        def strata(key): # By group; a result of a model without groups has no strata, so it is one group
            vals = getattr(res[key], 'strata', None)
            return np.asarray(vals if vals is not None else np.asarray(res[key].values)[:, None])
        ti = min(sim.ti, len(res[name]) - 1) # This step, whose stocks (the people at its start) are recorded already, and whose flows are not yet
        steps = 1 if over is None else ss.connectors.to_steps(sim, over)
        if getattr(mod.engine, 'rows', None) is not None: # The results by group are kept every few steps: the flows of the last steps are kept for this instead
            window = mod.engine.windows.get(name)
            if window is None or len(window) < steps:
                errormsg = f'{cond} cannot be read: the results of "{mod.name}" are kept by group every few steps, and the flows of its last steps were not kept for it; keep them more often with group_results=[...]'
                raise ValueError(errormsg)
            flows = sum((window[t % len(window)] for t in range(max(ti - steps, 0), ti)), np.zeros(window.shape[1]))
            people = mod.engine.people_now
        else:
            flows = strata(name)[max(ti - steps, 0):ti].sum(axis=0) # Over the steps before it
            people = sum(strata(key)[ti] for key,state in mod.graph.states.items() if state.people)
        level = np.zeros(len(flows), dtype=int) if by is None else np.maximum(sim.groups.group_levels[:, sim.groups.dim_index(by)], 0)
        num = np.bincount(level, weights=flows)
        den = np.bincount(level, weights=people)
        frac = np.divide(num, den, out=np.zeros(len(num)), where=den > 0)[level] # For each group
        if self.abm:
            return frac[sim.groups.group_raw()] if len(frac) > 1 else np.full(self.shape, frac[0])
        return frac[None, :]

    def event(self, mod, name, to=None):
        """ The people who went through a declared transition or transfer this step (to one destination, in a compartmental run: see `event_of()`) """
        engine = mod.engine
        if self.abm:
            return self.of_uids(engine.events.get(name, ss.uids()))
        if name in mod.graph.transfers: # The people who moved along a stratification this step
            raise ss.CapabilityError(f'the transfer "{name}" of "{mod.name}" as an event cannot run with solver="{self.sim.solver}" yet.\n'
                                     f'     Run with solver="abm", or leave the solver as "auto".')
        if self.mod is not None and mod is not self.mod: # Its fractions are of the states of another module
            raise ss.CapabilityError(f'the event {mod.name}.{name} cannot select people of "{self.mod.name}" with solver="{self.sim.solver}": a compartmental run does not follow which state of "{self.mod.name}" '
                                     f'the people who went through a transition of "{mod.name}" are in. Run with solver="abm", or use an event of "{self.mod.name}".')
        return engine.event_frac(name, to=to)

    def lineage(self, cond, depth=0):
        """ The events that the people of an event are all within: itself, the delivery it is an outcome of, the product, and what triggered the delivery, as (module name, outcome) """
        if not isinstance(cond, Cond) or depth > 50:
            return set()
        if cond.op == 'event':
            name, outcome = modname(cond.args[0]), cond.args[1]
            out = {(name, outcome), (name, None)}
            mod = self.module(name)
            if isinstance(mod, ss.Event):
                if mod.product is not None:
                    out |= {(mod.product.name, outcome), (mod.product.name, None)}
                out |= self.lineage(mod._trigger, depth + 1)
            return out
        elif cond.op in leaves:
            return {event_key(cond)} if is_event(cond) else set()
        return set() # Events combined are agents only (see group_reasons())

    def relation(self, ca, cb):
        """ How the people of two events are related: 'disjoint', 'a_in_b', 'b_in_a', or None if not known """
        la, lb = self.lineage(ca), self.lineage(cb)
        for name,o1 in la:
            if o1 is not None and isinstance(self.module(name), ss.Event) and any(n == name and o2 is not None and o2 != o1 for n,o2 in lb):
                return 'disjoint'
        key = lambda c: event_key(c) if isinstance(c, Cond) and c.op in leaves else None
        if key(cb) is not None and key(cb) in la:
            return 'a_in_b'
        elif key(ca) is not None and key(ca) in lb:
            return 'b_in_a'
        return None

    def event_of(self, event):
        """ The people an event (`tr`, `tr.to(B)`, `X.enter`, `X.exit`) happened to """
        mod = self.mod if event.module is None else self.module(modname(event.module))
        engine = mod.engine
        spec = event.spec()
        name = spec.get('tr')
        graph = getattr(mod, 'graph', None)
        if isinstance(name, str) and graph is not None and (name in graph.transitions or name in graph.transfers) and not (self.abm and 'to' in spec): # A declared transition or transfer (as compartments, also a branch of one)
            return self.event(mod, name, to=spec.get('to'))
        if self.abm:
            return self.of_uids(engine.event_uids(**spec))
        if 'tr' in spec:
            raise ss.CapabilityError(f'the condition {event} cannot run with solver="{self.sim.solver}" yet: it is an event that only agents record. Run with solver="abm".')
        kind, states = next(((k, v) for k,v in spec.items() if k in ['enter', 'exit']), (None, []))
        trs = [tr.name for tr in (graph.transitions.values() if graph is not None else []) if any(s.name in states for s in ((tr.dest or []) if kind == 'enter' else (tr.source or [])))]
        route = f'use the transition as the event, e.g. when={mod.name}.{trs[0]}' if trs else 'Run with solver="abm".'
        raise ss.CapabilityError(f'the condition {event} cannot run with solver="{self.sim.solver}" yet: entering or leaving a state as an event is agents only for now; {route}')

    def dim_strat(self, name):
        """ The stratification of the sim with a given name, if there is one """
        return next((strat for strat in self.sim.groups.strats if strat.name == name), None)

    def is_binned(self, name):
        sim = self.sim
        return sim.groups.strats[sim.groups.dim_index(name)].edges is not None

    def level(self, cond, value):
        """ A label of a stratification (e.g. 'high', or True) becomes its position; a duration compared with the time since an event, a number in the sim's unit """
        if isinstance(cond, Cond) and cond.op == 'memory' and isinstance(value, ss.TimePar):
            return ss.solvers.convert(value, self.sim.unit_base)
        if isinstance(cond, Cond) and cond.op in leaves and isinstance(value, (str, bool, np.bool_)):
            strat = self.dim_strat(cond.args[-1])
            if strat is not None and value in strat.labels:
                return strat.labels.index(value)
        return value

    def bands(self, op, a, b):
        """
        A binned dimension (e.g. `sir.age`, with bins [0, 5, 20]) compared with a number is compared with its bin edges:
        `sir.age < 5` is the people in the bins below 5, as a position (`< 1`)
        """
        is_dim = isinstance(a, Cond) and a.op == 'dim'
        if not is_dim or not sc.isnumber(b) or isinstance(b, (bool, np.bool_)) or not self.is_binned(a.args[0]):
            return op, a, b
        strat = self.sim.groups.strats[self.sim.groups.dim_index(a.args[0])]
        edges = edge_list(strat.edges)
        if op in ['==', '!=']:
            errormsg = f'The condition {a} {op} {b:n} compares the bins of "{strat.name}" ({sc.strjoin(strat.labels)}) with a number; give a bin by its label, e.g. {strat.name} == "{strat.labels[0]}", or a range by its edges, e.g. {strat.name} < {edges[-1]}'
            raise ValueError(errormsg)
        edge = on_edge(strat, b)
        if edge is None:
            errormsg = f'The condition {a} {op} {b:n} needs {b:n} to be an edge of the bins of "{strat.name}" ({edges}), since people are counted by bin; add it as an edge, or use one of those'
            raise ValueError(errormsg)
        index = int(np.flatnonzero(strat.edges == edge)[0])
        return ('<' if op in ['<', '<='] else '>='), a, index # Ages are continuous, so below an edge (or at most it) is the bins below it

    def check_edge(self, cond, value):
        """ In a compartmental run, an age threshold has to be the edge of an age group: the value, as that edge (see `on_edge()`) """
        if self.abm or not (isinstance(cond, Cond) and cond.op == 'people' and sc.isnumber(value)):
            return value
        name = cond.args[0]
        strat = self.dim_strat(name)
        if strat is not None and strat.edges is not None:
            edge = on_edge(strat, value)
            if edge is not None:
                return edge
            if strat.edges[0] < value:
                edges = edge_list(sorted(set(strat.edges.tolist() + [value])))
                raise ss.CapabilityError(f'a condition uses people.{name} and {value:n}, but the model\'s {name} bins are {edge_list(strat.edges)} and {value:n} falls inside a bin.\n'
                                         f'     Fix: add {value:n} as a bin edge, stratify({name}={edges}), or run with solver="abm".')
        return value

    #%% Selections

    def select(self, cond, uids=None):
        """
        Evaluate a condition, or a function of the sim, to a selection

        Args:
            cond (Cond/func/State/Arr/None): the condition; None selects everyone
        """
        sim = self.sim
        if cond is None:
            return self.everyone()
        if callable(cond) and not isinstance(cond, Cond):
            if ss.utils.takes_uids(cond):
                if not self.abm:
                    raise ss.CapabilityError(f'the function "{getattr(cond, "__name__", "function")}" cannot run with solver="{sim.solver}".\n'
                                             f'     It takes uids, which exist only per agent. Run with solver="abm".')
                out = ss.utils.call_fn(cond, self=self.mod, sim=sim, uids=sim.people.auids if uids is None else uids)
            else:
                out = ss.utils.call_fn(cond, self=self.mod, sim=sim)
        elif isinstance(cond, ss.Arr) and cond.initialized: # An array with values, e.g. sir.I | sir.R in a run as agents
            out = cond
        else:
            cond = as_cond(cond)
            out = cond.eval(self) if isinstance(cond, Cond) else self.expr(cond) if isinstance(cond, ss.internals.expressions.Expr) else cond
        return self.to_selection(out, cond)

    def expr(self, expr, mask=None):
        """ An expression of the model (a clock, a count, a parameter): one value per agent, or per group; given a mask, as agents, worked out only for those in it (0 for the others) """
        engine = self.mod.engine
        if self.abm:
            if mask is None:
                return engine.eval_for(expr, ss.uids(np.arange(self.shape[0])))
            uids = ss.uids(np.flatnonzero(mask))
            out = np.zeros(self.shape)
            out[uids] = engine.eval_for(expr, uids)
            return out
        return engine.eval(expr)

    def to_selection(self, out, cond=None):
        """ Convert what a condition returned (a boolean array, UIDs, or a lazy condition) to a selection """
        sim = self.sim
        if isinstance(out, (Cond, ss.State)):
            return self.select(out)
        if isinstance(out, ss.solvers.CountState):
            if out.engine.mod is not self.mod: # A state of another module, which may have the same name as one of this module's
                return self.select(Cond('state', out.engine.mod.name, out.state.name))
            return self.in_states([out.state.name]) * self.everyone()
        if self.abm:
            if isinstance(out, ss.uids):
                return self.of_uids(out)
            if isinstance(out, ss.Arr):
                out = out.raw
            out = np.asarray(out)
            if out.ndim == 0: # One value for everyone, e.g. a count compared with a number
                return np.full(self.shape, as_bool(out))
            if out.shape != self.shape:
                if out.ndim == 1 and len(out) == len(sim.people): # One value per active agent
                    mask = self.nobody()
                    mask[sim.people.auids] = out
                    return mask
                errormsg = f'The condition {cond} returned an array of shape {out.shape}; expected a boolean per agent or UIDs'
                if out.dtype.kind in 'iu': # Not read as UIDs, since an array as long as the people would then mean two things
                    errormsg += f'. If these are UIDs, return them as ss.uids(...), e.g. ss.uids([{sc.strjoin(out[:3])}{", ..." if len(out) > 3 else ""}])'
                raise ValueError(errormsg)
            return as_bool(out)
        if isinstance(out, ss.uids):
            raise ss.CapabilityError(f'the condition {cond} returned UIDs, which exist only per agent. In a compartmental run it has to return a boolean per group; or run with solver="abm".')
        if isinstance(out, ss.Arr):
            out = out.raw[:sim.groups.n_groups]
        out = np.asarray(out)
        if out.ndim == 1:
            if len(out) != sim.groups.n_groups:
                errormsg = f'The condition {cond} returned {len(out)} values; expected one per group ({sim.groups.n_groups})'
                raise ValueError(errormsg)
            out = out[None, :]
        out = out > 0 if out.dtype != bool and out.dtype.kind in 'iu' else out
        return np.broadcast_to(out, self.shape).astype(float)

    def per_person(self, val, convert=None, mask=None, owner=None):
        """ A value (a number, `ss.by`, or a function of the sim, and of `self`, the module it belongs to: `owner`, or the selector's module) as a scalar or one value per agent or per group; given a mask (see `expr()`), one that reads a clock is worked out only for those in it """
        sim = self.sim
        if isinstance(val, ss.internals.expressions.Expr) and any(isinstance(leaf, (ss.State, ss.internals.expressions.Prop)) for leaf in val.leaves): # Of people's properties or states (of any module), read for each person as who= reads them, e.g. multiply=1 - 0.9*meth.on
            val = person_cond(val)
        if isinstance(val, Cond): # E.g. multiply=ss.person.age/50
            val = val.eval(self)
            val = val.astype(float) if isinstance(val, np.ndarray) and val.dtype == bool else val
        if isinstance(val, ss.internals.expressions.Expr) and self.mod is not None: # A parameter (e.g. one that is fitted), or an expression of parameters
            val = self.expr(val, mask) if ss.internals.expressions.clocks_in(val) else self.mod.engine.eval(val) # One that reads a clock has a value for each agent
        if isinstance(val, ss.by):
            typed = None if convert is None else lambda v: convert(v) if isinstance(v, ss.TimePar) else v # Its typed values converted, as one given alone is (below)
            if self.abm and val.on_people(sim): # Read from each person
                return val.lookup(sim, convert=typed)
            ds, grid = val.grid(sim, convert=typed)
            return grid[tuple(self.dim(sim.groups.strats[d].name) for d in ds)]
        if callable(val) and not isinstance(val, ss.Dist):
            uids = {}
            if ss.utils.takes_uids(val): # A value for each agent alive, e.g. multiply=lambda sim, uids: ...
                if not self.abm:
                    raise ss.CapabilityError(f'the function "{getattr(val, "__name__", "function")}" cannot run with solver="{sim.solver}": it takes uids, which exist only per agent; give a value by group instead, e.g. multiply=ss.by(age=[1, 2])')
                uids = dict(uids=sim.people.auids)
            val = ss.utils.call_fn(val, self=self.mod if owner is None else owner, sim=sim, **uids)
        if isinstance(val, ss.TimePar) and convert is not None:
            val = convert(val)
        if isinstance(val, ss.Arr):
            val = val.raw if self.abm else val.raw[:sim.groups.n_groups]
        if ss.solvers.backends.jax.is_jax(val): # While the model is traced (see ss.solvers.Engine.xp)
            return val
        if np.ndim(val) == 0:
            return float(val)
        val = np.asarray(val, dtype=float)
        if self.abm:
            if len(val) != self.shape[0] and len(val) == len(sim.people):
                out = np.zeros(self.shape)
                out[sim.people.auids] = val
                return out
            return val
        return val[None, :] if val.ndim == 1 else val
