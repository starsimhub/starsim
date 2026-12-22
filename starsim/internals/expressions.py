"""
Expressions: the parameters (`ss.par`), counts, and arithmetic that rates, results, and conditions are made of, and how they are evaluated and printed

They exist so that a rate or result written once can be read by any solver, printed as an equation, and differentiated.
They belong to declared models, and a module written as code can also use `ss.par` and do arithmetic on such values.

Used with: agents and compartments; declared and coded modules
"""
import operator
import weakref
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['Expr', 'par', 'mother', 'attr']


#%% Helpers

def closest(name, options):
    """ The closest matches to a name (up to three, closest first), or all the options if none is close, for error messages """
    return sc.suggest(name, list(options), n=3) or list(options)


def did_you_mean(name, options):
    """ The end of a sentence in an error message: the closest matches to a name, e.g. "; did you mean S, I?", or "." if none is close; a name with no module (beta) is matched to the options' own names (sir.beta) """
    if not options:
        return '.'
    short = lambda opt: opt if '.' in name else opt.rpartition('.')[2]
    dists = sc.suggest(name, [short(opt) for opt in options], n=3, fulloutput=True) or {}
    best = min(dists.values(), default=0)
    close = [key for key,dist in dists.items() if dist <= best + 1 and dist < len(name)/2] # Not those much further away than the closest, nor any that differ in half the name or more (every one-letter state from another)
    matches = [opt for opt in options if short(opt) in close]
    return f'; did you mean {sc.strjoin(matches)}?' if matches else '.'


def total(items):
    """ The sum of some items (states, flows, or expressions), which need not be numbers, e.g. `total([S, I, R])` is `S + I + R` """
    return sum(items[1:], items[0])


#%% Expressions

class Shared:
    """ Something that is never changed once made, so copies of a sim share it rather than copying it """
    def __copy__(self): return self
    def __deepcopy__(self, memo): return self


class Nameable:
    """ Something declared in a class body (a state, transition, parameter, or outcome), which takes the name it is assigned to unless given one """
    def __set_name__(self, owner, name):
        if self.name is None:
            self.name = name
        return


def as_expr(obj):
    """ Convert an object to an expression: anything that is not one becomes an anonymous parameter """
    if isinstance(obj, Expr):
        return obj
    elif isinstance(obj, ss.internals.conditions.Cond): # A property of people (ss.person.age), or a condition, which is 1 or 0 for each person
        states = states_of(obj)
        if states is not None: # A set of states, Ia | Is, in a rate is the same as Ia + Is: exposure to the people in either
            return total(states)
        if ss.internals.conditions.on_population(obj) and (obj.op in cond_funcs or obj.op in arith): # On the time, parameters, or counts only, e.g. (ss.now > 2) & (ss.now < 3): the same function of them, so what it reads is seen
            args = [as_expr(arg) for arg in obj.args]
            return BinOp(obj.op, *args) if obj.op in arith else Func(cond_funcs[obj.op], *args)
        return Prop(obj)
    elif isinstance(obj, ss.internals.transitions.Transition) and obj.source is None: # e.g. S >> I + R @ 0.1, where @ binds before +
        errormsg = f'"@" binds before "+", so the destination of a transition is not a sum: several destinations are a dict of each and its fraction, e.g. ss.Transition(I, {{R: 0.9, D: 0.1}}, dur=10)'
        raise TypeError(errormsg)
    elif isinstance(obj, ss.internals.transitions.Transition):
        errormsg = f'A transition ({obj}) cannot be used inside a rate; did you mean one of its states?'
        raise TypeError(errormsg)
    elif obj is None or isinstance(obj, (int, float, complex, str, tuple, np.generic)): # A number cannot be told apart from an equal one, so each use is its own
        return par.inline(obj)
    wrapped = _wrapped.get(id(obj))
    if wrapped is None or wrapped.value is not obj: # The same object (e.g. beta = ss.seasonal(...)) used in several rates is one parameter, as if it were an ss.par
        wrapped = _wrapped[id(obj)] = par.inline(obj)
    return wrapped

cond_funcs = {'&':'logical_and', '|':'logical_or', '~':'logical_not', '>':'greater', '<':'less', '>=':'greater_equal', '<=':'less_equal', '==':'equal', '!=':'not_equal'} # The function each operator of a condition is (see as_expr())
_wrapped = weakref.WeakValueDictionary() # The parameter each object has been wrapped in, by id; the parameter holds the object, so the id is not reused while it lives


def states_of(cond):
    """ The states a condition joins with |, e.g. [Ia, Is] for Ia | Is, which means the same as Ia + Is in a rate or a count; None if it is anything else """
    if isinstance(cond, ss.internals.conditions.Cond) and cond.op == '|':
        return ss.internals.conditions.state_objects(cond)
    return None


arith = {'+':operator.add, '-':operator.sub, '*':operator.mul, '/':operator.truediv, '**':operator.pow} # For the values of expressions of parameters (see run_value())


def run_value(x):
    """ The value of an expression of parameters alone (e.g. 1 - dis.pars.eff_condom), with each parameter's current value (see `ss.Module._value()`); None if it reads anything else (a state, a count) """
    if isinstance(x, par):
        if x.literal or x.module is None:
            return x.raw
        elif isinstance(x.raw, ss.Dist): # Its engine reads it as its mean, which code should say if it means it
            errormsg = f'The parameter "{x.name}" of "{x.module.name}" is a distribution ({value_str(x.raw)}), which has no single value: use {x.name}.mean() for its mean, or draw from it'
            raise TypeError(errormsg)
        return x.module._value(x)
    elif isinstance(x, BinOp):
        a, b = run_value(x.a), run_value(x.b)
        return None if a is None or b is None else arith[x.op](a, b)
    elif isinstance(x, Expr):
        return None
    return x


def has_values(sim):
    """ Whether a sim's parameters have values for code (see `run_values()`): once the model is built and its modules are being given their values (`init_post()`), and from then on """
    return sim is not None and (sim.initialized or sim.__dict__.get('_valued', False))


def run_values(inputs):
    """
    The values to do arithmetic with, once the model is built: before then, arithmetic on a parameter builds an expression (part of
    the model); after, it is done on the parameters' current values, as code means it (e.g. `acts*(1 - disease.pars.eff_condom)`).
    None to build an expression: before the model is built (see has_values()), or if an input reads anything but parameters.
    """
    named = [leaf for x in inputs if isinstance(x, Expr) for leaf in x.leaves if isinstance(leaf, par) and not leaf.literal]
    if not named or Func.lowering or not all(has_values(getattr(leaf.module, 'sim', None)) for leaf in named):
        return None
    vals = [run_value(x) for x in inputs]
    if any(v is None for v in vals):
        return None
    if any(isinstance(x, ss.TimePar) for x in inputs): # With a typed value, a parameter that holds one is typed too (its current value is a number in the sim's unit), so e.g. ss.weeks(40) - preg.pars.loss_threshold is a duration in weeks
        for i,(x,v) in enumerate(zip(inputs, vals)):
            if isinstance(x, par) and isinstance(x.raw, ss.TimePar) and sc.isnumber(v):
                unit = x.module.sim.unit_base # E.g. 'year'
                vals[i] = (ss.internals.time.get_dur_class(unit) if x.raw.timepar_type == 'dur' else ss.internals.time.get_rate_class(f'per{unit}'))(v) # A rate's current value is per unit (see ss.Module._value())
    return vals


def binop(op, a, b):
    """ Arithmetic on an expression: another expression, or a value once the model is built (see run_values()) """
    vals = run_values([a, b])
    return BinOp(op, a, b) if vals is None else arith[op](*vals)


def compare(name, a, b):
    """ A comparison of an expression, which is 1 or 0: another expression, or a value once the model is built (see run_values()) """
    vals = run_values([a, b])
    return Func(name, a, b) if vals is None else getattr(np, name)(*vals)


class Expr:
    """
    Base class for anything that can appear in a rate or a result: states,
    counts, parameters, and arithmetic on them.
    """
    _is_expr = True # Checked by ss.TimePar so e.g. ss.peryear(0.02) * N.n defers to the expression

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """ NumPy functions of an expression (np.minimum(I.n, K), np.exp(-k * I.n)) are expressions too, as is arithmetic with NumPy numbers """
        name = ufunc.__name__
        if method != '__call__' or kwargs:
            return NotImplemented
        vals = run_values(inputs)
        if vals is not None: # On the values, once the model is built, e.g. a coded network's np.maximum(acts*(1 - disease.pars.eff_condom), 0)
            return ufunc(*vals)
        elif name in binops:
            return BinOp(binops[name], *inputs)
        elif name == 'negative':
            return BinOp('*', -1, inputs[0])
        elif name == 'clip':
            return as_expr(inputs[0]).clip(*inputs[1:])
        return Func(name, *inputs) # Or a TypeError naming the functions a rate can use

    def clip(self, min=None, max=None, out=None):
        """
        The expression kept between two values (`np.clip(x, lo, hi)` calls this)

        Args:
            min (float): the lowest value; if None, no lower limit
            max (float): the highest value; if None, no upper limit
            out (None): not used; present since `np.clip()` passes it
        """
        out = self if min is None else Func('maximum', self, min)
        return out if max is None else Func('minimum', out, max)

    def __add__(self, other):      return binop('+', self, other)
    def __radd__(self, other):     return binop('+', other, self)
    def __sub__(self, other):      return binop('-', self, other)
    def __rsub__(self, other):     return binop('-', other, self)
    def __mul__(self, other):      return NotImplemented if isinstance(other, (ss.internals.transitions.Transition, ss.internals.transitions.outcome, ss.internals.transitions.FlowSum)) else binop('*', self, other) # A parameter times a flow is a fraction of the flow, e.g. rho * infection
    def __rmul__(self, other):     return binop('*', other, self)
    def __truediv__(self, other):  return binop('/', self, other)
    def __rtruediv__(self, other): return binop('/', other, self)
    def __pow__(self, other):      return binop('**', self, other)
    def __rpow__(self, other):     return binop('**', other, self)
    def __neg__(self):             return binop('*', -1, self)
    def __pos__(self):             return self
    def __abs__(self):             return np.absolute(self)
    def __mod__(self, other):      return np.remainder(self, other)
    def __rmod__(self, other):     return np.remainder(other, self)
    def __floordiv__(self, other): return np.floor_divide(self, other)
    def __rfloordiv__(self, other):return np.floor_divide(other, self)
    def __round__(self, ndigits=None): return self.round(ndigits or 0)

    def round(self, decimals=0, out=None):
        """ The expression rounded to `decimals` places, halves to even, as NumPy and Python round (`np.round(x)` and `round(x)` call this); `out` is not used """
        return np.rint(self) if not decimals else np.rint(self*10**decimals)/10**decimals

    def __array_function__(self, func, types, args, kwargs):
        """ NumPy functions that are not ufuncs: np.where() and np.interp() of an expression are expressions; the rest are NumPy's own """
        if func is np.where and len(args) == 3 and not kwargs:
            return Func('where', *args)
        elif func is np.interp and not kwargs and len(args) == 3:
            return interp(*args)
        return func._implementation(*args, **kwargs)
    def __and__(self, other):      return NotImplemented if ss.internals.conditions.defers(other) else ss.internals.conditions.Cond('&', self, other) # As a condition, e.g. hiv.on_art & (hiv.on_art.time_in >= ss.months(6))
    def __rand__(self, other):     return NotImplemented if ss.internals.conditions.defers(other) else ss.internals.conditions.Cond('&', other, self)
    def __or__(self, other):       return NotImplemented if ss.internals.conditions.defers(other) else ss.internals.conditions.Cond('|', self, other)
    def __ror__(self, other):      return NotImplemented if ss.internals.conditions.defers(other) else ss.internals.conditions.Cond('|', other, self)
    def __invert__(self):          return ss.internals.conditions.Cond('~', self)
    def __rmatmul__(self, other):    return ss.internals.transitions.split_at(other, self) # A split with its driver, e.g. {D: p_death, R: None} @ ss.days(8)
    def __lt__(self, other):       return compare('less', self, other) # Comparisons are 1 or 0, e.g. a capacity: rate * (Q.n < 20)
    def __le__(self, other):       return compare('less_equal', self, other)
    def __gt__(self, other):       return compare('greater', self, other)
    def __ge__(self, other):       return compare('greater_equal', self, other)

    def __bool__(self):
        """ An expression of parameters that hold numbers has a value now, e.g. `if cov_a + cov_b > 1:` in `__init__()`; one of states has none until the model runs """
        if all(isinstance(leaf, par) and sc.isnumber(leaf.raw) for leaf in self.leaves):
            return bool(ss.internals.parameters.const_value(self))
        errormsg = f'Cannot use the expression "{self}" where Python needs a single True or False; it has no value until the model runs'
        raise TypeError(errormsg)

    @property
    def n(self):
        """ The number in these states, e.g. (S + I + R).n; or a weighted count, each person counted by a value of theirs, e.g. (ss.by(biting=w)*I).n """
        return Count(*self._weighted_states(), kind='n')

    @property
    def n_infectious(self):
        """ The number in these states, each counted by their infectiousness (`rel_trans`, with the products and modifiers on it, times the state's), e.g. what people shed into an environment: shedding*A.n_infectious """
        return Count(*self._weighted_states(), kind='n', trans=True)

    @property
    def frac(self):
        """ The fraction of the module's people in these states """
        return Count(self._sum_states(), kind='frac')

    @property
    def total(self):
        """ The number in these states in the whole population: in a model with places, in every place, not only the same one as with .n """
        return Count(self._sum_states(), kind='total')

    def _sum_states(self):
        """ The states in a plain sum of states, e.g. S + I + R """
        return self._weighted_states(weights=False)[0]

    def _weighted_states(self, weights=True):
        """ The states in a sum of states, and a weight for each that is not 1 (or None if none), which may be a value per person (e.g. `ss.by(biting=w)*I + 0.5*E`): (states, weights); without `weights`, a plain sum """
        const, terms = linear(self)
        weighted = {state:coef for state,coef in terms.items() if not is_one(coef)}
        if const is not None or (weighted and not weights):
            errormsg = f'".n" needs a sum of states such as (S + I + R), each with a weight per person if any (e.g. (ss.by(biting=w)*I).n), and ".frac" and ".total" a plain sum; not "{self}"'
            raise TypeError(errormsg)
        for state,coef in weighted.items():
            if not state.people or any(isinstance(leaf, (ss.internals.transitions.State, Count, Clock, Flow, Stock)) for leaf in coef.leaves):
                errormsg = f'the weight of {state.name} in "{self}.n" is {coef}; a weighted count is of people, each counted by a value of theirs (a number, an ss.by, or a property of people), not by states or counts'
                raise TypeError(errormsg)
        return list(terms.keys()), weighted or None

    @property
    def leaves(self):
        """ All the leaves (parameters, states, and counts) in this expression """
        return [self]

    def __repr__(self):
        return format_expr(self)


class par(Nameable, Expr):
    """
    A named parameter with bounds, a prior, and provenance

    A plain number, typed quantity, or distribution is accepted wherever a parameter
    is; use `ss.par` when it needs a name, bounds (so it can be fitted), or a source.

    Args:
        value (any): a number, typed quantity (e.g. `ss.perday(0.1)`), distribution, or function
        bounds (list): the lower and upper bounds; a parameter with bounds can be calibrated
        prior (`ss.Dist`): the prior distribution, for calibration (a SciPy distribution, e.g. `scipy.stats.norm(0.5, 0.1)`, is taken as `ss.Dist(dist=...)`)
        source (str): where the value came from (shown under the parameter by `describe()`)
        doc (str): a description of the parameter (likewise)
        name (str): the name; if not given, taken from the keyword or variable it is assigned to
        label (str): a human-readable name

    Examples:
        ```python
        beta = ss.par(0.05, bounds=[0.01, 0.5])
        S, I, R = ss.states(3)
        infection = S >> I @ beta * I
        ```
    """
    def __eq__(self, other):
        """ A parameter is equal to itself, and to a number if it holds that number; compared with a number while it holds something else (e.g. a distribution), it raises, rather than silently being False """
        if isinstance(other, (int, float, np.number)) and not isinstance(other, bool):
            if sc.isnumber(self.raw):
                return self.raw == other
            errormsg = f'Cannot compare the parameter "{self.name or self}", which is {value_str(self.raw)}, with the number {other}; compare the value it holds, par.raw'
            raise TypeError(errormsg)
        return self is other

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = Expr.__hash__

    unit_of = None # For a bare number given in place of a typed value, the class of that value (e.g. ss.perday), whose unit it is in

    def __init__(self, value=None, bounds=None, prior=None, source=None, doc=None, name=None, label=None):
        if bounds is not None and isinstance(value, (dict, list, tuple)): # One pair of bounds cannot fit several values
            errormsg = f'ss.par() has bounds={bounds} for several values ({value}); to fit them, give each its own ss.par with bounds, e.g. dict(home=ss.par(0.1, bounds=[0.01, 1]), ...), or ss.par(ss.by(...), bounds=...) for a value for each level'
            raise ValueError(errormsg)
        if bounds is not None and (all(sc.isnumber(b) for b in bounds) or all(isinstance(b, ss.Duration) for b in bounds)) and bounds[0] > bounds[1]:
            errormsg = f'ss.par() has bounds={bounds}, the lower bound above the upper; give them as [low, high], e.g. bounds=[{bounds[1]}, {bounds[0]}]'
            raise ValueError(errormsg)
        self.value = value
        self.bounds = bounds
        if prior is not None and not isinstance(prior, ss.Dist):
            if not hasattr(prior, 'logpdf') or isinstance(prior, type) or not hasattr(prior, 'dist'): # SciPy's frozen distribution (scipy.stats.norm(0.4, 0.1)), not the family (scipy.stats.norm)
                errormsg = f'prior={prior!r} of ss.par() is not a distribution; give one, e.g. prior=scipy.stats.norm(0.4, 0.1)'
                raise TypeError(errormsg)
            prior = ss.Dist(dist=prior) # A SciPy distribution, e.g. scipy.stats.norm(0.5, 0.1), as an ss.Dist
        self.prior = prior
        self.source = source
        self.doc = doc
        self.name = name
        self.name_given = name is not None # Named when made (name=), not by the variable it is assigned to
        self.label = label
        self.literal = False # An anonymous value written inline, e.g. the 0.5 in 0.5*A (see par.inline())
        self.anonymous = False # Made from a value written inline rather than given as ss.par, so it stays anonymous once a module names it: transitions copied into another disease take their own copy (see ss.internals.declaring.reuse())
        self.slot = None # The kind of slot it fills: 'rate', 'dur', or None (a plain number)
        self.module = None # Set by the graph when the parameter is registered
        self.midpoint = None # The value it starts from, if it was given only bounds (a guess, which describe() marks)
        if value is None and bounds is not None: # Start a fitted parameter from the middle of its bounds, on the scale they are searched on (see sim.fit())
            low, high = bounds
            self.value = self.midpoint = float(np.sqrt(low*high) if low > 0 and high >= 10*low else (low + high)/2)
        return

    def __set_name__(self, owner, name):
        super().__set_name__(owner, name)
        self.attr_name = name # The attribute of the class it was declared as, by which a module written as code finds its own copy (see __get__())
        return

    def __get__(self, obj, objtype=None):
        """ Declared in the class body of a module written as code: read from an instance, the instance's own copy, which holds its value (see `ss.Module.define_class_parts()`) """
        pars = getattr(obj, '__dict__', {}).get('pars')
        bounded = getattr(pars, '_bounded', None) if isinstance(pars, ss.Pars) else None
        if bounded:
            return bounded.get(self.__dict__.get('attr_name'), self)
        return self

    @classmethod
    def inline(cls, value, name=None):
        """ An anonymous value written inline, e.g. the 0.5 in `0.5*A`, kept as a number rather than made a parameter of the module; not for the user """
        out = cls(value, name=name)
        out.literal = out.anonymous = True
        return out

    def __getattr__(self, attr):
        """ The methods of a distribution or time value are its parameter's, as in a module written as code, e.g. `sir.pars.dur_inf.set(mean=8)` """
        value = self.__dict__.get('_value') # Not self.value, which would recurse while unpickling
        if not attr.startswith('_') and isinstance(value, (ss.Dist, ss.TimePar)):
            return getattr(value, attr)
        raise AttributeError(f"'par' object has no attribute '{attr}'")

    def __float__(self):
        """ A parameter that holds a number is that number, e.g. float(sir.pars.beta): the value it holds. Arithmetic on it, once the model is built, is its current value (in the sim's unit, with the modifiers on it applied) """
        if sc.isnumber(self.raw):
            return float(self.raw)
        errormsg = f'The parameter {f"{self.name!r} " if self.name else ""}is {value_str(self.raw)}, which is not a plain number; use its value, e.g. .raw, or arithmetic on it once the model is built for its current value'
        raise TypeError(errormsg)

    @property
    def value(self):
        return self.__dict__.get('_value')

    @value.setter
    def value(self, value):
        """
        A new value; one written in terms of this parameter (`sir.pars.beta = sir.pars.beta*2`) is in terms of its current value. A bare
        number in place of a typed value keeps its unit (`unit_of`), whatever the sim's `unit=` (see `ss.solvers.build.bare_units()`); once
        the model is built, it is in the sim's unit, as code reads the value (see `run_value()`), so the value read can be set back
        """
        if isinstance(value, Expr) and any(node is self for node in nodes(value)):
            value = folded(substitute(value, {id(self):par.inline(self.value)}))
        old = self.__dict__.get('_value')
        module = self.__dict__.get('module') # Not yet set while it is made
        sim = getattr(module, 'sim', None)
        if sc.isnumber(value) and isinstance(old, ss.TimePar) and has_values(sim) and sim.unit_base is not None: # E.g. 219 for sir.pars.beta*2 in a sim in years, when beta is ss.perday(0.3)
            value = old.to(sim.unit_base).replace(value).to(type(old))
        if not sc.isnumber(value):
            self.__dict__.pop('unit_of', None)
        elif isinstance(old, ss.TimePar):
            self.__dict__['unit_of'] = type(old)
        elif isinstance(old, ss.Dist) and isinstance(first := next(iter(old.pars.values()), None), ss.Duration): # E.g. a lognormal duration: a bare number is its duration, in its unit
            self.__dict__['unit_of'] = type(first)
        self.__dict__['_value'] = value
        if (cache := getattr(getattr(module, 'engine', None), 'cache', None)) is not None: # Values worked out from the old one, read again
            cache.clear()

    def in_own_unit(self, value):
        """
        A value for a sim that is already built (see `ss.Sim.restart()`), with a bare number in the unit of the value the model was built with, as
        a new sim takes it (see `ss.solvers.build.bare_units()`), rather than the sim's, in which code sets it; whatever units earlier restarts gave
        """
        if 'own_unit' not in self.__dict__:
            old = self.raw
            if isinstance(old, ss.Dist):
                old = next(iter(old.pars.values()), None)
                old = old if isinstance(old, ss.Duration) else None
            self.__dict__['own_unit'] = type(old) if isinstance(old, ss.TimePar) else None
        return self.own_unit(value) if self.own_unit is not None and sc.isnumber(value) else value

    @property
    def raw(self):
        """ The current value (the module holds this parameter itself, so a value set there is this one) """
        return self.value

    def merge(self, other):
        """
        Take what another parameter gives (its value, bounds, prior, and description), keeping this one's name and module, e.g. for `sir.pars.beta = ss.par(0.1, bounds=[0.05, 1])`

        Args:
            other (`ss.par`): the parameter to take values from
        """
        for attr in ['value', 'bounds', 'source', 'doc', 'label']:
            if getattr(other, attr) is not None:
                setattr(self, attr, getattr(other, attr))
        if other.bounds is not None or other.prior is not None: # New bounds come with their own prior, or none
            self.prior = other.prior
        return self

    def __repr__(self):
        bounds = f', bounds={self.bounds}' if self.bounds is not None else ''
        label = f', label={self.label!r}' if self.label else ''
        doc = f', doc={self.doc!r}' if self.doc and len(self.doc) < 40 else '' # A short description only
        return f'par({value_str(self.raw)}{bounds}{label}{doc})'


def value_str(val):
    """ String representation of a parameter value """
    if isinstance(val, float): return f'{val:n}'
    elif isinstance(val, ss.timeseries): return ss.internals.display.timeseries_str(val) # In a line, however many values it has
    elif isinstance(val, ss.internals.parameters.TimeValue): return repr(val)
    elif callable(val) and not isinstance(val, ss.Dist): return getattr(val, '__name__', 'function').replace('<lambda>', 'a lambda function')
    elif isinstance(val, ss.TimePar): return repr(val)
    elif isinstance(val, ss.by) and val.given: return f'by({", ".join(f"{k}={rounded(v)}" for k,v in val.given.items())})' # A value for each level, each to six figures as a number is
    return str(val)


def rounded(v):
    """ As text, numbers to six significant figures and time series in a line (see `value_str()`), in a list or a dict as given, as `value_str()` shows the values of an `ss.by` """
    if isinstance(v, dict):
        return '{' + ', '.join(f'{k!r}: {rounded(x)}' for k,x in v.items()) + '}'
    elif isinstance(v, (list, tuple, np.ndarray)):
        return '[' + ', '.join(rounded(x) for x in v) + ']'
    elif isinstance(v, (float, np.floating)):
        return repr(float(f'{v:.6g}'))
    return value_str(v) if isinstance(v, ss.timeseries) else repr(v)


def is_one(expr):
    """ Whether an expression is the literal number 1 """
    return isinstance(expr, par) and expr.literal and sc.isnumber(expr.value) and expr.value == 1


class Count(Expr):
    """
    The number of people (or things) in one or more states (`I.n`), that number as a fraction of the module's people (`I.frac`), or the number in the whole population (`I.total`, which in a model with places is not only the same place)

    A weighted count (`(ss.by(biting=w)*I).n`; `A.n_infectious`) counts each person by a value of theirs: `weights` by state (a value per person, e.g. an `ss.by`), and with `trans`, their infectiousness.
    """
    def __init__(self, states, weights=None, kind='n', trans=False):
        self.states = states
        self.weights = weights or None # {state: expression}, for those not counted as 1
        self.kind = kind
        self.trans = trans
        return

    @property
    def weighted(self):
        return self.weights is not None or self.trans


class Stock(Expr):
    """
    The number in a state, kept by group: what a bare state means in a result (`prevalence = I/N`)

    A bare state means something else in each place it can be written, and each is told apart when the
    model is made: in a rate, exposure to the people in it (`beta * I`); in a result, this; in a condition
    (`who=I`), being in it; and its number over every group is `I.n` (a `Count`).
    """
    def __init__(self, state):
        self.state = state
        return

    @property
    def name(self):
        return self.state.name


def changes(x):
    """
    How a value (e.g. a coverage, or an efficacy) can change during a run: `'never'` (a number, a typed value, an `ss.by` of them, or an expression of parameters that are, e.g.
    `ss.peryear(1)*uptake`), `'in time'` alone, so it can be worked out for every step before the run (`ss.timeseries`, `ss.seasonal`, `ss.now`, or an `ss.by` or expression of them), or `'in the run'` (anything else, e.g. a function of the sim)
    """
    kinds = ['never', 'in time', 'in the run']
    worst = lambda vals: max([changes(val) for val in vals], key=kinds.index, default='never')
    if isinstance(x, par):
        return changes(x.raw)
    elif x is None or sc.isnumber(x) or ss.solvers.backends.jax.is_jax(x) or (isinstance(x, ss.TimePar) and not isinstance(x, Expr)): # (A JAX value while the model is traced)
        return 'never'
    elif isinstance(x, ss.by):
        return worst(x.items)
    elif isinstance(x, ss.internals.parameters.TimeValue):
        return 'in time'
    elif isinstance(x, Expr) and all(isinstance(leaf, par) for leaf in x.leaves):
        return worst(x.leaves)
    return 'in the run'


def transform(obj, fn):
    """
    An expression or a condition with `fn` applied to each part, from the top: where it gives something else, that is the
    part; otherwise the part's operands (of arithmetic, a NumPy function, a condition in a rate, or a condition's operator) are transformed, and the part is made again only if any changed
    """
    new = fn(obj)
    if new is not obj:
        return new
    if isinstance(obj, BinOp):
        parts = [obj.a, obj.b]
    elif isinstance(obj, Func):
        parts = obj.args
    elif isinstance(obj, Prop):
        parts = [obj.cond]
    elif isinstance(obj, ss.internals.conditions.Cond) and obj.op not in ss.internals.conditions.leaves:
        parts = obj.args
    else:
        return obj
    new = [transform(part, fn) for part in parts]
    if all(a is b for a,b in zip(new, parts)):
        return obj
    if isinstance(obj, BinOp):
        return BinOp(obj.op, *new)
    elif isinstance(obj, Func):
        return Func(obj.name, *new, fn=obj.fn)
    elif isinstance(obj, Prop):
        return Prop(*new)
    out = object.__new__(type(obj)) # A condition, with what else it holds (e.g. the state it stands for)
    out.__dict__.update(obj.__dict__, _args=tuple(new))
    return out


def mapped(expr, func):
    """ An expression with `func` applied to each part that is not arithmetic or a NumPy function """
    return transform(expr, lambda e: e if isinstance(e, (BinOp, Func)) else func(e))


def as_stocks(expr):
    """ A result with each bare state in it read as the number in that state, by group (see `Stock`) """
    return mapped(expr, lambda e: Stock(e) if isinstance(e, ss.internals.transitions.State) else e)


def count_power(expr, kinds=('n', 'total')):
    """ How many counts of people (`I.n`) a rate is multiplied by, net of those it is divided by: 1 for `beta * I.n` (density-dependent), 0 for `beta * I.frac` or `k * N.n / S.n`; with `kinds=['frac']`, how many fractions of people (1 for `beta * I.frac`, frequency-dependent) """
    if isinstance(expr, Count):
        return int(expr.kind in kinds and all(getattr(s, 'people', True) for s in expr.states))
    elif isinstance(expr, BinOp):
        a, b = count_power(expr.a, kinds), count_power(expr.b, kinds)
        return a + b if expr.op == '*' else a - b if expr.op == '/' else max(a, b) if expr.op in ['+', '-'] else 0
    return 0


def dependence(rate, people=()):
    """
    How a rate per person grows with the people in states it counts: 'density' with their number (`beta*I.n`), 'frequency' with their
    fraction (`beta*I.frac`; or, given the states that are `people`, their number over the total of them, `beta*I.n/N.n`), or None
    """
    if rate is None:
        return None
    elif count_power(rate) > 0:
        return 'density'
    elif count_power(rate, kinds=['frac']) > 0:
        return 'frequency'
    num, den = factors(rate)
    if people and sum(is_total(f, people) for f in den) == 1 and sum(isinstance(f, Count) and f.kind == 'n' and all(st.people for st in f.states) for f in num) == 1: # Including a weighted count, (ss.by(w)*I).n/N.n
        return 'frequency'
    return None


class Prop(Expr):
    """ A property of people, or a condition, in a rate: each person's value (`ss.person.age`), or 1 for the people a condition holds for and 0 for the others (`ss.person.age > 65`); in a compartmental run, each group's value (a condition: the fraction of the group it holds for) """
    def __init__(self, cond):
        self.cond = cond
        return

    def leaves_of(self, op):
        """ The leaves of its condition of one kind, e.g. 'people' """
        return [c for c in nodes(self.cond) if isinstance(c, ss.internals.conditions.Cond) and c.op == op]

    @property
    def names(self):
        """ The properties of people it reads, e.g. ['age'] """
        return [c.args[0] for c in self.leaves_of('people') if len(c.args) == 1] # Not ss.person.get(name, default), which need not exist

    @property
    def arrays(self):
        """ The arrays of modules written as code that it reads, e.g. ['hiv.cd4'] """
        return [f'{ss.internals.conditions.modname(c.args[0])}.{c.args[1]}' for c in self.leaves_of('array')]


class Flow(Expr):
    """ The number of people who made a transition in the step, in a result: e.g. `infection / S`, the per-capita incidence """
    def __init__(self, tr):
        self.tr = tr
        return

    @property
    def name(self):
        return self.tr.name


def folded(expr):
    """ An expression of values alone (e.g. `perday(1) * 2`) worked out (`perday(2)`); otherwise the expression, with what can be worked out """
    if isinstance(expr, par) and expr.literal and not isinstance(expr.value, Expr):
        return expr.value
    if isinstance(expr, BinOp):
        a, b = folded(expr.a), folded(expr.b)
        if not isinstance(a, Expr) and not isinstance(b, Expr):
            try:
                return arith[expr.op](a, b)
            except Exception: # E.g. a distribution, which has no arithmetic: kept as an expression
                pass
        return BinOp(expr.op, a, b)
    return expr


def substitute(expr, subs):
    """ An expression with some parameters replaced, by id """
    return mapped(expr, lambda e: subs.get(id(e), e))


def unheld(expr):
    """ A rate with each parameter that holds an expression of states or counts (`ss.par(beta*I)`) replaced by that expression, since that is what it is: worked out as the rate is, under every solver, rather than as a value """
    def fn(e):
        if isinstance(e, par) and isinstance(e.value, Expr) and any(isinstance(part, (ss.internals.transitions.State, Count, HeldFrac)) for part in nodes(e.value)):
            if e.bounds is not None or e.prior is not None:
                errormsg = f'The parameter {e.name or ""} holds the rate {e.value}, which reads the model\'s states, so it cannot be fitted as a value; give the bounds or prior to the parameters inside it instead, e.g. beta = ss.par(0.3, bounds=[0.1, 1]) in ss.par(beta*I)'
                raise ValueError(errormsg)
            return unheld(e.value)
        return e
    return transform(expr, fn)


def interp(x, xp, fp):
    """ `np.interp(x, xp, fp)` of an expression x: straight lines between the points (xp, fp), and the ends beyond them, as a sum of a ramp for each line (`fp` may be expressions too) """
    xp = np.asarray(xp, dtype=float)
    if xp.ndim != 1 or len(xp) != len(fp) or len(xp) < 1 or np.any(np.diff(xp) <= 0):
        errormsg = f'np.interp() in a rate needs points xp that increase, and a value fp for each, not {len(xp)} points and {len(fp)} values'
        raise ValueError(errormsg)
    out = fp[0]
    for x0, x1, f0, f1 in zip(xp[:-1], xp[1:], fp[:-1], fp[1:]):
        ramp = np.clip(x, x0, x1)
        out = out + (f1 - f0)/(x1 - x0)*(ramp - x0 if x0 else ramp)
    return as_expr(out)


jax_funcs = [] # Each function of your own (@ss.jit) in a compartmental program, with how many arguments it takes, by its number there (the argument of kn.CALL)


def jax_index(fn, n):
    """ The number of a function of your own (@ss.jit) in a compartmental program, which the run in JAX looks up in `jax_funcs` """
    if (fn, n) not in jax_funcs:
        jax_funcs.append((fn, n))
    return jax_funcs.index((fn, n))


binops = dict(add='+', subtract='-', multiply='*', divide='/', true_divide='/', power='**')
comparisons = dict(less='<', less_equal='<=', greater='>', greater_equal='>=')


class Func(Expr):
    """
    A NumPy function of one or two expressions, e.g. `np.minimum(I.n, K)` or `np.exp(-k * I.n)`

    It exists so that NumPy functions keep working on expressions.
    """
    lowered = dict( # The functions written with those every backend has (in `names`), so every solver has them too; each is shown as itself, e.g. heaviside(x, 1) (expit is SciPy's, from scipy.special)
        expit = lambda x: 1/(1 + np.exp(-x)),
        heaviside = lambda x, h: Func('greater', x, 0) + h*(Func('greater_equal', x, 0) - Func('greater', x, 0)),
        sign = lambda x: Func('greater', x, 0) - Func('less', x, 0),
        tanh = lambda x: 2/(1 + np.exp(-2*x)) - 1,
        sinh = lambda x: (np.exp(x) - np.exp(-x))/2,
        cosh = lambda x: (np.exp(x) + np.exp(-x))/2,
        tan = lambda x: np.sin(x)/np.cos(x),
        exp2 = lambda x: 2**x,
        expm1 = lambda x: np.exp(x) - 1,
        log2 = lambda x: np.log(x)/np.log(2),
        log10 = lambda x: np.log(x)/np.log(10),
        log1p = lambda x: np.log(1 + x),
        square = lambda x: x*x,
        reciprocal = lambda x: 1/x,
        fabs = lambda x: np.absolute(x),
        fmin = lambda x, y: np.minimum(x, y),
        fmax = lambda x, y: np.maximum(x, y),
        hypot = lambda x, y: np.sqrt(x*x + y*y),
        float_power = lambda x, y: x**y,
        positive = lambda x: x,
        ceil = lambda x: -np.floor(-x),
        trunc = lambda x: np.sign(x)*np.floor(np.absolute(x)),
        remainder = lambda x, y: x - np.floor(x/y)*y, # The sign of y, as Python's %
        fmod = lambda x, y: x - np.trunc(x/y)*y, # The sign of x, as C's
        floor_divide = lambda x, y: np.floor(x/y),
        cbrt = lambda x: np.sign(x)*np.absolute(x)**(1/3),
        copysign = lambda x, y: np.absolute(x)*(1 - 2*Func('less', y, 0)),
        deg2rad = lambda x: x*(np.pi/180),
        radians = lambda x: x*(np.pi/180),
        rad2deg = lambda x: x*(180/np.pi),
        degrees = lambda x: x*(180/np.pi),
        arcsin = lambda x: 2*np.arctan(x/(1 + np.sqrt((1 - x)*(1 + x)))), # Accurate up to ±1
        arccos = lambda x: np.pi/2 - np.arcsin(x),
        arctan2 = lambda y, x: np.arctan(y/x) + np.pi*Func('less', x, 0)*(1 - 2*Func('less', y, 0)),
        arcsinh = lambda x: np.log(x + np.sqrt(x*x + 1)),
        arccosh = lambda x: np.log(x + np.sqrt(x*x - 1)),
        arctanh = lambda x: np.log((1 + x)/(1 - x))/2,
        logaddexp = lambda x, y: np.maximum(x, y) + np.log(1 + np.exp(-np.absolute(x - y))),
        logaddexp2 = lambda x, y: np.maximum(x, y) + np.log2(1 + 2**(-np.absolute(x - y))),
        equal = lambda x, y: Func('greater_equal', x, y)*Func('less_equal', x, y),
        not_equal = lambda x, y: Func('greater', x, y) + Func('less', x, y),
        logical_not = lambda x: 1 - np.not_equal(x, 0),
        logical_and = lambda x, y: np.not_equal(x, 0)*np.not_equal(y, 0),
        logical_or = lambda x, y: np.maximum(np.not_equal(x, 0), np.not_equal(y, 0)),
        logical_xor = lambda x, y: np.absolute(np.not_equal(x, 0) - np.not_equal(y, 0)),
        where = lambda c, x, y: np.not_equal(c, 0)*x + np.equal(c, 0)*y, # Both are worked out, so a value that is inf or nan where it is not chosen gives nan
    )
    native = dict(exp=1, log=1, sqrt=1, absolute=1, sin=1, cos=1, floor=1, rint=1, arctan=1, erf=1, minimum=2, maximum=2, less=2, less_equal=2, greater=2, greater_equal=2, latch=2) # Those every backend has (latch(on, off) is 1 from when `on` holds until `off` does, made from a modifier's until=: see ss.solvers.Compartmental.inline_modifiers())
    names = native | {k:f.__code__.co_argcount for k,f in lowered.items()} # The functions, and how many arguments each takes
    lowering = False # Whether a function is being written with others (see lower())
    scipy = ['expit', 'erf'] # The functions from scipy.special rather than NumPy (expit is lowered, so only erf is worked out by SciPy: see numpy())

    def __init__(self, name, *args, fn=None):
        if fn is None and name not in self.names:
            errormsg = (f'{name}() cannot be used in a rate (those that can are {sc.strjoin(f"np.{k}()" for k in self.names if k not in self.scipy + ["latch"])}, np.clip(), np.round(), np.interp(), expit(), and erf()); '
                        f'apply it as a factor instead, e.g. ss.modify(sir.infection, multiply=lambda sim: {name}(...))')
            raise TypeError(errormsg)
        if fn is None and self.names[name] != len(args):
            errormsg = f'np.{name}() takes {self.names[name]} argument{"s" if self.names[name] != 1 else ""} in a rate, not {len(args)}'
            raise TypeError(errormsg)
        self.name = name
        self.args = [as_expr(arg) for arg in args]
        self.fn = fn # A function of your own (@ss.jit), which only the run in JAX takes
        return

    @staticmethod
    def numpy(name, xp=np):
        """ The function of this name in NumPy, or in another NumPy (`xp`, e.g. jax.numpy), for working it out; erf() is SciPy's """
        if name == 'erf':
            import scipy.special
            return scipy.special.erf if xp is np else ss.solvers.backends.jax.jax().scipy.special.erf
        return getattr(xp, name)

    @property
    def leaves(self):
        return [leaf for arg in self.args for leaf in arg.leaves]

    def lower(self):
        """ The function written with those every backend has (see `lowered`), made once; or itself if it is one of them """
        if self.fn is not None or self.name not in self.lowered:
            return self
        if '_lower' not in self.__dict__:
            before, Func.lowering = Func.lowering, True # Written as an expression even once the model has values (see run_values()), since it is the same function of the parameters at every value
            try:
                self._lower = self.lowered[self.name](*self.args)
            finally:
                Func.lowering = before
        return self._lower


class HeldFrac(Shared, Expr):
    """
    The fraction holding a product, as a quantity in a rate (`itn.held_frac`): the fraction of the people in the same place who hold it,
    each counted by how much protection they have left (the product's `waning=`, if it is a function of time), or by a function
    of the time since delivery: `itn.held_frac(lambda t: ...)`, as `waning=` takes it (`fn(t)` or `fn(t, sim, uids)`)

    In a compartmental run, the people holding it are counted at each level of holding it (see `ss.boxcar`); a function is read
    at the middle of each level's time, relative to the plateau (so a product of boxcars of the same length, e.g. a bed net's usage,
    blocking, and killing, is exact). Worked out once a step.

    Args:
        product (`ss.Product`): the product (found in the sim by its name)
        weight (func): a function of the time since delivery, for what each holder counts as (default: the protection left)

    Examples:
        ```python
        itn = ss.Vaccine(efficacy=dict(bite_indoor=0.6), waning=ss.boxcar(plateau=ss.years(3)), name='itn')
        mortality = Sv >> ss.dead @ 1/life + a*f_in*itn.held_frac(lambda t: kill(t)) # Mosquitoes killed by nets, in proportion to the nets in use
        ```
    """
    def __init__(self, product, weight=None):
        self.product = product
        self.weight = weight
        return

    @property
    def name(self):
        return f'{self.product.name}.held_frac'

    def __call__(self, weight):
        """ The fraction with each holder counted by a function of the time since delivery """
        return HeldFrac(self.product, weight)

    def to_str(self, parent=False):
        return self.name if self.weight is None else f'{self.name}({getattr(self.weight, "__name__", "weight")})'

    def level_weights(self, sim):
        """ In a compartmental run: what a person at each level of holding the product counts as (0 for none) """
        product = self.product if getattr(self.product, 'sim', None) is sim else next(p for p in sim.products() if p.name == self.product.name)
        b = product.boxcar_form if product.fades else None
        if product.fades and b is None:
            raise ss.CapabilityError(f'{self.name} counts the people holding "{product.name}" by how much protection they have left, which fades by a function of time that only agents keep (an ss.boxcar() has a compartmental form)')
        if self.weight is None:
            n = 1 + (len(b.levels()) if b is not None else 1)
            return np.array([0.0] + [1.0]*(n - 1)) # Holding it is the protection left (the levels of a boxcar wane as agents' protection fades)
        if b is None:
            raise ss.CapabilityError(f'{self.name}({getattr(self.weight, "__name__", "weight")}) counts each holder by a function of the time since delivery, which in a compartmental run needs the product to wane as an ss.boxcar() (whose levels give the time)')
        k = b.stages
        times = [(i + 0.5)*b.plateau/k for i in range(k)] + ([b.plateau + b.decay] if b.decay is not None else [])
        if ss.utils.takes_uids(self.weight, names=('t', 'self', 'sim', 'uids'), positions={1:('t',), 3:('t', 'sim', 'uids')}):
            raise ss.CapabilityError(f'{self.name} counts each holder by a function of uids, which exist only per agent; with solver="{sim.solver}", give a function of t (and sim) alone')
        unit = ss.internals.time.get_dur_class(sim.unit_base)
        vals = []
        for t in times: # Each level's time, relative to the boxcar's own waning
            w = np.ravel(np.asarray(ss.utils.call_fn(self.weight, names=('t', 'self', 'sim', 'uids'), positions={1:('t',), 3:('t', 'sim', 'uids')}, t=unit(np.array([t.to(sim.unit_base).value])), sim=sim), dtype=float))[0]
            vals.append(w/max(float(b(t)), 1e-12))
        return np.array([0.0] + vals)


class Clock(Expr):
    """
    Time in a state (`X.time_in`), in a set of states since entering it from outside (`(A | B).time_in`), or the fraction
    of the scheduled dwell time in a state that has elapsed (`X.progress`, from 0 to 1)

    A duration in the sim's unit, so `X.time_in / ss.years(1)` is a number of years. It is NaN for anyone
    outside the states. As agents only.

    Args:
        states (list): the states, as `ss.State`s or (module, name) pairs (from a condition, `A | B`)
        kind (str): 'time_in' or 'progress'
    """
    made = [] # The clocks of sets of states made so far, as weak references, so that the engine of their module keeps the time each person entered the set, for code that reads one (see sets_of())

    def __init__(self, states, kind='time_in'):
        self.states = list(states)
        self.kind = kind
        if len(set(self.names)) > 1:
            Clock.made.append(weakref.ref(self))
        return

    @classmethod
    def sets_of(cls, module):
        """ The names of the sets of states of the clocks still in use that were made of a module's states, or of those of the module it was copied from (as the sim runs a copy of each module given), e.g. `[('A', 'B')]` """
        cls.made = [ref for ref in cls.made if ref() is not None]
        serial = getattr(module, '_serial', None)
        out = []
        for ref in cls.made:
            clock = ref()
            if clock is not None and serial is not None and getattr(clock.module, '_serial', None) == serial and tuple(clock.names) not in out:
                out.append(tuple(clock.names))
        return out

    @property
    def names(self):
        return [s[1] if isinstance(s, tuple) else s.name for s in self.states]

    @property
    def module(self):
        mods = [s[0] if isinstance(s, tuple) else s.module for s in self.states]
        return next((m for m in mods if m is not None), None)

    def to_str(self, parent=False):
        names = [s[1] if isinstance(s, tuple) else s.label_name for s in self.states]
        inner = names[0] if len(names) == 1 else '(' + ' | '.join(names) + ')'
        return f'{inner}.{self.kind}'


class mother(Shared, Expr):
    """
    A condition or expression evaluated on each unborn agent's mother (1/0 for a condition, or its value), and 0 for anyone born, unless include_born=True

    Usable in rates, `p=`, `who=`, `when=ss.on()`, and modifier conditions. Agents only: `solver='auto'` chooses them, and a compartmental solver stops with a `CapabilityError`.

    With `include_born=True` it is evaluated on the mother of anyone who has one, born or not, e.g. to reach the newborns
    of mothers who tested positive. An agent with no mother in the sim gets 0. A mother who has died or left is in
    none of her states, so a condition on them is false, but what was remembered of her (e.g. `anc.positive.since`) is still read.

    Args:
        x (Cond/State/Expr): e.g. `syph.Pv | syph.S2`, `hiv.rel_trans`, or `preg.P.time_in`
        include_born (bool): also for agents already born, not only the unborn

    Examples:
        ```python
        mtct = S >> C @ beta_m2c * ss.mother(Pv | Ph | S2 | EL | LL)
        fetal_eff = 0.98 - 0.23*(ss.mother(preg.P.time_in) > ss.weeks(27)) # 0.75 after 27 weeks; a comparison is 1 or 0
        newborn = ss.screen(test, who=ss.mother(anc.positive.since <= ss.years(1), include_born=True), when=preg.birth)
        ```
    """
    def __init__(self, x, include_born=False):
        if isinstance(x, mother):
            errormsg = 'ss.mother(ss.mother(...)) is not supported: an unborn agent has no unborn mother'
            raise ValueError(errormsg)
        self.x = ss.internals.conditions.as_cond(x) if isinstance(x, ss.internals.transitions.State) else x # A state means being in it, not exposure to it
        self.include_born = include_born
        return

    def to_str(self, parent=False):
        return f'mother({self.x}{", include_born=True" if self.include_born else ""})'


def nodes(obj, seen=None):
    """ Every part of an expression, a condition, or a list or dict of them, each once: e.g. the clocks a model reads are the parts that are clocks (see `clocks_in()`) """
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    if isinstance(obj, par):
        parts = [obj.value] if isinstance(obj.value, (Expr, ss.internals.conditions.Cond)) else []
    elif isinstance(obj, attr): # What a derived one is worked out from (one set at an event has the value it had then)
        parts = ([expr for names,expr in obj.cases] if obj.cases is not None else [obj.value]) if obj.kind == 'derived' else []
    elif isinstance(obj, Prop): # A condition in a rate
        parts = [obj.cond]
    elif isinstance(obj, Expr):
        parts = [leaf for leaf in obj.leaves if leaf is not obj] + list(getattr(obj, 'args', [])) + [getattr(obj, key, None) for key in ['a', 'b']] # E.g. a clock inside a comparison (Func)
    elif isinstance(obj, ss.internals.transitions.on):
        parts = [obj.x]
    elif isinstance(obj, ss.internals.conditions.Cond) and obj.op not in ss.internals.conditions.leaves:
        parts = obj.args
    elif isinstance(obj, (list, tuple)):
        parts = obj
    elif isinstance(obj, dict):
        parts = obj.values()
    else:
        parts = []
    for part in parts:
        yield from nodes(part, seen)
    return


def mothers_in(obj):
    """ Whether an expression, a condition, or a list or dict of them reads `ss.mother()` of the unborn (who need fetuses as agents) """
    return any(isinstance(part, mother) and not part.include_born for part in nodes(obj))


combines = dict(last=lambda old, new: new, first=lambda old, new: np.where(np.isnan(old), new, old), max=np.fmax, min=np.fmin, sum=lambda old, new: old + new)


class attr(Nameable, Expr):
    """
    A value for each person: drawn at an event, recorded at an event, drawn once when the person is made (a trait), or derived

    Which it is depends on `value` and `when=`: a distribution with `when=` is drawn when the event happens to
    someone; an expression (or the name of another attribute) with `when=` is recorded then, as it was just
    before the move; a dict of them by event (a transition, `tr.to(B)`, `X.enter`, ...) records each event's
    own value, with no `when=`; a distribution with no `when=` is a trait; and an expression, or a dict of one by state
    (states not listed give NaN), with no `when=` is derived, worked out when it is read. Attributes set on
    the same event are set in the order they are declared, and each sees the ones before it. As agents only.

    Args:
        value (Dist/Expr/str/dict): the distribution, the expression, the name of another attribute, a dict of expressions by state (or by a sum of states), or a dict of distributions or expressions by event
        when (Event/Transition): the event(s) that set it, joined with `|`; none for a trait or a derived attribute
        combine (str/func): how a new value is combined with the one already held: 'last' (the default), 'first', 'max', 'min', 'sum', or `fn(old, new)`
        init (float/Dist/Expr): the value before any event (default NaN, or 0 for `combine='sum'`): a number, or a distribution or an expression (e.g. of `ss.person`) drawn or worked out for each person when they are made (at the start, once placed in their states, and at birth)
        name (str): the name; if not given, taken from the keyword or class attribute it is assigned to
        label (str): a human-readable name

    Examples:
        ```python
        cd4_latent = ss.attr(ss.normal(500, 50), when=infection)                  # Drawn
        cd4_preart = ss.attr('cd4', when=start_art)                               # Recorded, just before starting
        rel_sev    = ss.attr(ss.normal(1, 0.2))                                 # A trait
        cd4        = ss.attr({latent: cd4_latent, falling: cd4_latent*(1 - falling.progress)}) # Derived
        dose       = ss.attr({contact: dose_hi, environment: cfu.n/N*frac})        # Recorded, a value for each event
        nab        = ss.attr(ss.uniform(0.5, 0.95), when=clearance, combine='max', init=0)
        n_inf      = ss.attr(1, when=I.enter, combine='sum', init=ss.poisson(mean=ss.person.age/20)) # Past infections at the start
        ```
    """
    def __init__(self, value, when=None, combine='last', init=None, name=None, label=None, **kwargs):
        ss.internals.transitions.check_kwargs(kwargs, 'ss.attr()', ['value', 'when', 'combine', 'init', 'name', 'label'], renamed=dict(on='ss.attr() takes no on=; use when=, the event(s) that set it'))
        if isinstance(when, ss.on):
            if when.delay is not None:
                errormsg = f'when= of an attribute is the event(s) that set it, at once; it takes no delay ({when})'
                raise ValueError(errormsg)
            when = when.x
        if not (callable(combine) or combine in combines):
            errormsg = f'combine= is one of {sc.strjoin(combines)}, or a function of (old, new); not {combine!r}'
            raise ValueError(errormsg)
        self.value = ss.internals.transitions.by_dist(value) # A distribution for each group, e.g. ss.by(urban={False: h0, True: h1}), is one distribution
        self.by_event = None # For a dict by event: (events, value) for each, set in ss.internals.graph.Graph.resolve_attrs()
        if isinstance(value, dict) and value and all(is_event(key) for key in value):
            if when is not None:
                errormsg = f'The attribute {name or ""} is a dict by event, whose keys are the events that set it, so it takes no when='
                raise ValueError(errormsg)
            when = list(value.keys())
        self.when = when # The event(s) that set it
        self.combine = combine
        self.init = init
        self.name = name
        self.label = label
        self.module = None # Set by the graph
        self.events = [] # The events that set it, as ss.internals.conditions.Event: see ss.internals.graph.Graph.resolve_attrs()
        self.cases = None # For a derived attribute: (state names, expression) for each case
        if self.kind == 'derived' and (combine != 'last' or init is not None):
            errormsg = f'A derived attribute ({self.label_name}) is worked out when it is read, so takes no combine= or init=; give it when= to record it at an event'
            raise ValueError(errormsg)
        return

    @property
    def kind(self):
        """ 'drawn', 'recorded', 'trait', or 'derived' (a dict by event is 'recorded', each event's value drawn or worked out) """
        random = isinstance(self.value, ss.Dist) or (isinstance(self.value, Expr) and bool(dists_in(self.value)))
        if self.when is None:
            return 'trait' if random else 'derived'
        return 'drawn' if random else 'recorded'

    @property
    def label_name(self):
        return self.name or '<unnamed attribute>'

    @property
    def default(self):
        """ The value before any event, as a number (one drawn for each person, `init_value`, is NaN, or 0 for `combine='sum'`, until drawn) """
        return self.init if self.init is not None and self.init_value is None else 0.0 if self.combine == 'sum' else np.nan

    @property
    def init_value(self):
        """ The distribution or expression the value before any event is drawn from or worked out from for each person, if it is one """
        return self.init if isinstance(self.init, (ss.Dist, Expr, ss.internals.conditions.Cond)) else None

    def combined(self, old, new):
        """ A new value combined with the one held """
        func = combines[self.combine] if isinstance(self.combine, str) else self.combine
        return np.asarray(func(old, new), dtype=float)

    def to_str(self, parent=False):
        return self.label_name

    __hash__ = object.__hash__

    def __deepcopy__(self, memo):
        new = object.__new__(type(self))
        memo[id(self)] = new
        for k,v in self.__dict__.items():
            new.__dict__[k] = sc.dcp(v, memo=memo) if k != 'module' else memo.get(id(v), v)
        return new


def is_event(key):
    """ Whether a key of a dict given to `ss.attr()` is an event (a transition, `tr.to(B)`, `X.enter`, `X.exit`, or several joined with |) rather than a state """
    if isinstance(key, (ss.internals.transitions.Transition, ss.internals.conditions.Event)):
        return True
    return isinstance(key, ss.internals.conditions.Cond) and key.op == '|' and all(is_event(arg) for arg in key.args)


def dists_in(expr):
    """ The distributions in an expression, as the parameters that hold them, e.g. `ss.uniform(0.5, 0.95)*ss.bernoulli(0.6)` """
    if isinstance(expr, ss.Dist):
        return [par.inline(expr)]
    if not isinstance(expr, Expr):
        return []
    return [leaf for leaf in expr.leaves if isinstance(leaf, par) and isinstance(leaf.value, ss.Dist)]


def events_in(on):
    """ The events of an attribute's when=: a transition, a branch (`tr.to(B)`), `X.enter` or `X.exit`, or several joined with `|` """
    if isinstance(on, ss.internals.transitions.Transition):
        return [ss.internals.conditions.Event('tr', on)]
    elif isinstance(on, ss.internals.conditions.Event):
        return [on]
    elif isinstance(on, ss.internals.conditions.Cond) and on.op == '|':
        return [e for arg in on.args for e in events_in(arg)]
    elif isinstance(on, (list, tuple)):
        return [e for item in on for e in events_in(item)]
    errormsg = f'when= of an attribute takes an event: a transition, a branch of one (tr.to(B)), X.enter, or X.exit, or several joined with |; not {on!r}'
    raise TypeError(errormsg)


def rebind(expr, memo):
    """ The expression with the states, transitions, and parameters it reads replaced by their copies in `memo`, e.g. `SIR(n=SIR.I + SIR.R)` reads the instance's copies of the class's states; other parameters are kept, not copied """
    def fn(e):
        if isinstance(e, (ss.internals.transitions.State, ss.internals.transitions.Transition, par)):
            return memo.get(id(e), e)
        elif isinstance(e, ss.internals.conditions.Event): # As ss.internals.conditions.rebind()
            return ss.internals.conditions.rebind(e, memo)
        elif isinstance(e, ss.internals.conditions.Cond) and e.op == 'memory': # e.g. recovery.n_times
            event = rebind(e.args[0], memo)
            return e if event is e.args[0] else ss.internals.conditions.Cond('memory', event, e.args[1])
        elif not isinstance(e, (Count, Flow, Clock)):
            return e
        new = sc.cp(e) # Always a copy, since these are compared by identity
        if isinstance(e, Flow):
            new.tr = rebind(e.tr, memo)
        else:
            new.states = [s if isinstance(s, tuple) else rebind(s, memo) for s in e.states]
        return new
    return transform(expr, fn)


def clocks_in(obj):
    """ The clocks an expression, a condition, or a list or dict of them reads """
    return [part for part in nodes(obj) if isinstance(part, Clock)]


def per_person_in(expr):
    """ Whether an expression has a value for each person or group rather than one for the whole model (so it cannot be a result): it reads a property of people, a clock, an attribute, a mother, or a parameter by level (ss.by) or spread across people (a distribution) """
    kinds = (Prop, Clock, attr, mother)
    return any(isinstance(part, kinds) or (isinstance(part, par) and isinstance(part.value, (ss.by, ss.Dist))) for part in nodes(expr))


class BinOp(Expr):
    """
    Arithmetic between two expressions

    It exists so that `beta * I.n / N` builds an expression that can be evaluated or printed later.
    """
    def __init__(self, op, a, b):
        self.op = op
        self.a = as_expr(a)
        self.b = as_expr(b)
        return

    def __rshift__(self, other):
        """ A sum of states as the sources of one transition, e.g. S + I + R >> D @ mu """
        if isinstance(other, ss.internals.transitions.Transition):
            return other.copy()._set_source(self._sum_states())
        return ss.internals.transitions.Transition(source=self._sum_states(), dest=other)

    @property
    def leaves(self):
        return self.a.leaves + self.b.leaves


precedence = {'>':0, '<':0, '>=':0, '<=':0, '==':0, '!=':0, '|':1, '&':2, '+':3, '-':3, '*':4, '/':4, '**':5} # Of arithmetic, comparisons, and logic, in expressions and conditions, as Python reads them


def op_of(x):
    """ The operator of a part of an expression or a condition, for its brackets (see `join_binop()`); None for a leaf or a function """
    if isinstance(x, Prop):
        x = x.cond
    if isinstance(x, BinOp) or (isinstance(x, ss.internals.conditions.Cond) and x.op in precedence):
        return x.op
    elif isinstance(x, Func) and x.name in comparisons:
        return comparisons[x.name]
    return None


def operand(x, op):
    """ An expression or a condition as text beside the operator `op`, bracketed if it binds less tightly, e.g. `(I.n > 1000)` beside `&` """
    p = precedence.get(op_of(x), 9)
    return f'({x!r})' if p < precedence[op] else repr(x)


def join_binop(e, fmt, op=None, a=None, b=None):
    """ Write arithmetic, a comparison, or a logical operation between two parts (`e.a` and `e.b`, or `a` and `b`), with parentheses only where they are needed: a - (b - c), a / (b * c), (a + b) ** c, (a > b) & c """
    a, b = (e.a, e.b) if a is None else (a, b)
    eop = getattr(e, 'op', None) or comparisons[e.name]
    p = precedence[eop]
    pa, pb = [precedence.get(op_of(x), 9) for x in (a, b)]
    ta, tb = fmt(a), fmt(b)
    if pa < p or (pa == p and (eop == '**' or p == 0)): # Comparisons do not chain
        ta = f'({ta})'
    if pb < p or (pb == p and (eop in ['-', '/'] or p == 0)):
        tb = f'({tb})'
    return f'{ta} {op or eop} {tb}'


def linear(expr, die=True):
    """
    Split an expression into a constant part and a coefficient for each bare state

    Returns `(const, terms)`, where `const` is an expression with no bare states
    (or None) and `terms` is a dict of `{state: coefficient}`. If the expression is not
    linear in its bare states, raises a `ValueError`, or returns None if `die=False`.
    """
    def split(expr):
        """ As linear(), with None for an expression that is not linear """
        if isinstance(expr, ss.internals.transitions.State):
            return None, {expr: par.inline(1)}
        elif isinstance(expr, BinOp):
            a, b = split(expr.a), split(expr.b)
            if a is None or b is None:
                return None
            (ca, ta), (cb, tb) = a, b
            op = expr.op
            if op in '+-':
                sign = (lambda x: x) if op == '+' else (lambda x: -x)
                const = ca if cb is None else (sign(cb) if ca is None else BinOp(op, ca, cb))
                terms = dict(ta)
                for state,coef in tb.items():
                    terms[state] = BinOp(op, terms[state], coef) if state in terms else sign(coef)
                return const, terms
            elif op == '*':
                if ta and tb:
                    return None
                elif not ta and not tb:
                    return expr, {}
                const, terms, other = (ca, ta, expr.b) if ta else (cb, tb, expr.a) # "other" is the side with no states
                terms = {state: (other if is_one(coef) else BinOp('*', other, coef)) for state,coef in terms.items()}
                const = None if const is None else BinOp('*', const, other)
                return const, terms
            elif op == '/':
                if tb:
                    return None
                elif not ta:
                    return expr, {}
                terms = {state: BinOp('/', coef, expr.b) for state,coef in ta.items()}
                const = None if ca is None else BinOp('/', ca, expr.b)
                return const, terms
            else:
                if ta or tb:
                    return None
                return expr, {}
        elif isinstance(expr, Func):
            args = [split(arg) for arg in expr.args]
            if any(arg is None or arg[1] for arg in args):
                return None
            return expr, {}
        return expr, {} # A parameter or a count

    out = split(expr)
    if out is None and die:
        raise ValueError(f'the expression "{expr}" is not linear in its states. Write the rate per person, where a bare state means contact with people in it (beta*I) and I.n is the number in it (beta*I.n); or the whole flow, with the source of the transition as a factor (beta*S*I/N, frequency-dependent, or beta*S*I, density-dependent).')
    return out


def factors(expr):
    """ The factors of a product, as lists of what is multiplied and what it is divided by, e.g. `([beta, S, I], [N])` for `beta*S*I/N` """
    if isinstance(expr, BinOp) and expr.op in '*/':
        na, da = factors(expr.a)
        nb, db = factors(expr.b)
        return (na + nb, da + db) if expr.op == '*' else (na + db, da + nb)
    return [expr], []


def as_counts(expr):
    """ The expression with each bare state replaced by the number in it, e.g. `beta*I` becomes `beta*I.n` """
    return mapped(expr, lambda e: e.n if isinstance(e, ss.internals.transitions.State) else e)


def product(num, den):
    """ The product of some factors, divided by others (see `factors()`) """
    out = num[0] if num else par.inline(1)
    for f in num[1:]:
        out = BinOp('*', out, f)
    for f in den:
        out = BinOp('/', out, f)
    return out


def counted_in(expr):
    """ The states of people whose number an expression is, each counted once, unweighted, or None: [I] for `I` or `I.n`, and [S, I, R] for `S + I + R`, `(S + I + R).n`, or `S.n + I.n + R.n` """
    if isinstance(expr, ss.internals.transitions.State):
        return [expr] if expr.people else None
    elif isinstance(expr, Count):
        return expr.states if expr.kind == 'n' and not expr.weighted and all(st.people for st in expr.states) else None
    elif isinstance(expr, BinOp) and expr.op == '+':
        a, b = counted_in(expr.a), counted_in(expr.b)
        if a is None or b is None or set(map(id, a)) & set(map(id, b)):
            return None
        return a + b
    return None


def is_total(expr, people):
    """ Whether an expression is the number of all the people of the module (see `counted_in()`): e.g. `N = S + I + R` (see `ss.states(include_sum=True)`), `N.n`, or `S.n + I.n + R.n` """
    states = counted_in(expr)
    return states is not None and set(map(id, states)) == set(map(id, people))


def as_frac(rate, people):
    """
    A rate per person written with a state over the total, as the fraction of people in it: `beta*I/N`, with `N` the total
    of the states that are people, is `beta*I.frac`. Any other rate is returned as it is, including one written with counts
    (`beta*I.n/N.n`, which is the fraction as written).

    A state written on its own in a rate (`beta*I`) is contact with the people in it; over the total, it is the fraction of
    people in it, as it would be in a result (`prevalence = I/N`).

    Args:
        rate (Expr): the rate per person, as written
        people (list): the states of the module that are people
    """
    num, den = factors(rate)
    totals = [i for i,f in enumerate(den) if is_total(f, people)]
    fracs = [i for i,f in enumerate(num) if not isinstance(f, Count) and counted_in(f)]
    if len(totals) != 1 or len(fracs) != 1:
        return rate
    num[fracs[0]] = Count(counted_in(num[fracs[0]]), kind='frac')
    den.pop(totals[0])
    return product(num, den)


def per_person(rate, src, people):
    """
    A rate written as the whole flow, as most other frameworks write it, as the rate per person in its source

    A rate with its source as a factor (`S >> I @ beta*S*I/N`) is the whole flow, so it is divided by the
    source, and its other states are numbers of people: `beta*S*I` is `beta*I.n` (density-dependent), and
    `beta*S*I/N`, over the total of the people, `beta*I.n/N.n`, the fraction of them (see `as_frac()`), `beta*I.frac`.
    Any other rate is per person already, and is returned as it is.

    Args:
        rate (Expr): the rate as written
        src (list): the sources of the transition
        people (list): the states of the module that are people
    """
    num, den = factors(rate)
    if len(src or []) != 1 or not any(f is src[0] for f in num):
        return rate
    num.pop(next(i for i,f in enumerate(num) if f is src[0]))
    out = product(num, den)
    frac = as_frac(out, people)
    if frac is not out: # A state over the total: its fraction
        return frac
    return product([as_counts(f) for f in num], [as_counts(f) for f in den]) # Otherwise, numbers of people


def divide(a, b, xp=np):
    """ Division in an expression: nothing divided by anything is nothing, e.g. the infectious fraction of an empty group; the inner where keeps a gradient finite """
    if np.ndim(a) == 0 and np.ndim(b) == 0 and not hasattr(a, 'shape'): # Plain numbers: by zero, infinite, as for an array
        with np.errstate(divide='ignore'):
            return 0.0 if a == 0 else np.float64(a) / b
    return xp.where(a == 0, 0.0, a / xp.where(a == 0, 1.0, b))


def power(a, b, xp=np):
    """ A power in an expression; in JAX, with no gradient by the exponent where a <= 0: it includes log(a), so would be NaN even for a constant exponent, e.g. (ss.now - 30)**2 """
    if xp is np:
        return a**b
    positive = a > 0
    return xp.where(positive, xp.where(positive, a, 1.0)**b, a**ss.solvers.backends.jax.jax().lax.stop_gradient(b))


def evaluate(expr, ctx):
    """
    Evaluate an expression

    The context `ctx` supplies the numbers: `ctx.value(par)`, `ctx.local_count(states)`
    and `ctx.local_frac(states)` (the number in some states, and that as a fraction of the
    people, in the same place as whoever the expression is evaluated for), and `ctx.exposure(state)`.
    """
    if isinstance(expr, BinOp):
        a, b = evaluate(expr.a, ctx), evaluate(expr.b, ctx)
        safe = {'/':divide, '**':power}.get(expr.op)
        return safe(a, b, getattr(ctx, 'xp', np)) if safe else arith[expr.op](a, b)
    elif isinstance(expr, Func) and expr.fn is None and expr.name in Func.lowered: # E.g. expit(x), as 1/(1 + exp(-x)), as every backend works it out
        return evaluate(expr.lower(), ctx)
    elif isinstance(expr, Func):
        xp = getattr(ctx, 'xp', np) # A context can give another NumPy, e.g. jax.numpy
        args = [evaluate(arg, ctx) for arg in expr.args]
        if expr.name == 'latch': # Whether it is on: from the engine, which remembers it
            return ctx.latch(expr, *args)
        elif expr.fn is not None: # A function of your own (@ss.jit): traced by JAX, or as written for NumPy
            out = expr.fn(*args) if xp is not np else expr.fn.py_func(*args)
            return out if xp is not np else np.asarray(out, dtype=float)
        return 1.0*Func.numpy(expr.name, xp)(*args) # A comparison is 1 or 0
    elif isinstance(expr, (Prop, ss.internals.conditions.Cond)): # A condition is 1 or 0 for each person, as in a rate: its leaves are evaluated as who= evaluates them (see ss.internals.conditions.Selector.leaf())
        return ctx.prop(expr.cond if isinstance(expr, Prop) else expr)
    elif isinstance(expr, par):
        return ctx.value(expr)
    elif isinstance(expr, Count):
        if hasattr(ctx, 'count_expr'): # An engine, which counts another disease's states through that disease
            return ctx.count_expr(expr)
        return ctx.local_count(expr.states) if expr.kind == 'n' else ctx.total_count(expr.states) if expr.kind == 'total' else ctx.local_frac(expr.states)
    elif isinstance(expr, ss.internals.transitions.State):
        return ctx.exposure(expr)
    elif isinstance(expr, Stock):
        return ctx.stock(expr.state)
    elif isinstance(expr, Flow):
        return ctx.flow(expr)
    elif isinstance(expr, Clock):
        return ctx.clock(expr)
    elif isinstance(expr, HeldFrac):
        return ctx.held_frac(expr)
    elif isinstance(expr, attr):
        return ctx.attr(expr)
    elif isinstance(expr, mother):
        return ctx.mother(expr)
    errormsg = f'Cannot evaluate {expr} ({type(expr)})'
    raise TypeError(errormsg)


def value_dimension(val):
    """
    The time dimension of a value: -1 for a rate, 1 for a duration, 0 for a number made by
    multiplying a rate by a duration (`ss.internals.time.dimless`), and None for anything untyped
    """
    if isinstance(val, ss.internals.time.dimless):
        return 0
    elif isinstance(val, ss.Duration):
        return 1
    elif isinstance(val, ss.Rate):
        return -1 if val.unit is not None else None # A probability with no unit is a plain number
    elif isinstance(val, ss.Dist):
        if val.unit is not None:
            return 1 if issubclass(val.unit, ss.Duration) else -1
        items = val.pars.values()
    elif isinstance(val, ss.internals.parameters.TimeValue):
        items = val.typed
    elif isinstance(val, ss.internals.parameters.by):
        items = val.items
    else:
        return None
    dims = [value_dimension(v) for v in items]
    return next((d for d in dims if d is not None), None)


def dimension(expr):
    """
    The time dimension of an expression, from the typed values in it (see `value_dimension()`),
    or None if nothing in it is typed: e.g. -1 for `ss.perday(0.3) * I`, 0 for `ss.perday(0.3) * I * ss.days(3)`,
    and NaN for a sum of values with different dimensions
    """
    if isinstance(expr, par):
        return value_dimension(expr.raw)
    elif isinstance(expr, BinOp):
        a, b = dimension(expr.a), dimension(expr.b)
        if a is None and b is None:
            return None
        elif expr.op in '+-':
            return a if b is None or a == b else b if a is None else np.nan
        elif expr.op == '*':
            return (a or 0) + (b or 0)
        elif expr.op == '/':
            if a is None and b == 1 and is_clock(expr.a): # A time in the sim's unit over a duration, e.g. recovery.since/ss.days(60); alone, it is read as a bare number is
                a = 1
            return None if a == b else (a or 0) - (b or 0) # A ratio of two values of one kind (e.g. two durations) is a plain number
        elif b is None and isinstance(expr.b, par) and sc.isnumber(expr.b.raw): # A power, e.g. a rate squared
            return a*expr.b.raw
        elif not a and not b: # A plain number to a plain power, e.g. 0.5**(recovery.since/ss.days(60))
            return None
        return np.nan
    elif isinstance(expr, Func) and expr.name in ['minimum', 'maximum']:
        return dimension(BinOp('+', *expr.args))
    return None # A state, a count, or a function of them (a comparison is 1 or 0)


def is_clock(expr):
    """ Whether an expression is a time in the sim's unit kept for each person: the time in a state (`I.time_in`), or since an event (`recovery.since`) """
    return isinstance(expr, Clock) and expr.kind == 'time_in' or isinstance(expr, Prop) and isinstance(expr.cond, ss.internals.conditions.Cond) and expr.cond.op == 'memory' and expr.cond.args[-1] == 'since'


def format_expr(expr, values=False, bare=None, mul='*', exact=False, unit=None):
    """
    Write an expression as text

    Args:
        expr (Expr): the expression
        values (bool): whether to print the values of parameters rather than their names
        bare (func): how to write a bare state (a function of the state, returning a string); by default, its name
        mul (str): the multiplication sign
        exact (bool): write numbers at full precision (e.g. for `sim.to_json()`), rather than to six significant figures
        unit (str): with `values='number'`, the unit the numbers are read in (e.g. 'day'): a rate written in another unit keeps its own (`0.02 per year`)
    """
    def number(e, x): # Whether a term is the number x, once values are written in (e.g. a death rate of 0)
        return bool(values) and not exact and isinstance(e, par) and sc.isnumber(e.raw) and e.raw == x
    def simple(e): # Without adding or taking away 0, or multiplying by 1, once values are written in: 1 - 0 is written as 1
        while isinstance(e, BinOp):
            if e.op in ['+', '-'] and number(e.b, 0) or e.op == '*' and number(e.b, 1):
                e = e.a
            elif e.op == '+' and number(e.a, 0) or e.op == '*' and number(e.a, 1):
                e = e.b
            else:
                break
        return e
    def fmt(e):
        if isinstance(e, BinOp):
            e = simple(e)
            if not isinstance(e, BinOp):
                return fmt(e)
            a, b = simple(e.a), simple(e.b)
            if a is not e.a or b is not e.b:
                e = BinOp(e.op, a, b)
            return join_binop(e, fmt, op=mul if e.op == '*' else e.op)
        elif isinstance(e, Func):
            if e.fn is None and e.name in comparisons:
                return join_binop(e, fmt, a=e.args[0], b=e.args[1])
            return f'{e.name}({", ".join(fmt(arg) for arg in e.args)})'
        elif isinstance(e, par):
            if e.name and not e.literal and not values:
                return e.name
            raw = e.raw
            if values == 'number' and isinstance(raw, ss.seasonal):
                return ss.internals.display.seasonal_str(raw, value_str(float(getattr(raw.mean, 'value', raw.mean))))
            if values == 'number' and isinstance(raw, ss.timeseries):
                return ss.internals.display.timeseries_str(raw)
            if values == 'number' and unit is not None and isinstance(raw, ss.Rate) and raw.unit is not None and type(raw.unit).base.removesuffix('s') != unit:
                return ss.internals.display.quantity_str(raw, 'rate', unit)
            text = value_str(raw.value if isinstance(raw, ss.TimePar) and values == 'number' else raw)
            if exact and isinstance(raw, float) and float(text) != raw: # E.g. 1 + 1e-9, which is "1" to six figures
                text = repr(float(raw))
            elif exact and isinstance(raw, ss.by):
                text = repr(raw)
            return text
        elif isinstance(e, ss.internals.transitions.State):
            return e.label_name if bare is None else bare(e)
        elif isinstance(e, Stock):
            return fmt(e.state)
        elif isinstance(e, Prop):
            return repr(e.cond)
        elif isinstance(e, Count):
            weights = e.weights or {}
            names = [s.label_name if s not in weights else f'{fmt(weights[s])}{mul}{s.label_name}' for s in e.states]
            inner = names[0] if len(names) == 1 and not weights else '(' + ' + '.join(names) + ')'
            return f'{inner}.{e.kind}{"_infectious" if e.trans else ""}'
        elif isinstance(e, (Clock, mother, HeldFrac)):
            return e.to_str()
        return str(e.name) # A flow
    return fmt(expr)
