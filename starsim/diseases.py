"""
Diseases: the base class (`ss.Disease`), diseases with transmission written as code (`ss.AgentDisease`), the record of who infected whom (`InfectionLog`), and the textbook models (`ss.SIR`, `ss.SIS`, `ss.SEIR`)

`ss.Disease` exists so that one class can hold a disease declared from states and transitions, written as code, or both. A declared disease runs with any solver; `ss.AgentDisease` and other code that works on individual agents runs as agents.

Used with: agents and compartments; declared and coded modules
"""
import inspect
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from .internals import declaring

__all__ = ['Disease', 'AgentDisease', 'SIR', 'SEIR', 'SIS'] # The public names, shown in the API reference; the rest are helpers



class BuiltAfterInit(type):
    """ Build what a disease declares in its `__init__()` (`define_states()`, `define_transitions()`) once that has finished """
    def __call__(cls, *args, **kwargs):
        self = cls.__new__(cls) # Called self, as a constructor of it: see ss.utils.assigned_name()
        self.__init__(*args, **kwargs)
        self.build_graph()
        return self


def check_stratify(stratify, where):
    """ The `stratify=` of a disease or a sim: one dict of dimensions, as `stratify()` takes them """
    if isinstance(stratify, (list, tuple)):
        merged = {k:v for call in stratify if isinstance(call, dict) for k,v in call.items()}
        errormsg = f'{where}(stratify=) takes one dict of dimensions, e.g. stratify={merged or dict(age=[0, 15])!r}, not a list of them (options of a dimension are ss.levels())'
        raise TypeError(errormsg)
    if not isinstance(stratify, dict):
        errormsg = f'{where}(stratify=) takes a dict of dimensions, e.g. stratify=dict(age=[0, 15, 65]), not {type(stratify).__name__}'
        raise TypeError(errormsg)
    return stratify


def class_body_example(dis):
    """ For messages: how to add a transition to a disease declared in a class body (built by its own `__init__()`), in the class body of a subclass; or '' """
    cls = type(dis)
    base = next((c for c in cls.__mro__ if any(isinstance(v, (ss.State, ss.Transition)) for v in vars(c).values())), None) # The class that declares the states
    if base is None or dis.graph is None:
        return ''
    path = f'ss.{base.__name__}' if getattr(ss, base.__name__, None) is base else f'ssl.{base.__name__}' if base.__module__.startswith('starsim.library') else base.__name__
    states = [s.name for s in dis.graph.people_states]
    src, dst = (states[-1], states[0]) if len(states) > 1 else ('R', 'S')
    name = cls.__name__ if cls is not base else f'My{base.__name__}'
    return f'; for a variant of {path}, declare the new ones in the class body of a subclass, e.g. class {name}({path}): waning = {path}.{src} >> {path}.{dst} @ ss.years(1)'


def spectral_radius(matrix):
    """ The largest absolute eigenvalue of a matrix: the reproduction number of a next-generation matrix (see `ss.Disease.R0()`), from its rows that are not zero (those where infection puts people), which have its eigenvalues that are not """
    rows = np.flatnonzero(np.any(matrix != 0, axis=1))
    return float(np.max(np.abs(np.linalg.eigvals(matrix[np.ix_(rows, rows)])), initial=0.0))


class Disease(ss.Module, metaclass=BuiltAfterInit):
    """
    A disease: states people are in and the transitions between them (declared), code, or both

    Declared from its states and transitions (see the examples), no methods need to be defined, and the
    disease can be run with any solver (see `ss.Sim`). The same disease can be declared in a class body
    (the class form), which can also add behavior by defining methods; `ss.SIR`, `ss.SIS`, and `ss.SEIR`
    are written this way.

    A disease can also be written as code: a subclass that declares
    nothing, defines its per-agent arrays (`define_states()`), and changes them in its
    own `step_state()` and `step()`; it runs as agents. One class can mix the two, e.g. a
    declared natural history and a coded array that its `step()` updates after
    `super().step()` has taken the declared transitions. Each lifecycle method runs the
    declared part through the disease's engine (which, for a disease that declares
    nothing, has nothing to run), so an override calls `super()` as for any module.
    `ss.AgentDisease` adds transmission written as code: `transmit(rel_trans=..., rel_sus=...)`,
    the same array operation as a declared transmission's (see `transmit()`).

    Note: CRN safe as agents.

    Args:
        args (list): transitions and outcomes, named from the variables they are assigned to (one by one, or in a list)
        pars (dict): parameter values by name
        transitions (list): transitions, as a list (for longer models)
        results (list): extra results: sums and ratios of states
        outcomes (list): `ss.outcome` objects
        init_prev (float): the initial prevalence, a fraction of people (up to 1), seeded through the transmission (by default 0.01, unless a state is given an initial value)
        init (dict): the fraction of people who start in each state, e.g. `dict(S=0.90, I=0.01, R=0.09)`, and, for a state that is not people, its amount, which can be read from the people (e.g. `dict(Sv=m*N)`, with `N = (S + I).n`); each value can be an `ss.by` or a function of the sim (in the class form, `init = dict(I=0.01)` in the class body; likewise `init_n` and `init_prev`). Keys can be states or their names. Or `init='equilibrium'`, to start at the model's equilibrium, with the values at the start: the one it settles into from its seeding (`init_prev`), with each group keeping its size as given (as agents, or with a stochastic solver, the shares of the ODE's, rounded to people); a warning says if that is the disease-free one. See `deriv()` for the rate of change it solves for; to solve for it again with new values, `sim.restart(pars=..., warm_start=True)`. Or a function of the sim, giving the share of each group's people in each compartment, laid out as `dis.y`, e.g. an equilibrium solved for another way. Can be set once the disease is made (see `ss.Disease.init`)
        init_n (int/dict): instead, a number of people: one number is seeded through the transmission, as `init_prev` is (e.g. `init_n=10`, a parameter, like `init_prev`); a dict is the number who start in each state, e.g. `dict(I=1)` for one person
        default_state (str/State): the state that everyone not put elsewhere starts in, and is born into (its name, or the state): by default, the one named `S` or `susceptible`, else the first state of people made (in the class form, `default_state = 'N'` in the class body). A state with a name of its own given under another keyword (e.g. `first=S`) raises, rather than being renamed
        strains (Strains): its strains (`ss.Strains`), which share its states; then `dis.strains`
        stratify (dict): the dimensions, as `stratify()` takes them, e.g. `dict(age={0: 0.3, 15: 0.6, 65: 0.1}, risk=ss.levels(['low', 'high'], states=[I]))`
        rel_sus (Dist): a distribution that each person's susceptibility is drawn from once, e.g. `ss.lognormal(mean=1, std=0.5)` (also in `ss.SIR` and the other ready-made diseases); it needs agents, so `solver='auto'` runs them, and a compartmental solver uses its mean, with a note. For a value by group, give `ss.levels(..., rel_sus=[...])` to `stratify()`
        rel_trans (Dist): likewise, each person's infectiousness, e.g. `ss.gamma(shape=0.2, scale=5)` (a mean of 1) for superspreading
        solver (abm): how this disease runs as agents, whatever the sim's solver says, e.g. `ss.solvers.abm(stepping='wholestep')` (see below); an error for a compartmental run
        kwargs (dict): one keyword per state, transition, parameter, result, function, or modifier (`ss.modify()`, of its own quantities, e.g. `fading=ss.modify('rel_trans', multiply=0.5, who=I)`); also `name`, `label`, and `dt`

    A disease's own `solver=` is useful when one disease of a sim needs a different way of running as agents from the others:

    - `ss.solvers.abm(stepping='wholestep')`: a discrete-time model, as code with `ss.bernoulli()` would usually be written: everything read at the start of a step takes effect at its end, and stays are whole steps; on average `ss.solvers.ode(integrator='discrete')`
    - `ss.solvers.abm(stepping='events')`: event by event, in continuous time
    - by default: the sim's, if it names a step; else the class's `suggested_solver` (e.g. `suggested_solver = ss.solvers.abm(stepping='wholestep')` in the class body); else `'midstep'` (see `ss.solvers.abm()` and `ss.solvers.agent_solver()`)

    The results are the number in each state (`I`), the flow along each transition by its
    name (`infection`, with its cumulative total as `res.infection.cum`), and the results and
    outcomes declared (e.g. `active=(E + I).frac`). Its infected states also give the results `infected`,
    the number in them, and `prevalence`, their fraction of everyone in the disease's states, unless it
    defines its own: those of its force of infection (`E` and `I` in `S >> E @ beta*I`), or those it says
    are infected (`infected = E + I + H`, `ss.State(infected=True)`, or `ss.states('S E I H R', infected='E I H')`).

    Examples:
        ```python
        # Operator form: declare the states, then the transitions
        S, I, R   = ss.states(3)
        infection = S >> I @ 0.3 * I
        recovery  = I >> R @ ss.days(10)
        sir = ss.Disease(infection, recovery, init_prev=0.01)
        ss.Sim(sir, stop=100).run().plot()

        # Class form: for when there is behavior that is not a transition
        class SIR(ss.Disease):
            S, I, R   = ss.states(3)
            infection = S >> I @ 0.3 * I
            recovery  = I >> R @ ss.days(10)

        # Written as code: a disease that is not transmitted
        class Anemia(ss.Disease):
            p_onset = ss.par(ss.bernoulli(0.01))
            anemic  = ss.BoolState(label='Anemic')

            def step_state(self):
                self.anemic[self.pars.p_onset.filter()] = True
        ```
    """
    graph = None # Its declared states and transitions (`ss.internals.graph.Graph`); None for a disease written as code
    engine = None # Runs the declared part (see ss.solvers.make_engine()); created when the sim is initialized
    infection_log = None # An InfectionLog, if an analyzer needs it (e.g. ss.infection_log; see ss.Analyzer)
    suggested_solver = None # How a declared module's class suggests it runs as agents, e.g. ss.solvers.abm(stepping='wholestep') (or the step, 'wholestep'): followed unless the sim's solver names a step, or the module has its own solver= (see ss.solvers.agent_solver())
    code_pars = () # Parameters of a declared module that its own code reads rather than its graph (e.g. ss.Pregnancy's fertility rates)
    remembered = () # The transitions whose memory something reads, by name (see _init_memory())
    remembered_events = {} # Other events whose memory something reads, by name: what the engine asks of each move (see _init_memory())
    trans_rng = None # The draws of transmission over each edge (ss.multi_random('source', 'target')), for transmit(rel_trans=..., rel_sus=...): a disease written as code defines it in __init__()
    _transmit_noted = False # Whether R0() or Rt() has said that its own transmit() is left out (once)

    _infection_methods = ['set_prognoses', 'transmissibility', 'susceptibility', 'route_betas', 'set_outcomes', 'finalize_infections', 'compute_transmission', 'transmit_route', 'set_congenital'] # Methods of ss.AgentDisease's transmission, which a declared transition never calls

    def __init_subclass__(cls, **kwargs):
        """ A class that declares states or transitions takes its transitions through its engine, which never calls the methods of ss.AgentDisease's transmission, so overriding one (e.g. set_prognoses() on a subclass of ss.SIS) would be silently ignored """
        super().__init_subclass__(**kwargs)
        if 'init' in vars(cls) and not isinstance(vars(cls)['init'], property): # Starting values in the class body (init = dict(I=0.01)), kept aside so that they don't hide the init property (see declaring.build())
            cls._class_init = vars(cls)['init']
            delattr(cls, 'init')
        overridden = [name for name in cls._infection_methods if name in vars(cls)]
        if overridden and any(not isinstance(val, ss.par) for val in ss.internals.transitions.class_members(cls).values()): # Parameters alone may be those of a disease written as code
            base = next((f'ssl.Agent{b.__name__}' for b in cls.__mro__ if b.__module__ == __name__ and b.__name__ in ['SIR', 'SIS', 'SEIR']), None)
            base = f'is an ss.AgentDisease, as {base} is (import starsim.library as ssl)' if base else 'is an ss.AgentDisease'
            errormsg = (f'{cls.__name__} declares states or transitions and defines {sc.strjoin(overridden)}, which a declared transition never calls, so it would be silently ignored.\n'
                        f'     To write a declared transmission as code, override transmit(self, transition), which gives who is infected (see ss.Disease.transmit()); a disease written as code from the start {base}.\n'
                        f'     {ss.internals.v3_deprecations.migrating}.')
            raise ss.CapabilityError(errormsg)
        rebound = [name for name in dict.fromkeys(k for base in cls.__mro__[1:] for k,v in vars(base).items() if isinstance(v, ss.par)) if name in vars(cls) and not isinstance(vars(cls)[name], (ss.par, ss.internals.expressions.Expr))]
        if rebound: # A declared parameter rebound to something else (a method, a number) is dropped from the model, and its transitions keep the base class's parameter, so it would be silently ignored
            name = rebound[0]
            how = (f'give the parameter a function as its value instead, e.g. self.pars.update({name}=self.my_{name}) in __init__(), where my_{name}(sim, uids) returns the value for those agents' if callable(vars(cls)[name]) else
                   f'to change its default, give the value in __init__(), e.g. super().__init__(**({{"{name}": {vars(cls)[name]!r}}} | kwargs))')
            errormsg = f'{cls.__name__} defines {sc.strjoin(rebound)}, a parameter of {cls.__mro__[1].__name__}, as {"a method" if callable(vars(cls)[name]) else "a value"}, which its transitions never read; {how}'
            raise ss.CapabilityError(errormsg)
        return

    def __init__(self, *args, pars=None, strains=None, stratify=None, solver=None, _names=None, **kwargs):
        super().__init__()
        self.strains = strains # Its ss.Strains, if it has strains: set now, so a subclass's __init__() can read it before the disease is built (see ss.strains.attach())
        if solver is not None:
            try:
                solver = ss.solvers.as_solver(solver)
            except ValueError as e:
                raise ValueError(f'{e} (a module\'s own solver is a way of running as agents, e.g. ss.solvers.abm(stepping="wholestep"))') from None
            if not isinstance(solver, ss.solvers.abm):
                raise ValueError(f'A module\'s own solver is a way of running as agents, ss.solvers.abm(stepping=...), not {solver!r}: the sim\'s solver= says how the whole model runs')
        self.solver = solver # Its own way of running as agents (see ss.solvers.agent_solver()); None follows the sim's
        self.callbacks = [] # Functions called with the agents an event happened to: see add_callback()
        if len(args) and (args[0] is None or isinstance(args[0], dict)): # Parameters can also be the first argument
            pars, args = args[0], args[1:]
        args = tuple(x for arg in args for x in (arg if isinstance(arg, (list, tuple)) else [arg])) # A list of transitions and outcomes is the same as giving them one by one
        members = ss.internals.transitions.class_members(type(self))
        if isinstance(self, AgentDisease): # Written as code, so the parameters in its class body are its own (see ss.Module.define_class_parts())
            members = {key:val for key,val in members.items() if not isinstance(val, ss.par)}
        if members and all(isinstance(val, ss.modify) for val in members.values()):
            errormsg = f'{sc.strjoin(members)} of {type(self).__name__} is a modifier, which is a member of a declared disease; for a disease written as code, give it to the sim, in connectors='
            raise ss.CapabilityError(errormsg)
        structure = declaring.structure_of(members) # Parameters alone in the class body are a disease written as code, unless its __init__() declares states and transitions that use them
        given = args or structure or declaring.has_structure(kwargs) # Its structure; a parameter's value (e.g. with bounds) is not
        later = members or strains is not None or stratify is not None or any(key in kwargs for key in ['init', 'init_n', 'init_prev', 'default_state']) or any(isinstance(v, ss.par) for v in kwargs.values()) # Only for a declared disease, so its states and transitions follow, from define_states() and define_transitions(); or for parameters in the class body, which are set once that is known (see build_graph())
        if given or later:
            names = (_names or ss.utils.caller_names(1, obj=self)) if given else {} # The names of the variables of the code that made it; or, made by the sim from the transitions it was given, of the code that made the sim
            if not given: # A parameter's value given by keyword (e.g. with bounds) sets the parameter of that name that the transitions declared next use, as pars= does
                pars = sc.mergedicts(pars, {key:kwargs.pop(key) for key in list(kwargs) if isinstance(kwargs[key], ss.par)})
            self._declared = declaring.declaration(members, args, pars=pars, kwargs=kwargs, names=names, strains=strains, stratify=stratify)
            if given: # Built now, so a subclass's __init__() can use it (e.g. self.pars) after super().__init__()
                self.build_graph()
            else: # Built once the subclass's __init__() has declared the rest
                self.set_metadata(**{key:kwargs.pop(key) for key in ss.internals.modules.module_args if key in kwargs})
        else: # Written as code: its own define_pars() and define_states() follow; or declared by define_states() and define_transitions()
            self.update_pars(pars, **kwargs)
        return

    def __setattr__(self, attr, value):
        """ A state or transition assigned once the disease is built would never be part of it, so it raises (see `declare()`) """
        if isinstance(value, (ss.State, ss.Transition)) and self.__dict__.get('graph') is not None and value is not getattr(self, attr, None):
            errormsg = (f'"{self.name}" was built when it was made, so the {type(value).__name__.lower()} "{attr}" would not be part of it' + (class_body_example(self) or '. Declare its states and transitions '
                        'in its __init__() or class body: for a variant of a disease, subclass it and call self.define_transitions() in __init__() after super().__init__()'))
            raise ss.CapabilityError(errormsg)
        return super().__setattr__(attr, value)

    def build_graph(self):
        """ Build the graph from what was declared: when the disease is made, or for one declared in its __init__(), after that (see `BuiltAfterInit`) """
        d = self.__dict__.pop('_declared', None)
        if d is None:
            return
        if not (d.args or declaring.structure_of(d.members) or d.strains is not None or d.stratify is not None or declaring.has_structure(d.kwargs)): # Nothing was declared, only parameters given (or in the class body): written as code
            self.define_class_parts({key:val for key,val in d.members.items() if isinstance(val, ss.par)}, {})
            return self.update_pars(d.pars, **d.kwargs)
        declaring.build(self, d.args, d.members, d.pars, d.kwargs, names=d.names, strains=d.strains)
        self.add_code_pars(d.code_pars)
        if d.strains is not None:
            ss.strains.attach(self, d.strains)
        if d.stratify is not None:
            self.stratify(**check_stratify(d.stratify, 'ss.Disease'))
        return

    def declare(self, args=(), kwargs=None, names=None, overwrite=False):
        """ Add declared members (states, transitions, results), to be built with the rest; see `define_transitions()`

        Args:
            args (list): the members to add, without names
            kwargs (dict): the members to add, by name
            names (dict): the names of the variables the members were assigned to, if known
            overwrite (bool): whether a member can replace one of the same name
        """
        if self.graph is not None:
            errormsg = f'"{self.name}" was built when it was made, so nothing more can be declared in it now' + (class_body_example(self) or (': its states, transitions, and results must be declared before that, '
                        'in its __init__() or class body (or given to ss.Disease() with the rest). A plain ss.Result can still be added, as to any module'))
            raise ss.CapabilityError(errormsg)
        d = self.__dict__.get('_declared')
        if d is None: # The first declaration of a disease that called super().__init__() with none
            d = self._declared = declaring.declaration(ss.internals.transitions.class_members(type(self)))
        names = names or {}
        kwargs = kwargs or {}
        for obj in args: # Positional members, named by name= or by the variable they were assigned to
            name = getattr(obj, 'name', None) or names.get(id(obj))
            if name is None:
                d.args.append(obj)
            else:
                kwargs = {name:obj} | kwargs # By name, so it can replace one
        for name,obj in kwargs.items():
            if not overwrite and (name in d.kwargs or name in d.members):
                raise ValueError(f'"{name}" is already declared in "{self.name}"; names must be unique within a module (or give overwrite=True to replace it)')
            d.kwargs[name] = obj
            if isinstance(obj, ss.Transition) and obj.name is None: # Named now, not only when built, so that a copy keeps the name (see ss.Transition.copy())
                obj.name = name
            self.setattribute(name, obj) # So the declarations that follow can use it, e.g. self.S >> self.I
        declared = {id(obj) for obj in d.kwargs.values()}
        d.names.update({i:n for i,n in names.items() if i not in declared}) # A local variable that holds a member already named by keyword (e.g. src = self.I) does not rename it
        return

    def define_states(self, *args, overwrite=False, **kwargs):
        """
        Define its states: declared states (`ss.State`), or for a disease written as code, arrays (see `ss.Module.define_states()`)

        Declared states are given in its `__init__()`, as for `define_transitions()`, and each is an attribute at once (`self.S`).

        Args:
            args (list): the states (`ss.states('S I R')`, or held in variables), or lists of them; or arrays (`ss.BoolArr`, ...)
            overwrite (bool): replace a state of the same name, rather than raising
            kwargs (dict): states by name (`S=ss.State(label='Susceptible')`); or for arrays, aliases
        """
        flat = [x for arg in args for x in (arg if isinstance(arg, list) and all(isinstance(y, ss.State) for y in arg) else [arg])]
        states = [x for x in flat if isinstance(x, ss.State)]
        named = {k:v for k,v in kwargs.items() if isinstance(v, ss.State)}
        if not states and not named: # Arrays, for a disease written as code
            return super().define_states(*args, overwrite=overwrite, **kwargs)
        if len(states) + len(named) < len(flat) + len(kwargs):
            errormsg = f'define_states() of "{self.name}" takes declared states (ss.State) or arrays (ss.BoolArr, ...), not both in one call'
            raise TypeError(errormsg)
        names = ss.utils.caller_names(1) # A state held in a variable takes its name, e.g. V = ss.State('Vaccinated'); self.define_states(V)
        for st in states:
            st.name = st.name or names.get(id(st)) or (st.label if isinstance(st.label, str) and st.label.isidentifier() else None) # Its variable, else its label if no variable holds it (ss.State('V'))
        unnamed = [st for st in states if st.name is None]
        if unnamed:
            raise ValueError(f'a state given to define_states() of "{self.name}" has no name: hold it in a variable, give it by keyword (define_states(V=ss.State())), or name it (ss.State(\'V\'), or ss.states(\'V W\'))')
        self.declare(states, named, overwrite=overwrite)
        return

    def define_transitions(self, *args, overwrite=False, **kwargs):
        """
        Define its transitions, in its `__init__()`, after its states

        For a declared disease whose structure depends on its arguments, so that it cannot be written
        in a class body: the states (`define_states()`), transitions, and results (`define_results()`)
        are built together once its `__init__()` has finished. Each is an attribute at once (`self.infection`).

        Args:
            args (list): transitions and outcomes, or lists of them, named by `name=` or by the variable they were assigned to
            overwrite (bool): replace a transition of the same name (e.g. one whose rate is changed), rather than raising
            kwargs (dict): transitions by name

        Examples:
            ```python
            class SIRS(ss.Disease):
                def __init__(self, waning=True, **kwargs):
                    super().__init__(init_prev=0.01, **kwargs)
                    self.define_states(ss.states('S I R'))
                    beta = ss.par(0.3)
                    self.define_transitions(
                        infection = self.S >> self.I @ beta*self.I,
                        recovery  = self.I >> self.R @ ss.days(10),
                    )
                    if waning:
                        self.define_transitions(waning=self.R >> self.S @ ss.days(100))
            ```
        """
        flat = [x for arg in args for x in (arg if isinstance(arg, (list, tuple)) else [arg])]
        self.declare(flat, kwargs, names=ss.utils.caller_names(1), overwrite=overwrite)
        return

    def define_results(self, *args, **kwargs):
        """
        Define results: for a declared disease, sums and ratios of states by name (e.g. `prevalence=I/(S + I + R)`, or `active=(E + I).frac`); otherwise `ss.Result` objects (see `ss.Module.define_results()`)

        Args:
            args (list): the results, as `ss.Result` objects or expressions
            kwargs (dict): the results of a declared disease, by name
        """
        declared = (ss.internals.expressions.Expr, ss.outcome, ss.internals.transitions.FlowSum)
        if not kwargs and not any(isinstance(arg, declared) for arg in args):
            return super().define_results(*args)
        if self.graph is not None: # Too late to declare (its states are no longer expressions, so the check below would blame the wrong thing)
            return self.declare(args, kwargs)
        if not all(isinstance(arg, declared) for arg in list(args) + list(kwargs.values())):
            errormsg = f'define_results() of "{self.name}" takes expressions of states (e.g. prevalence=I/(S + I + R)) or ss.Result objects, not both in one call'
            raise TypeError(errormsg)
        names = ss.utils.caller_names(1)
        for arg in args:
            if names.get(id(arg)) is None:
                errormsg = f'a result given to define_results() of "{self.name}" has no name: give it by keyword, e.g. define_results(prevalence=I/N)'
                raise ValueError(errormsg)
        self.declare(args, kwargs, names=names)
        return

    def define_pars(self, inherit=True, **kwargs):
        """
        Create or merge parameters; see `ss.Module.define_pars()`

        For a declared disease, a parameter defined here that is not one of its graph's (e.g. by a subclass, after
        `super().__init__()`, for its own code to read) is added to `code_pars`, so the sim does not reject it as one
        that nothing reads. A parameter set any other way (e.g. a misspelling in `pars=`) is still rejected.

        Args:
            inherit (bool): whether to add to the parameters that exist, rather than replace them
            kwargs (dict): the parameters, by name
        """
        out = super().define_pars(inherit=inherit, **kwargs)
        if '_declared' in vars(self): # Being declared: sorted once it is built, so more can still be declared after this
            self._declared.code_pars += list(kwargs)
        elif self.graph is not None:
            self.add_code_pars(kwargs)
        return out

    def add_code_pars(self, keys):
        """ Parameters its own code reads, not its graph's: see `define_pars()`

        Args:
            keys (list): the names of the parameters
        """
        self.code_pars = list(self.code_pars) + [k for k in keys if k not in self.graph.pars and k not in self.code_pars]
        return

    def stratify(self, inplace=True, **kwargs):
        """
        Stratify the disease by a property of the people in it (age, risk, place, ...), in place, and return it

        Every keyword is a dimension, with its levels: bin edges (for a continuous property such as age) or labels,
        or a dict of the fraction of the population in each level (if not given: from a named population or geography;
        for age groups, the world's ages; for a boolean dimension, or one that people are moved along, everyone at
        the first level; otherwise equal). `ss.levels()` adds the options that are needed less often: the states it
        applies to (`states=`), the people it applies to (`who=`), its kind, and the movement between places; with a single
        dimension, these can also be given beside it, e.g. `stratify(patch=towns, mobility=ss.geo.gravity())`.
        A value by level, e.g. a rate, is `ss.by()`: `S >> I @ beta*ss.by(risk=[1, 3])*I`, or for a disease
        already written, `ss.modify(sir.infection, multiply=ss.by(risk=[1, 3]))`.

        Args:
            inplace (bool): if False, return a stratified copy and leave this disease unchanged
            kwargs (dict): each dimension and its levels, e.g. `age=[0, 15, 65]`, `risk={'low': 0.8, 'high': 0.2}`, or `severity=ss.levels(['mild', 'severe'], states=[I])`;
                an `ss.transfer` passed as a keyword is added under that name; beside a single dimension, the options of `ss.levels()` (`mobility=`, `states=`, `who=`, ...)

        Examples:
            ```python
            sir.stratify(age={0: 0.3, 15: 0.6, 65: 0.1}) # With the fraction of people in each age group
            sir.stratify(age=[0, 15, 65], risk={'low': 0.8, 'high': 0.2})
            sir.stratify(sex=['female', 'male'], parity=ss.levels(['0', '1-2', '3+'], who=ss.person.female)) # Only women have a parity
            sir.stratify(severity=ss.levels({'mild': 0.9, 'severe': 0.1}, states=[sir.I]))
            sir.stratify(patch=towns, mobility=ss.geo.gravity(away=0.01)) # The same as patch=ss.levels(towns, mobility=...)
            ```
        """
        if self.graph is None:
            errormsg = f'"{self.name}" is written as code ({type(self).__name__}), so it has no states for stratify() to divide; its own code can read a property of people instead, or a sim stratified with sim.stratify() gives people the levels (people.<name>) for a network or a declared module to use'
            raise ValueError(errormsg)
        mod = self if inplace else self.copy()
        mod.graph.stratify(**kwargs)
        for strat in mod.graph.strats: # So a dimension can be used in a condition, e.g. who=~sir.vaccinated
            if not hasattr(mod, strat.name):
                cond = ss.internals.conditions.Cond('dim', strat.name)
                cond.owner = mod # So a delivery whose condition reads it is for this disease (see ss.internals.conditions.state_refs())
                mod.setattribute(strat.name, cond)
        return mod

    @property
    def init(self):
        """
        The starting values, as `init=` gives them (see `ss.Disease`): the share of people who start in each state (a dict of each state given one, by name), "equilibrium", or the function that gives the start

        Set it to start the disease another way, before the sim is made or on the sim's copy (`sim.diseases.sir.init = ...`), which takes it from the next
        `sim.init()`, `sim.restart()`, or `sim.run()` from the start. It replaces every state's `init=` (keeping `init_n=`), and the default `init_prev` (1%)
        applies only if nothing else is given, as when the disease is made:

            sir.init = dict(S=0.9, I=0.1) # Or {S: 0.9, I: 0.1}, by state
            sir.init = 'equilibrium'
            sir.init = my_start # A function of the sim, giving the share of each group in each compartment, laid out as sir.y
        """
        graph = self.graph
        if graph is None:
            return None
        if graph.equilibrium:
            return 'equilibrium'
        if graph.init_fn is not None:
            return graph.init_fn
        return {name:state.init for name,state in graph.states.items() if state.init is not None}

    @init.setter
    def init(self, value):
        if self.graph is None:
            errormsg = f'"{self.name}" is written as code, with no declared states to give starting values to; set its states in its own init_post(), or give it init_prev='
            raise ss.CapabilityError(errormsg)
        self.check_not_given('Setting init')
        self.graph.set_init(value)
        sim = self.__dict__.get('sim')
        if sim is not None and sim.initialized:
            base = sim._before_init # The copy that a rebuild (and sim.new()) starts from: given the same start
            if base is not None:
                for mod in [m for kind in ss.internals.simpars.module_kinds() for m in sc.tolist(base.pars.get(kind))]:
                    if isinstance(mod, Disease) and mod.name == self.name and mod is not self:
                        mod.graph.set_init(value)
            if self.engine is not None and hasattr(self.engine, 'start_deps'): # Its start is worked out again (see Compartmental.start_key())
                self.engine.start_deps = self.engine.start_held = None
        return

    @property
    def abm(self):
        """ Whether it runs as agents """
        return self.engine is not None and self.engine.agents

    @property
    def y(self):
        """
        The number of people in each compartment and group, when it runs as compartments: the array the solver itself steps
        (as in dy/dt), not a copy, so changing it changes the model, e.g. moving 10% of S to R in every group:

            moved = sir.y[0]*0.1
            sir.y[0] -= moved
            sir.y[2] += moved

        A manual override: nothing checks that people are moved rather than made or lost. Its rows are the compartments, in
        the order of the states (a state with stages has a row for each; `sir.I.rows` gives them), and its columns the groups (one if none; with
        several stratifications, every combination, the first stratification outermost).
        """
        if self.engine is None or self.engine.agents:
            raise ss.CapabilityError(f'{self.name}.y is the number in each compartment, which a run as agents does not have.\n'
                                     f'     Set the agents themselves, e.g. {self.name}.S[uids] = False and {self.name}.R[uids] = True.')
        return self.engine.y

    @property
    def transitions(self):
        """ The table of declared transitions; printing it also shows the matrix of sources by destinations; empty for a disease written as code """
        return self.graph.transitions if self.graph is not None else ss.internals.graph.TransitionTable()

    @property
    def states(self):
        """ Its declared states (`ss.State`) by name, e.g. `'second_line' in tb.states` or `[s for s in tb.states.values() if s.people]`; empty for a disease written as code. (The arrays behind them are `state_dict`.) """
        return sc.obj(self.graph.states) if self.graph is not None else sc.obj()

    @property
    def strats(self):
        """ Its stratifications by name, e.g. `tb.strats.age.edges` or `tb.strats.risk.labels` (as a condition, a level is `tb.age`) """
        return sc.obj({strat.name:strat for strat in self.graph.strats}) if self.graph is not None else sc.obj()

    def describe(self, out=None):
        """
        The resolved model, with every guessed default marked, as text that shows itself (`ss.internals.display.Text`), as `diagram()` is

        Args:
            out (`ss.internals.display.Description`): if given, add the description to it and return it
        """
        desc = ss.internals.display.Description() if out is None else out
        if self.graph is not None:
            ss.internals.display.describe_graph(self.graph, self.sim, out=desc)
            if self.strains is not None:
                self.strains.describe(self.graph, out=desc)
        else: # Written as code: its class, arrays, and parameters
            desc.section(f"{type(self).__name__} '{self.name}'", f'written as code, with {len(self.state_list)} arrays')
            desc.add('arrays', ', '.join(s.name for s in self.state_list))
            desc.add('parameters', ', '.join(self.pars.keys()))
        return desc if out is not None else desc.as_text()

    def equations(self):
        """
        The ODE system of the declared transitions, with symbolic parameter names, as text that shows itself (`ss.internals.display.Text`; `print()` it in a script)
        """
        if self.graph is None:
            errormsg = f'"{self.name}" is written as code ({type(self).__name__}), so it has no declared states and transitions to write as equations; only a declared disease has them (describe() shows its arrays and parameters)'
            raise ValueError(errormsg)
        return ss.internals.display.Text('\n'.join(ss.internals.display.equations(self.graph, self.engine)))

    def diagram(self, kind='plot', **kwargs):
        """
        The state-transition diagram: drawn as a Matplotlib figure, or as the text of a Mermaid flowchart (https://mermaid.js.org)

        People states are rounded and counts square (slanted in the text); transmissions are dashed; each
        arrow is labeled with its transition's name and value (`recovery: 10 days`), and
        the fraction that takes it for a transition with `p=`. For every disease of a sim, and how they act on each other, see `sim.diagram()`.

        Args:
            kind (str): 'plot' to draw it, or 'text' for the Mermaid text, which a notebook draws and `print()` shows (see `ss.internals.display.Diagram`)
            kwargs (dict): for a plot, passed to `ss.return_fig()` (e.g. `filename=`, `do_show=`)

        Example:
            ```python
            S, I, R = ss.states(3)
            sir = ss.Disease(infection=S >> I @ 0.3*I, recovery=ss.Transition(I, R, dur=ss.days(10)))
            sir.diagram()
            print(sir.diagram('text'))
            ```
        """
        return ss.internals.display.show_diagram([self.graph], [self.name], kind=kind, **kwargs)

    def R0(self, matrix=False, total_pop=None):
        """
        The basic reproduction number, from the next-generation matrix at the disease-free state

        By definition it is in a population with no infection and no immunity: everyone is taken to be in the first state
        (e.g. S), each group keeping its size, whoever starts infected (`init_prev=0.1`) or immune (`init=dict(R=0.9)`). If no transition links some states to the first (a chain of states for each host
        species), their people are in the state their own chain starts from. People filled by a constant inflow (births of a
        number a day) and counts that are not people (mosquitoes) are at their equilibrium, which the inflow and the rates out
        of them set (Λ/μ). The reproduction number at the start, with any immunity, is in `sim.describe()`, after R0,
        when it differs (`R0 = 15.2 (R = 1.52 at the start, with 10% susceptible)`).

        The model is laid out as an ODE: if the disease is in a sim, a copy of that sim
        is made with `solver='ode'`, with its mixing and stratification; otherwise a sim with
        the disease alone, under homogeneous mixing, with `total_pop` people (default: as a sim's, by default). Values that vary in time
        (a seasonal β) are taken at the start, so this is R0 at the start time. Interventions are left out, so a
        lockdown from the start (`interventions=ss.modify(...)`) does not lower it; modifiers given as connectors are part of
        the model, and count. For the reproduction number with them, see `Rt()`.
        A sim runs a copy of the disease it is given (unless it is made with `copy=False`), so the R0 of a sim's model is `sim.diseases.<name>.R0()`;
        this matters where a count is a number rather than a fraction of the people (mosquitoes per person).

        This is the largest eigenvalue of the next-generation matrix. Where infection
        passes through a vector (people infect mosquitoes, which infect people), each
        passage is a generation, so R0 is the square root of the classical Ross–Macdonald
        value. Shedding into a reservoir that is a count (such as water) is not an infection,
        so there R0 is the number of people infected through the reservoir by one person.

        Args:
            matrix (bool): if True, return the next-generation matrix (over the infected compartments of every group) rather than its largest eigenvalue
            total_pop (float): for a disease not in a sim, the number of people the model is laid out with (default: as a sim's, by default); it matters only with transmission by density (e.g. `beta*I.n`). A disease in a sim has its sim's

        Example:
            ```python
            S, I, R = ss.states(3)
            sir = ss.Disease(infection=S >> I @ 0.3*I, recovery=ss.Transition(I, R, dur=10))
            sir.R0() # 3.0
            ```
        """
        dis = self._as_ode('R0()', total_pop)
        ngm = self._ngm(dis.engine, 'R0')
        if matrix:
            return ngm
        R0 = spectral_radius(ngm)
        infected = {id(st) for st in dis.graph.infected}
        missed = dict.fromkeys(dst.name for tr in dis.graph.acquisitions for dst in tr.dest if isinstance(dst, ss.State) and id(dst) not in infected)
        if R0 == 0 and missed: # E.g. S >> E @ beta*I with E not marked infected, so no new infection is counted until it reaches I
            ss.warn(f'R0 of "{self.name}" is 0, since infection moves people into {sc.strjoin(missed)}, which {"is" if len(missed) == 1 else "are"} not marked infected; mark {"it" if len(missed) == 1 else "them"} so, e.g. ss.State("{next(iter(missed))}", infected=True)')
        return R0

    def set_R0(self, R0, par='beta', rtol=1e-6, max_iter=20):
        """
        Scale a parameter (by default β) so that the disease's `R0()` is the one given

        Where R0 is proportional to the parameter, as in most models, one scaling does it; otherwise (e.g. through a
        vector, where R0 goes as its square root) it is solved for, by Newton's method on a log scale. As with `R0()`,
        a disease in an initialized sim is set for the sim's model, with its mixing and groups, so set it on the sim's copy
        (`sim.diseases.sir.set_R0(2.5)`); a disease on its own is set for homogeneous mixing.

        Args:
            R0 (float): the target R0
            par (str): the parameter to scale, e.g. `'beta'`, or the name of another (`'beta_water'`)
            rtol (float): the relative tolerance on R0
            max_iter (int): the most times to work out R0 before raising an error

        Returns:
            The factor the parameter was scaled by

        Example:
            ```python
            import starsim.library as ssl
            covid = ssl.COVID()
            covid.set_R0(2.5)
            covid.R0() # 2.5
            ```
        """
        if not R0 > 0:
            errormsg = f'set_R0() of "{self.name}" needs an R0 above 0, not {R0}'
            raise ValueError(errormsg)
        if par not in self.pars:
            errormsg = f'"{self.name}" has no parameter "{par}" to set R0 with; its parameters are {sc.strjoin(self.pars.keys())}'
            raise KeyError(errormsg)
        log_target = np.log(R0)
        scale, power = 1.0, 1.0 # The factor so far, and how R0 goes with it (R0 ∝ scale**power), first taken as proportional
        last = None
        for i in range(max_iter):
            current = self.R0()
            if current <= 0:
                errormsg = f'R0 of "{self.name}" is {current}, so it cannot be scaled to {R0} by "{par}"'
                raise ValueError(errormsg)
            if abs(current/R0 - 1) <= rtol:
                return scale
            if last is not None: # Estimate how R0 goes with the parameter from the last two steps
                d_scale = np.log(scale) - last[0]
                power = (np.log(current) - last[1])/d_scale if d_scale else 0.0
                if abs(power) < 1e-9:
                    errormsg = f'R0 of "{self.name}" does not change with "{par}", so it cannot be set by it; give the parameter that sets transmission, e.g. set_R0({R0}, par="...")'
                    raise ValueError(errormsg)
            last = (np.log(scale), np.log(current))
            factor = np.exp((log_target - np.log(current))/power)
            value = self.pars[par]
            if isinstance(value, ss.par): # Scale the value it holds, keeping its type (e.g. ss.perday), whatever the sim's unit
                value.value = value.value*factor
            else:
                self.pars[par] = value*factor
            scale *= factor
        errormsg = f'set_R0() of "{self.name}" did not reach R0 = {R0} by scaling "{par}" in {max_iter} tries (R0 is {current})'
        raise RuntimeError(errormsg)

    def _ngm(self, engine, what, y=None, note=True):
        """
        The next-generation matrix of `R0()` or `Rt()` (see `ss.solvers.Compartmental.next_generation()`): from the declared rates of infection, so
        a `transmit()` of the disease's own is left out (with a warning); an error for a disease that infects nobody, or whose rate of infection is a function
        """
        is_func = lambda leaf: isinstance(leaf, ss.par) and callable(leaf.raw) and not isinstance(leaf.raw, (ss.Dist, ss.internals.parameters.TimeValue, ss.TimePar))
        funcs = [(flow.tr.name, leaf) for flow in engine.flows if getattr(flow.tr, 'acquisition', False) and flow.expr is not None for leaf in flow.expr.leaves if is_func(leaf)]
        if funcs:
            trname, leaf = funcs[0]
            errormsg = f'{what} of "{self.name}" cannot be worked out, since its rate of {trname} reads "{leaf.name or leaf}", a function; write the rate as an expression of the states, e.g. beta*I'
            raise ss.CapabilityError(errormsg)
        if self.custom_transmit and note and not self._transmit_noted: # Once for the module
            ss.warn(f'{what} of "{self.name}" is from its declared rates of infection; its own transmit() is left out')
            self._transmit_noted = True
        engine._own_rates = True # The declared rates, which its own transmit() replaces in a run
        try:
            ngm = engine.next_generation(y=y)
        finally:
            engine._own_rates = False
        if ngm is None:
            errormsg = f'Nothing in "{self.name}" moves people into an infected state, so it has no {what}'
            raise ValueError(errormsg)
        return ngm

    def Rt(self):
        """
        The reproduction number over the course of a run, as a result: the number one infectious person infects at each time point

        This is R0 at the state of the run at each time point: the largest eigenvalue of the next-generation matrix with the
        people in each state of each group as they were then (so fewer when some are immune), and the rates as they were then
        (so lower while an `ss.modify()` halves β). It falls below 1 as an outbreak peaks. As in `R0()`, the model is laid out
        as an ODE, a copy of the sim with `solver='ode'`, stepped alongside the run; a run as agents is taken by the counts in
        each state of each group. A state with several compartments (the stages of a dwell time) is split among them as in the
        copy; and the copy is what an intervention triggered by the state of the run sees.

        Example:
            ```python
            S, I, R = ss.states(3)
            sir = ss.Disease(infection=S >> I @ 0.3*I, recovery=ss.Transition(I, R, dur=10), name='sir')
            sim = ss.Sim(sir, total_pop=10_000, stop=150).run()
            sim.diseases.sir.Rt().plot() # From 3 at the start, below 1 after the peak
            ```
        """
        sim = self.sim
        if sim is None or not sim.results_ready:
            errormsg = f'"{self.name}" has no run to take R over time from: run the sim first, e.g. sim.run(), then sim.diseases.{self.name}.Rt() (for the start alone, see R0())'
            raise RuntimeError(errormsg)
        copy = ss.solvers.as_ode(sim, verbose=0).init()
        engine = copy.diseases[self.name].engine
        results = sim.results[self.name]
        stored = {} # The people in each state of each group at each kept time point
        group_ti = None
        for name in engine.state_comps.keys():
            res = results[name] if name in results else None # Not get(), which ignores case
            if res is None:
                continue
            elif getattr(res, 'strata', None) is not None:
                stored[name], group_ti = res.strata, res.group_ti
            elif engine.n_groups == 1:
                stored[name] = np.asarray(res.values, dtype=float)[:, None]
        if not stored:
            errormsg = f'"{self.name}" keeps no counts of its states by group, so its R over time cannot be worked out'
            raise ValueError(errormsg)
        tis = np.arange(copy.t.npts) if group_ti is None else np.asarray(group_ti)
        values = np.full(len(tis), np.nan)
        taken = 0 # The steps the copy has taken
        for row,ti in enumerate(tis):
            while taken <= ti: # Through the step that starts at this time point, so its rates are those of the run's
                copy.run_one_step()
                taken += 1
            y = engine.y.copy()
            for name,vals in stored.items():
                comps = engine.state_comps[name]
                now = y[comps]
                total = now.sum(axis=0)
                frac = np.divide(now, total, out=np.full_like(now, 1/len(comps)), where=total > 0)
                y[comps] = frac*vals[row]
            values[row] = spectral_radius(self._ngm(engine, 'R', y=y, note=row == 0))
        timevec = sim.results.timevec[tis]
        return ss.RatioResult(name='Rt', label=f'R over time ({self.name})', module=self.name, scale=False, timevec=timevec, values=values)

    def _as_ode(self, what, total_pop=None):
        """
        This disease in its model laid out as an ODE, initialized, for `R0()`, `deriv()` and `equilibrium()`: a copy of its sim with `solver='ode'` (without
        interventions: see `ss.solvers.choose.model_ode()`) if it is in an initialized sim, else of this disease alone, whatever the sim names it, with `total_pop` people
        """
        in_sim = self._in_sim(what, total_pop)
        try:
            if in_sim:
                return ss.solvers.choose.model_ode(self.sim).diseases[self.name]
            return ss.Sim(sc.dcp(self), solver='ode', total_pop=total_pop, verbose=0).init().diseases[0]
        except ss.CapabilityError as e: # Whatever the sim's own solver, these need the model as an ODE
            reason = str(e).splitlines()[0].removeprefix('cannot run with solver="ode": ').rstrip('.')
            hint = '; estimate it from a run as agents with analyzers=ss.infection_log() (the mean number infected by each of the first cases)' if what.startswith(('R0', 'Rt')) else ''
            raise ss.CapabilityError(f'{what} of "{self.name}" is worked out from the model laid out as an ODE, which this model cannot be ({reason}), whatever solver the sim runs with{hint}') from e

    def _in_sim(self, what, total_pop):
        """ Whether the disease is in an initialized sim, which has its own number of people, so that `total_pop=` (for a disease alone) is refused """
        in_sim = self.sim is not None and self.sim.initialized
        if in_sim and total_pop is not None:
            errormsg = f'{what} of "{self.name}" is for its sim, which has its own number of people ({self.sim.pars.total_pop:n}), so total_pop= is only for a disease not in a sim; leave it out, or make the sim with total_pop='
            raise ValueError(errormsg)
        return in_sim

    def _compartments(self, what, total_pop=None):
        """
        The engine of the compartments `deriv()` and `equilibrium()` use, and the number of people a fraction is of: this disease's own, if it runs as compartments
        in an initialized sim (1: in people); else that of its model as an ODE (see `_as_ode()`), at its start, and for a disease not in a sim, its `total_pop`
        (in fractions of it: with transmission by density, e.g. `beta*I.n`, the size matters)
        """
        if self._in_sim(what, total_pop) and not self.engine.agents:
            return self.engine, 1
        dis = self._as_ode(what, total_pop)
        return dis.engine, 1 if self._in_sim(what, total_pop) else dis.sim.pars.total_pop

    def deriv(self, y=None, t=None, total_pop=None):
        """
        The rate of change of each compartment, as in dy/dt, when it runs as compartments: the model's right-hand side

        It is worked out exactly, as the solvers work out the rates of a step, from the compartments `y` and the values
        of the parameters at time `t`, so that the model can be solved in other ways (e.g. for its equilibrium, or with an
        implicit solver from SciPy). `y`, and what is returned, are laid out as `y` is (see `ss.Disease.y`): a row for each
        compartment, in the order of the states (`sir.I.rows` gives a state's), and a column for each group. The rate is per unit of the sim's
        time (e.g. per year, with `unit='year'`). A fixed delay, a capacity, or a probability of 1 over a period has no rate of change, so is refused.
        For a disease run as agents, it is that of the model laid out as an ODE (as for `R0()`), at its start; for a disease not in a sim (or not yet initialized), as fractions (of the population of a sim's default size, as `R0()` takes).

        Args:
            y (array): the people in each compartment and group (default: as they are now, `sir.y`)
            t (date/float/`ss.Duration`): the time to take the values of the parameters at, as a time is given anywhere (default: the current time point)
            total_pop (float): for a disease not in a sim, the number of people the model is laid out with (default: as a sim's, by default); it matters only with transmission by density (e.g. `beta*I.n`). A disease in a sim has its sim's; the result is in fractions of it either way

        Example:
            ```python
            S, I, R = ss.states(3)
            sir = ss.Disease(infection=S >> I @ ss.perday(0.3)*I, recovery=I >> R @ ss.days(10), init=dict(I=0.01))
            sir.deriv() # [[-0.00297], [0.00197], [0.001]]: fractions of the population a day
            sim = ss.Sim(sir, total_pop=1000, stop=ss.days(100)).init()
            sim.diseases.sir.deriv() # [[-2.97], [1.97], [1.0]] people a day
            ```
        """
        engine, N = self._compartments('deriv()', total_pop)
        return engine.deriv(None if y is None else np.asarray(y)*N, t)/N

    def equilibrium(self, y=None, t=None, total_pop=None):
        """
        The compartments at the model's equilibrium, where `deriv()` is zero (or, in a population that grows, where every share is steady)

        It is the equilibrium that the model goes to from `y`: the endemic one if the infection persists, else the disease-free one,
        with a warning. Each set of groups that people move between keeps its size, as `init='equilibrium'` (see `ss.Disease`)
        starts a run, which is the usual way to use it; this gives the equilibrium itself, e.g. at a later time's values, or to
        compare with the end of a run. Laid out as `y` is (see `ss.Disease.y`), and refused for what `deriv()` refuses. For a disease not in a sim
        run as agents, it is that of the model laid out as an ODE (as for `R0()`), from its start; for a disease not in a sim (or not yet initialized), as fractions (of the population of a sim's default size, as `R0()` takes).

        Args:
            y (array): the people in each compartment and group to start from (default: as they are now, `sir.y`)
            t (date/float/`ss.Duration`): the time to take the values of the parameters at, as a time is given anywhere (default: the current time point)
            total_pop (float): for a disease not in a sim, the number of people the model is laid out with (default: as a sim's, by default); it matters only with transmission by density (e.g. `beta*I.n`). A disease in a sim has its sim's; the result is in fractions of it either way

        Example:
            ```python
            S, I, R = ss.states(3)
            sir = ss.Disease(infection=S >> I @ ss.perday(0.3)*I, recovery=I >> R @ ss.days(10), births=ss.birth(S, rate=ss.peryear(0.02)), deaths=ss.death(rate=ss.peryear(0.02)), init=dict(I=0.01))
            y = sir.equilibrium() # The endemic equilibrium, as fractions: S = 1/R0
            sir.deriv(y) # About 0
            sim = ss.Sim(sir, total_pop=1000).init()
            sim.diseases.sir.equilibrium() # The same, of its 1,000: [[333.5], [0.4], [666.1]]
            ```
        """
        engine, N = self._compartments('equilibrium()', total_pop)
        return engine.equilibrium(None if y is None else np.asarray(y)*N, t)/N

    def init_pre(self, sim):
        """ Link the disease to the sim, create its engine and objects, initialize results, and start its infection log if an analyzer needs it (e.g. `ss.infection_log`); see `ss.Module.init_pre()`

        Args:
            sim (Sim): the sim being initialized
        """
        if self.graph is not None and any(st.given_init for st in self.graph.states.values()): # A starting value set after the disease was made (e.g. by an importer) turns off the default seeding
            self.graph.unset_default_init_prev()
        unknown = [key for key in self.pars if key not in self.graph.pars and key not in self.code_pars] if self.graph is not None else [] # Added after the disease was made, so nothing reads it
        if unknown:
            hint = ' The starting values are given when the disease is made, e.g. ss.Disease(..., init=dict(I=0.01)) or init_n=dict(I=100), and cannot be set through pars.' if 'init' in unknown or 'init_n' in unknown else ''
            raise sc.KeyNotFoundError(f'"{self.name}" has no parameter named {sc.strjoin(unknown)}, so nothing would read it. Its parameters are {sc.strjoin(self.graph.pars.keys())}{ss.internals.expressions.did_you_mean(unknown[0], self.graph.pars.keys())}{hint}{ss.internals.v3_deprecations.hint(keys=unknown, call=f"ss.{type(self).__name__}")}')
        self.engine = ss.solvers.make_engine(self, sim)
        self.engine.define()
        self._init_memory(sim)
        super().init_pre(sim)
        if any(getattr(m, 'needs_infection_log', False) for m in [*sim.analyzers.values(), *sim.connectors.values()]): # e.g. ss.infection_log
            self.infection_log = InfectionLog(disease=self.name, networks=sim.networks.keys(), timeline=self.t)
        self.engine.init_pre()
        return

    def _init_memory(self, sim):
        """ The transitions and other events whose memory something reads (e.g. `tb.diagnosis.since`, `sir.I.enter.ever`), each with an array of when it last happened and one of how often (see `ss.solvers.deliveries.memory_needs()`)

        Args:
            sim (Sim): the sim being initialized
        """
        self.remembered, self.remembered_events = [], {}
        if self.graph is None or not self.graph.transitions: # Nothing declared to remember
            return
        needs = ss.solvers.deliveries.memory_needs(sim)
        self.remembered = [name for mod,name in needs if mod == self.name and name in self.graph.transitions]
        if self.abm and sim.solver.keep_times: # Or every transition's, to read after the run
            self.remembered += [name for name in self.graph.transitions if name not in self.remembered]
        events = sim.__dict__.get('_memory_events', {}) if needs else {}
        self.remembered_events = {key:events[(mod, key)].spec() for mod,key in needs if mod == self.name and (mod, key) in events} # What the engine asks of each move (see ss.solvers.Agents.record())
        for name in self.remembered + list(self.remembered_events):
            self.define_states(ss.FloatArr(f'last_{name}', label=f'Time index of the last {name}'), ss.FloatArr(f'count_{name}', default=0, label=f'Number of times: {name}'))
        return

    def init_post(self):
        """ Initialize the values of the states, and set the initial conditions of the declared states """
        super().init_post()
        self.engine.init_post()
        if self.callbacks and not self.abm:
            raise ss.CapabilityError(f'"{self.name}" has callbacks (add_callback()), which are called with the agents an event happened to, so it cannot run with solver="{self.sim.solver}". Run with solver="abm", or use ss.on() in a declared module.')
        return

    # The hooks the solvers call on a declared module, for one that needs more than its states and transitions (e.g. ss.Pregnancy)
    def compartmental_form(self, sim):
        """ A module that runs only as agents unless it defines this: make its small compartmental form, used only when a compartmental solver is named, and return the note that says what it leaves out

        Args:
            sim (Sim): the sim being initialized
        """
        return None

    def burnin_plan(self, engine):
        """ People part way through at the start: None for none (the default), or the plan for them (see `ss.Pregnancy.burnin_plan()` and `ss.solvers.Agents.backfill_burnin()`)

        Args:
            engine (Engine): the engine running this module
        """
        return None

    def make_children(self, tr, parents, ti):
        """ As agents, the children of the parents who went through a transition with births (`ss.birth(when=)`); returns their UIDs

        Args:
            tr (Transition): the transition with births
            parents (array): the parents
            ti (int): the step of the births
        """
        return self.engine.grow_children(tr, parents, ti)

    def also_happened(self, name, uids):
        """ As agents, others an event (a transition, by name) also happens to, as UIDs (e.g. the fetuses of a mother at a delivery); None for nobody else

        Args:
            name (str): the name of the transition
            uids (array): the agents it happened to
        """
        return None

    def add_callback(self, event, fn):
        """
        Call `fn(uids)` at the end of each step with the agents who went through a declared transition or event of this disease in it, from a module written as code (agents only)

        A declared module reacts to the same events with `ss.on()` instead. Pass a bound method (e.g. `self.on_delivery`), or register
        from `init_pre()`: the sim runs its own copy of each module, and a lambda made in `__init__()` would still refer to the original.

        Args:
            event (Transition/str): the transition or event, e.g. `preg.stillbirth`, `preg.loss`, or its name
            fn (func): called with the agents' UIDs (once for each time, so an agent can appear twice), only on a step when there are some

        Example:
            ```python
            preg.add_callback(preg.stillbirth, lambda uids: self.n_stillbirths.__setitem__(uids, self.n_stillbirths[uids] + 1))
            ```
        """
        self.check_not_given('add_callback()')
        if isinstance(event, ss.Transition):
            name = event.name
        elif isinstance(event, ss.internals.conditions.Event) and event.args[0] == 'tr': # E.g. preg.loss, several events
            name = event.args[1].name
        elif isinstance(event, (str, tuple)):
            name = event
        else:
            errormsg = f'add_callback() takes a transition or event of "{self.name}" (e.g. {self.name}.{next(iter(self.graph.transitions), "infection") if self.graph else "infection"}) or its name, not {event!r}; for entering or leaving states, use ss.on() in a declared module'
            raise TypeError(errormsg)
        self.callbacks.append((name, fn))
        return

    def run_callbacks(self):
        """ Call each function of add_callback() with the agents its event happened to since it was last called """
        for i,(name,fn) in enumerate(self.callbacks):
            uids = self.engine.fresh(f'callback{i}', name, unique=False)
            if len(uids):
                fn(uids)
        return

    def start_step(self):
        super().start_step()
        self.engine.start_step()
        return

    def finish_step(self):
        """ Once the step's flows are recorded (and the analyzers have run), its engine starts counting them afresh """
        super().finish_step()
        self.engine.clear_flows()
        return

    def step_state(self):
        """
        State changes at the start of the step, before the networks and interventions, by a disease written as code (e.g. recovery)

        The declared transitions are all taken together in `step()`, after the interventions,
        so a delivery sees the same people under every solver (as agents and as compartments).
        Compartments age by cohort here, before the interventions (see `ss.solvers.Compartmental.pre_shifts()`).
        """
        if self.engine is not None:
            self.engine.pre_shifts()
        return

    def on_death(self, uids):
        """
        What happens to agents when they die: as agents, they leave every declared state

        It is called once the step's deaths are settled, before the analyzers run. A disease written as code overrides it
        for what changes at death (e.g. clearing `infected`). A death is only requested during the step (e.g. in
        `step_state()`, as `ssl.AgentSIR` does), so an intervention on the same step can still avert it, and nothing
        needs undoing, since these changes are made only if the death happens. The sim does not call it directly:
        `people.step_die()` does, once it knows who died.

        Args:
            uids (array): the agents who died
        """
        if self.abm:
            self.engine.die(uids)
        return

    def current_value(self, key, uids=None):
        """
        `rel_sus` or `rel_trans` (`key`) of each agent with the modifiers and products active on it applied (`ss.modify(dis.rel_sus, ...)`), as agents:
        what transmission uses, whereas reading `dis.rel_sus` gives the base values, which a modifier never changes. Or a parameter (`key` is its
        name) with the modifiers active on it, in its own type, declared or written as code: one value, or one for each agent if they differ between agents.

        A disease written as code that reads one in its own code (including by `transmit(rel_trans=..., rel_sus=...)`) says so in its class,
        `allow_modifiers = ('rel_sus',)`, so that modifiers of it are applied rather than refused. A parameter it doesn't say this of is
        read from `self.pars` with the modifiers applied, which is one value, so a modifier of it can't differ between agents.

        Args:
            key (str): 'rel_sus', 'rel_trans', or the name of a parameter
            uids (uids): the agents to give the values of (default: an array of every agent, by UID)

        Example:
            ```python
            sim.diseases.sir.current_value('rel_sus') # With a vaccine's efficacy applied

            class Diabetes(ss.Disease):
                allow_modifiers = ('rel_sus',) # ss.modify(diabetes.rel_sus, ...) scales its onset
                def step(self):
                    uids = self.at_risk.uids
                    onset = self.pars.p_onset.rvs(uids)*self.current_value('rel_sus', uids) # ...
            ```
        """
        if key not in ['rel_sus', 'rel_trans']:
            if self.graph is not None and not self.abm and uids is not None:
                raise ss.CapabilityError(f'{self.name}.current_value() of some agents needs agents, which a compartmental run does not have; leave out uids, or use sim.what_modifies().')
            return super().current_value(key, uids)
        if not isinstance(self.engine, ss.solvers.Transmission):
            raise ss.CapabilityError(f'{self.name}.current_value() is the value of each agent with the modifiers applied, which only a run as agents has; in a compartmental run, sim.what_modifies({self.name}.{key}) lists the modifiers')
        arr = self[key]
        vals = arr.asnew(arr.raw*self.engine.mult_raw(key), cls=ss.FloatArr, copy=False)
        return vals if uids is None else vals[uids]

    def not_naive(self):
        """ The agents who have left the default state (e.g. who are no longer susceptible), for dynamic rescaling (see `ss.Sim.rescale()`) """
        return (~self[self.graph.default_state.name]).uids

    def move(self, *states, **kwargs):
        """
        Move people between this disease's states from code: `ss.move(src, dst, ...)`, or, given only the state to move them to,
        from whichever of its other states they are in

        Args:
            states (State/str): the state (or list of states) to move people from, if given, and the state to move them to (or `ss.dead`, `ss.outside`); each a state or its name
            kwargs (dict): passed to `ss.move()`, e.g. `p` or `uids`

        Examples:
            ```python
            sir.move(sir.I, sir.R, p=0.5) # Cure half of those infectious
            sir.move(sir.I, sir.R, uids=uids) # These agents, if they are infectious
            sir.move(sir.R, uids=uids) # These agents, from wherever they are (or sir.move(uids, sir.R), or sir.move(uids, 'R'))
            sir.move(ss.dead, uids=uids) # These agents die, whatever their state
            ```
        """
        if states and (isinstance(states[0], ss.uids) or (isinstance(states[0], np.ndarray) and np.issubdtype(states[0].dtype, np.integer))): # The agents first, e.g. sir.move(uids, sir.R)
            kwargs['uids'], states = states[0], states[1:]
        states = [self._state_by_name(s) for s in states]
        if len(states) == 1: # From any of its other states
            dst = states[0]
            src = [self[state.name] for state in self.graph.people_states if state.name != getattr(dst, 'name', None)]
        elif len(states) == 2:
            src, dst = states
        else:
            raise TypeError(f'"{self.name}".move() takes the state to move people to, and optionally first the state to move them from, not {len(states)} arguments')
        return ss.move(src, dst, **kwargs)

    def _state_by_name(self, state):
        """ For `move()`: a state given by name (`'R'`), or a list of them, as the state itself """
        if isinstance(state, (list, tuple)):
            return type(state)(self._state_by_name(s) for s in state)
        if not isinstance(state, str):
            return state
        if state not in self.graph.states:
            raise sc.KeyNotFoundError(f'"{state}" is not a state of "{self.name}". Its states are {sc.strjoin(self.graph.states.keys())}')
        return self[state]

    def infect(self, uids, strain=None):
        """
        Infect some agents now, from code (e.g. a strain introduced on a date): those in the first state move where its transmission puts them, counted in its flow and dated as its infections are (`ti_I.isclose(sim.ti)`), with a source of -1 in an `ss.infection_log`

        Args:
            uids (uids): the agents; those not in the first state are left where they are
            strain (str/Strain): for a disease with strains in shared states, the strain they are infected with (by default, as the split says)

        Returns:
            The agents infected

        Example:
            ```python
            covid.infect(sim.people.auids[:20], strain='alpha') # 20 imported cases of alpha
            ```
        """
        if self.engine is None:
            raise RuntimeError(f'"{self.name}" infects people once the sim is initialized (sim.init())')
        if self.graph is None or not self.graph.transmissions:
            raise ss.CapabilityError(f'disease.infect() infects people along the disease\'s declared transmission, but "{self.name}" declares none; a disease written as code infects people with its own code (e.g. ss.AgentDisease.infect())')
        if not self.abm:
            raise ss.CapabilityError(f'disease.infect() infects agents, but "{self.name}" is run with solver="{self.sim.solver}"; use ss.Event(S >> I) for a compartmental run')
        return self.engine.infect_now(ss.uids(uids), strain)

    def transmit(self, transition=None, rel_trans=None, rel_sus=None, beta=None):
        """
        Who is infected in this step by transmission: by one of the disease's declared transmissions (`transition`), or, as agents, from the
        transmissibility and susceptibility of each agent (`rel_trans` and `rel_sus`), over the sim's networks and other routes

        **Declared.** A declared disease's transmissions are its transitions whose rate depends on contact with infectious people (e.g. `S >> I @ beta*I`).
        Override this to write one as code, and call `super().transmit(transition)` for what the solver would do, e.g. to add a route of its own
        or remove some of the cases. The engine calls it once a step for each transmission, and moves those it gives along that transition,
        counted in its flow. A disease with one transmission can leave out the argument (`def transmit(self):`); with several, `transition`
        says which (e.g. `if transition.name == 'infection':`). As agents, it gives the new cases' UIDs (those not in one of the transition's
        source states are not moved); as compartments, the number infected in each group (or one number), taken from the source states in
        proportion, and moved as given, as the UIDs are: under the stochastic solvers, `super().transmit()` is a random draw, and a number that is not whole is rounded at random. Under every compartmental solver, it is taken once a step, at the start, as a move of that many (as `ss.move()` from code is), so
        that transition is no longer worked out within the step, even if the override only returns `super().transmit()`: the ODE is first order
        in dt, and binomial, Gillespie, and tau runs depend on the step (a note says so). A rate of the states (`S >> I @ beta*I`) keeps it within the step. Anything that
        needs individuals (UIDs) raises an error in a compartmental run; `if isinstance(self.sim.solver, ss.solvers.ode):` can give each its own.

        **As array operations.** With `rel_trans` and `rel_sus`, it is the same transmission as an operation that code calls, as agents (in a
        disease written as code, or in a declared one's own code): each edge of a network from `u` to `v` transmits with probability
        1 − exp(−`rel_trans[u]·rel_sus[v]`·H), where H is the hazard of the network's chance for the step (see `ss.Network.transmit()`), with the modifiers and products on
        `rel_trans` and `rel_sus` applied (so the disease says `allow_modifiers = ('rel_sus', 'rel_trans')`), and the draws of each edge from the
        disease's `trans_rng`; over a mixing pool, each person has a hazard, as for a declared disease. Someone reached by several is infected
        by the first, which is their source, recorded with the route in an `ss.infection_log`. Nobody is moved: the code that calls it says what
        happens to those infected.

        Args:
            transition (`ss.Transition`): the declared transmission; may be left out for a disease with only one
            rel_trans (array): the transmissibility of each agent, by UID, 0 for those not infectious (e.g. `self.rel_trans.raw*self.I.raw`)
            rel_sus (array): the susceptibility of each agent, by UID, 0 for those not susceptible
            beta (float/`ss.Rate`/dict): with `rel_trans` and `rel_sus`, the beta (a rate, or a number in the sim's unit; a dict gives one per network); by default `self.pars.beta`

        Returns:
            As agents, the UIDs of the new cases (`ss.uids`); as compartments, the number of them in each group

        Examples:
            ```python
            class Imported(ss.SIR): # A declared disease, with 2 imported cases a step added to its transmission
                def transmit(self, transition):
                    new = super().transmit(transition)
                    if isinstance(self.sim.solver, ss.solvers.abm): # And 2 imported cases a step, as agents
                        return new | self.sim.people.auids[self.S.raw[self.sim.people.auids]][:2]
                    return new + 2/self.sim.groups.n_groups

            class SIR(ss.Disease): # Written as code: the S >> I @ beta*I of ss.SIR, as agents
                allow_modifiers = ('rel_sus', 'rel_trans') # Read here, by transmit()
                ...
                def step(self):
                    new = self.transmit(rel_trans=self.rel_trans.raw*self.I.raw, rel_sus=self.rel_sus.raw*self.S.raw)
                    self.S[new] = False
                    self.I[new] = True
            ```
        """
        if rel_trans is not None or rel_sus is not None:
            return self.transmit_arrays(rel_trans, rel_sus, beta)
        trs = self.graph.transmissions if self.graph is not None else []
        if transition is None:
            if len(trs) != 1:
                errormsg = f'"{self.name}" has {len(trs)} transmissions ({sc.strjoin(tr.name for tr in trs) or "none"}), so transmit() is given which one (def transmit(self, transition), with transition.name one of them), or the arrays to transmit from (transmit(rel_trans=..., rel_sus=...))'
                raise ValueError(errormsg)
            return self.engine.transmitted(trs[0])
        name = transition if isinstance(transition, str) else transition.name
        found = [tr for tr in trs if tr.name == name]
        if not found:
            raise sc.KeyNotFoundError(f'"{name}" is not a transmission of "{self.name}"; its transmissions are {sc.strjoin(tr.name for tr in trs)}')
        return self.engine.transmitted(found[0])

    def transmit_arrays(self, rel_trans, rel_sus, beta=None):
        """ The transmission of `transmit(rel_trans=..., rel_sus=...)`: the new cases, with their sources and routes recorded in an `ss.infection_log` """
        if rel_trans is None or rel_sus is None:
            raise ValueError(f'"{self.name}".transmit() transmits from both rel_trans and rel_sus (one value for each agent, by UID); give both')
        if self.engine is None:
            raise RuntimeError(f'"{self.name}" transmits once the sim is initialized (sim.init())')
        if not self.sim.solver.agents:
            raise ss.CapabilityError(f'transmit(rel_trans=..., rel_sus=...) infects agents, but "{self.name}" is run with solver="{self.sim.solver}"; declare the transmission (e.g. S >> I @ beta*I) to run it as compartments')
        if self.trans_rng is None: # The draws of each edge, keyed by its source and target
            raise AttributeError(f'"{self.name}" has no trans_rng, which transmit() draws from; define it in __init__(): self.trans_rng = ss.multi_random(\'source\', \'target\')')
        if not len(self.sim.networks):
            β = self.pars.beta if beta is None else beta
            value = lambda v: v.values if isinstance(v, ss.peract) else v.value if isinstance(v, ss.Rate) else v
            if any(np.any(value(v)) for v in (β.values() if isinstance(β, dict) else [β])): # Not an error if not transmitted by design (beta=0)
                errormsg = (f'"{self.name}" transmits over networks and mixing pools, but the sim has none, so it would infect no one: add one (e.g. networks="random"), or give it beta=0 if it is not transmitted. '
                             '(A declared disease, such as ss.SIR, mixes homogeneously with no networks.)')
                raise ValueError(errormsg)
        engine = self.engine
        betamap = self.route_betas() if beta is None else engine.code_betas(beta)
        out = engine.over_routes(rel_trans, rel_sus, betamap)
        new, sources, routes = engine.first_infections([(srcs, trgs, nets) for trgs,srcs,nets in out])
        self.log_infections(new, sources, network=routes)
        return new

    def log_infections(self, uids, sources=-1, **data):
        """
        Record new infections in the disease's `ss.infection_log` (if it has one), at the step's time point: by a disease written as code, from `transmit()`, `infect()`, and the seeds

        Override it to record more about every infection. In particular, a disease with strains of its own (not `ss.Strains`)
        records each infection's strain by its label as `strain`, which `ssl.Genomes` (for `founders=`) and the samplers read.

        Args:
            uids (array): the agents infected
            sources (array/int): who infected them; -1 for seeds and others with no source
            data (dict): other data to record, one value or one for each agent (e.g. `network=`)

        Example:
            ```python
            class MyDisease(ss.AgentDisease):
                def log_infections(self, uids, sources=-1, **data):
                    labels = np.array(['wild', 'alpha'], dtype=object)
                    super().log_infections(uids, sources, strain=labels[self.variant[uids]], **data)
            ```
        """
        if self.infection_log is not None and len(uids):
            self.infection_log.add_entries(uids, sources, self.t.tvec[max(self.ti, 0)], **data)
        return

    def route_betas(self):
        """
        The beta of each of the sim's networks (by name), as a pair (p1 to p2, p2 to p1), that `transmit(rel_trans=..., rel_sus=...)` uses when not given `beta=`: by default `pars.beta`, as a number, rate, or dict by network, checked against them

        Override it for betas worked out by code, e.g. by sex or genotype, starting from `super().route_betas()`.

        **Example**:
        ```python
        class STI(ss.AgentDisease):
            def route_betas(self):
                betamap = super().route_betas()
                betamap['sexual'] = [self.pars.beta_m2f, self.pars.beta_f2m] # Male to female and female to male, on ss.SexualNet
                return betamap
        ```
        """
        return self.engine.code_betas()

    @property
    def custom_transmit(self):
        """ Whether the disease is declared and has its own `transmit()`, which the engine calls for its transmissions """
        return self.graph is not None and type(self).transmit is not Disease.transmit

    def call_transmit(self, tr):
        """ The disease's own `transmit()` for one of its transmissions, with or without the transition as its argument (see `transmit()`) """
        if len(inspect.signature(self.transmit).parameters):
            return self.transmit(tr)
        elif len(self.graph.transmissions) > 1:
            errormsg = f'"{self.name}" has {len(self.graph.transmissions)} transmissions ({sc.strjoin(tr.name for tr in self.graph.transmissions)}), so its transmit() is given which one: def transmit(self, transition), with transition.name one of them'
            raise TypeError(errormsg)
        return self.transmit()

    def count(self, who=None, by=None):
        """
        The number of people now in a state of this disease (or for whom a condition holds), under every solver: as agents,
        each counted by their weight and the sim's scale, as its results count them

        Args:
            who (State/Cond/str/list): the state (as code sees it, `sir.I`, or by name, `'I'`), several (a list, counted together), or a condition (e.g. `sir.I & (ss.person.age < 15)`); default: all of its people
            by (str/bool): instead, the number in each level of a dimension the sim is stratified by (its name, e.g. `'age'`), or in each group (`True`), as an array

        Examples:
            ```python
            sir.count('I') # The number infectious
            sir.count([sir.I, sir.R], by='age') # The number infectious or recovered in each age group
            ```
        """
        if self.engine is None:
            raise RuntimeError(f'"{self.name}" counts its people once the sim is initialized (sim.init())')
        if isinstance(who, (list, tuple)):
            parts = [self[x] if isinstance(x, str) else x for x in who]
            who = parts[0]
            for part in parts[1:]:
                who = who | part
        elif isinstance(who, str):
            who = self[who]
        return ss.internals.conditions.count_now(self.sim, who, self, by=by)

    def current_state(self, states=None, uids=None):
        """
        The state each agent is in, as a read-only `ss.IntArr` (by UID) of its index among `states`, or -1 for none

        The names of the states, in order, are its `.labels`, so `arr.labels[i]` is the name of index `i`.

        Args:
            states (list): the states to look in, as names or states (default: the module's states of people, in order)
            uids (uids): instead, only these agents, as an array of their indices (in the order given), without making one for everyone

        Example:
            ```python
            cs = sir.current_state() # 0 for S, 1 for I, 2 for R
            cs.labels[cs[uid]] # The name of an agent's state
            sir.current_state(uids=uids) # The index for some agents only
            ```
        """
        graph = self.graph
        if self.engine is None and self._given and self._copy:
            raise RuntimeError(f'"{self.name}" was given to a sim, which runs a copy of each module it is given (so it can be given to other sims); read the one that ran from the sim, e.g. sim.{self.name}.current_state(), or make it with copy=False')
        if self.engine is None:
            raise RuntimeError(f'"{self.name}" has the state of each agent once the sim is initialized (sim.init())')
        if isinstance(self.sim, ss.utils.Shrunk):
            raise RuntimeError(f'the state of each agent of "{self.name}" was dropped when the sim was shrunk; run it with shrink=False to keep it')
        if not self.abm:
            raise ss.CapabilityError(f'disease.current_state() is the state of each of the agents, but "{self.name}" is run with solver="{self.sim.solver}"; use the counts of its states (e.g. sim.results.{self.name}.S) instead')
        names = [s if isinstance(s, str) else s.name for s in sc.tolist(states)] if states is not None else [s.name for s in graph.people_states]
        unknown = [name for name in names if name not in graph.states]
        if unknown:
            raise sc.KeyNotFoundError(f'"{self.name}" has no state {sc.strjoin(unknown)}; its states are {sc.strjoin(graph.states.keys())}')
        rows = Ellipsis if uids is None else np.asarray(uids, dtype=np.int64) # Every slot of the arrays, or these agents
        age = self.sim.people.age # A plain array of the people, to copy
        raw = np.full(len(age.raw) if uids is None else len(rows), -1, dtype=ss.dtypes.int)
        for i,name in enumerate(names):
            raw[self[name].raw[rows]] = i
        if uids is not None:
            return raw
        raw.flags.writeable = False
        out = age.asnew(raw, cls=ss.IntArr, name='current_state', copy=False)
        out.label = f'Current state of {self.name}'
        out.nan = out.default = -1 # In none of the states
        out.labels = names
        return out

    def make_naive(self, uids):
        """
        Put agents back in the default state (e.g. S), as if they had never had the disease; for dynamic rescaling (see `ss.Sim.rescale()`)

        Args:
            uids (`ss.uids`): the agents to make naive
        """
        for state in self.graph.people_states:
            self[state.name][uids] = False
            self.engine.clear_exit(state.name, uids)
        naive = self.graph.default_state.name # As not_naive() reads it, which need not be the first state (e.g. V, S, I, R = ss.states(4) with default_state='S')
        self[naive][uids] = True
        self[f'ti_{naive}'][uids] = self.ti
        return

    def step(self):
        """ Take the declared transitions of the step, those that are not contact-mediated and then those that are, followed by any custom functions; a disease written as code overrides this """
        self.engine.step_state()
        self.engine.step()
        self.engine.step_funcs()
        if self.callbacks:
            self.run_callbacks()
        return

    def record_states(self):
        """ The counts of the states at the start of the step; for a disease written as code, the count of each `ss.BoolState` (see `ss.Module.record_states()`) """
        self.engine.record_states()
        return

    def record_events(self):
        """ The flows of the step, and the results worked out from them """
        self.engine.record_events()
        return

    def finalize_results(self):
        super().finalize_results()
        self.engine.finalize_results()
        return

    def shrink(self):
        super().shrink()
        self.engine.shrink()
        return


class AgentDisease(Disease):
    """
    A transmitted disease written as code, as agents: the plain array operations of an infection, each a method to override

    Gives the `susceptible`, `infected` (and `infectious`, by default the same), `rel_sus`, `rel_trans`, and `ti_infected`
    states; seeds `init_prev` of the people at the start; and each step transmits from `transmissibility()` to
    `susceptibility()` over the sim's networks (`transmit()`), counts the new cases in the `infection` result, and gives
    them their prognoses (`set_prognoses()`). A subclass overrides only what it needs: usually `set_prognoses()`, for what
    happens to those infected, and `step_state()`, for how their states change; those infected before birth (over
    `ss.PrenatalNet`) go to `set_congenital()` instead, which a disease with outcomes at birth overrides. Anything else
    is plain code on the arrays. The betas of the networks are `route_betas()`, which can be overridden too (e.g. by sex).

    An infection in a step is counted in transmission from the next step, so the infectious course scheduled from it starts
    there: schedule a move `dur` steps after it at `self.ti + 1 + dur`, in an `ss.TimeArr`, and take it when `due()`. A latent
    period, which does not transmit, starts halfway through the step, when the infection happened on average:
    `self.ti + 0.5 + dur`. These make it match the same disease declared, and the ODE (`self.ti + dur` is not wrong, but
    makes each infectious stay a step shorter: see the user guide on time). The seeds are dated by the step before the
    first (`self.ti` is -1 while they are set), so they have the same course.

    A disease that can be written as states and transitions is shorter declared (see `ss.SIR`), and runs with every solver;
    strains (`ss.Strains`) are only for a declared disease. A disease with strains of its own records each infection's strain in
    `log_infections()`, for `ssl.Genomes` and the samplers.

    Args:
        pars (dict): parameters, e.g. `beta` and `init_prev` (a fraction, or an `ss.bernoulli`)
        kwargs (dict): parameters; also `rel_sus=` and `rel_trans=`, a distribution each person's value is drawn from when they are made (e.g. `rel_trans=ss.gamma(shape=0.2, scale=5)`)

    Example:
        ```python
        class SIR(ss.AgentDisease):
            beta         = ss.par(ss.perday(0.05))
            init_prev    = ss.par(0.01)
            dur_inf      = ss.par(10)
            recovered    = ss.BoolState()
            ti_recovered = ss.TimeArr()

            def step_state(self):
                done = (self.infected & self.ti_recovered.due()).uids
                self.infected[done] = False
                self.recovered[done] = True

            def set_prognoses(self, uids, sources=None):
                super().set_prognoses(uids, sources)
                self.ti_recovered[uids] = self.ti + 1 + self.pars.dur_inf

        sim = ss.Sim(diseases=SIR(), networks='random', unit='day', stop=100).run()
        ```
    """
    allow_modifiers = ('rel_sus', 'rel_trans') # Read by transmit(), so ss.modify() of them and products (e.g. a vaccine) are applied

    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(init_prev=None) # None for no seeds
        self.define_states(
            ss.BoolState('susceptible', default=True, label='Susceptible'),
            ss.BoolState('infected', label='Infected'),
            ss.FloatArr('rel_sus', default=1.0, label='Relative susceptibility'), # Or drawn from a distribution given as rel_sus= (see update_pars())
            ss.FloatArr('rel_trans', default=1.0, label='Relative transmission'),
            ss.FloatArr('ti_infected', label='Time of infection'),
            infectious = 'infected', # Those who transmit; by default, everyone infected
        )
        self.trans_rng = ss.multi_random('source', 'target') # The draws of transmission over each edge, keyed by its source and target
        self.update_pars(pars, **kwargs)
        return

    def update_pars(self, pars=None, **kwargs):
        """ As `ss.Module.update_pars()`, and `rel_sus=` and `rel_trans=` as distributions, so a subclass that passes its keywords on here takes them too (e.g. `ssl.AgentSIR(rel_trans=...)`) """
        if 'strains' in kwargs or (isinstance(pars, dict) and 'strains' in pars): # Strains are added to declared states (see ss.strains.attach())
            errormsg = f'"{self.name}" is written as code, so it cannot take strains=; {ss.strains.one_per_strain}'
            raise ss.CapabilityError(errormsg)
        for key in ['rel_sus', 'rel_trans']: # Each person's own, drawn from a distribution when they are made, e.g. ssl.AgentSIR(rel_trans=ss.gamma(shape=0.2, scale=5))
            val = kwargs.pop(key, None)
            if isinstance(pars, dict) and isinstance(pars.get(key), ss.Dist):
                pars = dict(pars)
                val = pars.pop(key)
            if val is None:
                continue
            elif not isinstance(val, ss.Dist):
                errormsg = f'{key}= of "{self.name}" is a distribution that each person\'s {key} is drawn from, e.g. {key}=ss.gamma(shape=0.2, scale=5) (a mean of 1); not {val!r}. To scale it for everyone, scale beta instead'
                raise TypeError(errormsg)
            getattr(self, key).default = val # Its array, defined in __init__()
        return super().update_pars(pars, **kwargs)

    def init_pre(self, sim):
        if sc.isnumber(self.pars.init_prev): # A fraction, e.g. init_prev=0.01
            self.pars.init_prev = ss.bernoulli(self.pars.init_prev)
        return super().init_pre(sim)

    def init_post(self):
        """ Seed `init_prev` of the people born by the start (not the fetuses of pregnancies begun before it), dated by the step before the first """
        super().init_post()
        if self.pars.init_prev is None:
            return ss.uids()
        people = self.sim.people
        seeds = self.pars.init_prev.filter(people.auids[people.age[people.auids] >= 0])
        self.log_infections(seeds) # With no source (-1)
        saved, self.t.ti = self.t.ti, -1
        try:
            self.infect(seeds, log=False)
        finally:
            self.t.ti = saved
        return seeds

    def init_results(self):
        """ The counts of the states (one for each `ss.BoolState`), and the prevalence and new infections """
        super().init_results()
        self.define_results(
            ss.RatioResult('prevalence', dtype=float, scale=False, label='Prevalence'), # Averaged over a period, as the people alive are not yet a result here
            ss.FlowResult('infection',  dtype=int,   scale=True,  label='New infections'),
        )
        return

    def step(self):
        """ Transmit (`transmit()`), and infect the new cases """
        super().step() # The modifiers worked out again, once the interventions have run
        new = self.transmit()
        return self.infect(new, log=False) # transmit() logs them, with their sources

    def transmissibility(self):
        """ The transmissibility of each agent, by UID: `rel_trans`, 0 for those not infectious """
        return self.rel_trans.raw*self.infectious.raw

    def susceptibility(self):
        """ The susceptibility of each agent, by UID: `rel_sus`, 0 for those not susceptible """
        return self.rel_sus.raw*self.susceptible.raw

    def transmit(self, rel_trans=None, rel_sus=None, beta=None):
        """ Who is infected in this step: by default, from `transmissibility()` to `susceptibility()` (see `ss.Disease.transmit()`); nobody, for a disease with no `beta` (e.g. one infected only from code, with `infect()`) """
        if beta is None and 'beta' not in self.pars:
            return ss.uids()
        rel_trans = self.transmissibility() if rel_trans is None else rel_trans
        rel_sus = self.susceptibility() if rel_sus is None else rel_sus
        return super().transmit(rel_trans=rel_trans, rel_sus=rel_sus, beta=beta)

    def infect(self, uids, log=True):
        """
        Infect some agents now: those susceptible, counted in `infection` (except the seeds, which are prevalent), and given their prognoses

        Args:
            uids (uids): the agents (e.g. imported cases); those not susceptible are left as they are
            log (bool): record them in an `ss.infection_log`, with no source (-1)

        Returns:
            The agents infected

        Example:
            ```python
            flu.infect(sim.people.auids[:20]) # 20 imported cases
            ```
        """
        uids = ss.uids(uids)
        uids = uids[self.susceptible[uids]]
        if log:
            self.log_infections(uids)
        if self.sim.initialized:
            ss.results.add_count(self.results.infection, self.ti, uids, self.sim)
        self.set_outcomes(uids)
        return uids

    def set_outcomes(self, uids, sources=None):
        """
        Give those just infected their outcomes: those infected before birth (age 0 or less, e.g. over `ss.PrenatalNet`) by `set_congenital()`, the rest by `set_prognoses()`

        Args:
            uids (uids): the agents infected
            sources (array): who infected them, if known
        """
        unborn = self.sim.people.age[uids] <= 0
        if np.any(unborn):
            self.set_congenital(uids[unborn], None if sources is None else sources[unborn])
            uids, sources = uids[~unborn], None if sources is None else sources[~unborn]
        self.set_prognoses(uids, sources)
        return

    def set_congenital(self, uids, sources=None):
        """
        What happens to those infected before birth (over `ss.PrenatalNet`; see `set_outcomes()`): by default, the same as anyone infected (`set_prognoses()`)

        A disease with outcomes at birth overrides this, e.g. `ssl.CongenitalDisease` (`import starsim.library as ssl`), which schedules a
        birth outcome (a stillbirth, a congenital infection) for each.

        Args:
            uids (uids): the people infected before birth
            sources (array): who infected them, if known
        """
        return self.set_prognoses(uids, sources)

    def set_prognoses(self, uids, sources=None):
        """
        What happens to those infected, at the end of this step: by default, they are infected and no longer susceptible; override this for more

        Args:
            uids (uids): the agents infected
            sources (array): who infected them, if known
        """
        self.susceptible[uids] = False
        self.infected[uids] = True
        self.ti_infected[uids] = self.ti
        return

    def record_states(self):
        """ The counts of the states, and the prevalence, at the start of the step """
        super().record_states()
        res = self.results
        people = self.sim.people
        weights = ss.results.agent_weights(self.sim)
        if weights is None:
            alive = people._n_agents_alive()
        else: # Each agent by its weight, as infected is counted (not results.alive, which is already in people)
            unborn = people.unborn_uids()
            alive = weights[people.alive.uids].sum() - weights[unborn[people.alive.raw[unborn]]].sum()
        res.prevalence[self.ti] = res.infected[self.ti] / alive
        return

    def not_naive(self):
        """ The agents who have ever been infected, for dynamic rescaling (see `ss.Sim.rescale()`) """
        return self.ti_infected.notnan.uids

    def make_naive(self, uids, skip_states=('rel_sus', 'rel_trans')):
        """
        Reset agents to never having had the disease, for dynamic rescaling: every state to its default, except `skip_states`

        Args:
            uids (uids): the agents
            skip_states (list): the names of the states to keep (by default `rel_sus` and `rel_trans`, which other modules, e.g. vaccines, may have set)
        """
        for state in self.state_list:
            if state.name not in skip_states:
                state.set(uids)
        return


class InfectionLog:
    """
    A record of who infected whom, and when: kept by a disease when an analyzer needs it (e.g. `ss.infection_log`), to trace chains of transmission

    The infection log records transmission events and optionally other data
    associated with each transmission. Entries are stored as one chunk of arrays
    per call, so logging is cheap; they are combined when the log is read. Basic
    functionality is to track transmission with

    >>> Disease.infection_log.add_entries(targets, sources, t)

    or, for a single infection,

    >>> Disease.infection_log.append(source, target, t)

    Seed infections can be recorded with a source of `None` (or NaN), although all
    infections should have a target and a time. Other data can be captured in the
    log, either at the time of creation, or later on. For example

    >>> Disease.infection_log.add_entries(targets, sources, t, variant=variants)

    records extra data for each infection (`ss.Disease.transmit()` records the network this way).
    Modules can optionally add per-infection outcomes later as well, for example

    >>> Disease.infection_log.add_data(uids, t_dead=2024.25)

    This would be equivalent to having specified the data at the original time the log
    entry was created - however, it is more useful for tracking events that may or may
    not occur after the infection and could be modified by interventions (e.g., tracking
    diagnosis, treatment, notification etc.)

    A table of outcomes can be returned using `InfectionLog.to_df()`, and a NetworkX
    graph with `InfectionLog.to_graph()`. An analyzer that follows transmission as the
    sim runs reads each step's entries with `to_df(ti=self.ti)`:

    >>> new = sim.diseases.sir.infection_log.to_df(ti=self.ti) # In an analyzer's step()

    Args:
        disease (str): the name of the disease being logged
        networks (list): the names of the networks, used to convert the network IDs recorded by `ss.Disease.transmit()` to names in `to_df()`
        timeline (`ss.Timeline`): the disease's timeline, so that each entry has the time index it was logged at, for `to_df(ti=...)`
    """
    def __init__(self, disease=None, networks=None, timeline=None):
        self.disease = disease
        self.networks = sc.tolist(networks)
        self.timeline = timeline
        self.chunks = [] # One dict of arrays (t, source, target, and any extra data) per call to add_entries()
        self.chunk_ti = [] # The time index each chunk was logged at (None without a timeline), for to_df(ti=...)
        self.updates = [] # Data added with add_data(), applied when the log is read
        self.n = 0 # Number of entries
        return

    def __len__(self):
        return self.n

    def __bool__(self):
        """ Ensure that zero-length infection logs are still truthy """
        return True

    def __repr__(self):
        """ Brief summary of the log, without building the dataframe """
        times = f', t={self.chunks[0]["t"][0]}–{self.chunks[-1]["t"][0]}' if self.n else ''
        return f'InfectionLog(disease={self.disease!r}, n={self.n}{times})'

    def disp(self, **kwargs):
        """ Full display of the infection log

        Args:
            kwargs (dict): passed to `sc.pr()`
        """
        return sc.pr(self, **kwargs)

    def add_entries(self, uids, sources=None, time=None, **kwargs):
        """
        Record new infections

        Args:
            uids (array): the UIDs of the infected agents (targets)
            sources (array/int): the UIDs of the infecting agents; None or NaN for seed infections, or -1 (as a declared disease records its seeds)
            time (any): the time of infection (all entries in the chunk share it); by default the time point of the current step (the start, for seeds set before the first)
            kwargs (dict): extra data to store, either a scalar or one value per UID
        """
        n = len(uids)
        if n:
            if time is None:
                time = np.nan if self.timeline is None else self.timeline.tvec[max(self.timeline.ti, 0)]
            sources = np.nan if sources is None else sources
            chunk = dict(t=np.full(n, time, dtype=object), source=sources, target=uids, **kwargs)
            self.chunks.append({k:np.broadcast_to(v, n) if np.ndim(v) == 0 else np.array(v) for k,v in chunk.items()}) # Copy arrays, so later changes to them don't change the log
            self.chunk_ti.append(None if self.timeline is None else self.timeline.ti)
            self.n += n
        return

    def append(self, source, target, t, **kwargs):
        """ Record a single infection

        Args:
            source (int): who did the infecting
            target (int): who was infected
            t (int): the time of the infection
            kwargs (dict): other data to store with the entry
        """
        self.add_entries([target], [source], t, **kwargs)
        return

    def add_data(self, uids, **kwargs):
        """
        Record extra infection data

        This method can be used to add data to an existing transmission event.
        The most recent transmission event for each agent will be used.

        Args:
            uids (array): The UIDs of the target nodes (the agents that were infected)
            kwargs (dict): Remaining arguments are stored as data for each entry, either a scalar or one value per UID
        """
        uids = np.array(uids) # Copy arrays, so later changes to them don't change the log
        if len(uids):
            kwargs = {k:np.array(v) if np.ndim(v) else v for k,v in kwargs.items()}
            self.updates.append((self.n, uids, kwargs)) # Store the number of entries so far, so only earlier entries are updated
        return

    def entries(self, start=0):
        """
        The entries from the `start`-th on, as arrays: quick to call every step, for a module that follows the infections as they happen

        They are as logged: in the order they were logged, with the time index each was logged at (`ti`), sources of -1 or NaN for
        seeds and infections with no known source, network IDs rather than names, and without the data added later by `add_data()`;
        see `to_df()` for a table. Columns not logged with every entry are left out.

        Args:
            start (int): the number of entries already read (e.g. `len(log)` when they were last read)

        Returns:
            A dict of arrays, by column

        Example:
            ```python
            new = log.entries(start=self.n_read) # In a module's step()
            self.n_read = len(log)
            ```
        """
        sizes = np.cumsum([0] + [len(chunk['target']) for chunk in self.chunks])
        first = int(np.searchsorted(sizes, start, side='right')) - 1 # The chunk holding entry `start`
        chunks = self.chunks[max(first, 0):]
        if not chunks or start >= self.n:
            return dict(ti=np.array([], dtype=np.int64), source=np.array([]), target=np.array([], dtype=np.int64))
        keys = [k for k in chunks[0] if all(k in chunk for chunk in chunks)]
        out = {k:np.concatenate([chunk[k] for chunk in chunks]) for k in keys}
        out['ti'] = np.concatenate([np.full(len(chunk['target']), -1 if ti is None else max(ti, 0)) for chunk,ti in zip(chunks, self.chunk_ti[max(first, 0):])])
        skip = start - sizes[max(first, 0)]
        return {k:v[skip:] for k,v in out.items()}

    def to_df(self, ti=None):
        """
        Return a tabular representation of the log as a line list dataframe

        This function returns a dataframe containing columns for all quantities
        recorded in the log. Note that the log will contain `NaN` for quantities
        that are defined for some edges and not others (and which are missing for
        a particular entry)

        Args:
            ti (int): if given, only the entries logged at this time index of the disease (e.g. `ti=self.ti` in an analyzer's `step()`, for the infections of the step just taken; at `ti=0`, the seeds); it reads only those entries, so is quick to call every step

        Example:
            ```python
            class new_infections(ss.Analyzer):
                def init_results(self):
                    super().init_results()
                    self.define_results(ss.FlowResult('known', label='Infections from a known source'))

                def step(self):
                    df = self.sim.diseases.sir.infection_log.to_df(ti=self.ti)
                    self.results.known[self.ti] = (df.source >= 0).sum() # Not seeds (-1), nor those with no source (NA)

            sim = ss.Sim(diseases='sir', networks='random', analyzers=[ss.infection_log(), new_infections()]).run()
            ```
        """
        columns = ['t', 'source', 'target']
        if ti is None:
            keep = list(range(len(self.chunks)))
        else:
            if self.timeline is None:
                raise ValueError(f'The infection log of "{self.disease}" has no timeline, so it cannot find the entries of a time index; give InfectionLog(timeline=...) (a disease gives its own)')
            ti = int(ti) if ti >= 0 else self.timeline.npts + int(ti)
            keep = [i for i,cti in enumerate(self.chunk_ti) if cti == ti]
        if not keep:
            return sc.dataframe(columns=columns)

        # Only the entries from the first chunk kept on are needed: data added later can only change those, or later ones
        sizes = np.array([len(chunk['target']) for chunk in self.chunks])
        starts = np.concatenate([[0], np.cumsum(sizes)])
        offset = starts[keep[0]]
        df = pd.concat([pd.DataFrame(self.chunks[i]) for i in keep], ignore_index=True)

        # Apply data added later: for each UID, update its most recent entry at the time of the call
        if self.updates:
            targets_all = np.concatenate([chunk['target'] for chunk in self.chunks[keep[0]:]]) # From the first kept entry on
            row = np.full(len(targets_all), -1) # The row of the dataframe of each of those entries, if kept
            r = 0
            for i in keep:
                row[starts[i] - offset:starts[i+1] - offset] = np.arange(r, r + sizes[i])
                r += sizes[i]
            for n, uids, kwargs in self.updates:
                if n <= offset:
                    continue
                targets = targets_all[:n - offset]
                inds = np.flatnonzero(np.isin(targets, uids))
                last = pd.Series(inds, index=targets[inds]).groupby(level=0).last() # Most recent entry for each UID
                last = last[row[last.values] >= 0] # Of those kept
                if not len(last):
                    continue
                for k,v in kwargs.items():
                    if k not in df.columns or df[k].dtype != object:
                        df[k] = df[k].astype(object) if k in df.columns else None # Object dtype, so any value can be stored (e.g. a name, such as 'seed_infection', in a column of network IDs)
                    if np.ndim(v):
                        v = pd.Series(v, index=uids)[last.index].values # Match per-UID values to the entries
                    df.loc[row[last.values], k] = v

        # Convert network IDs to names, leaving any other values (e.g. names) as-is
        if self.networks and 'network' in df.columns:
            names = dict(enumerate(self.networks))
            df['network'] = df['network'].map(lambda v: names.get(v, v))
        if 'network' in df.columns and df['network'].isna().all(): # No route is known (e.g. homogeneous mixing, with no networks): no column of blanks
            df = df.drop(columns='network')
        df['t'] = [float(t.value) if isinstance(t, ss.Duration) else t for t in df['t']] # Plain numbers (on the disease's own axis), or dates, rather than durations, so times can be subtracted

        df = df.sort_values(['t', 'source', 'target'], kind='stable')
        df = df.reset_index(drop=True)

        # Use Pandas "Int64" type to allow nullable integers. This allows the 'source' column
        # to have an integer type corresponding to UIDs while simultaneously supporting the use
        # of null values to represent exogenous/seed infections
        df = df.fillna(pd.NA)
        df['source'] = df['source'].astype("Int64")
        df['target'] = df['target'].astype("Int64")
        return sc.dataframe(df)

    def to_graph(self):
        """ Return the log as a NetworkX `MultiDiGraph`, with sources and targets as nodes and the time as the edge key """
        import networkx as nx # Lazy import since slow
        graph = nx.MultiDiGraph()
        for row in self.to_df().to_dict('records'):
            source, target, t = row.pop('source'), row.pop('target'), row.pop('t')
            graph.add_edge(np.nan if pd.isna(source) else source, target, key=t, **row)
        return graph


class SIR(Disease):
    """
    An SIR model: susceptible, infected, and recovered, optionally with deaths from infection

    Declared from states and transitions (see `ss.Disease`), so it runs with any
    solver: as agents over networks, or as compartments. It is the textbook SIR: the
    infectious period is exponential, as any declared duration is, and nobody dies of
    the infection unless `p_death` is given. Its defaults are those of a respiratory
    infection: infectious for 10 days, with an R0 of 3 without a network (β × the
    duration); with a network, β is per contact, so R0 is that many times the number
    of contacts.

    Note: CRN safe as agents.

    Args:
        beta (float/`ss.per`/dict): the transmission rate (per contact, if there are networks, over each step of the contact, so `ss.probperday(p)` gives each contact a chance p in a day; a dict gives one per network, and `default=` for the networks it does not name)
        init_prev (float): the fraction of people who start infected (for a number of people, give `init_n=` instead, e.g. `init_n=10`)
        dur_inf (float/`ss.Duration`/`ss.Dist`): the mean time that people are infected for (by default 10 days), as an exponential; give a distribution (e.g. `ss.lognormal(mean=ss.days(10))`) for another shape
        p_death (float): the probability of death from infection, at the end of the infection (by default 0)
        kwargs (dict): passed to `ss.Disease`, e.g. `name`
        pars (dict): the same parameters, as a dict

    An SIR model written as code, with a lognormal `dur_inf` and `p_death=0.01`,
    is `ssl.AgentSIR`.

    Example:
        ```python
        sim = ss.Sim(diseases=ss.SIR(beta=0.03, dur_inf=ss.days(10)), networks='random', n_agents=5000) # R0 of 3 with 10 contacts each
        sim.run().plot()
        ```
    """
    beta      = ss.par(ss.perday(0.3))
    dur_inf   = ss.par(ss.days(10))
    p_death   = ss.par(0.0)
    S         = ss.State()
    I         = ss.State(infected=True) # Counted in the results infected and prevalence
    R         = ss.State()
    infection = ss.Transition(S, I, rate=beta * I)
    recovery  = ss.Transition(I, R, dur=dur_inf, p=1 - p_death)
    death     = ss.Transition(I, ss.dead, dur=dur_inf, p=p_death)


class SEIR(Disease):
    """
    An SEIR model: as `ss.SIR`, with an exposed (latent) state before people become infectious

    Note: CRN safe as agents.

    Args:
        beta (float/`ss.per`/dict): the transmission rate (per contact, if there are networks, over each step of the contact, so `ss.probperday(p)` gives each contact a chance p in a day; a dict gives one per network, and `default=` for the networks it does not name)
        init_prev (float): the fraction of people who start infected, who start exposed, in `E` (for a number of people, give `init_n=` instead); to start people infectious, give `init=dict(I=0.01)` or `init_n=dict(I=10)` instead
        dur_exp (float/`ss.Duration`/`ss.Dist`): the mean time that people are exposed (latent) for (by default 3 days; a number is in days, unless the sim is given unit=), as an exponential
        dur_inf (float/`ss.Duration`/`ss.Dist`): the mean time that people are infectious for (by default 10 days), as an exponential
        p_death (float): the probability of death from infection, at the end of the infection (by default 0)
        kwargs (dict): passed to `ss.Disease`, e.g. `name`
        pars (dict): the same parameters, as a dict

    As in `ss.SIR`, the defaults are those of a respiratory infection, each duration is
    exponential unless a distribution is given, and nobody dies of the infection unless
    `p_death` is given.

    An SEIR model written as code, with lognormal durations and `p_death=0.01`, is
    `ssl.AgentSEIR`.
    """
    beta      = ss.par(ss.perday(0.3))
    dur_exp   = ss.par(ss.days(3))
    dur_inf   = ss.par(ss.days(10))
    p_death   = ss.par(0.0)
    S         = ss.State()
    E, I      = ss.states('E I', infected=True) # Counted in the results infected and prevalence
    R         = ss.State()
    infection = ss.Transition(S, E, rate=beta * I)
    latency   = ss.Transition(E, I, dur=dur_exp)
    recovery  = ss.Transition(I, R, dur=dur_inf, p=1 - p_death)
    death     = ss.Transition(I, ss.dead, dur=dur_inf, p=p_death)


class SIS(Disease):
    """
    An SIS model: people recover from infection and are susceptible again

    Declared from states and transitions (see `ss.Disease`), so it runs with any solver.
    Its defaults are those of a respiratory infection that leaves no immunity: infectious
    for 10 days, with an R0 of 2 without a network, so that half of people are infected
    once it is endemic.

    Note: CRN safe as agents.

    Args:
        beta (float/`ss.per`/dict): the transmission rate (per contact, if there are networks, over each step of the contact, so `ss.probperday(p)` gives each contact a chance p in a day; a dict gives one per network, and `default=` for the networks it does not name)
        init_prev (float): the fraction of people who start infected (for a number of people, give `init_n=` instead, e.g. `init_n=10`)
        dur_inf (float/`ss.Duration`/`ss.Dist`): the mean time that people are infected for (by default 10 days), as an exponential unless a distribution is given
        kwargs (dict): passed to `ss.Disease`, e.g. `name`
        pars (dict): the same parameters, as a dict

    An SIS model with a per-agent immunity level, boosted by each infection and
    waning over time (`waning=`, `imm_boost=`), which has no declared form, is
    `ssl.AgentSIS`, written as code.
    """
    beta      = ss.par(ss.perday(0.2))
    dur_inf   = ss.par(ss.days(10))
    S         = ss.State()
    I         = ss.State(infected=True) # Counted in the results infected and prevalence
    infection = ss.Transition(S, I, rate=beta * I)
    recovery  = ss.Transition(I, S, dur=dur_inf)
