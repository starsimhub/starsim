"""
Gradients and log-densities in JAX, for fitting: `sim.gradient()`, `sim.log_density()`, `ss.jit(sim)`, and the log-density that NUTS samples

They take the run in JAX (`ss.solvers.backends.jax`) and differentiate it. The steps either side of the run are Python (working out the run's
numbers from the parameters, and the results from the run, including outcomes and the goodness of fit), and are differentiated by central
differences along the direction the run is differentiated in. They are cheap and smooth, so this is accurate to about 1e-9 of the value.

Used with: compartments; declared modules
"""
import types
import itertools
import contextlib
import numpy as np
import sciris as sc
import starsim as ss
from ..solvers.backends.jax import Equilibrium, Run, Unsupported, call, capture, check_same, declared_pars, entries, fit_without, give, jax, joint_runner, most_written, numbers, of_unit, outputs, runner, runs_without, shifted, static_fields, tracing, units

__all__ = ['gradient', 'of_results', 'Density', 'LogDensity', 'Compiled', 'JitResult'] # Used as ss.fitting.gradients (not imported into ss.fitting)

def gradient(sim, set_pars, x0, read, rel_step=1e-5):
    """
    The value of something read from a sim's run, and its derivative with respect to each of a set of values

    The run is differentiated by JAX (forward mode, one direction per value); see the
    module docstring for the rest.

    Args:
        sim (`ss.Sim`): an initialized sim that `ss.solvers.why_not(sim, 'jax')` allows, which is left as its run at x0
        set_pars (func): called with an array of values; restarts the sim with them (e.g. `lambda x: sim.restart(pars=dict(beta=x[0]))`)
        x0 (array): the values to work out the derivative at
        read (func): called with the sim after its run; returns a number or an array (or an `sc.obj` of arrays)
        rel_step (float): the step for the central differences, relative to each value (or absolute, for a value of 0)

    Returns:
        value, derivative: what `read()` returned at x0, and its derivative with respect to each value (a list, one per value, of the same type as the value)
    """
    x0 = np.asarray(x0, dtype=float)
    hs = rel_step*np.where(x0 != 0, np.abs(x0), 1.0)
    mods = sim.declared
    set_pars(x0)
    base = [capture(mod.engine) for mod in mods]
    dirs = [[] for mod in mods] # For each engine, the direction of each value
    for k,h in enumerate(hs):
        sides = []
        for sign in [1, -1]:
            set_pars(shifted(x0, k, sign*h))
            sides.append([capture(mod.engine) for mod in mods])
        for j in range(len(mods)):
            check_same([(c.program, c.how) for c in [sides[0][j], sides[1][j], base[j]]])
            dirs[j].append(difference(sides[0][j].X, sides[1][j].X, h))
    set_pars(x0)
    outs = outputs(sim, base)
    slopes = outputs(sim, base, kind='jvp', dX=dirs)
    give(sim, outs)
    value = read(sim.run())
    derivs = []
    for k,h in enumerate(hs):
        sides = []
        for sign in [1, -1]:
            set_pars(shifted(x0, k, sign*h))
            give(sim, outs, shift=[[sign*h*v[k] for v in slope[:3]] for slope in slopes])
            sides.append(read(sim.run()))
        derivs.append(difference(sides[0], sides[1], h))
    set_pars(x0)
    give(sim, outs)
    sim.run() # Leave the sim as its run at x0
    return value, derivs


def difference(a, b, h):
    """ (a - b)/2h, for numbers, arrays, or dicts of them: the central difference that `gradient()` takes of the runs at x ± h """
    if isinstance(a, dict):
        return sc.obj({key:difference(a[key], b[key], h) for key in a})
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))/(2*h)


def of_results(sim, results=None, pars=None):
    """ The derivative of results, or of a function of the run sim, with respect to parameters: see `ss.Sim.gradient()` """
    why = ss.solvers.why_not(sim, 'jax')
    if why:
        errormsg = (f'Gradients need a sim that runs in JAX, and this one cannot, since {why}; take central differences of runs with solver="ode" instead, e.g. f = lambda b: sim.restart(pars=dict(beta=b)).run().results.sir.infection.sum(), and (f(b + h) - f(b - h))/(2*h)')
        raise ss.CapabilityError(errormsg)
    found, set_pars, x0, bounds = entries(sim, None if pars is None else sc.tolist(pars))

    def read(sim):
        out = sc.obj()
        wanted = None if results is None else [sim.results.find(name) for name in sc.tolist(results)]
        for mod in sim.declared:
            for key,res in mod.results.items():
                if isinstance(res, ss.Result) and np.ndim(res.values) == 1 and (wanted is None or any(res is want for want in wanted)):
                    out.setdefault(mod.name, sc.obj())[key] = np.array(res.values, dtype=float)
        return out

    value, derivs = gradient(sim, set_pars, x0, results if callable(results) else read)
    if not callable(results) and not value:
        errormsg = f'Found no result named {sc.strjoin(sc.tolist(results))}'
        raise ValueError(errormsg)
    return sc.obj(zip(found.keys(), derivs))


def several(p):
    """ Whether a parameter has several values, each fitted on its own (see `ss.fitting.expand()`) """
    return isinstance(p.raw, (ss.by, np.ndarray, ss.timeseries))


def fitted_index(names, fitted, mods, sim, external=None):
    """
    The position among the fitted parameters of each parameter object that stands for one (by id: the fitted parameter, and
    the parameter of a module's graph that its name gives), and the names of those that a modifier changes, which neither the
    log-density (`Density`) nor IF2 (`ss.fitting.Swarm`) covers. A parameter that belongs to a likelihood (`external`) stands for itself only.
    One with several values (a value for each level, an array, or a time series) stands for none.
    """
    index, modified = {}, []
    for i,(name,p) in enumerate(zip(names, fitted)):
        own = external is None or not external[i]
        values = own and several(p)
        if not values:
            index[id(p)] = i
        if own:
            modname, _, key = (name.rpartition('[')[0] if values else name).rpartition('.')
            for mod in mods:
                if modname and mod.name != modname:
                    continue
                graph_par = mod.graph.pars.get(key)
                if graph_par is not None and not values:
                    index[id(graph_par)] = i
                if sim.modifiers.get((mod.name, 'par', key)) and name not in modified:
                    modified.append(name)
    return index, modified


def convert_fitted(raw, val, unit_base, xp=np):
    """ A fitted value as the engine uses it, in the sim's unit (`unit_base`): a probability as a rate, and a duration or rate in that unit; xp is the array namespace (NumPy, or JAX's) """
    if isinstance(raw, ss.prob):
        period = 1.0 if raw.unit is None else raw.unit.to(unit_base).value
        return -xp.log1p(-val)/period
    elif isinstance(raw, ss.TimePar):
        return val*ss.solvers.convert(type(raw)(1.0), unit_base)
    return val


def fixed_rate(flow, dw, ctx):
    """ The rate of a flow before its multipliers, from the values in ctx (as `ss.solvers.Compartmental.flow_base()`): for a dwell time `dw`, its stages (each group's own, if ragged) over its mean; otherwise its expression """
    if flow.expr is not None:
        return ss.internals.expressions.evaluate(flow.expr, ctx)
    val = ctx.value(dw.par)
    kg = dw.kg if flow.kind == 'stage' else None
    return ((flow.stages if kg is None else kg) if flow.kind == 'stage' else 1)/(1/val if dw.is_rate else val)


def rate_flows(engine, fitted):
    """ The flows of an engine whose rate is worked out from fitted parameters alone (`fitted(leaf)` says whether a parameter is): (index, flow, dwell time) of each """
    out = []
    for f,flow in enumerate(engine.flows):
        if flow.dynamic or flow.kind == 'conveyor': # The flow out of a conveyor has no rate of its own (see ss.solvers.numba.compartmental.convey())
            continue
        dw = engine.dwells.get(flow.tr.name) if flow.expr is None else None
        leaves = flow.expr.leaves if flow.expr is not None else [dw.par] if dw is not None and dw.dist is None else []
        if dw is not None and dw.dist is not None and any(fitted(leaf) for leaf in dw.par.leaves):
            raise Unsupported(f'a parameter of the distribution of a dwell time ("{flow.tr.name}")')
        if any(fitted(leaf) for leaf in leaves):
            out.append((f, flow, dw))
    return out


def with_deaths(engine, flows):
    """ The flows of a run (steps by transitions, and perhaps groups), with the deaths of each transition that may end in death, as `ss.solvers.Compartmental.count_deaths()` """
    ind = engine.tr_index
    for tr in engine.graph.transitions.values():
        if tr.may_die and tr._ends and not tr.stays:
            flows = flows.at[:, ind[f'{tr.name}.dead']].set(flows[:, ind[tr.name]] - sum(flows[:, ind[f'{tr.name}.{dst.name}']] for dst in tr.dest))
    if flows.ndim == 3: # By group: births driven by a flow, in the groups they are born into (see ss.solvers.Compartmental.place_births())
        for tr in engine.flow_births(kernels=True):
            if engine.birth_map(tr) is not None:
                flows = flows.at[:, ind[tr.name]].set(flows[:, ind[tr.name]] @ engine.birth_map(tr))
    return flows


class Context(sc.prettyobj):
    """ What the results' expressions are evaluated with in JAX: the parameters as the engine has them (the fitted ones as JAX values: see `tracing()`), and the number in each state """
    def __init__(self, density, engine, x, n=None):
        self.density = density
        self.engine = engine
        self.x = x
        self.n = n
        self.series = False
        self.xp = jax().numpy
        return

    def value(self, p):
        return self.engine.value(p) # The fitted parameters hold JAX values (see tracing())

    def prop(self, cond):
        """ A property of people, which is fixed for each group: as the engine has it """
        if self.n is not None: # In a result
            return ss.solvers.engine.StockCtx.prop(self, cond)
        return self.engine.prop(cond)

    def stock(self, state):
        return self.n[state.name]

    def count(self, states):
        return sum(self.stock(s) for s in states)

    def frac(self, states):
        xp = self.xp
        n = self.count(self.engine.graph.people_states)
        return xp.where(n > 0, self.count(states)/xp.where(n > 0, n, 1.0), 0.0)

    local_count = count
    local_frac = frac

    def total_count(self, states):
        return self.xp.sum(self.count(states))

    def exposure(self, state):
        if self.n is None:
            raise Unsupported(f'a rate that depends on "{state.name}" where only parameters were expected')
        return self.stock(state)


class Density(sc.prettyobj):
    """
    The log of the posterior density of a sim's fitted parameters, as one function in JAX, so that it can be compiled and differentiated whole (see `sim.fit()` with method='nuts')

    The numbers in the run are worked out from the parameters by the model's own code, with the parameters as
    JAX values (see `tracing()`), so whatever the model does with them is in the function. Then the run, the
    results that have data, and the likelihood and priors. If anything is not covered, `Unsupported` says what.

    Args:
        sim (`ss.Sim`): an initialized sim that `ss.solvers.why_not(sim, 'jax')` allows
        fitted (dict): the fitted parameters, by name
        x0 (array): their values to start from
        set_pars (func): restarts the sim with an array of values
        likelihood (dict): the likelihood of each data series, as for `ss.fitting.loglik()`
        weights (dict): a multiplier on each series' log-likelihood
        external (list): for each parameter, whether it belongs to a likelihood given at calibration time (rather than to the model)
        bounds (tuple): the lowest and highest value of each parameter, over which a step is allowed as many substeps as the run needs (default: each parameter's `bounds`)
        priors (bool): whether the priors are included, or only the likelihood (as a best fit takes them, through its own penalty)
        clamp (bool): whether to work out, and compile, the runs that the density takes
    """
    def __init__(self, sim, fitted, x0, set_pars, likelihood=None, weights=None, external=None, bounds=None, priors=True, clamp=True):
        import starsim.fitting # For its likelihoods and priors, which are worked out here in JAX
        self.sim = sim
        self.fitted = list(fitted.values())
        self.names = list(fitted.keys())
        self.x0 = np.asarray(x0, dtype=float)
        self.set_pars = set_pars
        self.likelihood = likelihood
        self.weights = weights or {}
        self.external = external or [False]*len(x0)
        self.bounds = bounds
        self.priors = priors
        self.clamp = clamp
        self.mods = list(sim.declared)
        self.engines = [mod.engine for mod in self.mods]
        self.units = units(sim)
        self.index, _ = fitted_index(self.names, self.fitted, self.mods, sim, self.external) # For the parameters of the likelihoods
        delays = [f'{mod.name}.{name}' for mod in self.mods for name,oc in mod.graph.outcomes.items() for p in [oc.delay, *ss.internals.graph.delay_pars(oc).values()] if isinstance(p, ss.par) and {p.name, f'{mod.name}.{p.name}'} & set(self.names)]
        if delays: # Its delay is a table of fractions by step (see ss.solvers.Engine.delay_kernel()), not a function of the value
            raise Unsupported(f'the fitted delay of the outcome "{delays[0]}"')
        self.init_program()
        self.init_outputs()
        for p,val in zip(self.fitted if priors else [], self.x0): # A prior that is not covered says so now, not when the density is first traced
            ss.fitting.logprior(p, val, xp=jax().numpy)
        return

    def limits(self):
        """ The lowest and highest value of each parameter (its initial value for one without bounds) """
        if self.bounds is not None:
            return [np.asarray(b, dtype=float) for b in self.bounds]
        bound = ss.fitting.bound_value
        lims = [[bound(b, p.raw) for b in p.bounds] if p.bounds is not None else [x, x] for p,x in zip(self.fitted, self.x0)]
        return np.array(lims, dtype=float).T

    def corners(self):
        """ The points where the substeps a step needs are worked out: the corners of the bounds (or with more than 4 parameters, each parameter at each of its bounds, the others at their initial values) """
        lows, highs = self.limits()
        if len(self.x0) <= 4:
            return [np.array(corner) for corner in itertools.product(*zip(lows, highs))]
        return [shifted(self.x0, i, lim[i] - self.x0[i]) for i in range(len(self.x0)) for lim in [lows, highs]]

    #%% The numbers in the run

    def capture(self, x):
        """ The numbers in the run of each engine with some parameter values, worked out in Python """
        self.set_pars(x)
        return [numbers(engine) for engine in self.engines]

    def init_program(self):
        """ The run of each set of engines that are run together, laid out as the model is at the values it starts from """
        captured = self.capture(self.x0)
        self.programs = [c.program for c in captured]
        self.hows = [c.how for c in captured]
        self.X0 = [c.X for c in captured]
        self.keys = [Run.key(program, *how) for program,how in zip(self.programs, self.hows)]
        self.runs = []
        for unit in self.units:
            j = unit[0]
            joint = self.engines[j].joint if len(unit) > 1 else None
            parts = [(self.programs[i], self.hows[i]) for i in unit]
            if not self.clamp:
                self.runs.append(Run(parts[0][0], *parts[0][1], n_max=1) if joint is None else joint_runner(joint, parts, n_max=1))
                continue
            base = runner(self.engines[j], *parts[0]) if joint is None else joint_runner(joint, parts)
            if not base.n_sub: # The most a step needs at the start and at the corners of the bounds, with room to spare, so that a draw anywhere within them gets the substeps it needs
                need = np.asarray(call(base, 'run', of_unit(unit, self.X0))[3]).max() # As NumPy, since a JAX array's max() outside x64 warns that it is truncated
                for x in self.corners():
                    corner = self.capture(x)
                    if all(Run.key(c.program, *c.how) == key for c,key in zip(corner, self.keys)): # Laid out as at the start
                        need = max(need, np.asarray(call(base, 'run', of_unit(unit, [c.X for c in corner]))[3]).max())
                n_max = int(2**np.ceil(np.log2(max(2*need, 1))))
            else:
                n_max = base.n_sub
            self.runs.append(Run(parts[0][0], *parts[0][1], n_max=n_max) if joint is None else joint_runner(joint, parts, n_max=n_max))
        self.set_pars(self.x0)
        self.starts = [None]*len(self.engines) # How each engine that starts at its equilibrium finds it
        for unit,run in zip(self.units, self.runs):
            for j in unit:
                if self.engines[j].graph.equilibrium: # Never one of several diseases tracked jointly (see ss.solvers.Compartmental.program_at())
                    self.starts[j] = Equilibrium(self.engines[j], run)
        return

    def tracing(self, x):
        """ The sim, restarted with the parameter values x (JAX values) while the run is traced: see `tracing()` """
        return tracing(self.engines, self.set_pars, x, self.x0)

    def numbers(self, x):
        """ The numbers in the run of each engine, as JAX arrays, at some parameter values: worked out by the model's own code, traced (call within `tracing()`) """
        out = []
        for j,engine in enumerate(self.engines):
            c = numbers(engine)
            if Run.key(c.program, *c.how) != self.keys[j]:
                changed = [name for name in static_fields(c.program) if not np.array_equal(getattr(c.program, name), getattr(self.programs[j], name))]
                raise Unsupported(f'a model laid out differently when its parameters are not the values it was built with ({sc.strjoin(changed)} of "{engine.mod.name}"), e.g. a rate of 0, which leaves a flow out', self.names)
            X = {key:jax().numpy.asarray(c.X[key]) for key in self.X0[j]} # Kept as at the start (a table that is the same for every group, once), as JAX arrays, which the run can index with its step
            changed = [key for key in X if np.shape(X[key]) != np.shape(self.X0[j][key])]
            if changed: # E.g. a delivery taken in the run at some values and not at others
                raise Unsupported(f'a model laid out differently when its parameters are not the values it was built with ({sc.strjoin(changed)} of "{engine.mod.name}")', self.names)
            if self.starts[j] is not None:
                X['y'] = self.starts[j](X)
            out.append(X)
        return out

    #%% What is compared with the data

    def init_outputs(self):
        """ Which result each data series is compared with, and the matrix that lines it up with the data """
        sim = self.sim
        self.member = [np.array([[comp.state.name == name for comp in engine.comps] for name in engine.graph.states], dtype=float) for engine in self.engines] # Which compartments each state is
        self.series = []
        if sim.data is None: # For ss.jit(), which finds the results itself (see Compiled)
            return
        liks = ss.fitting.likelihoods(sim, likelihood=self.likelihood)
        for col,lik in liks.items():
            if lik is not None and not isinstance(lik, ss.Dist):
                raise Unsupported(f'the likelihood of "{col}", a function')
        self.series = ss.fitting.data_series(sim, liks, self.weights)
        for s in self.series:
            col, name = s.col, s.name
            if s.j is None:
                raise Unsupported(f'the data series "{col}", which is not a result of a declared disease')
            engine = self.engines[s.j]
            graph = engine.graph
            staying = name.startswith('n_') and name[2:] in engine.outcomes # The number in an outcome that people stay in
            if name not in graph.states and not staying and name not in graph.transitions and name not in graph.outcomes and name not in graph.exprs:
                raise Unsupported(f'the data series "{col}" is the result "{name}", which is not a state, a transition, an outcome, or an expression')
            if (name in graph.outcomes and name not in engine.outcomes) or (staying and engine.outcomes[name[2:]].stay is None and engine.outcomes[name[2:]].p_leave is None):
                raise Unsupported(f'the outcome "{name}"')
            rows, cols = np.nonzero(s.W) # Each data point is a step's value, or the total over the steps since the last: kept as the entries that are not zero, since the whole matrix is the data points times the steps
            s.W = (rows, cols, s.W[rows, cols], s.W.shape[0])
        return

    def outcomes(self, engine, ctx, new, npts):
        """ The outcomes, as `ss.solvers.Compartmental.derived_outcomes()` works them out """
        jnp = jax().numpy
        out = {}
        for name,info in engine.outcomes.items():
            amount = 0.0
            for key,weight in info.sources:
                if key not in new and key not in out: # The flow to one destination of a transition with several, e.g. cin.CA
                    raise Unsupported(f'the outcome "{name}", from the flow to one destination ({key})')
                flow = new[key] if key in new else out[key]
                if isinstance(weight, ss.internals.expressions.Expr):
                    weight = ss.internals.expressions.evaluate(weight, ctx)
                if np.ndim(weight) > 0:
                    raise Unsupported(f'the outcome "{name}", whose weight differs by group')
                amount = amount + flow*weight
            kernel = info.kernel
            now = amount*kernel[0] if len(kernel) == 1 else jnp.convolve(amount, jnp.asarray(kernel))[:npts]
            before = lambda x: jnp.concatenate([jnp.zeros(1), x[:-1]]) # The number in it at the start of each step, from the steps before (see Compartmental.derived_outcomes())
            if info.stay is not None: # Each arrival leaves after a stay drawn for it
                leaving = jnp.convolve(now, jnp.asarray(info.stay))[:npts]
                out[f'n_{name}'] = before(jnp.cumsum(now - leaving))
            elif info.p_leave is not None: # A fraction leaves at each step: the arrivals of each step, decaying since
                decay = (1 - np.asarray(info.p_leave, dtype=float))**np.arange(npts)
                out[f'n_{name}'] = before(jnp.convolve(now, jnp.asarray(decay))[:npts])
            out[name] = now
        return out

    def results(self, x, stocks, flows):
        """ The results that have data, from the run of each engine: a dict by data column """
        out = {}
        for j,engine in enumerate(self.engines):
            graph = engine.graph
            for keep in {None if s.keep is None else tuple(s.keep) for s in self.series if s.j == j}: # Everyone, or the groups of each stratum with data
                series = [s for s in self.series if s.j == j and (None if s.keep is None else tuple(s.keep)) == keep]
                weight = 1.0 if keep is None else np.array(keep)
                counts = (stocks[j]*weight).sum(axis=-1) @ self.member[j].T # Steps by states
                totals = with_deaths(engine, (flows[j]*weight).sum(axis=-1))
                n = {name:counts[:, s] for s,name in enumerate(graph.states)}
                new = {name:totals[:, ind] for name,ind in engine.tr_index.items()}
                ctx = Context(self, engine, x, n=n)
                outcomes = self.outcomes(engine, ctx, new, counts.shape[0]) if any(s.name in graph.outcomes or s.name[2:] in graph.outcomes for s in series) else {}
                for s in series:
                    name = s.name
                    if name in n:
                        val = n[name]
                    elif name in new:
                        val = new[name]
                    elif name in outcomes:
                        val = outcomes[name]
                    else:
                        val = ss.internals.expressions.evaluate(graph.exprs[name], ctx)
                    out[s.col] = val
        return out

    def loglik(self, dist, observed, model, x):
        """ As `ss.fitting.logpdf()`, in JAX, with the fitted parameters of the likelihood (or in an expression of them, e.g. `ss.nbinom(n=1/k)`) at their values in x """
        def value(p):
            i = self.index.get(id(p))
            return x[i] if i is not None else p.raw
        ctx = types.SimpleNamespace(value=value, xp=jax().numpy)
        Expr = ss.internals.expressions.Expr
        return ss.fitting.logpdf(dist, observed, model, xp=jax().numpy, pars={key:ss.internals.expressions.evaluate(val, ctx) if isinstance(val, Expr) else val for key,val in ss.fitting.lik_pars(dist).items()})

    #%% The whole of it

    def reverse(self):
        """ Make the runs differentiable in reverse mode (each step takes its most substeps), for `jax.grad`; forward mode, as NUTS uses, is faster without """
        for run in self.runs:
            run.fixed = True
        return self

    def run_units(self, x):
        """ The runs at some parameter values: the stocks and the flows of each engine, and the most substeps a step of any run needed (more than it took, if clamped by `n_max`) """
        Xs = self.numbers(x)
        stocks = [None]*len(self.engines)
        flows = [None]*len(self.engines)
        need = 0
        for unit,run in zip(self.units, self.runs):
            y_end, unit_stocks, unit_flows, n = run.function(clamp=True)(of_unit(unit, Xs))
            for k,j in enumerate(unit):
                stocks[j], flows[j] = (unit_stocks, unit_flows) if len(unit) == 1 else (unit_stocks[k], unit_flows[k])
            need = jax().numpy.maximum(need, n)
        return stocks, flows, need

    def states(self, x):
        """ The number in each state at each time point, at some parameter values: a dict of JAX arrays by 'module.state' """
        with self.tracing(x):
            stocks = self.run_units(x)[0]
        out = {}
        for j in [j for unit in self.units for j in unit]: # In the order the units run
            total = stocks[j].sum(axis=-1) # Over the groups
            for i,name in enumerate(self.engines[j].graph.states):
                out[f'{self.mods[j].name}.{name}'] = total @ self.member[j][i]
        return out

    def __call__(self, x):
        """ The log of the posterior density at some parameter values (a JAX array), up to a constant """
        return self.evaluate(x)[0]

    def evaluate(self, x):
        """ The log of the posterior density at some parameter values, and the most substeps a step of any run needed (more than it took, if clamped by `n_max`) """
        with self.tracing(x):
            stocks, flows, need = self.run_units(x)
            results = self.results(x, stocks, flows)
        total = 0.0
        for s in self.series:
            rows, cols, w, n_rows = s.W
            model = jax().ops.segment_sum(w*results[s.col][cols], rows, num_segments=n_rows) # The matrix times the result
            total = total + s.weight*self.loglik(s.lik, s.expected, model, x).sum()
        if self.priors:
            for i in range(len(self.fitted)):
                total = total + ss.fitting.logprior(self.fitted[i], x[i], xp=jax().numpy)
        return total, need


class LogDensity(sc.prettyobj):
    """
    The log of the posterior density of a sim's fitted parameters as a function of their values, in JAX, for use outside `sim.fit()`: see `ss.Sim.log_density()`

    Attributes:
        names (list): the parameters, in the order of the values
        x0 (array): their current values
        fn (func): the function itself, of a JAX array of values, which can be composed with JAX (`jax.grad`, `jax.vmap`, `jax.hessian`, ...), or used in a model of your own; it includes the priors of the parameters (`prior=`, or uniform over the bounds, a constant), so a model of your own that gives them priors of its own should not give them `prior=` too

    Examples:
        ```python
        density = sim.log_density()
        def model(): # In NumPyro, with a prior of its own
            beta = numpyro.sample('beta', numpyro.distributions.Uniform(0.05, 1))
            numpyro.factor('sim', density.fn(jax.numpy.stack([beta])))
        ```
    """
    def __init__(self, sim, pars=None, likelihood=None):
        why = ss.solvers.why_not(sim, 'jax')
        if why:
            errormsg = f'The log-density in JAX needs a sim that runs in JAX, and this one cannot, since {why}; {fit_without}'
            raise ss.CapabilityError(errormsg)
        if sim.data is None:
            raise ValueError('The log-density is of the data given the parameters, but the sim has no data; attach it with ss.Sim(..., data=df)')
        fitted, set_pars, self.x0, bounds = entries(sim, None if pars is None else sc.tolist(pars))
        self.names = list(fitted.keys())
        try:
            self.density = Density(sim, fitted, self.x0, set_pars, likelihood=likelihood, bounds=bounds).reverse()
        except Unsupported as E:
            errormsg = f'The log-density in JAX does not cover {E} yet; {fit_without}'
            raise ss.CapabilityError(errormsg) from E
        jx = jax()
        if not jx.config.jax_enable_x64: # Its numbers are 64-bit, so JAX's own functions of it (jax.grad, jax.vmap, a sampler's) need 64-bit numbers by default too
            jx.config.update('jax_enable_x64', True)
            ss.note("JAX's numbers are now 64-bit by default (jax_enable_x64), which the log-density needs to be used with JAX's own functions")
        self.fn = self.density
        with jx.enable_x64(True):
            self._value = jx.jit(self.density)
            self._grad = jx.jit(jx.grad(self.density))
            self._states = jx.jit(self.density.states)
        return

    def apply(self, func, x):
        """ One of the compiled functions, at some values (compiled the first time) """
        with jax().enable_x64(True), ss.solvers.backends.timed_compile('the log-density', 'JAX', 0.5, 5):
            return func(jax().numpy.asarray(x, dtype=float))

    def __call__(self, x):
        """ The log-density at some values """
        return float(self.apply(self._value, x))

    def grad(self, x):
        """ Its gradient, by reverse-mode automatic differentiation (one pass, whatever the number of parameters) """
        return np.asarray(self.apply(self._grad, x))

    def run(self, x):
        """ The number in each state at each time point, at some values: a dict of arrays by 'module.state' """
        return {key:np.asarray(val) for key,val in self.apply(self._states, x).items()}



#%% A sim as a compiled function

class Compiled(sc.prettyobj):
    """
    A sim compiled into a function of its parameters: see `ss.jit()`

    The model is written out as JAX code for it alone, with everything from the parameters to the results in one compiled call: the values in
    the rates, the start, the run, and the results asked for. Each step is taken by fourth-order Runge-Kutta, with the same number of substeps in every step,
    since choosing them step by step, as a sim does, takes longer than a small model's step. If the error of any is too large, the run is taken again with more.

    Attributes:
        pars (dict): the parameters, and their values by default
        t (array): the time points of the results
        fn (func): the function itself in JAX, from an array of the values (in the order of `pars`) to a dict of the results, to compose with JAX's own (e.g. `jax.vmap`, `jax.jacfwd`)

    Args:
        sim (`ss.Sim`): the sim, with declared diseases, run as an ODE
        pars (list): the parameters that can be given values, by name (default: every one that is a number)
        results (list/func): the results to return, by name (default: every state, transition, outcome, and expression); or a function of them (by module and name, as `sim.results`, each a `JitResult`), compiled with the model (so written with `jax.numpy`), whose output is returned instead
    """
    tol = 2e-5 # The error allowed in a substep (see `Run.stepper()`), which is estimated as 4-10 times what it is
    first = 4 # The substeps to try first (at least 2, to show the error)
    most = 10_000 # The most to try

    def __init__(self, sim, pars=None, results=None):
        sim = sim.new(verbose=0).init() # Its own copy
        sim.data = None # The results are asked for by name, rather than by what there is data for
        why = ss.solvers.why_not(sim, 'jax')
        if why:
            raise ss.CapabilityError(f'ss.jit() of a sim needs one that runs in JAX, and this one cannot, since {why}; {runs_without}')
        number = lambda mod, name, p: sc.isnumber(p.raw.value if isinstance(p.raw, ss.TimePar) else p.raw)
        names = sc.tolist(pars) if pars is not None else list(declared_pars(sim, number))
        if not names:
            raise ValueError('The sim has no parameters that are numbers, so there is nothing for ss.jit() to make it a function of')
        try:
            while True:
                try:
                    self.init_density(sim, names)
                    break
                except Unsupported as E:
                    if pars is not None or not E.pars or len(E.pars) >= len(self.pars):
                        raise
                    ss.warn(f'ss.jit() keeps {sc.strjoin(E.pars)} at the value{"s" if len(E.pars) > 1 else ""} given, since it does not cover {E} yet')
                    names = [name for name in self.pars if name not in E.pars]
            self.func = results if callable(results) else None
            self.find_results(None if self.func else results)
        except Unsupported as E:
            raise ss.CapabilityError(f'ss.jit() of a sim does not cover {E} yet; {runs_without}') from E
        for run in self.density.runs:
            getattr(run, 'run', run).write_flows(most_written) # Those of joint states have a run of their own
        self.compiled = {}
        return

    def init_density(self, sim, names):
        """ Work out how the numbers in the run follow from the parameters named """
        fitted, set_pars, x0, bounds = entries(sim, names)
        self.pars = sc.objdict({name:p.raw for name,p in fitted.items()})
        self.x0 = x0
        self.density = Density(sim, fitted, x0, set_pars, bounds=bounds, priors=False, clamp=False)
        self.t = sim.t.timevec
        return

    def find_results(self, names=None):
        """ Find the results asked for, as `Density.results()` takes them """
        density = self.density
        have = {} # By module.name
        for j,(mod,engine) in enumerate(zip(density.mods, density.engines)):
            graph = engine.graph
            for name in [*graph.states, *engine.tr_index, *engine.outcomes, *graph.exprs]:
                have.setdefault(f'{mod.name}.{name}', sc.objdict(name=name, j=j, keep=None))
        short = [item.name for item in have.values()]
        found = []
        for name in (have if names is None else sc.tolist(names)):
            keys = [key for key,item in have.items() if name in [key, item.name]]
            if len(keys) != 1:
                options = sc.strjoin([key.split('.', 1)[1] if short.count(item.name) == 1 else key for key,item in have.items()])
                raise ValueError(f'"{name}" is {"a result of several modules" if keys else "not a result that ss.jit() can return"}; choose from {options}')
            item = have[keys[0]]
            found.append(sc.objdict(item, col=name if names is not None else item.name if short.count(item.name) == 1 else keys[0]))
        def covered(item):
            """ Whether a result can be worked out in JAX; an error if it was asked for by name """
            density.series = [item]
            shapes = [(X['y'].shape, how[1], engine.n_trans + len(engine.movers)) for X,how,engine in zip(density.X0, density.hows, density.engines)]
            spec = lambda *shape: jax().ShapeDtypeStruct(shape, float)
            try:
                with jax().enable_x64(True):
                    jax().eval_shape(density.results, spec(len(density.x0)), [spec(npts, *y) for y,npts,nf in shapes], [spec(npts, nf, y[1]) for y,npts,nf in shapes])
                return True
            except Unsupported:
                if names is not None:
                    raise
                return False
        kept = [item for item in found if covered(item)]
        if len(kept) < len(found):
            ss.warn(f'ss.jit() leaves out the results {sc.strjoin([item.col for item in found if item not in kept])}, which it does not cover yet')
        density.series = kept
        self.results = [item.col for item in kept]
        return

    def run(self, run, X):
        """ The compartments and flows of a run, with enough substeps in every step """
        lax, jnp = jax().lax, jax().numpy
        func = run.function()
        if run.n_sub or getattr(run, 'run', run).solver: # As many as the solver was given, or Euler's method
            return func(X)[1:3]

        def attempt(carry):
            n = carry[0]
            _, stocks, flows, error = func(X, n)
            need = n*jnp.clip(1.2*(error/self.tol)**0.25, 0, 4) # The error of a substep goes with the fourth power of its length
            more = jnp.where(jnp.isnan(error), 4*n, jnp.maximum(jnp.ceil(need), n + 1).astype(int)) # A NaN is from a substep far too long
            return more, (error <= self.tol) | (n >= self.most), stocks, flows

        blank = [jax().tree.map(lambda val: jnp.zeros(val.shape, val.dtype), part) for part in jax().eval_shape(func, X, self.first)[1:3]]
        empty = jnp.isnan(sum(val['y'].sum() for val in (X if isinstance(X, tuple) else [X]))) # No equilibrium to start from
        _, _, stocks, flows = lax.while_loop(lambda carry: ~carry[1], attempt, (jnp.asarray(self.first), empty, *blank))
        return jax().tree.map(lambda val: jnp.where(empty, jnp.nan, val), (stocks, flows))

    def fn(self, x):
        jnp = jax().numpy
        density = self.density
        with density.tracing(x):
            Xs = density.numbers(x)
            stocks, flows = [None]*len(density.engines), [None]*len(density.engines)
            for unit,run in zip(density.units, density.runs):
                unit_stocks, unit_flows = self.run(run, of_unit(unit, Xs))
                for k,j in enumerate(unit):
                    stocks[j], flows[j] = (unit_stocks, unit_flows) if len(unit) == 1 else (unit_stocks[k], unit_flows[k])
            out = density.results(x, stocks, flows)
        npts = max(how[1] for how in density.hows)
        out = {name:jnp.broadcast_to(out[name], (npts,)) for name in self.results}
        return self.func(self.view(out, stocks, flows)) if self.func else out

    def view(self, out, stocks, flows):
        """ The results of a run, as a function of them takes them: by module and name, each state and transition by group (see `JitResult`) """
        density = self.density
        strats = density.sim.groups.strats
        res = sc.objdict()
        for j,(mod,engine) in enumerate(zip(density.mods, density.engines)):
            mine = res[mod.name] = sc.objdict()
            for col,val in out.items(): # Outcomes and expressions, in total
                module, _, name = col.rpartition('.')
                if module in ('', mod.name):
                    mine[name] = JitResult(name, val[:, None], [])
            for name,val in zip(engine.graph.states, jax().numpy.einsum('tcg,sc->stg', stocks[j], density.member[j])):
                mine[name] = JitResult(name, val, strats)
            moved = with_deaths(engine, flows[j])
            for name,ind in engine.tr_index.items():
                mine[name] = JitResult(name, moved[:, ind], strats)
        return res

    def __call__(self, pars=None, **kwargs):
        """
        Run the model

        Args:
            pars (dict): the values of parameters, by name (those not given have their defaults), with units, or as numbers in the unit each was given in (see `pars`); arrays run it once for each set of values
            kwargs (dict): the same, as keywords

        Returns:
            The results by name, each an array by time (or by run and time, if any parameter is an array)
        """
        pars = sc.mergedicts(pars, kwargs)
        wrong = [name for name in pars if name not in self.pars]
        if wrong:
            raise ValueError(f'ss.jit() made this sim a function of {sc.strjoin(self.pars.keys())}, not {sc.strjoin(wrong)}; to add one that is a number, name it in ss.jit(sim, pars=[...])')
        def number(name, val, x):
            """ A value in the unit the parameter was given in """
            new = pars.get(name, x)
            if isinstance(new, ss.TimePar):
                if not isinstance(val, ss.TimePar):
                    raise TypeError(f'"{name}" is a number without a unit, so cannot be given {new}')
                new = new.to(type(val)).value
            return np.asarray(new, dtype=float)
        vals = [number(name, val, x) for (name, val),x in zip(self.pars.items(), self.x0)]
        x = np.stack(np.broadcast_arrays(*vals), axis=-1)
        if x.ndim > 2:
            raise ValueError('The values of a parameter are a number, or a list or 1D array with one for each run')
        jx = jax()
        new = x.ndim not in self.compiled
        with jx.enable_x64(True), ss.solvers.backends.timed_compile('the sim', 'JAX', 0.5, 10) if new else contextlib.nullcontext():
            if new:
                self.compiled[x.ndim] = jx.jit(self.fn if x.ndim == 1 else jx.vmap(self.fn) if jx.default_backend() != 'cpu' else lambda x: jx.lax.map(self.fn, x)) # One after another on a CPU, since together, each would wait for the one that takes the most substeps
            out = jx.tree.map(np.array, self.compiled[x.ndim](x))
        if self.func:
            return out
        lost = np.any([np.isnan(val).any(axis=-1) for val in out.values()], axis=0)
        if lost.any() and any(start is not None for start in self.density.starts):
            errormsg = f'No stable equilibrium to start from was found{f" for {lost.sum()} of {len(lost)} runs" if x.ndim == 2 else ""} with these values'
            if lost.all():
                raise RuntimeError(errormsg)
            ss.warn(f'{errormsg}; their results are NaN')
        return sc.objdict(out)


class JitResult(sc.prettyobj):
    """
    A result of a run of `ss.jit()`, as a function of the results takes it (`ss.jit(sim, results=func)`), in JAX

    Like a sim's result (`ss.Result`), it has its `values` over time and `select()` by group, which a function of
    the results can use as it would a sim's, e.g. `res.tb.I.select(age='15+').values`.

    Args:
        name (str): its name
        by_group (array): its values, by time point and group
        strats (list): the stratifications of the groups (see `sim.groups`)
    """
    def __init__(self, name, by_group, strats):
        self.name = name
        self.by_group = by_group
        self.strats = strats
        return

    @property
    def values(self):
        return self.by_group.sum(axis=-1)

    # Used as its values, as a sim's result is (an array): indexed, summed, or in arithmetic
    def __jax_array__(self): return self.values
    def __getitem__(self, key): return self.values[key]
    def __len__(self): return len(self.values)
    def __neg__(self): return -self.values
    def __abs__(self): return abs(self.values)
    def __add__(self, other): return self.values + other
    def __radd__(self, other): return other + self.values
    def __sub__(self, other): return self.values - other
    def __rsub__(self, other): return other - self.values
    def __mul__(self, other): return self.values*other
    def __rmul__(self, other): return other*self.values
    def __truediv__(self, other): return self.values/other
    def __rtruediv__(self, other): return other/self.values
    def __pow__(self, other): return self.values**other

    @property
    def shape(self):
        return self.values.shape

    def sum(self, *args, **kwargs):
        return self.values.sum(*args, **kwargs)

    def select(self, **dims):
        """ The groups with these levels of each dimension (see `ss.Result.select()`), the others left out """
        keep = np.ones(self.by_group.shape[-1], dtype=bool)
        names = [strat.name for strat in self.strats]
        for dim,levels in dims.items():
            if dim not in names:
                raise ValueError(f'"{self.name}" has no dimension "{dim}" to select by{f"; it has {sc.strjoin(names)}" if names else ""}')
            strat = self.strats[names.index(dim)]
            keep &= np.isin(self.strats[0].sim_coords[:, names.index(dim)], [strat.index(level) for level in sc.tolist(levels)])
        return JitResult(self.name, self.by_group*keep, self.strats)
