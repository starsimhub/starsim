"""
Not for the user: the ODE run in JAX: gradients of results with respect to parameters, and many runs at once

A compartmental engine flattens its flows into a `ss.solvers.numba.compartmental.Program`. The kernels
(Numba or Rust) step through it; `run()` here takes the same program and runs the same
fourth-order Runge-Kutta (or Euler) steps in JAX, so that the run can be
differentiated (`gradient()`) and many runs with different values can be taken in
one call (`run_sets()`). JAX is imported only when one of these is used.

What JAX differentiates is the run: the program's numbers, and the compartments at
the start, to the compartments and flows at every step. The steps either side of it
are Python (working out those numbers from the parameters, and the results from
the run, including outcomes and the goodness of fit), and are differentiated by
central differences along the direction the run is differentiated in. They are cheap
and smooth, so this is accurate to about 1e-9 of the value.

Used with: compartments; declared modules
"""
import os
import sys
import math
import itertools
import contextlib
import traceback
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['jax', 'Run', 'JointRun', 'run', 'run_sets', 'gradient', 'of_results', 'Density', 'LogDensity', 'Compiled', 'JitResult', 'Unsupported'] # Used as ss.internals.gradients (not imported into ss); these are the names documented

# For messages: the routes without JAX
fit_without = 'sim.fit() fits it without JAX, e.g. method="nelder-mead"'
runs_without = 'to run it for many values, use ss.parallel(sim, pars=dict(beta=[0.2, 0.3, 0.4]))'

# The parts of the program that are numbers, and so can be differentiated (the rest says how the flows are put together)
diff_fields = ['inflow', 'contacts', 'mat', 'sh_val', 'tgt_w', 'crd_w', 'maps', 'mov_rate']
table_fields = ['fixed', 'mult', 'consts', 'rel_trans'] # As tables over the steps: see ss.solvers.Compartmental.tables()


def static_fields(program):
    """ The parts of the program that say how its flows are put together, rather than numbers: what decides whether a run can be reused (`Run.key()`) or taken with others (`check_same()`) """
    return [name for name in program._fields if name not in diff_fields + table_fields + ['mov_base']] # mov_base is in mov_rate: see numbers_in()


def numbers_in(program, xp=np):
    """ The parts of the program that are numbers (`diff_fields`), as arrays (of NumPy, or `xp`); for movement whose rate is a parameter, `mov_rate` is its rate without it, which each step's value multiplies (see `Run.moving()`) """
    out = {name:xp.array(getattr(program, name), dtype=float) for name in diff_fields}
    out['mov_rate'] = xp.where(program.mov_par >= 0, program.mov_base, out['mov_rate'])
    return out


platform_advice = 'run JAX on the CPU: ss.options.jax_platform = "cpu" (or the environment variable STARSIM_JAX_PLATFORM=cpu, or JAX_PLATFORMS=cpu)' # What to do when JAX fails to start on a GPU
original = {} # JAX's platforms, and JAX_PLATFORMS, before ss.options.jax_platform first changed them (see jax()), which "auto" goes back to


def jax():
    """
    Import JAX (imported only when first used, since it takes a few tenths of a second), on the platform that `ss.options.jax_platform` says

    If JAX has not been imported yet, it is given a device for each core of the CPU (or as many as the threads
    asked for in the environment: see `ss.settings.thread_limit`), so that the chains of a posterior run on cores
    of their own. If JAX has started already on other platforms, it is started again on these ("auto" goes back
    to the platforms JAX had before Starsim first changed them). Its devices are started here, so that a GPU that
    fails to start says what to do.
    """
    if ss.options.jax_platform != 'auto':
        if not original: # About to change them for the first time
            env = os.environ.get('JAX_PLATFORMS')
            original.update(env=env, platforms=sys.modules['jax'].config.jax_platforms if 'jax' in sys.modules else env)
        platforms = ss.options.jax_platform
        os.environ['JAX_PLATFORMS'] = platforms # So that processes started from this one (e.g. MultiSim's) use them too
    elif original: # Changed by Starsim before: go back
        platforms = original['platforms']
        if original['env'] is None:
            os.environ.pop('JAX_PLATFORMS', None)
        else:
            os.environ['JAX_PLATFORMS'] = original['env']
    else:
        platforms = False # Nothing to change
    if 'jax' not in sys.modules:
        if 'xla_force_host_platform_device_count' not in os.environ.get('XLA_FLAGS', ''): # As many as the threads asked for in the environment, if any (e.g. OMP_NUM_THREADS=1: see ss.settings.thread_limit)
            devices = min(os.cpu_count() or 1, ss.settings.thread_limit or os.cpu_count() or 1)
            os.environ['XLA_FLAGS'] = f'{os.environ.get("XLA_FLAGS", "")} --xla_force_host_platform_device_count={devices}'.strip()
    try:
        import jax
    except ImportError as E:
        errormsg = 'Gradients, and ss.jit() of a sim, need JAX, which is not installed: use pip install "starsim[jax]". Fitting by methods without gradients works without it.'
        raise ImportError(errormsg) from E
    from jax._src import xla_bridge
    started = xla_bridge.backends_are_initialized() # By Starsim or anything else
    if platforms is not False and (jax.config.jax_platforms or None) != (platforms or None):
        if started: # On other platforms: start again
            import jax.extend
            jax.extend.backend.clear_backends()
            started = False
        jax.config.update('jax_platforms', platforms)
    if not started:
        if not jax.config.jax_platforms:
            check_plugins()
        try:
            jax.devices()
        except Exception as E:
            errormsg = f'JAX could not start its devices ({type(E).__name__}: {E}).\nIf this is a GPU that JAX cannot use, {platform_advice}'
            raise RuntimeError(errormsg) from E
    if jax.config.jax_compilation_cache_dir is None: # Keep what is compiled for later sessions, unless told otherwise (e.g. by JAX_COMPILATION_CACHE_DIR)
        jax.config.update('jax_compilation_cache_dir', os.path.join(os.path.expanduser('~'), '.cache', 'starsim', 'jax'))
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.25)
        if jax.config.jax_compilation_cache_max_size == -1: # Unlimited, JAX's default: keep it to 1 GB, dropping what was used least recently
            jax.config.update('jax_compilation_cache_max_size', 2**30)
    return jax


def check_plugins():
    """
    Warn, before JAX starts its devices, of a GPU plugin of another version than jaxlib (e.g. jax-cuda12-plugin 0.9.2 with
    jaxlib 0.12), which can crash XLA itself, so that no Python error can say what to do; nothing if JAX_PLATFORMS is set
    """
    if os.environ.get('JAX_PLATFORMS'):
        return
    import importlib.metadata as md
    try:
        jaxlib = md.version('jaxlib')
    except md.PackageNotFoundError:
        return
    plugins = {}
    for dist in md.distributions():
        name = (dist.metadata['Name'] or '').lower().replace('_', '-')
        if name.startswith(('jax-cuda', 'jax-rocm')):
            plugins[name] = dist.version
    wrong = {name:v for name,v in plugins.items() if v != jaxlib}
    if wrong:
        ss.warn(f'JAX has GPU plugins of another version than jaxlib {jaxlib} ({sc.strjoin(f"{k} {v}" for k,v in wrong.items())}), which can crash XLA when it starts. '
                f'If it does, {platform_advice}; or install the plugin of the same version as jaxlib')
    return


#%% The run

def ratio(num, den):
    """ num/den, or 0 where den is not positive (as in the kernels: e.g. the fraction of an empty place is 0) """
    jnp = jax().numpy
    return jnp.where(den > 0, num/jnp.where(den > 0, den, 1.0), 0.0)


class OneHot(sc.prettyobj):
    """
    Which of n rows each group is in (e.g. its place), applied as a one-hot matrix would be, but as sums and indexing (O(groups), not O(groups²)): nothing at all when each group is its own row

    Args:
        index (array): the row of each group
        n (int): the number of rows
    """
    def __init__(self, index, n):
        self.index = np.asarray(index, dtype=int)
        self.n = n
        ng = len(self.index)
        k = ng//n if n else 0
        rows = np.arange(n)
        if n == ng and np.array_equal(self.index, rows):
            self.kind = 'identity'
        elif n*k == ng and np.array_equal(self.index, np.repeat(rows, k)): # Each row's groups together (one row: all of them)
            self.kind = 'blocks'
        elif n*k == ng and np.array_equal(self.index, np.tile(rows, k)): # Each row's groups k apart
            self.kind = 'strided'
        else:
            self.kind = 'scatter'
        return

    def sum(self, v):
        """ The sum of v (by group) over the groups in each row """
        if self.kind == 'identity':
            return v
        elif self.kind == 'blocks':
            return v.reshape(self.n, -1).sum(axis=1)
        elif self.kind == 'strided':
            return v.reshape(-1, self.n).sum(axis=0)
        return jax().ops.segment_sum(v, self.index, self.n)

    def spread(self, w):
        """ The value of each group's row, from w by row """
        return w if self.kind == 'identity' else w[self.index]

    def local(self, v):
        """ The sum of v over the groups in the same row as each group """
        return self.spread(self.sum(v))


class Run(sc.prettyobj):
    """
    One engine's run, as a function of the numbers in it

    Args:
        program (Program): the engine's program, for how its flows are put together
        dt (float): the timestep
        npts (int): the number of steps
        solver (int): 0 for RK4, 1 for Euler, 2 for the discrete-time model (see `ss.solvers.numba.compartmental.solvers`)
        n_sub (int): the number of substeps a step, or 0 for enough that no compartment turns over, or grows through its inflows, by more than a quarter in one
        n_max (int): the most substeps a step can take; a run that needs more is taken again with more
    """
    def __init__(self, program, dt, npts, solver, n_sub, n_max):
        self.p = program
        self.dt = dt
        self.npts = npts
        self.solver = solver
        self.n_sub = n_sub
        self.n_max = n_sub if n_sub else n_max
        self.fixed = False # Whether a clamped step always takes n_max substeps (those past the ones it needs change nothing), so the run can be differentiated in reverse mode
        self.compiled = dict()
        self.layout()
        return

    @staticmethod
    def key(program, dt, npts, solver, n_sub):
        """ What a compiled run depends on, apart from the numbers in it """
        static = [getattr(program, name) for name in static_fields(program)]
        return (dt, npts, solver, n_sub) + tuple(np.asarray(v).tobytes() + str(np.shape(v)).encode() for v in static)

    def layout(self):
        """ Work out, once, the matrices that put the flows together """
        p = self.p
        nf = len(p.src)
        ng = len(p.places)
        self.nf, self.ng = nf, ng
        self.nflows = p.n_trans + p.n_movers
        self.dynamic = [f for f in range(nf) if p.starts[f] < p.starts[f+1]]
        self.leaves = np.flatnonzero(p.src >= 0) # The flows that leave a compartment
        self.place = OneHot(p.places, p.n_places) # Which place each group is in
        self.cells = [OneHot(p.levels[t], int(p.sizes[t])) for t in range(len(p.sizes))] # ... and which level of each stratification
        self.sets = [p.set_comps[p.set_starts[s]:p.set_starts[s+1]] for s in range(len(p.set_starts) - 1)]
        self.set_w = [p.set_w[p.set_starts[s]:p.set_starts[s+1]] for s in range(len(p.set_starts) - 1)] # The row of consts that weights each, or -1
        self.tgt_flow = np.repeat(np.arange(nf), np.diff(p.tgt_starts)) # The flow each target belongs to
        self.crd_flow = np.repeat(np.arange(nf), np.diff(p.crd_starts)) # ... and each transition a flow is also counted as

        # Where each flow takes people, and what it is counted as, as matrices (which XLA does much faster than adding into arrays at indices)
        named = np.flatnonzero(p.named)
        self.plain = named[p.record[named] < 0]
        self.mapped = named[p.record[named] >= 0]
        self.count_mat = np.zeros((self.nflows, nf)) # Transitions by flows: 1 where a flow is counted as its transition
        self.count_mat[p.index[self.plain], self.plain] = 1
        nt = len(p.tgt_comp)
        self.tgt_plain = np.flatnonzero(p.tgt_map < 0) if nt else np.zeros(0, dtype=int)
        self.tgt_mapped = np.flatnonzero(p.tgt_map >= 0) if nt else np.zeros(0, dtype=int)
        self.gather_tgt = np.zeros((nt, nf)) # Targets by flows: which flow each target takes people from
        self.gather_tgt[np.arange(nt), self.tgt_flow] = 1
        recs = np.flatnonzero(p.tgt_rec >= 0) if nt else np.zeros(0, dtype=int)
        self.rec_mat = np.zeros((self.nflows, nt)) # Transitions by targets: 1 where a target is also counted in the flow to its destination
        self.rec_mat[p.tgt_rec[recs], recs] = 1
        ncr = len(p.crd_index)
        self.credit_mat = np.zeros((self.nflows, ncr)) # Transitions by credits
        self.credit_mat[p.crd_index, np.arange(ncr)] = 1
        self.gather_crd = np.zeros((ncr, nf))
        self.gather_crd[np.arange(ncr), self.crd_flow] = 1
        self.simple = p.n_places == 1 and ng == 1 # One group: no places or cells to go through
        self.dense_frac = 8*len(p.sh_val) >= p.n_places**2 > 1 # A time fraction with at least an eighth of its entries is taken as a matrix (see function())
        conveyors = [(p.starts[i], p.starts[i+1]) for i in range(nf, len(p.starts) - 1)] # After the flows' operations (see ss.solvers.numba.compartmental.convey())
        self.cv_flow = np.array([p.args[a] for a,b in conveyors], dtype=int)
        slots = [p.args[a+1:b] for a,b in conveyors] # The slots of each conveyor: its first, last, and each that people move along from and to
        self.cv_first = np.array([s[0] for s in slots], dtype=int)
        self.cv_last = np.array([s[-1] for s in slots], dtype=int)
        self.cv_prev = np.array([c for s in slots for c in s[:-1]], dtype=int)
        self.cv_next = np.array([c for s in slots for c in s[1:]], dtype=int)
        self.cv_exits = (p.src[None, :] == self.cv_last[:, None]).astype(float) # The other exits of the last slot of each conveyor, which act on the people there until they leave (see ss.solvers.numba.compartmental.release_rates())
        self.comp_mats = {}
        self.write_flows(most_written if self.n_sub else most_written//4) # A step that chooses its own substeps has many more copies of the rates to compile
        return

    def write_flows(self, most):
        """ Put the flows together one by one, if there are at most this many of them and of groups: see `derivs_written()` """
        self.written = self.solver == 0 and self.nf <= most and self.ng <= most and not len(self.mapped) and not len(self.tgt_mapped)
        return

    def comp_matrices(self, nc):
        """ For nc compartments: the compartments by flows (-1 where a flow leaves) and by targets (1 where a target not mapped between groups takes people) """
        if nc not in self.comp_mats:
            p = self.p
            leave = np.zeros((nc, self.nf))
            leave[p.src[self.leaves], self.leaves] = -1
            arrive = np.zeros((nc, len(p.tgt_comp)))
            arrive[p.tgt_comp[self.tgt_plain], self.tgt_plain] = 1
            self.comp_mats[nc] = (leave, arrive)
        return self.comp_mats[nc]

    def rates(self, ys, vals, latch=None):
        """ The rate of every flow, by group, with the compartments at ys and the program's values in vals: as `ss.solvers.numba.compartmental.step()` works them out (`latch`: see `evaluate()`) """
        jnp = jax().numpy
        p = self.p
        fixed, mult, consts, rel_trans, X = vals
        fixed = jnp.broadcast_to(fixed, (self.nf, self.ng)) # A table kept once for every group (see capture())
        if not self.dynamic:
            return fixed
        n = ys[p.people].sum(axis=0) # The people in each group
        local_n = n if self.simple else self.place.local(n) # ... and in the same place as each group
        exposures = []
        for e in range(len(p.exp_set)): # Exposure to each infectious state through each mixing term
            s = p.exp_set[e]
            if s < 0: # The sum of the -s exposures before it, in order
                expo = exposures[e+s]
                for x in range(e+s+1, e):
                    expo = expo + exposures[x]
                exposures.append(expo)
                continue
            infectious = (self.members(ys, s, consts)*rel_trans[e]).sum(axis=0) # Each member counted by its weight, if it has one
            expo = 0.0
            if self.simple and not p.use[0].any() and not p.use[2].any() and not p.exp_n[e]: # One group, mixing with itself
                for t in range(len(p.sizes)):
                    expo = expo + X['contacts'][min(e, len(p.contacts) - 1), t]*ratio(infectious, n)
                exposures.append(expo)
                continue
            for t in range(len(p.sizes)):
                if p.exp_n[e] and not p.use[1, t]: # A count, which only the contact matrices act on
                    continue
                num = self.cells[t].sum(infectious)
                den = self.cells[t].sum(n)
                block = int(p.block[t])
                if p.use[0, t]: # Move people to where they spend their time
                    num = self.frac(num, block, X, True)
                    den = self.frac(den, block, X, True)
                prev = num if p.exp_n[e] else ratio(num, den)
                if p.use[1, t]: # Mix between the levels in each place
                    prev = (prev.reshape(-1, block) @ X['mat'][t, :block, :block].T).ravel()
                if p.use[2, t]: # Mix between places
                    prev = self.frac(prev, block, X, False)
                expo = expo + X['contacts'][min(e, len(p.contacts) - 1), t]*self.cells[t].spread(prev)
            exposures.append(expo)

        rows = [fixed[f] for f in range(self.nf)]
        regs = {} # The parts used more than once (see ss.solvers.numba.compartmental.LOAD), those several rates share first
        self.evaluate(ys, 0, p.starts[0], consts, exposures, local_n, regs, latch)
        for f in self.dynamic: # The operations on a stack, as in the kernels
            rows[f] = jnp.broadcast_to(self.evaluate(ys, p.starts[f], p.starts[f+1], consts, exposures, local_n, regs, latch), (self.ng,))*mult[f]
        return jnp.stack(rows)

    def members(self, ys, s, consts):
        """ The compartments of set s, by group, each times its weight if it has one (as `ss.solvers.numba.compartmental.member()`) """
        jnp = jax().numpy
        rows = self.set_w[s]
        out = ys[self.sets[s]]
        if (rows >= 0).any():
            out = out*jnp.stack([jnp.broadcast_to(consts[r], (self.ng,)) if r >= 0 else jnp.ones(self.ng) for r in rows])
        return out

    def evaluate(self, ys, a, b, consts, exposures, local_n, regs, latch=None):
        """
        The value of the operations a to b-1 of the program, by group, with the compartments at ys (as `ss.solvers.numba.compartmental.step()` works out a rate)

        `latch` is the value of each latch (a modifier's until=: see `ss.solvers.numba.compartmental.LATCH`) by group, and a dict to put their new values in at the start of a step, or None after it
        """
        jnp = jax().numpy
        p = self.p
        kn = ss.solvers.numba.compartmental
        stack = []
        for k in range(a, b):
            op, arg = p.ops[k], p.args[k]
            if op == kn.CONST:
                stack.append(consts[arg])
            elif op == kn.LOAD:
                stack.append(regs[arg])
            elif op == kn.STORE:
                regs[arg] = stack.pop()
            elif op == kn.NOISE: # Noise on a rate, which the ODE leaves out (its mean, 1)
                pass
            elif op == kn.LATCH:
                off, on = stack.pop(), stack.pop()
                held, fresh = latch
                if fresh is not None:
                    fresh[arg] = jnp.where(on > 0, 1.0, jnp.where(off > 0, 0.0, held[arg]))
                stack.append(fresh[arg] if fresh is not None else held[arg])
            elif op == kn.EXPOSURE:
                stack.append(exposures[arg])
            elif op == kn.TOTAL: # In the whole population, every place
                stack.append(jnp.broadcast_to(self.members(ys, arg, consts).sum(), (self.ng,)))
            elif op == kn.GROUP: # In the same group
                stack.append(self.members(ys, arg, consts).sum(axis=0))
            elif op in [kn.COUNT, kn.FRAC]:
                local = self.members(ys, arg, consts).sum(axis=0)
                if not self.simple:
                    local = self.place.local(local)
                stack.append(ratio(local, local_n) if op == kn.FRAC else local) # As ss.solvers.numba.compartmental.leaf_frac()
            elif op == kn.CALL: # A function of your own (@ss.jit), of a value for each group
                fn, n = ss.internals.expressions.jax_funcs[arg]
                xs = [jnp.broadcast_to(x, (self.ng,)) for x in stack[len(stack)-n:]]
                del stack[len(stack)-n:]
                stack.append(jnp.broadcast_to(fn(*xs), (self.ng,)))
            elif op >= kn.EXP:
                x = stack.pop()
                func = {kn.EXP:jnp.exp, kn.LOG:jnp.log, kn.SQRT:jnp.sqrt, kn.ABS:jnp.abs, kn.SIN:jnp.sin, kn.COS:jnp.cos, kn.FLOOR:jnp.floor, kn.RINT:jnp.rint, kn.ATAN:jnp.arctan, kn.ERF:jax().scipy.special.erf}[op]
                stack.append(func(x))
            else:
                y = stack.pop()
                x = stack.pop()
                if   op == kn.ADD: stack.append(x + y)
                elif op == kn.SUB: stack.append(x - y)
                elif op == kn.MUL: stack.append(x * y)
                elif op == kn.DIV: stack.append(jnp.where(x == 0, 0.0, x/jnp.where(x == 0, 1.0, y))) # As in the kernels: nothing divided by anything is nothing
                elif op == kn.POW: stack.append(ss.internals.expressions.power(x, y, jnp))
                elif op == kn.MIN: stack.append(jnp.minimum(x, y))
                elif op == kn.MAX: stack.append(jnp.maximum(x, y))
                elif op == kn.LT:  stack.append(jnp.where(x < y, 1.0, 0.0))
                elif op == kn.LE:  stack.append(jnp.where(x <= y, 1.0, 0.0))
                elif op == kn.GT:  stack.append(jnp.where(x > y, 1.0, 0.0))
                elif op == kn.GE:  stack.append(jnp.where(x >= y, 1.0, 0.0))
                else:
                    raise ValueError(f'Unknown operation {op} on two values in the program of a rate')
        return stack[0] if stack else None # None for the shared parts, which leave nothing on the stack

    def frac(self, v, block, X, by_columns):
        """ The time fraction between places times values by place and level (as `ss.solvers.numba.compartmental.frac()`) """
        jnp = jax().numpy
        p = self.p
        v = v.reshape(-1, block)
        if self.dense_frac:
            return (X['sh_mat' if by_columns else 'sh_mat_t'] @ v).ravel()
        frm, to = (p.sh_pair[0], p.sh_pair[1]) if by_columns else (p.sh_pair[1], p.sh_pair[0]) # Taken from the entry's row and added to its column, or the reverse
        return jnp.zeros_like(v).at[to].add(X['sh_val'][:, None]*v[frm]).ravel()

    def moving(self, X, consts):
        """ The numbers of the run, with the rates of the movers whose rate is a parameter from the step's values (as `ss.solvers.numba.compartmental.set_movers()`) """
        p = self.p
        ent = np.flatnonzero(p.mov_par >= 0)
        if not len(ent):
            return X
        consts = jax().numpy.broadcast_to(consts, (len(consts), self.ng)) # A table kept once for every group (see capture())
        return dict(X, mov_rate=X['mov_rate'].at[ent].multiply(consts[p.mov_par[ent], p.mov_pair[0, ent]], unique_indices=True)) # (Which JAX needs told, for gradients)

    def mover(self, ys, X, m):
        """ The compartments that mover m moves between groups, the groups each entry moves them to, and the rate at which they move, by entry """
        p = self.p
        ent = slice(p.mov_starts[1, m], p.mov_starts[1, m+1])
        frm, to = p.mov_pair[0, ent], p.mov_pair[1, ent]
        comps = p.mov_comps[p.mov_starts[0, m]:p.mov_starts[0, m+1]]
        return comps, frm, to, ys[comps][:, frm]*X['mov_rate'][ent]

    def derivs(self, ys, rates, X, h, written=True):
        """ The rate of change of each compartment, and of each transition and mover (`written`: whether to write the flows out one by one, if the model is small enough, which is faster to run but slower to compile) """
        jnp = jax().numpy
        if self.written and written:
            return self.derivs_written(ys, rates, X)
        p = self.p
        nc = ys.shape[0]
        dy = jnp.zeros_like(ys)
        df = jnp.zeros((self.nflows, self.ng))
        for m in range(p.n_movers): # Movement between groups
            comps, frm, to, moved = self.mover(ys, X, m)
            dy = dy.at[comps].add(jnp.zeros((len(comps), self.ng)).at[:, to].add(moved).at[:, frm].add(-moved))
            df = df.at[p.n_trans + m].add(jnp.zeros(self.ng).at[frm].add(moved.sum(axis=0)))
        src = np.maximum(p.src, 0)
        leave_mat, arrive_mat = self.comp_matrices(nc)
        amount = jnp.where((p.src >= 0)[:, None], rates*ys[src], rates*X['inflow'])
        if self.solver in (1, 2): # Euler: outflows that would take more than everyone in a compartment are scaled down together; the discrete-time model: they take 1 - exp(-x) of it, x their total rate times the step
            total = -leave_mat @ (rates*(p.src >= 0)[:, None]*h)
            if self.solver == 1:
                scale = jnp.where(total > 1, 1/jnp.where(total > 1, total, 1.0), 1.0)
            else:
                safe = jnp.where(total != 0, total, 1.0)
                scale = jnp.where(total != 0, -jnp.expm1(-safe)/safe, 1.0)
            amount = jnp.where((p.src >= 0)[:, None], amount*scale[src], amount)
        dy = dy + leave_mat @ amount
        df = df + self.count_mat @ amount
        mapped = self.mapped
        if len(mapped):
            df = df.at[p.index[mapped]].add(jnp.einsum('kg,kgh->kh', amount[mapped], X['maps'][p.record[mapped]]))
        if len(p.tgt_comp):
            moved = (self.gather_tgt @ amount)*X['tgt_w']
            dy = dy + arrive_mat @ moved
            df = df + self.rec_mat @ moved
            mapped = self.tgt_mapped
            if len(mapped):
                dy = dy.at[p.tgt_comp[mapped]].add(jnp.einsum('kg,kgh->kh', moved[mapped], X['maps'][p.tgt_map[mapped]]))
        if len(p.crd_index):
            df = df + self.credit_mat @ ((self.gather_crd @ amount)*X['crd_w'])
        return dy, df

    def derivs_written(self, ys, rates, X):
        """
        As `derivs()`, with every flow written out as its own sum, as by hand, rather than put together by matrices

        XLA makes one piece of code of it, but runs each product with a matrix on its own, which for a small model takes 20 to 30 times longer; for a large
        one, compiling it takes too long (it grows with the number of flows).
        """
        jnp = jax().numpy
        p = self.p
        zero = jnp.zeros(self.ng)
        dy = [zero]*ys.shape[0]
        df = [zero]*self.nflows
        amounts = [rates[f]*(ys[src] if src >= 0 else X['inflow'][f]) for f,src in enumerate(p.src)]
        for f in self.leaves:
            dy[p.src[f]] = dy[p.src[f]] - amounts[f]
        for f in self.plain:
            df[p.index[f]] = df[p.index[f]] + amounts[f]
        for t,(f,comp) in enumerate(zip(self.tgt_flow, p.tgt_comp)):
            moved = amounts[f]*X['tgt_w'][t]
            dy[comp] = dy[comp] + moved
            if p.tgt_rec[t] >= 0:
                df[p.tgt_rec[t]] = df[p.tgt_rec[t]] + moved
        for c,(f,ind) in enumerate(zip(self.crd_flow, p.crd_index)):
            df[ind] = df[ind] + amounts[f]*X['crd_w'][c]
        for m in range(p.n_movers): # Movement between groups
            ent = slice(p.mov_starts[1, m], p.mov_starts[1, m+1])
            entries = list(zip(p.mov_pair[0, ent], p.mov_pair[1, ent], range(ent.start, ent.stop)))
            for comp in p.mov_comps[p.mov_starts[0, m]:p.mov_starts[0, m+1]]:
                out, into = [0.0]*self.ng, [0.0]*self.ng
                for frm,to,e in entries:
                    moved = ys[comp, frm]*X['mov_rate'][e]
                    out[frm] = out[frm] + moved
                    into[to] = into[to] + moved
                out = jnp.stack([zero[0] + v for v in out])
                dy[comp] = dy[comp] + jnp.stack([zero[0] + v for v in into]) - out
                df[p.n_trans + m] = df[p.n_trans + m] + out
        return jnp.stack(dy), jnp.stack(df) if df else jnp.zeros((0, self.ng))

    def stepper(self, X, clamp=False, count=None):
        """
        One step of the run, as a function of the compartments at its start and its number: returns the compartments at its end, the flows over it, and the substeps it needed

        Args:
            X (dict): the numbers in the run (see `capture()`)
            clamp (bool): if True, a step takes at most `n_max` substeps, so that the run is the same function everywhere (for sampling, where it cannot be taken again with more)
            count (int): the substeps to take in every step by RK4, whatever it needs; the error of each compartment is then returned instead of the substeps needed (see `function()`)
        """
        jx = jax()
        jnp = jx.numpy
        lax = jx.lax
        K = ss.solvers.numba.compartmental
        dt, n_max = self.dt, self.n_max
        rk4 = self.solver == 0
        rows = {}
        latch = None

        def at(table, ti):
            """ A table's value at step ti """
            return table[0] if table.shape[0] == 1 else table[ti]

        sizes = [len(getattr(self.p, name)) for name in table_fields]
        staged = rk4 and any(n and X[name].shape[1] == 3*n for name,n in zip(table_fields, sizes)) # Values that vary smoothly within a step, taken at the time of each stage (see ss.solvers.numba.compartmental.staged())

        def vals(ti, s=-1.0):
            """ The values of the step, at s within it, from -1 at its start to 1 at its end (for those that vary within it: see ss.solvers.numba.compartmental.at_stage()) """
            out = [rows[name] if name in rows else at(X[name], ti) for name in table_fields]
            return [v[:n] + s*(v[n:2*n] + s*v[2*n:]) if n and v.shape[0] == 3*n else v for v,n in zip(out, sizes)] + [X]

        def step(y, ti, step_rows=None, held=None):
            nonlocal rows, latch
            rows = step_rows or {} # The rows of the tables that vary in time for this step, if given (see function())
            if held is not None and len(held): # The latches, worked out at the start of the step, and held over it (see ss.solvers.numba.compartmental.LATCH)
                fresh = {}
                self.rates(y, vals(ti), (held, fresh))
                held = held.at[np.array(list(fresh))].set(jnp.stack(list(fresh.values())))
            latch = (held, None)
            now = self.moving(X, vals(ti)[2])
            due = y[self.cv_last] # The people due to leave each conveyor, at a constant rate over the step (see ss.solvers.numba.compartmental.convey())

            if len(self.cv_flow): # The people due to leave each conveyor leave at a constant rate over the step, as the inflow of its flow (whose last target is its last slot, with a fraction of -1), lowered so that the slot is empty at its end with its other exits (see ss.solvers.numba.compartmental.release_rates())
                x = self.cv_exits @ jnp.maximum(self.rates(y, vals(ti), latch), 0.0)*dt
                small = x < 1e-12
                frac = jnp.where(small, 1.0, jnp.where(small, 1.0, x)/jnp.expm1(jnp.where(small, 1.0, x)))
                Xs = dict(now, inflow=X['inflow'].at[self.cv_flow].set(due/dt*frac))
            else:
                Xs = now
            def numbers(at):
                """ The numbers of the run at time `at` within the step, with the rates of the movers then """
                return dict(Xs, mov_rate=self.moving(X, vals(ti, 2*at/dt - 1)[2])['mov_rate']) if staged else Xs

            if count is not None:
                n = count
            elif self.n_sub:
                n = need = self.n_sub
            else: # Enough substeps that no compartment turns over by more than a quarter in one, nor grows by more than a quarter through its inflows (see ss.solvers.numba.compartmental.step())
                rates0 = self.rates(y, vals(ti), latch)
                fastest = jnp.max(rates0[self.leaves]) if len(self.leaves) else 0.0
                if len(self.p.mov_rate):
                    fastest = jnp.maximum(fastest, jnp.max(now['mov_rate']))
                dy0 = self.derivs(y, rates0, Xs, dt/jnp.maximum(jnp.ceil(fastest*dt/0.25), 1))[0]
                for m in range(self.p.n_movers): # Not through people moving in from other groups, which the movers' rates allow for already (see ss.solvers.numba.compartmental.step())
                    comps, frm, to, moved = self.mover(y, now, m)
                    dy0 = dy0.at[comps].add(-jnp.zeros((len(comps), self.ng)).at[:, to].add(moved))
                least = 1e-9*y.sum() # Not a compartment that is only starting to fill: of everyone, not of its group (see ss.solvers.numba.compartmental.step())
                filling = (dy0 > 0) & (y > least)
                growing = jnp.max(jnp.where(filling, dy0/jnp.where(filling, y, 1.0), 0.0))
                for comps in self.sets: # Nor a count that a rate reads, over all its compartments (see ss.solvers.numba.compartmental.step())
                    tot, grow = y[comps].sum(axis=0), dy0[comps].sum(axis=0)
                    rising = (grow > 0) & (tot > least)
                    growing = jnp.maximum(growing, jnp.max(jnp.where(rising, grow/jnp.where(rising, tot, 1.0), 0.0)))
                speed = lax.stop_gradient(jnp.maximum(fastest, growing))
                n = need = jnp.maximum(jnp.ceil(speed*dt/0.25), 1)
                fast = speed*dt/n > K.FAST # Too fast for RK4: by Dormand-Prince, from a substep of the quarter rule's length (see ss.solvers.numba.compartmental.FAST)
                h_fast = dt/n
                if clamp:
                    n = jnp.minimum(n, n_max)
            h = dt/n

            def derivs(ys, h=h, at=0.0):
                """ The rates of change at ys, at time `at` within the step """
                return self.derivs(ys, self.rates(ys, vals(ti, 2*at/dt - 1), latch), numbers(at), h)

            def substep(y, flows, k=0):
                """ Substep k: the compartments and flows after it, and the rates of change at its first and last stages """
                dy1, df1 = derivs(y, at=k*h)
                if rk4:
                    dy2, df2 = derivs(y + h/2*dy1, at=(k + 0.5)*h)
                    dy3, df3 = derivs(y + h/2*dy2, at=(k + 0.5)*h)
                    dy4, df4 = derivs(y + h*dy3, at=(k + 1)*h)
                    new_y = y + h/6*(dy1 + 2*dy2 + 2*dy3 + dy4)
                    new_f = flows + h/6*(df1 + 2*df2 + 2*df3 + df4)
                else:
                    dy4 = dy1
                    new_y = y + h*dy1
                    new_f = flows + h*df1
                return new_y, new_f, dy1, dy4

            def sub(s, carry):
                y, flows = carry
                new_y, new_f, _, _ = substep(y, flows, s)
                active = s < n
                return jnp.where(active, new_y, y), jnp.where(active, new_f, flows)

            def substeps(y):
                flows = jnp.zeros((self.nflows, self.ng))
                if count is not None:
                    def even(s, carry):
                        y, flows, last, error = carry
                        y, flows, dy1, dy4 = substep(y, flows, s)
                        return y, flows, dy4, jnp.where(s > 0, jnp.maximum(error, jnp.abs(h/6*(last - dy1))), error) # The change at the end of a substep is that at the start of the next, so how far the last stage was from it is its error (by the third-order method that uses it instead)
                    y_end, flows, _, error = lax.fori_loop(0, count, even, (y, flows, jnp.zeros_like(y), jnp.zeros_like(y)))
                    return y_end, flows, jnp.maximum(error, -y_end) # And a compartment below zero, as one that is unstable ends up
                elif self.n_sub: # A given number of substeps: written out, which XLA runs faster than a loop inside the loop over steps
                    carry = (y, flows)
                    for s in range(self.n_sub):
                        carry = sub(s, carry)
                    y_end, flows = carry
                elif clamp and self.fixed: # A loop with a fixed count, which reverse mode needs; the substeps past those the step needs are skipped (except under vmap, where both branches are taken)
                    y_end, flows = lax.fori_loop(0, n_max, sub, (y, flows))
                else: # As many substeps as the step needs (a loop with a fixed count would take n_max every time); the first outside the loop, since most steps need only one, and a loop costs more than a substep
                    def body(carry):
                        s, y, flows = carry
                        y, flows = sub(s, (y, flows))
                        return s + 1, y, flows
                    y, flows = sub(0, (y, flows))
                    most = jnp.where(fast, 1, n) if rk4 else n # A step by Dormand-Prince takes none of these: under vmap, both branches of the lax.cond() below are taken, so they would be worked out and thrown away
                    _, y_end, flows = lax.while_loop(lambda carry: carry[0] < most, body, (1, y, flows))
                return y_end, flows, need

            def dormand_prince(y):
                """ The step by Dormand-Prince, as ss.solvers.numba.compartmental.step() takes it: substeps of its own length, each kept if its error is within the tolerance (the attempts count as the substeps the step needs; clamped, the last it may take ends the step) """
                A, B, E = K.DP_A, K.DP_B, K.DP_E
                least = 1e-9*y.sum()

                def attempt(carry):
                    k, t, h, y, flows, dy0, df0, forced = carry
                    last = (k >= n_max - 1) if clamp else False # Clamped, the last attempt it may take ends the step, and the step counts as needing more
                    ends = h == dt - t
                    h = jnp.where(last, dt - t, h)
                    dys, dfs = [dy0], [df0]
                    for stage in range(1, 7):
                        ys = y + h*sum(A[stage, j]*dys[j] for j in range(stage))
                        dy, df = derivs(ys, h, t + K.DP_C[stage]*h)
                        dys.append(dy)
                        dfs.append(df)
                    err = jnp.abs(h*sum(E[j]*dys[j] for j in range(7)))/(least + K.TOL*jnp.maximum(jnp.abs(y), jnp.abs(ys)))
                    worst = lax.stop_gradient(jnp.max(jnp.where(err > 0, err, 0.0))) # (Not a NaN: see ss.solvers.numba.compartmental.step())
                    ok = (worst <= 1) | (h < 1e-6*dt)
                    forced = forced | (last & ~(ok & ends))
                    keep = ok | last
                    y = jnp.where(keep, ys, y)
                    flows = jnp.where(keep, flows + h*sum(B[j]*dfs[j] for j in range(7)), flows)
                    dy0, df0 = jnp.where(keep, dys[6], dy0), jnp.where(keep, dfs[6], df0)
                    t = jnp.where(keep, t + h, t)
                    h = jnp.minimum(h*jnp.where(worst == 0, 5.0, jnp.clip(0.9*jnp.where(worst == 0, 1.0, worst)**-0.2, 0.2, 5.0)), K.DP_MOST*h_fast) # (See ss.solvers.numba.compartmental.DP_MOST)
                    left = dt - t
                    h = jnp.where((h > left) | (left - h < 1e-9*dt), left, h)
                    return k + 1, t, h, y, flows, dy0, df0, forced

                def going(carry):
                    return ~(carry[1] >= dt*(1 - 1e-12))

                dy0, df0 = derivs(y, h_fast)
                t0 = jnp.where(fast, 0.0, dt) # A step that is not by Dormand-Prince takes no attempts (as for count in substeps())
                carry = (jnp.asarray(0), jnp.asarray(t0, dtype=y.dtype), jnp.asarray(h_fast, dtype=y.dtype), y, jnp.zeros((self.nflows, self.ng)), dy0, df0, jnp.asarray(False))
                if clamp and self.fixed: # A loop with a fixed count, for reverse mode, the attempts after the last skipped
                    carry = lax.fori_loop(0, n_max, lambda s, c: lax.cond(going(c), attempt, lambda c: c, c), carry)
                else:
                    carry = lax.while_loop(going, attempt, carry)
                k, _, _, y_end, flows = carry[:5]
                return y_end, flows, (k + carry[7]).astype(jnp.result_type(need))

            if count is not None or self.n_sub or not rk4:
                y_end, flows, need = substeps(y)
            else:
                y_end, flows, need = lax.cond(fast, dormand_prince, substeps, y)
            if len(self.cv_flow): # Everyone in a conveyor moves along one slot
                y_end = y_end.at[self.cv_next].set(y_end[self.cv_prev]).at[self.cv_last].add(y_end[self.cv_last]).at[self.cv_first].set(0.0) # What is left in the last slot stays, to leave with the next (see ss.solvers.numba.compartmental.convey())
            return jnp.maximum(y_end, 0.0), flows, need, held # The compartments after the step, as the kernels record them, the substeps it needed (more than it took, if clamped), and the latches

        return step

    @staticmethod
    def deliver(y, X, ti):
        """
        The deliveries at time point ti, at the start of the step from it, in order (see `ss.solvers.numba.compartmental.apply_shifts()`): each moves some of the people in each group to another,
        or (a move between states, or a cure) into another state; returns the compartments after them, and the flows they are counted in (those cured)
        """
        jnp = jax().numpy
        landed = []
        held = jnp.zeros((X['sh_keep'].shape[1], *y.shape)) # The people reached, or left out, that later deliveries follow
        for k in range(X['sh_due'].shape[0]):
            offered = y*X['sh_all'][k] + jnp.tensordot(X['sh_src'][k], held, axes=1) # To everyone, or to those of an earlier one
            reached = offered*X['sh_sel'][k]*X['sh_due'][k, ti]
            cov = X['sh_cov'][k]*X['sh_mult'][X['sh_row'][k, ti].astype(int)]
            a = reached*cov
            b = reached - a
            total, cap = a.sum(), X['sh_cap'][k, ti]
            over = total > cap
            a = a*jnp.where(over, jnp.where(over, cap, 1.0)/jnp.where(over, total, 1.0), 1.0) # Held to the capacity; the rest stay (see ss.solvers.numba.compartmental.serve())
            m = a*(1 - X['sh_take'][k]) # Of those reached, those not protected by an all-or-nothing product, or not cured
            a = a - m
            moves = X['sh_moves'][k] # 1 for a move between states, whose people land in the state's compartments (sh_land)
            landed.append(moves*(a.sum(axis=0) @ X['sh_to'][k]))
            stay, left = a @ X['sh_to'][k], b @ X['sh_rest'][k]
            missed = m @ X['sh_miss'][k]
            y = y - reached + (reached*cov - a - m) + (1 - moves)*stay + X['sh_land'][k]*landed[-1] + left + missed
            held = held + X['sh_keep'][k][:, None, None]*(stay + missed) + X['sh_left'][k][:, None, None]*left
        return y, X['sh_credit'] @ jnp.stack(landed) if landed else 0.0

    def prepare(self, X):
        """
        The numbers of a run, with what is worked out from them once a run: the time fraction as a matrix from place to
        place, if it is dense (a product with it is much faster in XLA than adding into an array at indices: 4x for 50
        places), and its transpose (since XLA transposes a matrix that is an input again at every step: 10x slower for 260 places)
        """
        if not self.dense_frac:
            return X
        p = self.p
        zeros = jax().numpy.zeros((p.n_places, p.n_places))
        return dict(X, sh_mat=zeros.at[p.sh_pair[1], p.sh_pair[0]].add(X['sh_val']), sh_mat_t=zeros.at[p.sh_pair[0], p.sh_pair[1]].add(X['sh_val']))

    def function(self, clamp=False):
        """
        The run, as a function of a dict of its numbers (see `capture()`): returns the compartments after the last step, at the start of each step, the flows over each step, and the most substeps a step needed
        (or given a `count` of substeps to take in every step, the largest error of one: see `stepper()`)

        Args:
            clamp (bool): see `stepper()`
        """
        jx = jax()
        jnp = jx.numpy

        def run(X, count=None):
            X = self.prepare(X)
            step = self.stepper(X, clamp, count)
            steps = self.npts # One from each time point
            rows = {name:X[name][:steps] for name in table_fields if X[name].shape[0] > 1} # Each step's row of the tables that vary in time, given to it by the scan, rather than read from the whole table at each step (which reverse mode turns into adding into a table as large at every step)
            def body(carry, xs):
                y, held = carry
                ti, step_rows = xs
                y_start = y
                y, cured = self.deliver(y, X, ti)
                y_end, flows, n, held = step(y, ti, step_rows, held)
                flows = flows + cured
                return (y_end, held), (y_start, flows, n)
            latches = self.p.args[self.p.ops == ss.solvers.numba.compartmental.LATCH] # The row of each
            init = (X['y'], jnp.zeros((latches.max() + 1 if len(latches) else 0, self.ng))) # Every latch is off at the start
            (y_end, _), (stocks, flows, n) = checkpointed(body, init, (jnp.arange(steps), rows), steps, self.fixed and self.checkpoint(X)) # Step ti goes from time point ti to ti+1, with the values at the start of it; the compartments at each time point are those at the start of its step, as the kernels record them
            if count is not None: # The error of a substep, relative to the most people in each compartment, since one that has only started to fill has few to be wrong about
                n = n.max(axis=0)/(stocks.max(axis=0) + 1e-9*X['y'].sum())
            return y_end, stocks, flows, jnp.max(n)

        return run

    def checkpoint(self, X):
        """ Whether a run differentiated in reverse mode keeps the state at only about √T of its T steps (see `checkpointed()`): if what reverse mode would otherwise keep (the compartments at each substep and stage) is large """
        kept = self.npts*self.n_max*4*np.size(X['y'])*8
        return kept > checkpoint_bytes

    def get(self, kind='run'):
        """ The compiled run: 'run' for one, 'many' for a batch, 'jvp' for its derivative along a batch of directions """
        if kind not in self.compiled:
            self.compiled[kind] = compile_run(self.function(), kind)
        return self.compiled[kind]


most_written = 100 # The most flows, and groups, that a run writes out one by one (see Run.derivs_written())
checkpoint_bytes = 200e6 # What reverse mode may keep of a run before it is checkpointed (see Run.checkpoint())


def checkpointed(body, init, xs, steps, checkpoint):
    """
    `jax.lax.scan(body, init, xs)` over `steps` steps; with `checkpoint`, as about √T outer steps of √T inner steps each, with only the
    state at the start of each outer step kept for reverse mode (the inner steps are taken again), so that its memory grows as the
    square root of the run's length, at the cost of a second forward pass (as Jaxley's `nested_checkpoint_scan()` does). The steps
    past the end that make the inner steps whole (given a time `ti >= steps`) change nothing.
    """
    jx = jax()
    jnp = jx.numpy
    if not checkpoint:
        return jx.lax.scan(body, init, xs)
    inner = int(np.ceil(np.sqrt(steps)))
    outer = int(np.ceil(steps/inner))
    pad = outer*inner - steps
    def split(v, first=False):
        v = jnp.concatenate([v, steps + jnp.arange(pad)]) if first else jnp.concatenate([v, jnp.repeat(v[-1:], pad, axis=0)]) # The time past the end, and the last rows again
        return v.reshape((outer, inner) + v.shape[1:])
    def masked(y, xs):
        y_end, out = body(y, xs)
        return jx.tree_util.tree_map(lambda a, b: jnp.where(xs[0] < steps, a, b), y_end, y), out
    ti, rows = xs
    xs = (split(ti, first=True), jx.tree_util.tree_map(split, rows))
    y_end, outs = jx.lax.scan(jx.checkpoint(lambda y, xs: jx.lax.scan(masked, y, xs)), init, xs)
    return y_end, jx.tree_util.tree_map(lambda v: v.reshape((outer*inner,) + v.shape[2:])[:steps], outs)


def compile_run(run, kind):
    """ A run compiled for one use: 'run' for one, 'many' for a batch, 'jvp' for its derivative along a batch of directions """
    jx = jax()
    if kind == 'run':
        func = jx.jit(run)
    elif kind == 'many':
        func = jx.jit(jx.vmap(run))
    else:
        func = jx.jit(lambda X, dX: jx.vmap(lambda d: jx.jvp(run, (X,), (d,))[1][:3])(dX)) # The substeps a step needs have no derivative
    return ss.solvers.backends.timed_first_call(func, dict(run='the run', many='the runs', jvp='the gradient')[kind], 'JAX', 0.2, 5) # Compiled at its first call


class JointRun(sc.prettyobj):
    """
    The diseases of joint states, run together by the joint states' program (see `ss.solvers.JointStates`)

    Called with a tuple of the numbers of each disease's run: they are put together into the numbers of the
    program (`ss.solvers.JointStates.numbers()`), which is run as any other, and its output is split between the diseases
    again. Returns what `Run.function()` does, with a tuple over the diseases for each of the first three.

    Args:
        joint (`ss.solvers.JointStates`): the joint states
        run (Run): the run of its program
    """
    def __init__(self, joint, run):
        self.joint = joint
        self.run = run
        self.npts = run.npts
        self.n_sub = run.n_sub
        self.compiled = dict()
        return

    @property
    def n_max(self):
        return self.run.n_max

    @n_max.setter
    def n_max(self, value):
        self.run.n_max = value
        return

    @property
    def fixed(self):
        """ Whether the run of the program takes a fixed number of substeps, for reverse mode (see `Run`) """
        return self.run.fixed

    @fixed.setter
    def fixed(self, value):
        self.run.fixed = value
        return

    def function(self, clamp=False):
        jnp = jax().numpy
        inner = self.run.function(clamp)

        def run(Xs, count=None): # The joint states are looked up when traced, so a run shared by the sims of a model keeps only the latest one's (see `joint_runner()`)
            y_end, stocks, flows, n = inner(self.joint.numbers(list(Xs), xp=jnp), count)
            parts = [self.joint.split(k, y_end, stocks, flows, xp=jnp) for k in range(len(Xs))]
            return tuple(part[0] for part in parts), tuple(part[1] for part in parts), tuple(part[2] for part in parts), n

        return run

    get = Run.get


def capture(engine, compact=True):
    """
    The numbers in an engine's run, as it is set up now (with its current parameter values), as an `sc.obj` with `program`, `how` (how to run it: dt, npts, solver, n_sub), and `X` (the numbers)

    Args:
        compact (bool): keep a table that is the same for every group once for all of them, rather than for each (as the kernels take it)
    """
    xp = engine.xp # JAX's, while traced (see traced())
    args, tables = engine.run_args()
    y, program, dt, npts, solver, n_sub = args
    X = numbers_in(program, xp)
    X.update({name:xp.array(table if grouped or not compact else table[:, :, :1], dtype=float) for name,table,grouped in zip(table_fields, tables, engine.tables_by_group)})
    X['y'] = xp.array(y, dtype=float)
    sh = engine.shifts # The deliveries, with where each group's people go as matrices
    onehot = lambda to: np.eye(engine.n_groups)[to] if len(to) else np.zeros((0, engine.n_groups, engine.n_groups))
    which = lambda keys: (keys[:, None] == np.arange(len(engine.held))[None, :]).astype(float) # As deliveries by the people kept
    X.update(sh_mult=sh.mult, sh_row=sh.row.astype(float), sh_src=which(sh.src), sh_all=(sh.src < 0).astype(float), sh_keep=which(sh.keep), sh_left=which(sh.left))
    X.update(sh_due=sh.due.astype(float), sh_sel=sh.sel, sh_cov=sh.cov, sh_to=onehot(sh.to), sh_rest=onehot(sh.rest), sh_take=sh.take, sh_miss=onehot(sh.miss), sh_land=sh.land, sh_moves=(sh.land.sum(axis=(1, 2)) > 0).astype(float),
             sh_cap=sh.cap, sh_credit=(sh.credit[None, :] == np.arange(program.n_trans + program.n_movers)[:, None]).astype(float)) # The flow each delivery's cures are counted in, as flows by deliveries
    return sc.obj(program=program, how=(dt, npts, solver, n_sub), X=X)


def is_jax(val):
    """ Whether a value is a JAX array, e.g. a parameter's value while the model is traced as a function of it (see `traced()`) """
    return type(val).__module__.startswith(('jax', 'jaxlib'))


@contextlib.contextmanager
def tracing(engines, set_pars, x, x0):
    """
    Restart the sim with the parameter values x, a JAX array, so that the model's own code, and any function of the user's in it, works out the
    numbers in the run from them, traced by JAX (see `ss.solvers.Engine.xp`); afterwards, the engines are put back as they were, and the sim
    restarted with the values x0
    """
    saved = [dict(engine.__dict__) for engine in engines]
    for engine in engines:
        engine.xp = jax().numpy
    try:
        set_pars(x)
        yield
    except (TypeError, jax().errors.ConcretizationTypeError, jax().errors.TracerArrayConversionError) as E: # A function of the user's that JAX can't trace
        where = user_frame(E)
        if where is None or (isinstance(E, TypeError) and 'Tracer' not in str(E)): # Starsim's own, or not a tracing error
            raise
        raise ss.CapabilityError(f'{where} uses the value of a parameter in a way that JAX can\'t follow (e.g. float(), a NumPy function, or an if on its value), so it can\'t be compiled with the model; '
                                 f'write it with arithmetic on the parameter and jax.numpy (e.g. jnp.sqrt(), jnp.where() for an if), or give it as an expression of parameters (e.g. 0.9*(1 - np.exp(-k*budget)))') from E
    finally:
        for engine,kept in zip(engines, saved):
            engine.__dict__.clear()
            engine.__dict__.update(kept)
        set_pars(x0)
    return


def user_frame(E):
    """ Where in the user's own code (not Starsim's or a package's) an error was raised, as 'name() at file:line'; None if nowhere """
    own = os.path.dirname(ss.__file__)
    frames = [f for f in traceback.extract_tb(E.__traceback__) if not f.filename.startswith(own) and 'site-packages' not in f.filename and not f.filename.startswith(os.path.dirname(os.__file__))]
    if not frames:
        return None
    f = frames[-1]
    name = 'a function' if f.name == '<lambda>' else f'{f.name}()'
    return f'{name} at {os.path.basename(f.filename)}:{f.lineno}'


def numbers(engine):
    """ The numbers in an engine's run, as `capture()` gives them, with those its equilibrium is solved from (see `Equilibrium.capture()`) """
    c = capture(engine)
    if engine.graph.equilibrium:
        c.X.update(Equilibrium.capture(engine, c.X))
    return c


runs = {} # The runs made in this session, by what they depend on apart from the numbers in them (see `Run.key()`), so a new sim of the same model is not traced and compiled again


def runner(engine, program, how):
    """ The engine's `Run`, made again only if how its flows are put together has changed, and shared with any other engine whose flows are put together the same way """
    kept = engine.jax_run
    if kept is not None and kept.program is program and kept.how == how: # The same program: nothing can have changed
        return kept.run
    key = Run.key(program, *how)
    if key not in runs:
        runs[key] = Run(program, *how, n_max=kept.run.n_max if kept is not None else 4)
    engine.jax_run = sc.obj(program=program, how=how, run=runs[key]) # The engine's run in JAX, and what it was made for
    return runs[key]


def joint_runner(joint, captured, n_max=None):
    """ The `JointRun` of joint states, from the program and how to run each of its engines; made again only if how the program's flows, or the engines' within it, are put together has changed (or, with `n_max`, always), and shared with any other joint states put together the same way, as `runner()` does """
    programs = [program for program,how in captured]
    if joint.program is None or joint.built != [id(p) for p in programs]:
        joint.build(programs)
    how = captured[0][1][:4]
    if n_max is not None:
        return JointRun(joint, Run(joint.program, *how, n_max=n_max))
    key = (Run.key(joint.program, *how),) + tuple(Run.key(program, *eng_how) for program,eng_how in captured) # The engines' programs fix where each one's numbers go in the joint states'
    if key not in runs:
        runs[key] = JointRun(joint, Run(joint.program, *how, n_max=4))
    runs[key].joint = joint # Put together the same way, so the same run; the numbers are gathered from these joint states (and an earlier sim's is not kept)
    return runs[key]


def units(sim):
    """ The declared modules that are run together, by their positions in `sim.declared`: the diseases of each set of joint states (in the order they step), and each other one on its own """
    names = [mod.name for mod in sim.declared]
    out = [[names.index(name) for name in joint.names] for joint in sim.joint_states]
    crossed = {j for unit in out for j in unit}
    out += [[j] for j in range(len(names)) if j not in crossed]
    return out


def of_unit(unit, values):
    """ What a unit (see `units()`) is run with, from a value for each engine: its engine's, or a tuple of its engines' """
    return values[unit[0]] if len(unit) == 1 else tuple(values[j] for j in unit)


def shifted(x, k, h):
    """ A copy of the values x, with value k moved by h: the points of a central difference (see `difference()`), and the corners of the bounds """
    x = x.copy()
    x[k] += h
    return x


def run_joint(joint):
    """ Take a whole run of the diseases of joint states in JAX: returns, for each, what `ss.solvers.numba.compartmental.run()` does """
    captured = [capture(engine) for engine in joint.engines]
    run = joint_runner(joint, [(c.program, c.how) for c in captured])
    ys, stocks, flows, n = call(run, 'run', tuple(c.X for c in captured))
    return [(np.asarray(ys[k]), np.asarray(stocks[k]), np.asarray(flows[k]), 0.0) for k in range(len(captured))]


def call(run, kind, *args):
    """ Call a compiled run, taking it again with more substeps if a step needed more than it allowed """
    jx = jax()
    with jx.enable_x64(True):
        while True:
            out = run.get(kind)(*args)
            if kind == 'jvp' or run.n_sub:
                return out
            need = int(np.max(out[3]))
            if need <= run.n_max:
                return out
            run.n_max = int(2**np.ceil(np.log2(need))) # Rounded up, so that it is compiled again only a few times
            run.compiled.clear()


def run(engine):
    """ Take a whole run of an engine in JAX: returns what `ss.solvers.numba.compartmental.run()` does """
    c = capture(engine)
    y, stocks, flows, n = call(runner(engine, c.program, c.how), 'run', c.X)
    return np.asarray(y), np.asarray(stocks), np.asarray(flows), 0.0


#%% Many runs, and gradients

def stack(Xs):
    """ The numbers of several runs (each `capture()`'s `X`) as one batch, stacked along a new first axis, for `outputs()` to take them in one call """
    return {key:np.stack([X[key] for X in Xs]) for key in Xs[0]}


def check_same(programs):
    """ Runs can only be taken together if their flows are put together in the same way """
    first, how = programs[0]
    if all(h == how and all(getattr(p, name) is getattr(first, name) for name in static_fields(first)) for p,h in programs): # The same arrays, so nothing to compare
        return
    keys = {Run.key(program, *how) for program,how in programs}
    if len(keys) > 1:
        errormsg = 'The parameter values change how the model is laid out (e.g. the number of stages of a dwell time), so the runs cannot be taken together'
        raise ValueError(errormsg)
    return


def outputs(sim, Xs, kind='run', dX=None):
    """ Take the runs of each engine: Xs is, for each engine, what `capture()` gives (a list of them, for kind='many') """
    out = [None]*len(sim.declared)
    for unit in units(sim):
        if kind == 'many':
            programs = [[(c.program, c.how) for c in Xs[j]] for j in unit]
            for progs in programs:
                check_same(progs)
            args = [tuple(stack([c.X for c in Xs[j]]) for j in unit)]
        else:
            programs = [[(Xs[j].program, Xs[j].how)] for j in unit]
            args = [tuple(Xs[j].X for j in unit)] + ([tuple(stack(dX[j]) for j in unit)] if kind == 'jvp' else [])
        if len(unit) == 1:
            run = runner(sim.declared[unit[0]].engine, *programs[0][0])
            out[unit[0]] = [np.asarray(v) for v in call(run, kind, *[arg[0] for arg in args])]
        else:
            joint = sim.declared[unit[0]].engine.joint
            res = call(joint_runner(joint, [progs[0] for progs in programs]), kind, *args)
            for k,j in enumerate(unit):
                out[j] = [np.asarray(v[k]) for v in res[:3]] + [np.asarray(v) for v in res[3:]]
    return out


def give(sim, outs, shift=None):
    """ Give each engine the output of its run, so that `sim.run()` uses it instead of running the kernels (see `ss.solvers.Compartmental.run_all()`) """
    for j,mod in enumerate(sim.declared):
        y, stocks, flows = outs[j][:3]
        if shift is not None:
            dy, dstocks, dflows = shift[j]
            y, stocks, flows = y + dy, stocks + dstocks, flows + dflows
        mod.engine.given = (y, stocks, flows, 0.0)
    return


def run_sets(sim, par_sets):
    """
    Run a sim with many sets of parameter values, taking the runs in one call to JAX

    Each set is a dict of values by name, as for `sim.restart(pars=...)`. Only for a
    sim that `ss.solvers.why_not(sim, 'jax')` allows: an ODE that the kernels run from start to finish.

    Args:
        sim (`ss.Sim`): an initialized sim
        par_sets (list): the values of each run

    Returns, for each declared module, its results over the runs, as `ss.solvers.Compartmental.run_many()` does.
    """
    mods = sim.declared
    captured = [[] for mod in mods]
    for pars in par_sets:
        sim.restart(pars=pars)
        for j,mod in enumerate(mods):
            captured[j].append(capture(mod.engine))
    outs = outputs(sim, captured, kind='many')
    base = sim._par_values
    results = sc.obj()
    for j,mod in enumerate(mods): # The number in each state, by group
        engine = mod.engine
        states = list(engine.graph.states)
        member = np.array([[comp.state.name == name for comp in engine.comps] for name in states], dtype=float)
        stocks = np.einsum('rtcg,sc->rtsg', outs[j][1], member)
        flows = outs[j][2]
        npts = engine.mod.t.npts
        nbytes = len(par_sets)*npts*(stocks.shape[2] + flows.shape[2])*engine.n_groups*8
        keep_groups = bool(sim.groups.strats) and nbytes <= engine.max_bytes # As in run_many()
        if not keep_groups:
            stocks, flows = stocks.sum(axis=-1, keepdims=True), flows.sum(axis=-1, keepdims=True)
        runs = []
        for i,pars in enumerate(par_sets): # Results worked out from the values of the parameters in each run (an outcome can depend on them)
            sim._par_values = sc.mergedicts(base, pars)
            ss.solvers.set_par_values(sim)
            engine.cache.clear()
            runs.append(engine.collect(stocks[i:i+1], flows[i:i+1]))
        results[mod.name] = concat_runs(runs)
    sim._par_values = base
    ss.solvers.set_par_values(sim)
    return results


def concat_runs(runs):
    """ The results of several runs (each what `engine.collect()` gives) joined along the runs; the values by group, if kept, are at every time point """
    out = sc.obj()
    for key in runs[0]:
        if key == 'group_ti':
            continue
        elif key in ['groups', 'denoms']: # By result
            out[key] = sc.obj({k:np.concatenate([run[key][k] for run in runs]) for k in runs[0][key]})
        elif key == 'parts': # A ratio's numerator and denominator, by result
            out[key] = sc.obj({k:[np.concatenate([run[key][k][i] for run in runs]) for i in range(2)] for k in runs[0][key]})
        else:
            out[key] = np.concatenate([run[key] for run in runs])
    out.group_ti = None
    return out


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


def find_pars(sim, names=None, several=False):
    """
    The parameters named (by name, or 'module.name' where needed), or every one that has bounds: an `sc.obj` of them by name

    Args:
        several (bool): whether a parameter may have several values (a value for each level, an array, or a time series), and a name may be of one of them ("beta[a]"); see `entries()`
    """
    wanted = None if names is None else [base_name(name) if several else name for name in names]
    out = declared_pars(sim, lambda mod, name, p: (wanted is None and p.bounds is not None) or (wanted is not None and (name in wanted or f'{mod.name}.{name}' in wanted)))
    missing = [name for name in sc.tolist(wanted) if not any(name == key or key.endswith(f'.{name}') or name.endswith(f'.{key}') for key in out)] if wanted is not None else [] # By name, or 'module.name'
    if missing or not out:
        options = [f'{mod.name}.{k}' for mod in sim.declared for k in mod.graph.pars]
        what = f'no parameter named {sc.strjoin(missing)}' if missing else 'no parameter with bounds'
        errormsg = f'Found {what}; parameters are {sc.strjoin(options)}'
        raise ValueError(errormsg)
    for key,p in out.items():
        val = p.raw.value if isinstance(p.raw, ss.TimePar) else p.raw
        if not (sc.isnumber(val) or (several and isinstance(val, (ss.by, np.ndarray, ss.timeseries)))):
            what = 'a number, a value for each level (ss.by), an array, or a time series' if several else 'a single number'
            errormsg = f'Only a parameter that is {what} can be differentiated with respect to, not "{key}" ({p.raw})'
            raise ValueError(errormsg)
    return out


def declared_pars(sim, keep):
    """ The parameters of the declared modules that `keep(mod, name, par)` selects, by name (see `par_key()`); a parameter shared by several modules is taken once """
    out = sc.obj()
    for mod in sim.declared:
        for name,p in mod.graph.pars.items():
            if keep(mod, name, p) and not any(p is q for q in out.values()):
                out[par_key(sim, mod, name)] = p
    return out


def par_key(sim, mod, name):
    """ The name of a declared module's parameter: by its name, or as 'module.name' if other modules have other parameters of that name """
    same = [m.graph.pars[name] for m in sim.declared if name in m.graph.pars]
    return name if all(q is same[0] for q in same) else f'{mod.name}.{name}'


def base_name(name):
    """ The name of the parameter that an entry of one with several values is of ("beta" for "beta[a]") """
    return name.rpartition('[')[0] if name.endswith(']') else name


def entries(sim, names=None):
    """
    The parameters named, or every one that has bounds (see `find_pars()`), with each that has several values as an entry for
    each value, named as a fit names them (see `ss.fitting.expand()`)

    Returns the entries by name; the setter of `gradient()` (a function of an array of values that restarts the sim with them);
    the values now; and the lowest and highest value of each (the value now, for one without bounds)
    """
    import starsim.internals.fitting # For the entries of a parameter with several values
    found, levels, elements = ss.fitting.expand(sim, find_pars(sim, names, several=True))
    if names is not None: # Only the values named, of a parameter with several ("beta[a]")
        named = lambda key: any(m in [key, base_name(key)] or key.endswith(f'.{m}') or base_name(key).endswith(f'.{m}') for n in names for m in [n, n.split('.', 1)[-1]]) # 'sir.beta' is 'beta' when one module has it (find_pars() has chosen the module)
        found = sc.obj({key:p for key,p in found.items() if named(key)})
    if not found: # E.g. a value for each combination of levels, which expand() leaves out
        raise ss.CapabilityError(f'found no parameter to take the gradient of{" among " + sc.strjoin(names) if names else ""}; for a value for each combination of levels, take a difference by hand, e.g. sim.restart(pars={{"beta[0-14,lo]": v}})')
    raws = [ss.fitting.entry(name, p, levels, elements) for name,p in found.items()]
    x0, types = ss.fitting.start_values(raws)
    bounds = np.array([[elements[name].low, elements[name].high] if name in elements else [ss.fitting.bound_value(b, raw) for b in p.bounds] if p.bounds is not None else [x, x] for name,p,raw,x in zip(found.keys(), found.values(), raws, x0)], dtype=float).T
    keys = list(found.keys())
    pars = sim._par_values

    def set_pars(x):
        sim.restart(pars=sc.mergedicts(pars, ss.fitting.to_pars(keys, found, x, types, elements)))

    return found, set_pars, x0, bounds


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


#%% The log-density in JAX

class Unsupported(Exception):
    """
    Something in the model that the log-density in JAX does not cover yet

    It exists so that the reason can be given to the user rather than a JAX error.

    Args:
        why (str): what is not covered
        pars (list): the names of the fitted parameters it is because of, if it is (without which the rest is covered)
    """
    def __init__(self, why, pars=None):
        super().__init__(why)
        self.pars = pars or []
        return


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


class Equilibrium(sc.prettyobj):
    """
    The compartments at a model's equilibrium, where a run with `init='equilibrium'` starts, as a function in JAX of the numbers in the run

    The same method as `ss.solvers.Compartmental.equilibrium()`, which explains it, with exact derivatives in place of finite differences. The
    equilibrium can be differentiated, in forward or reverse mode, though the loop that finds it can't: its last step is Newton's
    method from where the loop ended, which does not move it but does have its derivatives. NaN if there is no stable equilibrium.

    Args:
        engine (`ss.solvers.Compartmental`): the engine, initialized
        run (`Run`): its run, for the rates and the rate of change
    """
    def __init__(self, engine, run):
        self.run = run
        self.shape = engine.seed_y.shape
        with engine.program_at():
            labels = engine.components()
        people = np.zeros(self.shape[0], dtype=bool)
        people[engine.people_comps] = True
        self.people = people
        self.labels = labels
        self.lab = np.broadcast_to(labels, self.shape).ravel()
        self.member = ((labels[None, None, :] == np.arange(labels.max() + 1)[:, None, None]) & people[None, :, None]).reshape(labels.max() + 1, -1).astype(float) # The people's compartments of each set of groups that people move between
        self.kept = engine.kept_sizes() # The groups whose sizes are put back
        self.rows = np.argmax(self.member*np.maximum(engine.seed_y, 0).ravel(), axis=1) # The equation of each set replaced by its total
        return

    @staticmethod
    def capture(engine, X):
        """ The numbers it is worked out from, as `capture()` takes those of the run `X`: the compartments it is solved for from, and the program's values at the start of the first step (those of the run are at its middle) """
        xp = engine.xp
        with engine.program_at():
            p = engine.program
            out = {f'start_{name}':xp.array(getattr(p, name), dtype=float)[None] for name in table_fields} # As tables with a single row
            if engine.checking and any(not np.array_equal(val, X[name]) for name,val in numbers_in(p).items()):
                raise Unsupported('a start at the equilibrium of a model whose movement, or fractions, vary in time')
        return dict(out, start_y=xp.array(engine.seed_y, dtype=float))

    def __call__(self, X):
        jx = jax()
        jnp, lax = jx.numpy, jx.lax
        n = self.lab.size
        eye = jnp.eye(n)
        run, member, lab, rows = self.run, self.member, self.lab, self.rows

        def setup(X):
            """ The rate of change of the shares (each set's people summing to 1) as a function of them, and the size of the set each is a share of """
            X = run.prepare(X)
            vals = [X[f'start_{name}'][0] for name in table_fields] + [X]
            X = run.moving(X, vals[2])
            latch = (jnp.zeros((n, run.ng)), None) # Every latch is off at the start
            scale = (member @ X['start_y'].ravel())[lab]
            def F(u):
                ys = (u*scale).reshape(self.shape)
                dz = run.derivs(ys, run.rates(ys, vals, latch), X, 0.0, written=n <= 30)[0].ravel()/scale
                return dz - ((member @ dz)/(member @ u))[lab]*u
            return F, scale

        def newton(F, J, u, h):
            """ The change in u over an implicit Euler step of length h (Newton's method, if it is long), each set's people kept """
            return jnp.linalg.solve((eye/h - J).at[rows].set(member), F(u).at[rows].set(1 - member @ u))

        held = {key:lax.stop_gradient(val) for key,val in X.items()}
        F, scale = setup(held)
        jac = jx.jacfwd(F)
        exact = lambda J: jnp.max(jnp.linalg.eigvals(J).real)

        def estimate(J, m=8):
            """ The fastest growth, by Arnoldi's method, as `ss.solvers.Compartmental.growth()`, which is faster for a larger matrix """
            above = 0.02*fastest
            lu = jx.scipy.linalg.lu_factor(above*eye - J)
            Q, H = jnp.zeros((m + 1, n)).at[0].set(1/np.sqrt(n)), jnp.zeros((m + 1, m))
            def grow(j, carry):
                Q, H = carry
                w = jx.scipy.linalg.lu_solve(lu, Q[j])
                for _ in range(2):
                    along = Q @ w # Those not found yet are 0
                    w = w - along @ Q
                    H = H.at[:, j].add(along)
                size = jnp.linalg.norm(w)
                more = size > 1e-12
                return Q.at[j+1].set(jnp.where(more, w/jnp.where(more, size, 1.0), 0.0)), H.at[j+1, j].set(jnp.where(more, size, 0.0))
            Q, H = lax.fori_loop(0, m, grow, (Q, H))
            vals = jnp.linalg.eigvals(H[:m, :m])
            none = jnp.abs(vals) < 1e-12 # A direction that isn't there
            return jnp.max(jnp.where(none, -jnp.inf, (above - 1/jnp.where(none, 1.0, vals)).real))

        growth = exact if n <= 30 else estimate
        level = 1e-9 if n <= 30 else 1e-7 # As ss.solvers.Compartmental.equilibrium()
        u0 = held['start_y'].ravel()/scale
        J0 = jac(u0)
        fastest = jnp.maximum(jnp.max(jnp.abs(jnp.diag(J0))), 1e-12)

        def step(carry):
            it, tries, settled, found, u, h, J = carry # J is the derivatives at u, carried, since each place they are worked out is compiled apart
            rate = lax.switch(jnp.where(found, 2, jnp.where(settled < 2, 1, 0)), [lambda J: 0.0, growth, exact], J)
            stable = found & (rate <= 1e-6*fastest)
            def off(u): # Off an unstable equilibrium, the way it is unstable (by inverse iteration), and again
                v = jnp.ones(n)
                for _ in range(3):
                    v = jnp.linalg.solve((1.001*rate + 1e-9*fastest)*eye - J, v)
                    v = v/jnp.max(jnp.abs(v))
                return u + 1e-3*jnp.abs(v)
            away = found & ~stable
            h = jnp.where(found, 0.1/fastest, h)
            tries = tries + away
            settled = jnp.where(found, 0, settled)
            growing = ~found & (settled < 2) & (rate > level*fastest)
            h = jnp.where(growing, jnp.minimum(h, 0.5/jnp.where(growing, rate, 1.0)), h)
            settled = jnp.where(growing, 0, settled + (it > 0))
            du = newton(F, J, u, h)
            falling = (du < 0) & (u > 0)
            frac = jnp.min(jnp.where(falling, 0.9*u/jnp.where(falling, -du, 1.0), 1.0))
            whole = frac >= 1
            v = u + jnp.minimum(frac, 1.0)*du
            v = jnp.where(v < 1e-15, 0.0, v)
            done = whole & (h*fastest >= 1e6) & jnp.all(jnp.abs(du) <= 1e-10*jnp.abs(v) + 1e-14)
            h = jnp.where(whole, jnp.minimum(h*jnp.where(settled >= 2, 1000.0, 10.0), 1e12/fastest), h/2)
            u = lax.cond(away, off, lambda u: jnp.where(stable, u, v), u)
            return it + 1, jnp.where(stable, -1, tries), settled, done & ~away, u, h, jac(u)

        _, tries, _, _, u, _, J = lax.while_loop(lambda c: (c[0] < 600) & (c[1] >= 0) & (c[1] < 3), step, (0, 0, 0, False, u0, 0.1/fastest, J0)) # Tries is -1 once it is found, and stable
        F, scale = setup(X)
        u = u + newton(F, J, u, 1e8/fastest) # Not infinite, for a model with a line of equilibria (e.g. of strains that are the same)
        y = (jnp.where(tries < 0, u, jnp.nan)*scale).reshape(self.shape)
        have, want = [jx.ops.segment_sum(vals[self.people].sum(axis=0), self.kept, num_segments=run.ng)[self.kept] for vals in [y, X['start_y']]] # Each group's size is put back as it started
        return jnp.maximum(y*ratio(want, have), 0.0)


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
        import starsim.internals.fitting # For its likelihoods and priors, which are worked out here in JAX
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
        """ As `ss.fitting.logpdf()`, in JAX, with the fitted parameters of the likelihood at their values in x """
        def par(val):
            i = self.index.get(id(val)) if isinstance(val, ss.par) else None
            return x[i] if i is not None else (val.raw if isinstance(val, ss.par) else val)
        return ss.fitting.logpdf(dist, observed, model, xp=jax().numpy, pars={key:par(val) for key,val in ss.fitting.lik_pars(dist).items()})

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
                    ss.note(f'ss.jit() keeps {sc.strjoin(E.pars)} at the value{"s" if len(E.pars) > 1 else ""} given, since it does not cover {E} yet')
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
            ss.note(f'ss.jit() leaves out the results {sc.strjoin([item.col for item in found if item not in kept])}, which it does not cover yet')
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
