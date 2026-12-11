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
import itertools
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['jax', 'Run', 'JointRun', 'run', 'run_sets', 'gradient', 'of_results', 'Density', 'LogDensity', 'Unsupported'] # Used as ss.internals.gradients (not imported into ss); these are the names documented

# The parts of the program that are numbers, and so can be differentiated (the rest says how the flows are put together)
diff_fields = ['inflow', 'contacts', 'mat', 'sh_val', 'tgt_w', 'crd_w', 'maps', 'mov_rate']
table_fields = ['fixed', 'mult', 'consts', 'rel_trans'] # As tables over the steps: see ss.solvers.Compartmental.tables()


def static_fields(program):
    """ The parts of the program that say how its flows are put together, rather than numbers: what decides whether a run can be reused (`Run.key()`) or taken with others (`check_same()`) """
    return [name for name in program._fields if name not in diff_fields + table_fields]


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
        errormsg = 'Gradients need JAX, which is not installed: use pip install "starsim[jax]". Fitting by methods without gradients works without it.'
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
            elif op >= kn.EXP:
                x = stack.pop()
                func = {kn.EXP:jnp.exp, kn.LOG:jnp.log, kn.SQRT:jnp.sqrt, kn.ABS:jnp.abs, kn.SIN:jnp.sin, kn.COS:jnp.cos}[op]
                stack.append(func(x))
            else:
                y = stack.pop()
                x = stack.pop()
                if   op == kn.ADD: stack.append(x + y)
                elif op == kn.SUB: stack.append(x - y)
                elif op == kn.MUL: stack.append(x * y)
                elif op == kn.DIV: stack.append(jnp.where(x == 0, 0.0, x/jnp.where(x == 0, 1.0, y))) # As in the kernels: nothing divided by anything is nothing
                elif op == kn.POW: stack.append(x ** y)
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

    def mover(self, ys, X, m):
        """ The compartments that mover m moves between groups, the groups each entry moves them to, and the rate at which they move, by entry """
        p = self.p
        ent = slice(p.mov_starts[1, m], p.mov_starts[1, m+1])
        frm, to = p.mov_pair[0, ent], p.mov_pair[1, ent]
        comps = p.mov_comps[p.mov_starts[0, m]:p.mov_starts[0, m+1]]
        return comps, frm, to, ys[comps][:, frm]*X['mov_rate'][ent]

    def derivs(self, ys, rates, X, h):
        """ The rate of change of each compartment, and of each transition and mover """
        jnp = jax().numpy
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

    def stepper(self, X, clamp=False):
        """
        One step of the run, as a function of the compartments at its start and its number: returns the compartments at its end, the flows over it, and the substeps it needed

        Args:
            X (dict): the numbers in the run (see `capture()`)
            clamp (bool): if True, a step takes at most `n_max` substeps, so that the run is the same function everywhere (for sampling, where it cannot be taken again with more)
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

        def vals(ti):
            return [rows[name] if name in rows else at(X[name], ti) for name in table_fields] + [X]

        def step(y, ti, step_rows=None, held=None):
            nonlocal rows, latch
            rows = step_rows or {} # The rows of the tables that vary in time for this step, if given (see function())
            if held is not None and len(held): # The latches, worked out at the start of the step, and held over it (see ss.solvers.numba.compartmental.LATCH)
                fresh = {}
                self.rates(y, vals(ti), (held, fresh))
                held = held.at[np.array(list(fresh))].set(jnp.stack(list(fresh.values())))
            latch = (held, None)
            due = y[self.cv_last] # The people due to leave each conveyor, at a constant rate over the step (see ss.solvers.numba.compartmental.convey())

            if len(self.cv_flow): # The people due to leave each conveyor leave at a constant rate over the step, as the inflow of its flow (whose last target is its last slot, with a fraction of -1), lowered so that the slot is empty at its end with its other exits (see ss.solvers.numba.compartmental.release_rates())
                x = self.cv_exits @ jnp.maximum(self.rates(y, vals(ti), latch), 0.0)*dt
                small = x < 1e-12
                frac = jnp.where(small, 1.0, jnp.where(small, 1.0, x)/jnp.expm1(jnp.where(small, 1.0, x)))
                Xs = dict(X, inflow=X['inflow'].at[self.cv_flow].set(due/dt*frac))
            else:
                Xs = X
            if self.n_sub:
                n = need = self.n_sub
            else: # Enough substeps that no compartment turns over by more than a quarter in one, nor grows by more than a quarter through its inflows (see ss.solvers.numba.compartmental.step())
                rates0 = self.rates(y, vals(ti), latch)
                fastest = jnp.max(rates0[self.leaves]) if len(self.leaves) else 0.0
                if len(self.p.mov_rate):
                    fastest = jnp.maximum(fastest, jnp.max(X['mov_rate']))
                dy0 = self.derivs(y, rates0, Xs, dt/jnp.maximum(jnp.ceil(fastest*dt/0.25), 1))[0]
                for m in range(self.p.n_movers): # Not through people moving in from other groups, which the movers' rates allow for already (see ss.solvers.numba.compartmental.step())
                    comps, frm, to, moved = self.mover(y, X, m)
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

            def derivs(ys, h=h):
                return self.derivs(ys, self.rates(ys, vals(ti), latch), Xs, h)

            def sub(s, carry):
                y, flows = carry
                dy1, df1 = derivs(y)
                if rk4:
                    dy2, df2 = derivs(y + h/2*dy1)
                    dy3, df3 = derivs(y + h/2*dy2)
                    dy4, df4 = derivs(y + h*dy3)
                    new_y = y + h/6*(dy1 + 2*dy2 + 2*dy3 + dy4)
                    new_f = flows + h/6*(df1 + 2*df2 + 2*df3 + df4)
                else:
                    new_y = y + h*dy1
                    new_f = flows + h*df1
                active = s < n
                return jnp.where(active, new_y, y), jnp.where(active, new_f, flows)

            def substeps(y):
                flows = jnp.zeros((self.nflows, self.ng))
                if self.n_sub: # A given number of substeps: written out, which XLA runs faster than a loop inside the loop over steps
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
                    count = jnp.where(fast, 1, n) if rk4 else n # A step by Dormand-Prince takes none of these: under vmap, both branches of the lax.cond() below are taken, so they would be worked out and thrown away
                    _, y_end, flows = lax.while_loop(lambda carry: carry[0] < count, body, (1, y, flows))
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
                        dy, df = derivs(ys, h)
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
                    h = h*jnp.where(worst == 0, 5.0, jnp.clip(0.9*jnp.where(worst == 0, 1.0, worst)**-0.2, 0.2, 5.0))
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

            if self.n_sub or not rk4:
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
        for k in range(X['sh_due'].shape[0]):
            reached = y*X['sh_sel'][k]*X['sh_due'][k, ti]
            a = reached*X['sh_cov'][k]
            b = reached - a
            total, cap = a.sum(), X['sh_cap'][k, ti]
            over = total > cap
            a = a*jnp.where(over, jnp.where(over, cap, 1.0)/jnp.where(over, total, 1.0), 1.0) # Held to the capacity; the rest stay (see ss.solvers.numba.compartmental.serve())
            m = a*(1 - X['sh_take'][k]) # Of those reached, those not protected by an all-or-nothing product, or not cured
            a = a - m
            moves = X['sh_moves'][k] # 1 for a move between states, whose people land in the state's compartments (sh_land)
            landed.append(moves*(a.sum(axis=0) @ X['sh_to'][k]))
            y = y - reached + (reached*X['sh_cov'][k] - a - m) + (1 - moves)*(a @ X['sh_to'][k]) + X['sh_land'][k]*landed[-1] + b @ X['sh_rest'][k] + m @ X['sh_miss'][k]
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

        Args:
            clamp (bool): see `stepper()`
        """
        jx = jax()
        jnp = jx.numpy

        def run(X):
            X = self.prepare(X)
            step = self.stepper(X, clamp)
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

        def run(Xs): # The joint states are looked up when traced, so a run shared by the sims of a model keeps only the latest one's (see `joint_runner()`)
            y_end, stocks, flows, n = inner(self.joint.numbers(list(Xs), xp=jnp))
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
    args, tables = engine.run_args()
    y, program, dt, npts, solver, n_sub = args
    X = {name:np.array(getattr(program, name), dtype=float) for name in diff_fields}
    X.update({name:np.array(table if grouped or not compact else table[:, :, :1], dtype=float) for name,table,grouped in zip(table_fields, tables, engine.tables_by_group)})
    X['y'] = np.array(y, dtype=float)
    sh = engine.shifts # The deliveries, with where each group's people go as matrices
    onehot = lambda to: np.eye(engine.n_groups)[to] if len(to) else np.zeros((0, engine.n_groups, engine.n_groups))
    X.update(sh_due=sh.due.astype(float), sh_sel=sh.sel, sh_cov=sh.cov, sh_to=onehot(sh.to), sh_rest=onehot(sh.rest), sh_take=sh.take, sh_miss=onehot(sh.miss), sh_land=sh.land, sh_moves=(sh.land.sum(axis=(1, 2)) > 0).astype(float),
             sh_cap=sh.cap, sh_credit=(sh.credit[None, :] == np.arange(program.n_trans + program.n_movers)[:, None]).astype(float)) # The flow each delivery's cures are counted in, as flows by deliveries
    return sc.obj(program=program, how=(dt, npts, solver, n_sub), X=X)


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
        errormsg = f'Gradients need a sim that runs in JAX, and this one cannot, since {why}'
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
    """
    pass


def several(p):
    """ Whether a parameter has several values, each fitted on its own (see `ss.fitting.expand()`) """
    return isinstance(p.raw, (ss.by, np.ndarray, ss.timeseries))


def fitted_index(names, fitted, mods, sim, external=None):
    """
    The position among the fitted parameters of each parameter object that stands for one (by id: the fitted parameter, and
    the parameter of a module's graph that its name gives), and the names of those that a modifier changes, which neither the
    log-density (`Density`) nor IF2 (`ss.fitting.Swarm`) covers. A parameter that belongs to a likelihood (`external`) stands for itself only.
    One with several values (a value for each level, an array, or a time series) stands for none: each of its values is one of the
    numbers that change linearly in the run (see `Density.init_program()`).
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


def time_value(raw, ctx, years, values=None):
    """ A value that varies in time (`ss.seasonal()` or `ss.timeseries()`), at each of the years, with the parameters inside it from ctx (as its series() works it out), or with the `values` of a time series fitted value by value """
    jnp = ctx.xp
    val = lambda v: ss.internals.expressions.evaluate(v, ctx) if isinstance(v, ss.internals.expressions.Expr) else ctx.engine.convert(v)
    if any(isinstance(ss.internals.parameters.const_value(v), ss.prob) for name in raw.fields for v in sc.tolist(getattr(raw, name))):
        raise Unsupported(f'a fitted parameter inside {raw}, which is a probability')
    if isinstance(raw, ss.seasonal):
        return val(raw.mean)*jnp.maximum(0.0, 1 + val(raw.amplitude)*jnp.cos(2*np.pi*(years - raw.peak_frac)/raw.period_years))
    elif isinstance(raw, ss.timeseries):
        _, i, j, w = raw.weights(years, ctx.engine.sim)
        vals = jnp.stack([jnp.asarray(val(v), dtype=float) for v in raw.values] if values is None else values)
        return vals[i]*(1 - w) + vals[j]*w
    raise Unsupported(f'a fitted parameter inside {raw}')


class Context(sc.prettyobj):
    """ What expressions are evaluated with in JAX: the fitted parameters as JAX values, the others as the engine has them, and (for results) the number in each state """
    def __init__(self, density, engine, x, n=None, series=False):
        self.density = density
        self.engine = engine
        self.x = x
        self.n = n
        self.series = series # Whether a value that varies in time is wanted at every row of the tables, rather than now
        self.xp = jax().numpy
        return

    def value(self, p):
        density = self.density
        i = density.index.get(id(p))
        if i is not None:
            return density.convert(i, self.x[i])
        levels = density.levels.get(id(p))
        if levels is not None: # A value for each level: each group's, from the value of its level
            if self.n is not None: # In a result, whose counts are summed over the groups
                raise Unsupported(f'a result that uses a parameter with a value for each level ({p.raw})')
            positions, M = levels
            return self.xp.stack(density.values(positions, self.x, self.engine)) @ M
        if self.n is not None and id(p) in density.arrays: # In a result, where its values are not among the numbers in the run
            raise Unsupported(f'a result that uses a parameter whose value is an array ({p.raw})')
        years = density.timed.get((id(self.engine), id(p)))
        if years is not None: # A value that varies in time with fitted parameters inside it, or fitted value by value: at every row of the tables, or at every step for a result
            positions = density.series_of.get(id(p))
            val = time_value(p.raw, self, years, values=None if positions is None else density.values(positions, self.x, self.engine))
            return val[:, None] if self.series else val
        kept = self.engine.series.get(id(p)) if self.series else None
        if kept is not None: # Rows by groups, as in the engine's tables
            return kept[1]
        return self.engine.value(p)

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

    The numbers in the run are worked out from the parameters in JAX: the values in the rates
    by evaluating the model's own expressions, and the rest (e.g. the compartments at the start)
    from the change in them as each parameter changes, which has to be linear (checked at the corners
    and the middle of the bounds when it is built). Then the run, the results that have data, and the
    likelihood and priors. If anything is not covered, `Unsupported` says what.

    Args:
        sim (`ss.Sim`): an initialized sim that `ss.solvers.why_not(sim, 'jax')` allows
        fitted (dict): the fitted parameters, by name
        x0 (array): their values to start from
        set_pars (func): restarts the sim with an array of values
        likelihood (dict): the likelihood of each data series, as for `ss.fitting.loglik()`
        weights (dict): a multiplier on each series' log-likelihood
        external (list): for each parameter, whether it belongs to a likelihood given at calibration time (rather than to the model)
        bounds (tuple): the lowest and highest value of each parameter, over which a step is allowed as many substeps as the run needs (default: each parameter's `bounds`)
    """
    def __init__(self, sim, fitted, x0, set_pars, likelihood=None, weights=None, external=None, bounds=None):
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
        self.priors = True # Whether the priors are included, or only the likelihood (as a best fit takes them, through its own penalty)
        self.mods = list(sim.declared)
        self.engines = [mod.engine for mod in self.mods]
        self.units = units(sim)
        self.index, modified = fitted_index(self.names, self.fitted, self.mods, sim, self.external)
        self.init_several()
        if modified:
            raise Unsupported(f'a modifier of the fitted parameter "{modified[0]}"')
        delays = [f'{mod.name}.{name}' for mod in self.mods for name,oc in mod.graph.outcomes.items() for p in [oc.delay, *ss.internals.graph.delay_pars(oc).values()] if isinstance(p, ss.par) and {p.name, f'{mod.name}.{p.name}'} & set(self.names)]
        if delays: # Its delay is a table of fractions by step (see ss.solvers.Engine.delay_kernel()), not a function of the value
            raise Unsupported(f'the fitted delay of the outcome "{delays[0]}"')
        self.init_program()
        self.init_outputs()
        for p,val in zip(self.fitted, self.x0): # A prior that is not covered says so now, not when the density is first traced
            ss.fitting.logprior(p, val, xp=jax().numpy)
        return

    def init_several(self):
        """
        For each parameter with several values (see `ss.fitting.expand()`), how its value is worked out from the fitted ones: a value
        for each level as each group's (`levels`, the matrix from the levels to the groups), and a time series by interpolating
        them (`series_of`), both exactly, as a parameter with one value is; an array (`arrays`) as the numbers in the run that change
        linearly with it. Also the value of each entry as the parameter holds it (`raws`), for `convert()`.
        """
        self.raws = [p.raw for p in self.fitted]
        self.levels, self.series_of, self.arrays = {}, {}, set()
        for name,p,ext in zip(self.names, self.fitted, self.external):
            if ext or not several(p) or id(p) in self.levels or id(p) in self.series_of or id(p) in self.arrays: # Each parameter once, by its first entry
                continue
            key = name.rpartition('[')[0]
            raw = p.raw
            if isinstance(raw, ss.by):
                labels, values = ss.fitting.vector_labels(self.sim, raw, key), sc.tolist(raw.values)
            elif isinstance(raw, ss.timeseries):
                labels, values = [str(t) for t in raw.times], raw.values
            else:
                self.arrays.add(id(p))
                continue
            positions = [(self.names.index(f'{key}[{label}]') if f'{key}[{label}]' in self.names else None, v) for label,v in zip(labels, values)] # Each value's position among the fitted ones (None if it is not fitted), and its value as given
            for i,v in positions:
                if i is not None:
                    self.raws[i] = v
            if isinstance(raw, ss.by):
                n = len(positions)
                M = np.array([ss.by(**{raw.dim:list(np.eye(n)[k])}).per_group(self.sim) for k in range(n)], dtype=float) # The levels by the groups: each group's value is the value of its level (or a mean of them)
                self.levels[id(p)] = (positions, M)
            else:
                self.series_of[id(p)] = positions
        return

    def values(self, positions, x, engine):
        """ The values of a parameter with several values, in the sim's unit: those fitted from x, the others as given """
        return [self.convert(i, x[i]) if i is not None else engine.convert(raw) for i,raw in positions]

    def convert(self, i, val):
        """ A fitted value as the engine uses it: in the sim's unit (see `convert_fitted()`) """
        raw = self.raws[i]
        if not (isinstance(raw, ss.TimePar) or self.external[i] or sc.isnumber(raw)):
            raise Unsupported(f'the fitted parameter "{self.names[i]}" is a {type(raw).__name__}')
        return convert_fitted(raw, val, self.sim.unit_base, jax().numpy)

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
        return [capture(engine) for engine in self.engines]

    def init_program(self):
        """ Work out which numbers in the run depend on which parameters, and how """
        captured = self.capture(self.x0)
        self.timed = {} # The values that vary in time with fitted parameters inside them (e.g. the mean and amplitude of ss.seasonal()), which are not linear in them, so are worked out in JAX, by engine and parameter: the year of each row of the tables
        for engine in self.engines:
            for p in engine.time_pars:
                if isinstance(p.raw, ss.internals.parameters.TimeValue) and (id(p) in self.series_of or any(id(q) in self.index for q in p.raw.pars)):
                    years = self.timed[(id(engine), id(p))] = engine.table_years(p.raw)
                    with jax().enable_x64(True):
                        same = np.allclose(np.asarray(Context(self, engine, self.x0, series=True).value(p)), engine.series[id(p)][1], rtol=1e-12, atol=0)
                    if not same:
                        raise Unsupported(f'how {p.raw} varies in time')
        self.programs = [c.program for c in captured]
        self.hows = [c.how for c in captured]
        self.X0 = [c.X for c in captured]
        keys = [Run.key(program, *how) for program,how in zip(self.programs, self.hows)]
        same_layout = lambda captured: all(Run.key(c.program, *c.how) == key for c,key in zip(captured, keys))
        corners = [] # The numbers at the corners of the bounds, where the run is laid out as at the start
        for x in self.corners():
            captured = self.capture(x)
            if same_layout(captured):
                corners.append((x, [c.X for c in captured]))
        middle = np.mean(self.limits(), axis=0) # And at the middle of the bounds, where with many parameters all of them have moved (see corners())
        captured = self.capture(middle)
        checked = corners + [(middle, [c.X for c in captured])] if same_layout(captured) else corners

        # The run of each set of engines that are run together, with room to spare for the substeps
        self.runs = []
        for unit in self.units:
            j = unit[0]
            joint = self.engines[j].joint if len(unit) > 1 else None
            parts = [(self.programs[i], self.hows[i]) for i in unit]
            base = runner(self.engines[j], *parts[0]) if joint is None else joint_runner(joint, parts)
            if not base.n_sub: # The most a step needs at the start and at the corners of the bounds, with room to spare, so that a draw anywhere within them gets the substeps it needs
                need = np.asarray(call(base, 'run', of_unit(unit, self.X0))[3]).max() # As NumPy, since a JAX array's max() outside x64 warns that it is truncated
                for x,Xs in corners:
                    need = max(need, np.asarray(call(base, 'run', of_unit(unit, Xs))[3]).max())
                n_max = int(2**np.ceil(np.log2(max(2*need, 1))))
            else:
                n_max = base.n_sub
            program, how = parts[0]
            self.runs.append(Run(program, *how, n_max=n_max) if joint is None else joint_runner(joint, parts, n_max=n_max))

        # The values in the rates that are fitted, and the flows whose rate is worked out from fitted parameters alone
        self.consts = []
        self.fixed = []
        for engine in self.engines:
            fitted = lambda leaf: id(leaf) in self.index or id(leaf) in self.levels or (id(engine), id(leaf)) in self.timed
            self.consts.append({k:p for k,p in enumerate(engine.prog_pars) if fitted(p)})
            self.fixed.append([(f, flow, dw, np.reshape(engine.flow_mult(flow), -1).astype(float)) for f,flow,dw in rate_flows(engine, fitted)]) # The multiplier for each group, or once for all (as the table is then kept: see capture())

        # The rest, by how they change with each parameter
        h = 1e-4*np.where(self.x0 != 0, np.abs(self.x0), 1.0)
        self.slopes = [{} for engine in self.engines]
        for i in range(len(self.x0)):
            sides = []
            for sign in [1, -1]:
                captured = self.capture(shifted(self.x0, i, sign*h[i]))
                if not same_layout(captured):
                    raise Unsupported(f'the fitted parameter "{self.names[i]}" changes how the model is laid out')
                sides.append([c.X for c in captured])
            for j,X0 in enumerate(self.X0):
                for key in X0:
                    slope = (sides[0][j][key] - sides[1][j][key])/(2*h[i])
                    if np.any(slope != 0):
                        self.slopes[j].setdefault(key, {})[i] = slope
        self.set_pars(self.x0)
        self.check_linear(checked)
        return

    def check_linear(self, checked, rtol=1e-6, atol=1e-9):
        """
        Check that the numbers worked out from their slopes at the start (see `numbers()`) are what they are at other points (the
        corners and the middle of the bounds), and raise `Unsupported` naming those that are not, e.g. a fraction of `q*q`

        Args:
            checked (list): each point, and the numbers in the run of each engine there
            rtol (float): how far a number may be from its value, relative to it (the slopes, by central differences, put a number that is linear off by about 1e-12 of it, or 1e-8 with bounds 10^4 times the starting value)
            atol (float): the same, relative to the largest of its kind (e.g. for a number found as the difference of two large ones)
        """
        for x,Xs in checked:
            for j,X0 in enumerate(self.X0):
                exact = dict(consts=list(self.consts[j]), fixed=[f for f,flow,dw,mult in self.fixed[j]]) # The values worked out exactly instead
                for key,start in X0.items():
                    slopes = self.slopes[j].get(key, {})
                    line = start + sum(slope*(x[i] - self.x0[i]) for i,slope in slopes.items())
                    value = Xs[j][key]
                    off = ~np.isclose(line, value, rtol=rtol, atol=atol*max(np.abs(start).max(initial=0), np.abs(value).max(initial=0)))
                    if key in exact:
                        off[:, exact[key], :] = False
                    if off.any():
                        wheres = [tuple(where) for where in np.argwhere(off)]
                        moved = [i for i in slopes if any(slopes[i][where] != 0 for where in wheres)] or [i for i in range(len(x)) if x[i] != self.x0[i]]
                        names = sc.strjoin([f'"{self.names[i]}"' for i in sorted(moved)], sep=' and ')
                        what = sc.strjoin(list(dict.fromkeys(self.describe(j, key, where) for where in wheres)), sep=' and ')
                        raise Unsupported(f'{what}, which {"is" if " and " not in what else "are"} not linear in the fitted parameter{"s" if len(moved) > 1 else ""} {names}')
        return

    def describe(self, j, key, where):
        """ What a number in the run of engine `j` is, for a message: the entry `where` of `key` """
        engine = self.engines[j]
        name = lambda c: 'outside the model' if c is None or c < 0 else engine.comps[c].state.name
        if key == 'y':
            return f'the initial number in {name(where[0])}'
        if key == 'tgt_w':
            program = self.programs[j]
            f = np.searchsorted(program.tgt_starts, where[0], side='right') - 1
            return f'the fraction of {name(engine.flows[f].src)} going to {name(program.tgt_comp[where[0]])}'
        if key in ['inflow', 'fixed', 'mult']:
            f = where[0] if key == 'inflow' else where[1]
            return f'the {dict(inflow="inflow", fixed="rate", mult="multiplier of the rate")[key]} of "{engine.flows[f].tr.name}"'
        kinds = dict(contacts='contacts', mat='mixing', rel_trans='relative transmissibility', consts='values in the rates', crd_w='fractions', maps='movement', mov_rate='movement')
        return f'the {kinds.get(key, "deliveries" if key.startswith("sh_") else key)} in the run'

    def numbers(self, x):
        """ The numbers in the run of each engine, as JAX arrays, at some parameter values """
        jnp = jax().numpy
        out = []
        for j,engine in enumerate(self.engines):
            X = {}
            for key,X0 in self.X0[j].items():
                val = jnp.asarray(X0)
                for i,slope in self.slopes[j].get(key, {}).items(): # Linear in each parameter (checked in check_linear()); the values in the rates are replaced below by what they exactly are
                    val = val + slope*(x[i] - self.x0[i])
                X[key] = val
            ctx = Context(self, engine, x, series=True)
            for k,p in self.consts[j].items():
                X['consts'] = X['consts'].at[:, k, :].set(ctx.value(p))
            for f,flow,dw,mult in self.fixed[j]:
                X['fixed'] = X['fixed'].at[:, f, :].set(fixed_rate(flow, dw, ctx)*mult)
            out.append(X)
        return out

    #%% What is compared with the data

    def init_outputs(self):
        """ Which result each data series is compared with, and the matrix that lines it up with the data """
        sim = self.sim
        liks = ss.fitting.likelihoods(sim, likelihood=self.likelihood)
        for col,lik in liks.items():
            if lik is not None and not isinstance(lik, ss.Dist):
                raise Unsupported(f'the likelihood of "{col}", a function')
        self.member = [np.array([[comp.state.name == name for comp in engine.comps] for name in engine.graph.states], dtype=float) for engine in self.engines] # Which compartments each state is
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
                totals = (flows[j]*weight).sum(axis=-1)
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
            errormsg = f'The log-density in JAX needs a sim that runs in JAX, and this one cannot, since {why}'
            raise ss.CapabilityError(errormsg)
        if sim.data is None:
            raise ValueError('The log-density is of the data given the parameters, but the sim has no data; attach it with ss.Sim(..., data=df)')
        fitted, set_pars, self.x0, bounds = entries(sim, None if pars is None else sc.tolist(pars))
        self.names = list(fitted.keys())
        try:
            self.density = Density(sim, fitted, self.x0, set_pars, likelihood=likelihood, bounds=bounds).reverse()
        except Unsupported as E:
            errormsg = f'The log-density in JAX does not cover {E} yet'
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

