"""
Test the kernels: that a run taken in one call matches the same run taken step by step; the backends and threads;
ss.jit; and the exact draws in starsim/solvers/numba/draws.py
"""

# %% Imports and settings
import os
import sys
import subprocess
from unittest import mock
import pytest
import numpy as np
import sciris as sc
import scipy.integrate as spi
import scipy.special as spec
import scipy.stats as sps
import starsim as ss
from corpus import kernel_models as models, largest_diff

kw = dict(verbose=0)
D = ss.solvers.numba.draws


def run(key, how, **kwargs):
    """ Run a model with a call to the kernels at each step ('step'), or in one call ('all') """
    sim = models[key](**kwargs).init()
    if how == 'all' and key != 'tb':
        assert sim._compiled_reason() is None
    return sim.perf_profile(kind='loop', plot=False).sim if how == 'step' else sim.run() # Recording the time of each step is one of the things that needs the loop


# %% Define the tests

@sc.timer()
def test_ode():
    sc.heading('Testing that the ODE gives the same run in one call to the kernels as step by step')
    for key in ['seir', 'commute', 'malaria', 'tb', 'delay', 'biting']: # Seasonal, stages and a branch; mixing, commuting and aging; counts that are not people; a transfer, so stepped; a conveyor; a weighted count
        diff = largest_diff(run(key, 'all'), run(key, 'step'))
        assert diff < 1e-9, f'{key}: the whole run differs from the stepped one by {diff}' # A value that varies in time is tabulated for a whole run, and worked out at each stage when stepped
    S, I, R = ss.states('S I R') # An epidemic that dies out: its infected end at 0, not in subnormal numbers, which are many times slower
    sim = ss.Sim(ss.Disease(infection=S >> I @ 0.1*I, recovery=I >> R @ 1.0, init=dict(I=0.01), name='sir'), stop=1000, solver='ode', **kw).run()
    I = sim.results.sir.I.values
    assert I[-1] == 0 and not ((I > 0) & (I < 1e-300)).any()
    f = lambda t, y: [-5e-4*y[3]*y[0], 5e-4*y[3]*y[0] - 52*y[1], 52*y[1], 1000*y[1] - 17*y[3]] # An epidemic driven by a count that is not people, empty at the start: how fast the loop through it grows is seen within the first step
    for dt in [ss.weeks(1), ss.days(1)]:
        S, I, R = ss.states('S I R')
        W = ss.State(name='W', people=False)
        d = ss.Disease(infection=S >> I @ ss.peryear(5e-4)*W.n, recovery=I >> R @ ss.peryear(52), shedding=ss.outside >> W @ ss.peryear(1000)*I.n, decay=W >> ss.dead @ ss.peryear(17), init_n=dict(I=100), name='d')
        sim = ss.Sim(d, total_pop=1e6, solver='ode', unit='year', start=0, dur=ss.years(0.2), dt=dt, **kw).run()
        t = np.asarray(sim.timevec, float)
        exact = spi.solve_ivp(f, (0, t[-1]), [1e6 - 100, 100, 0, 0], t_eval=t, method='DOP853', rtol=1e-11, atol=1e-9).y[1]
        assert np.abs(sim.results.d.I.values - exact).max() < 1e-5*exact.max(), f'dt={dt}' # 1e-2 at daily steps when only the start of the step was looked at

    def endemic(**kwargs): # At its equilibrium, with a branch fast enough for Dormand-Prince, whose error estimate there is 0: its substeps stay short enough to be stable
        S, I, R, F = ss.states('S I R F', infected='I')
        r0 = ss.par(4.0, bounds=[1, 10])
        recovery = ss.Transition(I, {F: 0.01, R: None}, dur=ss.days(10))
        d = ss.Disease(S >> I @ r0*ss.peryear(36.5)*I, recovery, F >> R @ ss.days(1), R >> S @ ss.years(4), init='equilibrium', name='d')
        return ss.Sim(d, total_pop=1e6, start=2000, stop=2010, dt=ss.days(7), solver='ode', **kw, **kwargs)
    base = endemic().run()
    noop = endemic(interventions=ss.vaccinate(efficacy=0, waning=ss.years(5), rate=ss.peryear(0.2), start=2005)).run() # A program with no effect leaves the run as it was
    assert largest_diff(base, noop) < 1e-12
    if ss.fitting.no_jax() is None: # Its derivative, through the run, matches finite differences (it grew without bound)
        sim = endemic().init()
        read = lambda s: s.results.d.I.values.copy()
        _, (deriv,) = ss.fitting.gradients.gradient(sim, lambda x: sim.restart(pars=dict(r0=x[0])), [4.0], read)
        fd = (read(sim.restart(pars=dict(r0=4.004)).run()) - read(sim.restart(pars=dict(r0=3.996)).run()))/0.008
        assert np.allclose(deriv, fd, rtol=1e-3)
    return


@sc.timer()
def test_weighted_count():
    sc.heading('Testing that a weighted count is worked out within each step, as I.n is')
    sim = lambda w=(0.5, 2.0), dt=1, solver='ode': models.biting(w, dt=ss.days(dt), solver=solver).run().results.sir.I.values
    I, fine = sim(), sim(dt=0.25)[::4]
    assert np.abs(I - fine).max()/fine.max() < 1e-5 # Fourth order, not held through each step
    for solver in ['ode', 'binomial']: # Weights of 1 are I.n
        assert np.array_equal(sim((1, 1), solver=solver), sim(None, solver=solver))
    return


@sc.timer()
def test_factored_mixing():
    sc.heading('Testing that a contact matrix within places, with commuting, mixes as the product of the time fractions and the matrix')
    sim = models.commute().init()
    mixing = sim.contact_rates
    term = mixing.terms[0]
    pre, post = np.kron(mixing.time_frac.toarray(), np.eye(3)), np.kron(mixing.time_frac.toarray(), term.matrix) # The whole matrix between towns by ages, which is not formed
    rng = np.random.default_rng(1)
    infectious, n = rng.random(sim.groups.n_groups), 1 + rng.random(sim.groups.n_groups)
    num, den = [np.bincount(term.cells, weights=v, minlength=9) @ pre for v in [infectious, n]]
    expected = (post @ (num/den))[term.cells]
    assert np.allclose(mixing.term_exposure(term, infectious, n), expected, rtol=1e-12, atol=0)
    assert len(sim.diseases.sir.engine.movers) == 1 and sim.diseases.sir.engine.movers[0].matrix.nnz == 6 # Aging: from each of the first two age groups in each town to the next
    return


@sc.timer()
def test_stages():
    sc.heading('Testing that people pass through as many stages of a dwell time as they should in a step, with another way out: the same as the ODE')
    def cohort(solver):
        E, I, D = ss.states('E I D')
        sim = ss.Sim(ss.Disease(onset=ss.Transition(E, I, dur=ss.normal(7, 1)), death=ss.Transition(E, D, dur=20), default_state='E', name='d'), unit='day', stop=10, total_pop=1_000_000, solver=solver, **kw)
        return sim.run().results.d
    ode, res = cohort('ode'), cohort('binomial')
    assert np.allclose([res.I[6], res.I[8], res.D[10]], [ode.I[6], ode.I[8], ode.D[10]], rtol=0.01)

    def latent(solver): # Three latent states, written out: a substep of the chain binomial is Euler's step, drawn, so a stay in each isn't half a substep longer (which halved this epidemic)
        S, E1, E2, E3, I, R = ss.states('S E1 E2 E3 I R')
        d = ss.Disease(infection=S >> E1 @ 2*I, l2=E1 >> E2 @ 2, l3=E2 >> E3 @ 2, onset=E3 >> I @ 2, recovery=I >> R @ 1, init_n=dict(I=1e4), name='d')
        return ss.Sim(d, total_pop=1e9, unit='week', stop=20, solver=solver, **kw).run().results.d.I[-1]
    assert np.isclose(latent(ss.solvers.binomial(substeps=5)), latent(ss.solvers.ode(integrator='euler', substeps=5)), rtol=0.03)
    return


@sc.timer()
def test_seasonal_steps():
    sc.heading('Testing that the exact solver follows a value that varies within a step')
    def make(solver, dt, seed=0, pop=5000):
        S, I = ss.states('S I')
        sis = ss.Disease(infection=ss.Transition(S, I, rate=ss.seasonal(mean=ss.perday(0.15), amplitude=0.5, peak=0.25) * I), recovery=ss.Transition(I, S, dur=ss.days(10)), init_prev=0.05, name='sis')
        sim = ss.Sim(sis, solver=solver, dt=dt, dur=ss.years(2), total_pop=pop, rand_seed=seed, **kw).run()
        steps = int(round(728/dt.days)) # The first 728 days, eight whole quarters, as the steps from the last time point go past two years
        return sim.results.sis.infection[:steps].sum()/pop, sim.solver
    ode = make('ode', ss.days(1))[0]
    runs = [make('gillespie', ss.days(91), seed) for seed in range(3)] # Steps of a quarter of a year, held at their middle: about 3% too many infections, against 5-6% held at the start
    mean = np.mean([run[0] for run in runs])
    assert str(runs[0][1]) == 'gillespie'
    assert np.isclose(mean, ode, rtol=0.04), f'{mean:n} infections per person, against {ode:n} for the ODE'
    # A step function next to a value that varies smoothly is held for each step, by the ODE stepped as by a whole run
    days = [f'2020-01-{d:02d}' for d in range(1, 32)]
    beta = ss.par(0.5, name='b')*ss.seasonal(mean=0.9, amplitude=0.1)*ss.timeseries(dict(zip(days, np.linspace(1.0, 0.3, len(days))))) # A time series is a step function by default
    def sim():
        S, I, R = ss.states('S I R')
        sir = ss.Disease(infection=ss.Transition(S, I, rate=beta * I), recovery=ss.Transition(I, R, rate=ss.perday(0.25)), init_n=dict(I=100), name='sir')
        return ss.Sim(sir, unit='day', start='2020-01-01', stop='2020-02-15', total_pop=1e6, **kw)
    stepped = sim()
    stepped.run_one_step() # And a step at a time from then on
    assert np.allclose(stepped.run().results.sir.I, sim().run().results.sir.I, rtol=1e-9)
    # The ODE takes a value that varies smoothly at the time of each stage of its substeps, so they make it as accurate as for one that does not vary
    S, I, R = ss.states('S I R')
    beta = ss.perday(0.5)*(1 + 0.2*np.cos(2*np.pi*ss.now/ss.days(365)))
    sir = ss.Disease(infection=S >> I @ beta*I, recovery=I >> R @ ss.perday(0.1), init=dict(I=1e-3), name='sir')
    I8 = ss.Sim(sir, total_pop=1, unit='day', stop=200, solver=ss.solvers.ode(substeps=8), **kw).run().results.sir.I.values
    b = lambda t: 0.5*(1 + 0.2*np.cos(2*np.pi*t/365))
    exact = spi.solve_ivp(lambda t, y: [-b(t)*y[0]*y[1], b(t)*y[0]*y[1] - 0.1*y[1]], (0, 200), [1 - 1e-3, 1e-3], method='DOP853', rtol=1e-10, atol=1e-12, t_eval=np.arange(201)).y[1]
    assert np.abs(I8 - exact).max() < 1e-6*exact.max() # 7e-6 with it held over each step
    return


@sc.timer()
def test_module_beside_kernels():
    sc.heading('Testing that a module with a step of its own does not change a run, and that a parameter it sets is used')
    class Counts(ss.Analyzer):
        def step(self):
            self.last = self.sim.results.sis.I[self.ti] # Results are there for it to read at each step

    class Halves(ss.Intervention):
        def step(self):
            if self.ti == 50:
                self.sim.diseases.sis.pars.beta.value /= 2

    class Replaces(ss.Intervention): # The tables of a whole run no longer hold from then on
        def step(self):
            if self.ti == 50:
                self.sim.diseases.sis.pars.beta = ss.perday(0.05)

    def make(beta=ss.seasonal(mean=ss.perday(0.2), amplitude=0.3), **kwargs):
        return ss.Sim(ss.SIS(beta=beta, dur_inf=ss.days(10), init_prev=0.01), unit='day', stop=200, total_pop=1e5, **kw, **kwargs)

    for solver in ['ode', 'binomial']:
        whole = make(solver=solver).run()
        stepped = make(solver=solver, analyzers=Counts()).run()
        assert np.array_equal(whole.results.sis.I, stepped.results.sis.I), f'{solver}: a module that does nothing changed the run'
        assert stepped.analyzers[0].last == whole.results.sis.I[-1]

    halved = make(beta=ss.perday(0.2), interventions=Halves()).run().results.sis.I
    before = make(beta=ss.perday(0.2)).run().results.sis.I
    assert np.array_equal(halved[:50], before[:50])
    assert halved[-1] < before[-1], 'a parameter set by a module was not used'
    replaced = make(interventions=Replaces()).run()
    assert replaced.results.sis.I[-1] < 0.2*make().run().results.sis.I[-1], 'a value that varied in time was kept after a module replaced it'
    return


@sc.timer()
def test_threads():
    sc.heading('Testing the BLAS threads, even with Starsim imported last, and that a limit on threads in the environment is kept for JAX (see ss.solvers.backends.jax.jax())')
    env = {k:v for k,v in os.environ.items() if k not in ['SCIRIS_NUM_THREADS', 'STARSIM_BLAS_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']}
    code = 'import numpy, scipy.linalg, sciris as sc, starsim as ss; print(ss.settings.thread_limit, ss.options.blas_threads, *(getter() for setter,getter in sc.limit_threads.find_libs()))'
    def threads(**extra):
        return subprocess.run([sys.executable, '-c', code], env=env | extra, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1].split()
    for extra,n,limit in [({}, 1, 'None'), (dict(STARSIM_BLAS_THREADS='3', SCIRIS_NUM_THREADS='2'), 3, None), (dict(OMP_NUM_THREADS='2'), None, '2')]: # Starsim's own default of one BLAS thread is not a limit
        out = threads(**extra)
        if n is not None:
            assert set(map(int, out[1:])) == {n}, f'Expected {n} BLAS threads with {extra}, not {out}' # Off Linux, Sciris finds no libraries, so only the option is checked
        if limit is not None:
            assert out[0] == limit
    return


def test_auto_plain():
    sc.heading('Testing that with "auto" and no Rust, compartmental runs take plain Python until compiling Numba pays')
    C, K = ss.solvers.backends.compiling, ss.solvers.numba.compartmental
    with ss.options.context(backend='auto'), mock.patch.object(ss.solvers.backends.rust, 'on', False), mock.patch.object(C, 'on_disk', None), mock.patch.object(C, 'cached', lambda *args, **kwargs: False), mock.patch.object(K, 'step', sc.objdict(signatures=[])): # As if nothing were compiled
        assert C.choose() is C.uncompiled()
        assert 'take plain Python' in C.compile_status().summary
        with mock.patch.object(C, 'plain_seconds', 1e3):
            assert C.choose() is K
        with ss.options.context(require_compiled=True):
            assert C.choose() is K
    return


def test_jit():
    sc.heading('Testing a function traced by JAX by ss.jit, and its gradient')
    import jax
    score = lambda x: np.sum(np.log1p(np.exp(-x**2)))
    def longest_run(x):
        """ A loop: the longest run of values above the mean """
        m = x.mean()
        best = cur = 0
        for v in x:
            cur = cur + 1 if v > m else 0
            best = max(best, cur)
        return best
    x = np.random.default_rng(1).normal(size=100)
    with jax.enable_x64(True):
        js = ss.jit(score)
        xj = jax.numpy.asarray(x)
        assert np.isclose(float(js(xj)), score(x), rtol=1e-12)
        assert np.allclose(jax.grad(js)(xj), -2*x*np.exp(-x**2)/(1 + np.exp(-x**2)), rtol=1e-10)
        assert ss.jit(longest_run)(xj) == longest_run(x) # JAX can't trace a loop over values, so it is run as NumPy (with a note)
        with pytest.raises(TypeError):
            jax.grad(ss.jit(lambda x: x[0] if x[0] > 0 else x[1]))(xj) # Under a trace there is no going back to NumPy, so it says why
    return


def test_compiled_step():
    sc.heading('Testing a step written as one compiled pass: ss.jit(parallel=True), dist.key(), and ss.utils.count_by()')
    import numba as nb

    @ss.jit(parallel=True)
    def flip(state, key, p):
        for i in nb.prange(len(state)):
            if ss.draws.uniform(key, i) < p:
                state[i] = 1 - state[i]

    class Flipper(ss.Module):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.define_states(ss.Arr('state', dtype=np.uint8, default=0))
            self.rand = ss.random()

        def init_results(self):
            super().init_results()
            self.define_results(ss.Result('on', kind='stock', groups=True))

        def step(self):
            seed, ind = self.rand.seed, self.rand.ind
            key = self.rand.key()
            uids = self.sim.people.auids[:50]
            assert np.array_equal([ss.draws.uniform(key, u) for u in uids], ss.internals.dists.hash_uniforms(seed, ind, uids, dtype=np.float64)) # As the distribution draws them
            flip(self.state.raw, key, 0.3)
            place = self.sim.groups.level('patch')
            counts = ss.utils.count_by(self.state.raw, 2, place, 2)
            assert np.array_equal(counts[1], np.bincount(place[self.state.raw == 1], minlength=2))
            assert counts.sum() == len(self.sim.people)
            self.results.on.set_groups(self.ti, counts[1])

    def run(threads):
        with ss.options.context(threads=threads):
            sim = ss.Sim(Flipper(name='flip'), n_agents=5000, stop=10, verbose=0)
            sim.stratify(patch=['a', 'b'])
            return sim.run().results.flip.on.values
    assert np.array_equal(run(1), run(4)) # The same whatever the number of threads
    return


@pytest.mark.numba # Compiles Numba's draws, so CI runs it only in the jobs for Numba (see pytest.ini)
@sc.timer()
def test_jit_sim():
    sc.heading('ss.jit() of a sim gives the results of sim.restart().run(), from its equilibrium, for one set of parameters or several, and a function of them by group')
    pytest.importorskip('jax')
    S, I, R = ss.states('S I R')
    beta = ss.par(ss.perday(0.4), name='beta', bounds=[0.2, 0.8])
    p_death = ss.par(0.0, name='p_death')
    dis = ss.Disease(infection=S >> I @ beta*I, recovery=ss.Transition(I, {R: None, ss.dead: p_death}, dur=ss.days(8)), births=ss.birth(S, rate=ss.peryear(0.2)),
                     deaths=ss.death(rate=ss.peryear(0.2)), init='equilibrium', init_prev=1e-3, name='sir')
    dis.stratify(age={0:0.3, 15:0.7}, ageing=ss.transfer(dict(age=('0-14', '15+')), rate=ss.peryear(ss.timeseries([0, 50], [0.4, 4])))) # At a rate that changes in time
    sim = ss.Sim(dis, total_pop=1e6, stop=ss.days(50), aging=False, verbose=0).init()
    run = ss.jit(sim)
    betas = np.array([0.3, 0.6])
    many = run(beta=betas, p_death=0.1)
    for i,b in enumerate(betas):
        res = sim.restart(pars=dict(beta=ss.perday(b), p_death=0.1)).run().results.sir
        one = run(beta=ss.perweek(7*b), p_death=0.1) # With units of its own
        for key in ['S', 'I', 'infection', 'recovery.dead']:
            assert np.allclose(one[key], res[key].values, rtol=1e-5, atol=1e-3)
            assert np.allclose(many[key][i], one[key], rtol=1e-9)
    only = ss.jit(sim, pars='beta', results='I')
    assert list(only()) == ['I']
    jax = ss.solvers.backends.jax.jax()
    with jax.enable_x64(True): # As a function within JAX, its derivative is that of the sim's own runs
        slope = jax.jacfwd(lambda x: only.fn(x)['I'][-1])(np.array([0.4]))[0]
    up, down = [sim.restart(pars=dict(beta=ss.perday(b))).run().results.sir.I.values[-1] for b in [0.401, 0.399]]
    assert np.isclose(slope, (up - down)/0.002, rtol=1e-3)
    adults = ss.jit(sim, pars='beta', results=lambda res: res.sir.I.select(age='15+').values[-1]/res.sir.I.values[-1]) # A function of the results, compiled with the run
    res = sim.restart().run().results.sir.I
    assert np.isclose(adults(), res.select(age='15+').values[-1]/res.values[-1], rtol=1e-5)
    share = lambda res: res.sir.I.select(age='15+')[-1]/(res.sir.I.select(age='0-14') + res.sir.I.select(age='15+'))[-1] # Written as for a sim's results, which are arrays
    assert np.isclose(ss.jit(sim, pars='beta', results=share)(), share(sim.results), rtol=1e-5)
    with pytest.raises(ValueError, match='function of'):
        run(gamma=2)

    # A starting value that is a parameter (alone, or inside ss.by), and a vaccine's efficacy and coverage, are parameters of the traced run too
    I0 = ss.par(1e-3)
    dis = ss.Disease(infection=S >> I @ ss.perday(0.4)*I, recovery=I >> R @ ss.perday(0.2), init=dict(I=ss.by(patch=[I0, 0])), name='sir')
    dis.stratify(patch=ss.levels(['a', 'b'], kind='space'))
    vx = ss.vaccinate(efficacy=ss.par(0.9), leaky=False, coverage=ss.par(0.5), when=ss.days(10))
    sim = ss.Sim(dis, interventions=vx, total_pop=1.0, unit='day', stop=ss.days(40), verbose=0).init()
    vals = dict(I0=[1e-3, 1e-2], efficacy=[0.9, 0.2], coverage=[0.5, 0.8])
    out = ss.jit(sim, results='I')(**vals)
    for i in range(2):
        ref = sim.restart(pars={k:v[i] for k,v in vals.items()}).run().results.sir.I.values
        assert np.allclose(out['I'][i], ref, rtol=1e-5)
    return


@sc.timer()
def test_jit_rate():
    sc.heading('A function of your own (@ss.jit) in a rate gives what the same rate as an expression does, with its gradient, and the functions of a rate run in JAX as in the kernels')
    pytest.importorskip('jax')
    @ss.jit
    def saturating(i, k):
        return i/(1 + k*np.sqrt(i))
    def make(own, **kwargs):
        S, I = ss.states('S I')
        k = ss.par(2.0, name='k')
        x = I.frac
        rate = saturating(x, k) if own else x/(1 + k*np.sqrt(x))
        rate = rate*(1 + 0.1*(np.floor(10*x) + np.arctan(x) + spec.erf(x) + np.where(x > 0.3, x, 2*x) + np.interp(x, [0, 0.5, 1], [1, 0, 2])))
        return ss.Sim(ss.Disease(S >> I @ ss.perday(0.6)*rate, I >> S @ ss.days(8), init_prev=0.01, name='sis'), unit='day', stop=100, verbose=0, **kwargs)
    own, twin = make(True).run(), make(False).run()
    assert np.allclose(own.results.sis.prevalence.values, twin.results.sis.prevalence.values, rtol=1e-12)
    with ss.options.context(backend='jax'): # The new functions in JAX, as in the kernels
        assert np.allclose(make(False).run().results.sis.prevalence.values, twin.results.sis.prevalence.values, rtol=1e-10)
    grad = lambda sim: sim.gradient('sis.prevalence', pars='sis.k').k.sis.prevalence
    assert np.allclose(grad(own), grad(twin), rtol=1e-8)
    for solver in ['binomial', 'abm']:
        with pytest.raises(ss.CapabilityError, match='JAX'):
            make(True, solver=solver, **(dict(n_agents=500) if solver == 'abm' else {})).run()
    return


@sc.timer()
def test_exact_draws():
    sc.heading('Testing the exact draws: exp, log, log1p, expm1, and the inverse normal CDF; the counter-based uniforms; and the inverse CDFs of ss.Dist against SciPy')
    rng = np.random.default_rng(1)
    x = np.concatenate([-rng.uniform(0, 708, 10_000), rng.uniform(0, 709, 1000), -10**rng.uniform(-15, 0, 1000)])
    y = 10**rng.uniform(-300, 300, 10_000)
    z = np.concatenate([rng.uniform(-0.999, 5, 10_000), 10**rng.uniform(-17, -1, 1000)*rng.choice([-1, 1], 1000)])
    u = np.concatenate([rng.random(10_000), 10**rng.uniform(-300, -1, 1000), 1 - 10**rng.uniform(-16, -1, 1000)])
    for f, a, ref in [(D.exp, x, np.exp), (D.log, y, np.log), (D.log1p, z, np.log1p), (D.expm1, x, np.expm1), (D.ndtri, u, spec.ndtri)]:
        out, r = np.array([f(v) for v in a[::50]]), ref(a[::50])
        err = np.max(np.abs(out - r)/np.maximum(np.abs(r), 1e-300 if f is not D.ndtri else 1))
        assert err < 2e-15, f'{f.__name__}: max relative error {err:.1e}'

    # The same hash as ss.Dist's common random numbers
    slots = rng.integers(0, 10**9, 1000)
    assert np.array_equal([D.uniform(D.key(11, 4), s) for s in slots], ss.internals.dists.hash_uniforms(11, 4, slots, dtype=np.float64))
    assert np.array_equal(D.uniforms(D.key(11, 4), 5, np.empty(3)), [D.uniform(D.key(11, 4), i) for i in [5, 6, 7]])

    # The compiled inverse CDFs give what SciPy gives (up to rounding at a step of a discrete CDF, about as likely as a uniform landing on it)
    u = rng.random(20_000)
    n = rng.integers(1, 200, 20_000)
    lam = 10**rng.uniform(-3, 2, 20_000) # Some above a mean of 30, which SciPy takes
    cases = [
        (ss.internals.dists.inverse('expon', u, 3.0), sps.expon.ppf(u, scale=3)),
        (ss.internals.dists.inverse('weibull', u, 1.7, 2.0), sps.weibull_min.ppf(u, 1.7, scale=2)),
        (ss.internals.dists.inverse('binomial', u, n, 0.3, big=n*0.3 > 30, fallback=lambda v, i: sps.binom.ppf(v, n[i], 0.3)), sps.binom.ppf(u, n, 0.3)),
        (ss.internals.dists.inverse('nbinom', u, 2.0, 0.3), sps.nbinom.ppf(u, 2, 0.3)),
        (ss.internals.dists.inverse('poisson', u, lam, big=lam > 30, fallback=lambda v, i: sps.poisson.ppf(v, lam[i])), sps.poisson.ppf(u, lam)),
    ]
    for ours, scipy in cases:
        assert np.allclose(ours, scipy, rtol=1e-12)
    return


if __name__ == '__main__':
    T = sc.timer()
    test_ode()
    test_weighted_count()
    test_factored_mixing()
    test_stages()
    test_seasonal_steps()
    test_module_beside_kernels()
    test_threads()
    test_jit()
    test_jit_sim()
    test_compiled_step()
    test_jit_rate()
    test_exact_draws()
    T.toc()
