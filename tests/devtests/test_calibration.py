"""
Test calibration
"""

#%% Imports and settings
import starsim as ss
import starsim.internals.fitting
import numpy as np
import pandas as pd
import scipy.special as sps
import sciris as sc
import pytest


#%% Define the tests

@sc.timer()
def test_particle_filter():
    sc.heading('Testing the particle filter\'s weekly spans, and a likelihood that is a function')
    def make(beta=0.5, data=None):
        beta = ss.par(beta, bounds=[0.1, 1], name='beta')
        S, I, R = ss.states(3)
        infection = S >> I @ beta * I
        cases = ss.outcome(0.5 * infection, delay=ss.days(3), likelihood=ss.poisson())
        sir = ss.Disease(infection, I >> R @ ss.days(6), cases, init=dict(I=0.002), name='sir')
        return ss.Sim(sir, unit='day', start='2020-01-01', stop='2020-04-01', solver='binomial', total_pop=10_000, data=data, verbose=0, rand_seed=3)

    truth = make().run().results.sir
    weekly = np.add.reduceat(truth.cases.values, np.arange(0, len(truth.cases), 7))[:-1] # A flow is compared with its total over the steps from its data point to the next (the last, partial week left out)
    data = pd.DataFrame(dict(cases=np.random.default_rng(1).poisson(weekly)), index=truth.timevec[::7][:len(weekly)])

    # A likelihood can be a function of the data and the model's values, as for one the core lacks; here the Poisson's own, which gives the same
    sim = make(data=data).init()
    filt = ss.fitting.ParticleFilter(sim)
    assert filt.series[0].spans[-1][0] > 70 # The last weekly point is worked out from its own week, not from the start
    poisson = lambda observed, model: observed*np.log(np.maximum(model, 1e-9)) - np.maximum(model, 1e-9) - sps.gammaln(observed + 1)
    assert np.isclose(ss.fitting.ParticleFilter(sim, likelihood=dict(cases=poisson))(n_particles=100, rand_seed=1), filt(n_particles=100, rand_seed=1))
    ran = make(data=data).run()
    assert np.isclose(ss.fitting.loglik(ran, likelihood=dict(cases=poisson)), ss.fitting.loglik(ran))
    return filt


@sc.timer()
def test_fitted_mobility():
    sc.heading('Testing a fitted share of time away from home: restarted, run over values, differentiated, and fitted by IF2')
    def make(away=0.1, data=None, solver='binomial'):
        S, I, R = ss.states(3)
        infection = S >> I @ 0.4 * I
        cases = ss.outcome(infection, likelihood=ss.poisson())
        sir = ss.Disease(infection, I >> R @ ss.days(6), cases, init_n=dict(I=ss.by(patch=[20, 0])), name='sir')
        sir.stratify(patch=ss.levels(ss.geo.geography(names=['a', 'b']), mobility=ss.geo.Mobility(matrix=[[0, 1], [1, 0]], away=ss.par(away, bounds=[0.001, 0.3], name='away'))))
        return ss.Sim(sir, unit='day', start='2020-01-01', stop='2020-04-01', solver=solver, total_pop=20_000, data=data, verbose=0, rand_seed=3)

    # A restart with a new value works out the movement again, as a new sim does
    sim = make(solver='ode').init()
    n_I = lambda away: sim.restart(pars=dict(away=away)).run().results.sir.I.values.copy()
    assert np.allclose(n_I(0.01), make(away=0.01, solver='ode').run().results.sir.I.values)
    msim = ss.parallel(make(solver='ode'), pars=dict(away=[0.01, 0.1]))
    assert np.allclose(msim.results.sir.I.select(away=0.01).values.ravel(), n_I(0.01))

    # Its gradient is that of the runs
    h = 1e-5
    grad = sim.restart(pars=dict(away=0.1)).gradient(results='I', pars='away').away.sir.I
    assert np.allclose(grad, (n_I(0.1 + h) - n_I(0.1 - h))/(2*h), rtol=1e-3, atol=1e-2)

    # IF2 gives each particle its own movement, and finds the value that made the data
    truth = make(away=0.01, solver='ode').run().results.sir
    weekly = np.add.reduceat(truth.cases.values, np.arange(0, len(truth.cases), 7))[:-1]
    data = pd.DataFrame(dict(cases=np.random.default_rng(1).poisson(weekly)), index=truth.timevec[::7][:len(weekly)])
    fit = make(data=data).fit(method=ss.fitting.method('if2', particles=100, iterations=10, chains=2), rand_seed=1, verbose=False)
    assert 0.005 < fit.table.set_index('par').best.away < 0.02, fit.table
    return fit


@sc.timer()
def test_fit_inputs(tmp_path):
    sc.heading('Testing data by calendar year, results on their own timeline, settings of code, and workers that resume')

    # Data by calendar year (an integer year column) is the year each row names, not 1 January of it; one parameter of a deterministic sim takes one search
    def make(beta=0.3, data=None):
        beta = ss.par(beta, bounds=[0.05, 1], name='beta')
        S, I, R = ss.states(3)
        sir = ss.Disease(S >> I @ beta*I, I >> R @ ss.years(2), ss.Transition(R, S, dur=ss.years(3)), init_prev=0.01, name='sir')
        return ss.Sim(sir, start=2000, stop=2020, dt=ss.years(0.05), data=data, verbose=0)
    res = make().run().results.sir
    flows, stocks = res.infection.resample('year'), res.I.resample('year', summarize_by='mean') # A flow summed over each year, a stock averaged over it
    df = pd.DataFrame(dict(year=flows.timevec, infection=flows.values, I=stocks.values)).iloc[1:-1]
    fit = make(beta=0.5, data=df).fit(verbose=0)
    assert np.isclose(fit.pars.beta, 0.3, rtol=1e-3) # Not a year off
    assert len(fit.trials) < 60 # One search

    # A module with a timestep of its own, a setting of an intervention written as code, a bounded parameter passed through a package's Pars, and a column that a loss of its own does not read
    class cure(ss.Intervention):
        def __init__(self, p=0.1, **kwargs):
            super().__init__(**kwargs)
            self.p = p # A setting kept as an attribute, as Covasim's are
            self.p_retest = p # Held by two attributes, as Covasim's symp_quar_prob copies symp_prob: one parameter
            return
        def step(self):
            sis = self.sim.diseases.sis
            cured = sis.I.uids[np.random.default_rng(self.ti).random(sis.I.sum()) < self.p]
            sis.I[cured] = False
            sis.S[cured] = True
            return
    defaults = sc.dcp(ss.RandomNet().pars) # As a package builds a module's parameters
    defaults.update(n_contacts=ss.par(4, bounds=[2, 10]))
    net = ss.RandomNet(pars=defaults)
    data = pd.DataFrame(dict(year=np.arange(2002, 2010), sis_prevalence=0.1, notes=1))
    sim = ss.Sim(diseases=ss.SIS(dt=ss.years(1)), networks=net, interventions=cure(p=ss.par(0.1, bounds=[0.01, 0.5])), n_agents=300, start=2000, stop=2010, data=data, verbose=0)
    sim.pars.diseases.pars.init_prev = 0.2 # Changed after the sim was built: the fit's runs use it too
    with pytest.raises(KeyError, match='the data column "notes" matches no result'): # Compared with the results, the column must match one
        sim.fit()
    loss = lambda sim: abs(sim.results.sis.prevalence[-1] - 0.1)
    path = tmp_path/'fit.log'
    fit = sim.fit(loss=loss, verbose=0, method=ss.fitting.method('optuna', n_trials=6, workers=2, storage=path))
    assert list(fit.pars.keys()) == ['n_contacts', 'p'] and len(fit.trials) == 6
    assert fit.sim.diseases.sis.pars.init_prev.value == 0.2 and fit.sim.interventions.cure.p == fit.sim.interventions.cure.p_retest
    again = sim.fit(loss=loss, verbose=0, method=ss.fitting.method('optuna', n_trials=8, storage=path)) # Resumed: two more trials
    assert len(again.trials) == 8 and np.allclose(again.trials.objective[:6], fit.trials.objective)
    return fit


@sc.timer()
def test_fit_what_is_not_a_parameter():
    sc.heading('Testing fitting a value set in code, values in a dict parameter, and data from an analyzer added after the sim was made')

    class clearance(ss.Intervention): # A module written as code with a dict parameter, as HPVsim's cin_fn
        def __init__(self, **kwargs):
            super().__init__()
            self.define_pars(cure=dict(p=0.05, start=0))
            self.update_pars(**kwargs)
            return
        def step(self):
            sis = self.sim.diseases.sis
            p = self.pars.cure['p'] # Its code sees the value
            cured = sis.I.uids[np.random.default_rng(self.ti).random(sis.I.sum()) < p]
            sis.I[cured] = False
            sis.S[cured] = True
            return

    class counter(ss.Analyzer):
        def init_results(self):
            super().init_results()
            self.define_results(ss.Result('infected', kind='stock'), ss.Result('by_age', kind='stock', columns=['young', 'old'], shape=(self.t.npts, 2)))
            return
        def step(self):
            sis, age = self.sim.diseases.sis, self.sim.people.age
            self.results.infected[self.ti] = sis.I.sum()
            self.results.by_age[self.ti] = [(sis.I & (age < 30)).sum(), (sis.I & (age >= 30)).sum()]
            return

    def set_trans(sim, rel=ss.par(1.0, bounds=[0.5, 2])): # A value set in code, as Covasim's custom_fn: a keyword argument of a function given as a module
        sim.diseases.sis.rel_trans[:] = rel
        return

    data = pd.DataFrame({'year':np.arange(2002, 2010), 'counter.infected':60, 'counter.by_age.young':20}) # An analyzer's results, one of them a column
    cures = [clearance(name=name, cure=dict(p=ss.par(0.05, bounds=[0.01, 0.3]), start=0)) for name in ['c1', 'c2']]
    sim = ss.Sim(diseases=ss.SIS(), networks='random', interventions=cures + [set_trans], n_agents=300, start=2000, stop=2010, dt=ss.months(1), data=data, verbose=0)
    sim.pars.analyzers += counter() # Added after the sim was made: kept by sim.new(), so the fit's runs have it
    fit = sim.fit(method=ss.fitting.method('optuna', n_trials=6), verbose=0)
    assert set(fit.pars.keys()) == {'c1.cure.p', 'c2.cure.p', 'rel'} # Named with its module where the name alone is ambiguous
    assert fit.sim.interventions.c1.pars.cure['p'] == fit.pars['c1.cure.p'] and fit.sim.interventions.set_trans.pars.rel == fit.pars.rel
    problem = ss.fitting.Problem(sim, reseed=False, verbose=0)
    assert problem.choose('optuna') == 'optuna' and not problem.fresh # The same seeds at every point, even under Optuna

    return fit


@sc.timer()
def test_fit_arrays():
    sc.heading('Testing fitting an array, with an element fixed, and a penalty on the values')
    target = np.array([0.2, 0.5])
    def knots(sim, curve=ss.par(np.array([0.3, 0.3, 0.9]), bounds=[np.array([0, 0, 0.9]), np.array([1, 1, 0.9])])): # The last element fixed: its bounds are equal
        return
    sim = ss.Sim(n_agents=100, start=2000, stop=2002, interventions=knots, verbose=0)
    loss = lambda sim: np.sum((sim.interventions.knots.pars.curve[:2] - target)**2)
    fit = sim.fit(loss=loss, method='nelder-mead', verbose=0)
    assert list(fit.table.par) == ['curve[0]', 'curve[1]']
    assert np.allclose(fit.pars.curve, [0.2, 0.5, 0.9], atol=1e-3)
    smooth = sim.fit(loss=loss, penalty=lambda pars: 10*np.diff(pars['curve'][:2])[0]**2, method='nelder-mead', verbose=0)
    assert np.isclose(np.diff(smooth.pars.curve[:2])[0], 0.3/21, atol=2e-3) # The minimum of (a - 0.2)^2 + (b - 0.5)^2 + 10(b - a)^2
    assert np.isclose(smooth.objective, 2*(0.15 - 0.15/21)**2 + 10*(0.3/21)**2, atol=1e-4) # The penalty is part of what is minimized
    return fit


@sc.timer()
def test_fit_fresh_seeds():
    sc.heading('Testing that a fit with fresh seeds at each point returns a value among its best trials')
    def make(init_prev=ss.par(0.005, bounds=[0.001, 0.1]), data=None, rand_seed=1): # No transmission, so the number infected is the infections at the start (as Typhoidsim's test)
        sis = ss.SIS(beta=0, dur_inf=ss.years(100), init_prev=init_prev)
        return ss.Sim(diseases=sis, n_agents=2000, start=2000, stop=2002, dt=ss.months(1), data=data, rand_seed=rand_seed, verbose=0)
    data = make(init_prev=0.02, rand_seed=2).run().to_synthetic_data('sis.I')
    fit = make(data=data).fit(method=ss.fitting.method('optuna', n_trials=30, n_runs=4), verbose=0)
    top = fit.trials.nsmallest(5, 'objective').init_prev
    assert top.min() <= fit.pars.init_prev <= top.max(), f'{fit.pars.init_prev:n} is outside the best trials ({top.min():n} to {top.max():n})'
    assert np.isclose(fit.pars.init_prev, 0.02, rtol=0.25)
    return fit


@sc.timer()
def test_fit_bounds_and_combinations():
    sc.heading('Testing bounds given with the names to fit, a value for each combination of two stratifications, and Optuna with a sampler of its own')
    import optuna
    def model(beta, strata=None):
        S, I, R = ss.states('S I R')
        infection = S >> I @ beta*I
        d = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases'), init=dict(I=0.01), name='sir')
        return d.stratify(**strata) if strata else d
    base = dict(total_pop=10_000, unit='day', stop=60, verbose=0)
    data = ss.Sim(model(0.5), **base).run().to_synthetic_data('cases', resample='week', noise=None)
    fit = ss.Sim(model(ss.par(0.3, bounds=[0.1, 1])), data=data, **base).fit(pars=dict(beta=[0.6, 0.9]), method='nelder-mead', verbose=0) # The bounds given replace the parameter's own
    assert np.isclose(fit.pars.beta, 0.6)
    fit = ss.Sim(model(ss.par(0.3, bounds=[0.1, 1])), data=data, **base).fit(method='optuna', sampler=optuna.samplers.QMCSampler(seed=1), n_trials=20, verbose=0)
    assert type(fit.study.sampler).__name__ == 'QMCSampler'

    strata = dict(age=[0, 15], risk=['lo', 'hi'])
    truth = np.array([[0.4, 0.9], [0.3, 0.5]])
    res = ss.Sim(model(ss.by(truth, dims=['age', 'risk']), strata), group_results=['sir.cases'], **base).run().results.sir.cases
    weeks = np.arange(0, 56, 7)
    data = pd.DataFrame({f'cases[age={a}, risk={r}]':np.add.reduceat(res.select(age=a, risk=r).values[:56], weeks) for a in ['0-14', '15+'] for r in ['lo', 'hi']}) # Weekly totals
    data['time'] = weeks
    beta = ss.par(ss.by(np.full((2, 2), 0.5), dims=['age', 'risk']), bounds=[0.1, 1.5])
    fit = ss.Sim(model(beta, strata), data=data, **base).fit(method='nelder-mead', verbose=0)
    assert list(fit.table.par) == ['beta[0-14,lo]', 'beta[0-14,hi]', 'beta[15+,lo]', 'beta[15+,hi]']
    assert np.allclose(fit.pars.beta.array, truth, atol=0.01)
    sim = ss.Sim(model(beta, strata), **base).restart(pars={'beta[15+,lo]': 1.2}) # One combination set by name, as the fit labels it
    assert sim.diseases.sir.pars.beta.raw.array[1, 0] == 1.2
    assert ss.fitting.with_level(ss.by(patch=dict(b=0.2, a=0.9)), 1, 0.5).given['patch'] == dict(b=0.2, a=0.5) # Values by label are set by label
    return fit


def test_pars_by_level():
    sc.heading('Testing values by level set by name: ss.par in a table given to ss.by(), and one value per level with the sim (not the disease) stratified')
    kw = dict(total_pop=10_000, unit='day', stop=60, verbose=0)
    S, I, R = ss.states('S I R')
    ps = [ss.par(0.3, bounds=[0.05, 1], name=f'b{i}') for i in range(4)]
    table = ss.by(dict(age=['0-14', '0-14', '15+', '15+'], patch=['a', 'b', 'a', 'b'], value=ps))
    sir = ss.Disease(S >> I @ table*I, I >> R @ ss.days(8), init=dict(I=0.01), name='sir').stratify(age=[0, 15], patch=['a', 'b'])
    sim = ss.Sim(sir, **kw)
    cases = lambda **pars: sim.restart(pars=pars).run().results.sir.infection.sum()
    assert cases(b0=0.9, b1=0.9, b2=0.9, b3=0.9) > 1.1*cases(b0=0.3, b1=0.3, b2=0.3, b3=0.3) # A copy of the module (the sim's) still reads its parameters in the table
    S, I, R = ss.states('S I R')
    beta = ss.par(ss.by(age=[0.3, 0.3]), bounds=[0.05, 1])
    sim = ss.Sim(ss.Disease(S >> I @ beta*I, I >> R @ ss.days(8), init=dict(I=0.01), name='sir'), stratify=dict(age=[0, 15]), **kw)
    assert cases(**{'beta[0-14]': 0.6}) > cases(**{'beta[0-14]': 0.3}) + 100 # The levels of the sim's stratification, by label
    return sim


@sc.timer()
def test_emulator_stochastic():
    sc.heading('Testing the emulator on a stochastic sim, whose chance makes the posterior wider than that of its ODE: against the particle filter on a grid')
    beta = ss.par(0.4, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(5), ss.outcome(infection, name='cases', likelihood=ss.poisson()), init=dict(I=0.005), name='sir')
    pars = dict(total_pop=2000, unit='day', stop=42, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.35), solver='binomial', rand_seed=3, **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, solver='binomial', **pars)

    runner = sim.new().init()
    filt = ss.fitting.ParticleFilter(runner)
    grid = np.linspace(0.2, 0.6, 41)
    loglik = []
    for b in grid:
        runner.restart(pars=dict(beta=b))
        loglik.append(filt(n_particles=300, rand_seed=1))
    cdf = np.cumsum(np.exp(loglik - np.max(loglik)))
    lo, mid, hi = np.interp([0.025, 0.5, 0.975], cdf/cdf[-1], grid + (grid[1] - grid[0])/2)

    fit = sim.fit(method='emulator', samples=400, workers=1)
    t = fit.table.iloc[0]
    assert fit.diagnostics.evaluations > 400 and len(fit.samples) == 400 and len(fit.trajectories) == 400
    assert np.allclose([t.lower, t['median'], t.upper], [lo, mid, hi], atol=0.12*(hi - lo)), (t, lo, mid, hi)
    ode = sim.new(solver='ode').fit(method='emulator', samples=200).table.iloc[0]
    assert ode.upper - ode.lower < 0.7*(hi - lo) # The ODE takes no account of chance in the epidemic
    assert len(fit.project(n_runs=3).sims) == 3
    return fit


if __name__ == '__main__':
    test_particle_filter()
    test_fitted_mobility()
    test_fit_what_is_not_a_parameter()
    test_fit_arrays()
    test_fit_fresh_seeds()
    test_fit_bounds_and_combinations()
    test_pars_by_level()
