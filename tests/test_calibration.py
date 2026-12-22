"""
Test calibration
"""

#%% Imports and settings
import starsim as ss
import starsim.fitting
import os
import tempfile
import numpy as np
import pandas as pd
import sciris as sc
import scipy.optimize as spo
import scipy.special as spsp
import scipy.stats as sps
import pytest
from unittest import mock


#%% Define the tests


@sc.timer()
def test_best_trial():
    sc.heading('Testing that a search of a deterministic sim that ends short of its best point gives that point, and that an unknown method is refused')
    beta = ss.par(0.3, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    sir = ss.Disease(S >> I @ beta*I, I >> R @ ss.days(8), init=dict(I=0.01), name='sir')
    pars = dict(total_pop=10_000, unit='day', stop=60, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().to_synthetic_data('I')
    search = spo.minimize
    def stalled(fun, x0, **kwargs): # As SciPy's CG did after a failed line search: back at the start, having tried better
        res = search(fun, x0, **kwargs)
        res.x, res.fun = x0, fun(x0)
        return res
    with mock.patch.object(spo, 'minimize', stalled):
        fit = ss.Sim(sir, data=data, **pars).fit(method=ss.fitting.method('nelder-mead', scan=0), verbose=0)
    assert np.isclose(fit.pars.beta, 0.5, rtol=0.01) and fit.objective <= fit.trials.objective.min()*1.001
    with pytest.raises(ValueError):
        ss.Sim(sir, data=data, **pars).fit(method='cg', verbose=0)

    # Stages: the fit of each is kept
    nm = ss.fitting.method('nelder-mead', scan=0, maxiter=20)
    fit = ss.Sim(sir, data=data, **pars).fit(method=[nm, nm], verbose=0)
    assert len(fit.stages) == 2 and fit.stages[1] is fit and fit.objective <= fit.stages[0].objective

    # By default, a fit with likelihoods is by Gauss-Newton, which needs no JAX, and takes any likelihood (e.g. a function)
    dur = ss.par(ss.days(8), bounds=[3, 15])
    k = ss.par(0.5, bounds=[0.1, 1])
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ dur, ss.outcome(k*infection, name='seen'), init=dict(I=0.01), name='sir')
    data = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().to_synthetic_data('seen')
    normal = lambda observed, model: -0.5*((observed - model)/(0.1*model + 1))**2
    fit = ss.Sim(sir, data=data, **pars).fit(likelihood=dict(seen=normal), verbose=0)
    assert fit.method == 'gauss-newton' and np.isclose(fit.pars.beta, 0.5, rtol=0.05)
    with mock.patch.object(ss.fitting.problem, 'no_jax', lambda: 'JAX is not installed'): # Without JAX, gradients by finite differences
        fit = ss.Sim(sir, data=data, **pars).fit(likelihood=ss.normal(std=1), verbose=0)
    assert fit.method == 'gauss-newton' and np.isclose(fit.pars.beta, 0.5, rtol=0.05)

    # A likelihood of the whole sim, with data of its own, for the methods that need only its value
    I_true = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().results.sir.I.values
    whole = lambda sim: -0.5*np.sum(((sim.results.sir.I.values - I_true)/50)**2)
    sim = ss.Sim(sir, **pars)
    assert np.isclose(sim.fit(pars=['beta', 'dur'], likelihood=whole, verbose=0).pars.beta, 0.5, rtol=0.02)
    posterior = sim.fit(pars=['beta'], likelihood=whole, method='smc', samples=40, chains=1, workers=1, verbose=0)
    assert np.isclose(posterior.samples.beta.mean(), 0.5, rtol=0.02)
    for method in ['gauss-newton', 'nuts', 'abc-smc']:
        with pytest.raises(ValueError, match='the likelihood is a function of the sim'):
            sim.fit(likelihood=whole, method=method, verbose=0)
    return fit


@sc.timer()
def test_fit_keywords():
    sc.heading('Testing a method with its settings as keywords, likelihoods for every series or none, fit.loglik() and fit.mismatch() (and loglik() of a sim restarted but not run), the checks of a fit, a traced seasonal amplitude, and sim.optimize()')
    beta = ss.par(0.3, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases'), init=dict(I=0.01), name='sir')
    pars = dict(total_pop=10_000, unit='day', stop=40, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().to_synthetic_data(['cases', 'I'], resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, **pars)
    fit = sim.fit(likelihood=ss.poisson(), method='nelder-mead', scan=2) # One likelihood for every series; a setting of the method as a keyword
    assert fit.measure == 'negative log-likelihood' and np.isclose(fit.pars.beta, 0.5, rtol=0.05) and fit.objective < fit.objective_before
    assert np.isclose(fit.loglik(), -fit.objective) and fit.loglik() == ss.fitting.loglik(fit.sim, likelihood=ss.poisson()) # By the fit's own likelihood
    assert fit.mismatch() == ss.fitting.mismatch(fit.sim) and set(fit.loglik(by_series=True).keys()) == {'cases', 'I'}
    assert fit.diagnostics.evaluations == len(fit.trials) # Every evaluation, as SciPy's search scored it

    # The checks of a fit: the posterior predictive at each data point, a rolling origin, and the best values recovered from data drawn at them
    pred = fit.check_predictive(n_runs=50).table
    assert len(pred) == 2*len(data) and pred.inside.mean() >= 0.8 and (pred.lower < pred.upper).all() and (pred.lower % 1 == 0).all() # The likelihood's noise, not the model's band; drawn counts, so whole
    cv = fit.cross_validate(folds=2, n_runs=20)
    first = cv.predictions[cv.predictions.fold == 0]
    assert all(f.method == 'nelder-mead' for f in cv.fits) and len(cv.table) == 4 and cv.table.converged.all()
    assert cv.fits[0].sim.data.dropna(how='all').index.max() < first.time.min() == cv.table.origin[0] + 7 # Fitted to the data before what it predicts
    assert np.isfinite(cv.table.skill).any() and cv.table.skill.max() > 0 # Better than persistence somewhere, near the peak
    rec = fit.check_recovery(reps=1)
    assert rec.data[0].notna().equals(fit.sim.data.notna()) and rec.fits[0].method == 'nelder-mead' # Drawn at the data's points, and fitted the same way
    assert np.isclose(rec.table.estimate[0], fit.pars.beta, rtol=0.05) and 'inside' not in rec.table # A best fit has no interval
    disp = sim.fit(likelihood=ss.nbinom(n=ss.par(10, bounds=[1, 500], name='dispersion')), method='nelder-mead', scan=0) # A likelihood's own parameter is not the sim's, so a projection leaves it out
    assert 'dispersion' not in disp.pars and 'dispersion' in disp.scoring.lik_pars and 'dispersion' in list(disp.table['par']) and disp.project(stop=50).results.sir.cases.values.shape[-1] == 51
    assert disp.refit(data).table.initial.tolist() == disp.table.initial.tolist() # A refit starts the dispersion where the fit did, not at its best value
    assert ss.fitting.loglik(fit.sim, likelihood=ss.nbinom(n=1/ss.par(0.1, name='k'))) == ss.fitting.loglik(fit.sim, likelihood=ss.nbinom(n=10)) # An expression of a parameter is worked out
    with pytest.raises(RuntimeError, match='run it first'): # Restarted but not run: no results to score, rather than the last run's
        ss.fitting.loglik(ss.Sim(sir, data=data, **pars).run().restart(pars=dict(beta=0.6)), likelihood=ss.poisson())
    # A fitted seasonal amplitude, traced by JAX (as NUTS traces it): the log-density's gradient matches finite differences
    amp = ss.par(0.1, bounds=[0, 0.5], name='amp')
    yearly = pd.DataFrame(dict(year=np.arange(2001, 2006), **{'sir.infection': np.full(5, 3000)}))
    for init in [dict(init_prev=0.01), dict(init='equilibrium')]: # Also from an equilibrium, solved within the trace
        seas = ss.Disease(S >> I @ ss.seasonal(mean=ss.peryear(30), amplitude=amp, peak=0)*I, I >> R @ ss.days(10), R >> S @ ss.years(2), name='sir', **init)
        ld = ss.Sim(seas, total_pop=1e5, start=2000, stop=2006, dt=ss.days(7), data=yearly, verbose=0).log_density(likelihood=ss.poisson())
        eps = 1e-6
        assert np.isclose(ld.grad(ld.x0)[0], (ld(ld.x0 + eps) - ld(ld.x0 - eps))/(2*eps), rtol=1e-4), init
    # Spending allocated to reach a goal
    S, I, R = ss.states(3)
    a, b = ss.par(50.0, name='spend_a'), ss.par(50.0, name='spend_b') # Program a cuts transmission twice as much as b
    cov = lambda spend: np.minimum(spend/0.01/(S + I + R).total, 1)
    sir = ss.Disease(S >> I @ 0.3*(1 - 0.5*cov(a) - 0.25*cov(b))*I.frac, I >> R @ ss.days(10), init_n=dict(I=10), name='sir')
    sim = ss.Sim(sir, total_pop=10_000, unit='day', stop=100, verbose=0)
    best = sim.optimize(ss.fitting.minimize('sir.R'), spend=['spend_a', 'spend_b'])
    assert best.value < best.value_before and best.alloc['spend_a'] > best.alloc['spend_b'] # The program that does more gets more

    # Parameters that the data can tell apart only by their product: not when one also appears alone, as in an outcome (rho*infection)
    def pairs(cases):
        S, I, R, F = ss.states('S I R F')
        rho, cfr = ss.par(0.3, bounds=[0.05, 1]), ss.par(0.02, bounds=[0.005, 0.06])
        infection = S >> I @ ss.perday(0.3)*I
        outcomes = dict(cases=ss.outcome(rho*infection)) if cases else {}
        dis = ss.Disease(infection, ss.Transition(I, {F: rho*cfr, R: None}, dur=ss.days(7)), **outcomes, init_prev=0.01, name='px')
        return ss.fitting.product_pairs(ss.Sim(dis, total_pop=1e4, unit='day', stop=10, verbose=0).init(), ['rho', 'cfr'])
    assert pairs(cases=False) == [('rho', 'cfr', 'product')] and pairs(cases=True) == []
    assert 'solver="ode"' in ss.fitting.ParticleFilter.reason(ss.Sim(ss.SIR(), unit='day', stop=10, verbose=0)) # A sim not yet initialized is

    # A ridge: early growth determines only beta - 1/dur, so searches that agree on the score end far apart, with a note; and a fit without the priors, which the sim keeps
    S, I, R = ss.states(3)
    ridge = lambda beta, dur: ss.Sim(ss.Disease(S >> I @ beta*I, I >> R @ dur, init_prev=1e-4, name='sir'), total_pop=1e6, unit='day', stop=25, verbose=0)
    dur = ss.par(ss.days(5), bounds=[2, 100], prior=ss.normal(20, 1))
    sim = ridge(ss.par(0.2, bounds=[0.1, 2]), dur)
    sim.data = ss.SimData(pd.DataFrame(dict(time=np.arange(26), prevalence=ridge(0.3, ss.days(10)).run().results.sir.prevalence.values)))
    fit = sim.fit(likelihood=dict(prevalence=ss.normal(std=1e-3)), method='nelder-mead', priors=False)
    assert fit.converged and fit.measure == 'negative log-likelihood' and any('ended far apart in "dur"' in note for note in fit.sim.notes)
    assert dur.prior is not None
    return fit


@sc.timer()
def test_fit_start():
    sc.heading('Testing fitting the start date (bounds as text, a date back, sensitivity over runs of different lengths), and a fit that cannot start saying which row and why')
    beta = ss.par(0.3, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases', likelihood=ss.poisson()), init_n=dict(I=10), name='sir')
    pars = dict(total_pop=10_000, stop='2024-04-01', verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.5), start='2024-01-15', **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, pars=dict(beta=0.5), start=ss.par('2024-01-10', bounds=['2024-01-01', '2024-02-01']), **pars)
    fit = sim.fit(pars=['start'], method='nelder-mead', scan=0)
    assert isinstance(fit.pars.start, ss.date) and isinstance(fit.table.best[0], ss.date)
    assert abs(fit.pars.start.years - ss.date('2024-01-15').years)*365 <= 3, fit.pars.start # The true start
    with pytest.warns(match='outside the simulated period'): # A fit to only some of the data
        ss.Sim(sir, data=data, start='2024-01-15', **sc.mergedicts(pars, dict(stop='2024-03-01'))).fit(pars=['beta'], method='nelder-mead', scan=0, verbose=0)
    seed = ss.Event(S >> I, n=5, when=ss.par('2024-01-20', bounds=['2024-01-16', '2024-01-30'], name='beta')) # A name the model has too
    with pytest.raises(ValueError, match='both called "beta"'):
        ss.Sim(sir, interventions=seed, data=data, start='2024-01-15', **pars).fit(verbose=0)
    assert list(sim.sensitivity_analysis(n=8, verbose=False).index) == ['beta', 'start']
    lagged = lambda delay: ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases', delay=delay, likelihood=ss.poisson()), init_n=dict(I=10), name='sir') # An outcome's delay, exponential as a duration is, fitted
    lag_data = ss.Sim(lagged(ss.days(8)), pars=dict(beta=0.5), start='2024-01-15', **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    lag = ss.Sim(lagged(ss.par(ss.days(3), bounds=[ss.days(1), ss.days(15)], name='delay')), data=lag_data, pars=dict(beta=0.5), start='2024-01-15', **pars).fit(pars=['delay'], method='nelder-mead', scan=0)
    assert abs(lag.pars.delay.days - 8) < 1.5, lag.pars.delay
    engine = lag.sim.diseases.sir.engine # A delay between whole days is split between them, as events spread over a day would be, not rounded, so the fit is smooth in it
    assert np.allclose(engine.delay_kernel(ss.constant(ss.days(2.3))), [0, 0, 0.7, 0.3]) and np.allclose(engine.delay_kernel(ss.uniform(ss.days(2), ss.days(3))), [0, 0, 0.5, 0.5])
    gamma = lambda mean: ss.gamma(mean=mean, std=ss.days(2)) # A parameter inside a distribution: of a dwell time, which a compartmental run lays out as stages when the sim is built, so each value is a new sim; and of a delay
    staged = lambda dur, delay: ss.Disease(infection, I >> R @ gamma(dur), ss.outcome(0.5*infection, name='cases', delay=gamma(delay), likelihood=ss.poisson()), init_n=dict(I=10), name='sir')
    stage_data = ss.Sim(staged(ss.days(8), ss.days(8)), pars=dict(beta=0.5), start='2024-01-15', **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(staged(ss.par(ss.days(5), bounds=[2, 15], name='dur'), ss.par(ss.days(8), bounds=[2, 15])), data=stage_data, pars=dict(beta=0.5), start='2024-01-15', **pars)
    fit = sim.fit(pars=['dur'], method='nelder-mead', scan=0)
    assert abs(fit.pars.dur.days - 8) < 1, fit.pars.dur
    assert 'cases_delay_mean' in fit.sim.diseases.sir.pars # The delay's, found to fit too
    bad = data.copy()
    bad.loc[3, 'cases'] = -2
    with pytest.raises(ValueError, match=f'cases at {bad.date[3].date()} is -2, which ss.poisson'):
        ss.Sim(sir, data=bad, start='2024-01-15', **pars).fit(verbose=0)

    # An ODE that would be stepped in Python for every run is refused, with every reason and what to write instead, unless asked for
    def look(sim):
        return
    S, I, R = ss.states(3)
    death = R >> ss.dead @ ss.days(50)
    stepped = ss.Disease(S >> I @ beta*I, I >> R @ ss.days(8), death=death, replace=ss.birth(S, when=death, children=1), wane=ss.Transition(R, S, when=R.n > 1e6), init_n=dict(I=10), name='sir')
    stepped = ss.Sim(stepped, data=data.rename(columns=dict(cases='I')), interventions=look, start='2024-01-15', solver='ode', **pars)
    with pytest.raises(ss.CapabilityError, match='(?s)look has a step.*ss.modify.*"wane" is triggered by.*require_compiled=False'):
        stepped.fit()
    stepped.run() # A run on its own is not refused
    quick = dict(method='nelder-mead', scan=0, maxiter=1, verbose=0)
    with ss.options.context(require_compiled=False): # The option decides, unless the fit says
        stepped.fit(**quick)
        with pytest.raises(ss.CapabilityError):
            stepped.fit(require_compiled=True, **quick)
    with ss.options.context(require_compiled=True): # An error in any run, also in another process
        stepped.fit(require_compiled=False, **quick)
        for run in [stepped.copy().run, lambda: ss.parallel(stepped, n_runs=2, workers=2)]:
            with pytest.raises(ss.CapabilityError, match='look has a step'):
                run()

    def blowup(sim): # A run that raises at some points (e.g. a model with no equilibrium there) is scored as impossible, unless die=True
        if sim.diseases.sir.results.I[sim.ti] > 5_000:
            raise ValueError('no equilibrium here')
    with pytest.warns(RuntimeWarning, match='raised an error at'):
        raised = ss.Sim(sir, data=data, interventions=blowup, start='2024-01-15', **pars).fit(pars=['beta'], method='nelder-mead', scan=0, require_compiled=False) # Since blowup() is called at each step
    assert raised.diagnostics.raised > 0 and abs(raised.pars.beta - 0.5) < 0.05
    with pytest.raises(ValueError, match='no equilibrium'):
        ss.Sim(sir, data=data, interventions=blowup, start='2024-01-15', **pars).fit(pars=['beta'], method='nelder-mead', scan=0, die=True, require_compiled=False)
    return fit


@sc.timer()
def test_posterior_choices():
    sc.heading('Testing prior draws truncated to the bounds, ABC-SMC (refused for a deterministic sim, and with no claim of convergence), and the default fit of an ODE without JAX')
    # Prior draws: a normal prior truncated to the bounds, as the samplers use it, not clipped to them (which put 31% of the draws at the bound)
    beta = ss.par(0.3, bounds=[0.1, 0.5], prior=ss.normal(0.45, 0.1), name='beta')
    S, I, R = ss.states(3)
    sim = ss.Sim(ss.Disease(S >> I @ beta*I, I >> R @ ss.days(8), init=dict(I=0.01), name='sir'), unit='day', stop=30, verbose=0)
    draws = np.array(ss.fitting.prior_draws(sim, 2000, rand_seed=1)['beta'])
    truncated = sps.truncnorm((0.1 - 0.45)/0.1, (0.5 - 0.45)/0.1, loc=0.45, scale=0.1)
    assert 0.1 < draws.min() and draws.max() < 0.5 and abs(draws.mean() - truncated.mean()) < 3*truncated.std()/np.sqrt(len(draws))

    # Two diseases with a beta of their own: each is drawn, named as sim.new() takes it
    two = lambda name, b: ss.Disease(S >> I @ ss.par(b, bounds=[b - 0.05, b + 0.05])*I, I >> R @ ss.days(8), init=dict(I=0.01), name=name)
    sim2 = ss.Sim([two('a', 0.15), two('b', 0.55)], total_pop=1000, unit='day', stop=30, verbose=0)
    draws = ss.fitting.prior_draws(sim2, 3, rand_seed=1)
    assert list(draws.keys()) == ['a.beta', 'b.beta']
    new = sim2.new(pars={k:v[0] for k,v in draws.items()}).init()
    assert new.diseases.b.pars.beta.value == draws['b.beta'][0]

    # A rate per year in a sim in days: its draws stay typed, and a bare number is in its unit (per year), whatever unit=, checked against its bounds
    wane = ss.par(ss.peryear(1), bounds=[ss.peryear(0.5), ss.peryear(2)], name='wane')
    sim3 = ss.Sim(ss.Disease(S >> I @ 0.3*I, I >> R @ ss.days(8), R >> S @ wane, init=dict(I=0.01), name='sir'), unit='day', stop=30, verbose=0)
    assert all(isinstance(v, ss.peryear) and 0.5 <= v.value <= 2 for v in ss.fitting.prior_draws(sim3, 4, rand_seed=1)['wane'])
    assert sim3.new(pars=dict(wane=1.5)).init().diseases.sir.pars.wane.raw == ss.peryear(1.5)
    with pytest.raises(ValueError, match='outside its bounds'):
        sim3.new(pars=dict(wane=3)).init()

    # Synthetic data drawn from a lognormal given by its log_std, as its log-likelihood reads it
    vals = ss.fitting.draw(ss.lognormal(log_std=0.3), np.full(20_000, 100.0), np.random.default_rng(1))
    assert abs(np.log(vals).std() - 0.3) < 0.01 and abs(vals.mean() - 100) < 1

    # ABC-SMC: refused for a deterministic sim, whose width it would set by the number of generations; for a stochastic one, it reports its tolerance rather than convergence
    beta = ss.par(0.3, bounds=[0.1, 1])
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases'), init=dict(I=0.01), name='sir')
    pars = dict(total_pop=2000, unit='day', stop=40, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.5), **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    abc = ss.fitting.method('abc-smc', samples=20, generations=2)
    with pytest.raises(ss.CapabilityError): # Refused for a deterministic sim
        ss.Sim(sir, data=data, **pars).fit(method=abc, likelihood=ss.poisson())
    fit = ss.Sim(sir, data=data, solver='binomial', **pars).fit(method=abc)
    diag = fit.diagnostics
    assert fit.converged is None and 'approximate posterior' in fit.why and np.isfinite(diag.tolerance) and 1 <= diag.generations <= 2 and 0 < diag.acceptance[0] <= 1

    # An ODE that JAX can't run (here, for a module written as code): L-BFGS-B with SciPy's finite differences for three parameters, and particle MCMC for a posterior
    dur, k = ss.par(ss.days(8), bounds=[3, 15]), ss.par(0.5, bounds=[0.1, 1])
    sir = ss.Disease(infection, I >> R @ dur, ss.outcome(k*infection, name='cases', likelihood=ss.poisson()), init=dict(I=0.01), name='sir')
    pars = dict(total_pop=10_000, unit='day', stop=60, verbose=0, interventions=lambda sim: None)
    data = ss.Sim(sir, pars=dict(beta=0.5, k=0.3), **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    fit = ss.Sim(sir, data=data, **pars).fit(method=ss.fitting.method('l-bfgs-b', scan=0, maxiter=5), require_compiled=False, verbose=0) # A few steps, by SciPy's finite differences
    assert fit.objective < fit.objective_before
    return fit


@sc.timer()
def test_pmcmc():
    sc.heading('Testing particle MCMC: on an ODE (the exact likelihood), chains from different starts, and projections that continue the runs kept with the draws')
    beta = ss.par(0.3, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases', likelihood=ss.poisson()), init=dict(I=0.001), name='sir')
    pars = dict(total_pop=2000, unit='day', stop=80, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.4), **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, **pars)

    # On an ODE, the same random walk on the exact likelihood, with chains from different points of the scan
    grid = np.linspace(0.36, 0.44, 101)
    runner = sim.new().init()
    loglik = np.array([ss.fitting.loglik(runner.restart(pars=dict(beta=b)).run()) for b in grid])
    cdf = np.cumsum(np.exp(loglik - loglik.max()))
    lo, hi = np.interp([0.025, 0.975], cdf/cdf[-1], grid) # The exact 95% interval
    with mock.patch.object(ss.fitting.problem, 'pmmh', wraps=ss.fitting.pmmh) as called:
        fit = sim.fit(method=ss.fitting.method('pmcmc', draws=300, warmup=300, chains=3, parallel=False))
    z0 = called.call_args.args[1]
    assert len(np.unique(z0.round(6), axis=0)) == 3 # Each chain from its own start
    t = fit.table
    assert abs(t.lower[0] - lo) < 0.003 and abs(t.upper[0] - hi) < 0.003, (t.lower[0], t.upper[0], lo, hi)
    assert fit.trajectories is None # An ODE's run at each draw is its trajectory
    assert fit.diagnostics.evaluations == len(fit.trials) + 3*(300 + 300 + 1) # The scan's, and each chain's: its start, warm-up, and draws

    # With draws='auto' (the default), the chains are taken further in batches until they agree, with enough effective draws, and no further
    auto = sim.fit(method=ss.fitting.method('pmcmc', warmup=300, chains=3, parallel=False, batch=100), verbose=False)
    n = len(auto.samples)//3
    assert n % 100 == 0 and n < 20_000, n
    assert auto.table.rhat.max() <= 1.01 and auto.table.ess.min() >= 400, auto.table
    draws = np.stack([auto.samples[auto.samples.chain == c][['beta']].to_numpy() for c in range(3)])
    rhat, ess = ss.fitting.diagnose(draws[:, :n - 100]) # One batch fewer was not yet enough
    assert not (np.all(rhat <= 1.01) and np.all(ess >= 400)), (rhat, ess)

    # A stochastic sim: a run drawn from the filter with each draw, which a projection continues
    sim = ss.Sim(sir, data=data.iloc[:6], solver='binomial', **pars) # Data to day 42
    fit = sim.fit(method=ss.fitting.method('pmcmc', draws=40, warmup=40, chains=2, particles=50, parallel=False))
    assert len(fit.trajectories) == len(fit.samples)
    assert all(len(line.get_xdata()) == 6 for line in fit.plot().axes[0].lines) # The model's weekly cases, over the same weeks as the data
    path = fit.trajectories[-1].sir
    assert path.ti == 42 and path.stocks.sir.shape == (42, 3)
    weekly = 0.5*path.flows.sir[:, 0].reshape(6, 7).sum(axis=1) # The cases expected in the run, which follows the data
    assert np.all(np.abs(weekly - data.cases.values[:6]) < 5*np.sqrt(data.cases.values[:6]) + 5)
    proj = fit.project(n_runs=5, rand_seed=1, stop=100)
    rows = fit.samples.sample(n=5, random_state=1).index # The draws projected
    for k,i in enumerate(rows):
        assert np.array_equal(proj.results.sir.I.values[k, :42], fit.trajectories[i].sir.stocks.sir[:, 1]) # Up to the last data point, the run kept
    assert len(set(proj.results.sir.I.values[:, 41])) > 1 and proj.results.sir.I.values.shape == (5, 101)
    vx = fit.project(dict(vx=ss.vaccinate(efficacy=0.9, coverage=0.5, when=[60])), n_runs=5, rand_seed=1, stop=100, restart=False) # A vaccine adds a dimension (who holds it), which the runs continue in
    assert np.array_equal(vx.results.sir.I.values[:, :60], proj.results.sir.I.values[:, :60]) # The same runs until it is given
    T = ss.State('T') # A new step of care, which the runs continue into, starting empty; with a new stratification, split by its fractions
    care = ss.Disease(infection, I >> R @ ss.days(8), I >> T @ ss.days(20), T >> R @ ss.days(2), ss.outcome(0.5*infection, name='cases'), init=dict(I=0.001), name='sir')
    care = fit.project(dict(base=None, care=dict(diseases=care), risk=dict(diseases=sir.copy().stratify(risk={'low':0.7, 'high':0.3}))), n_runs=5, rand_seed=1, stop=100, restart=False)
    assert np.array_equal(care.results.sir.I.values[:5, :42], care.results.sir.I.values[5:10, :42]) and care.results.sir.I.values.shape == (15, 101)
    # IF2, with a fitted rate that also has a parameter that is not fitted
    gamma, k = ss.par(0.1, bounds=[0.05, 0.3], name='gamma'), ss.par(1.0, name='k')
    sis = ss.Disease(S >> I @ 0.3*I, I >> R @ gamma*k, init=dict(I=0.01), name='sir')
    truth = ss.Sim(sis, total_pop=1000, unit='day', stop=60, solver='binomial', verbose=0).run().results.sir
    fit2 = ss.Sim(sis, total_pop=1000, unit='day', stop=60, solver='binomial', verbose=0, data=pd.DataFrame(dict(I=truth.I.values[::5]), index=truth.timevec[::5]))
    fit2 = fit2.fit(method=ss.fitting.method('if2', particles=50, iterations=3, chains=1), likelihood=ss.poisson(), rand_seed=1, verbose=False)
    assert 0.05 <= fit2.table.best[0] <= 0.3
    assert fit2.diagnostics.evaluations == 11 + 3 + 5 # The passes of the filter: scoring 11 starts, the chain's 3, and 5 scoring its estimate

    proj = fit.project(n_runs=5, rand_seed=1, stop=100, restart=True) # Each draw from the start instead
    assert proj.results.sir.I.values.shape == (5, 101) and proj.sims[0].results_ready
    vaccination = ss.vaccinate(efficacy=0.9, start=50, coverage=lambda sim: 0.5) # An intervention the kernels don't take, so the runs can't be continued
    with pytest.warns(RuntimeWarning, match='from the start'):
        proj = fit.project(dict(vx=vaccination), n_runs=3, rand_seed=1, stop=100)
    assert proj.sims[0].results_ready
    return fit


@sc.timer()
def test_ridge():
    sc.heading('Testing Gauss-Newton and the emulator on the start of an outbreak, which hardly separates transmission from recovery: against the exact posterior on a grid')
    beta, gamma = ss.par(0.5, bounds=[0.05, 1.5]), ss.par(0.3, bounds=[0.01, 1.2])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ gamma*I, ss.outcome(infection, name='cases', likelihood=ss.poisson()), init=dict(I=1e-4), name='sir')
    pars = dict(total_pop=1e5, unit='day', stop=42, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.3, gamma=0.2), **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, **pars)

    runner = sim.new().init()
    diffs, gammas = np.linspace(0.087, 0.108, 25), np.linspace(0.06, 0.36, 25) # Across the ridge, which is narrow, and along it
    logpost = np.array([[ss.fitting.loglik(runner.restart(pars=dict(beta=g + d, gamma=g)).run()) for g in gammas] for d in diffs])
    cdf = np.cumsum(np.exp(logpost - logpost.max()).sum(axis=0))
    exact = np.interp([0.025, 0.5, 0.975], cdf/cdf[-1], gammas + (gammas[1] - gammas[0])/2) # Each sum is up to the far edge of its cell

    fit = sim.fit(method='gauss-newton')
    assert fit.converged and -fit.objective >= logpost.max()
    post = sim.fit(method='emulator', samples=300)
    t = post.table.set_index('par').loc['gamma']
    assert post.converged and len(post.samples) == 300
    assert np.allclose([t.lower, t['median'], t.upper], exact, atol=0.1*(exact[2] - exact[0])), (t, exact)
    disp = sim.fit(method='gauss-newton', likelihood=ss.nbinom(n=ss.par(5, bounds=[1, 1e4], name='dispersion'))) # A value of the likelihood itself changes no model value
    assert disp.converged and abs(disp.objective - fit.objective) < 0.1 # The data are Poisson, which a negative binomial nears as its dispersion grows
    with pytest.raises(ss.CapabilityError): # Agents have no particle filter
        sim.new(solver='abm', n_agents=1000).fit(method='emulator')

    run = ss.fitting.Problem.run
    def fails(self, x, **kwargs): # Away from the best values, a run raises an error: skipped, as with the other methods
        if x[0] > 0.6:
            raise RuntimeError('no such epidemic')
        return run(self, x, **kwargs)
    with mock.patch.object(ss.fitting.Problem, 'run', fails), pytest.warns(match='raised an error'):
        for method,kw in [('gauss-newton', {}), ('emulator', dict(samples=100))]:
            assert abs(sim.fit(method=method, verbose=0, **kw).objective - fit.objective) < 0.1, method
    return post


@sc.timer()
def test_smc():
    sc.heading('Testing SMC: the exact posterior and evidence of an ODE, a warning if max_runs stops it early, and runs kept with the draws of a stochastic sim')
    beta = ss.par(0.3, bounds=[0.1, 1])
    S, I, R = ss.states(3)
    infection = S >> I @ beta*I
    sir = ss.Disease(infection, I >> R @ ss.days(8), ss.outcome(0.5*infection, name='cases', likelihood=ss.poisson()), init=dict(I=0.001), name='sir')
    pars = dict(total_pop=2000, unit='day', stop=80, verbose=0)
    data = ss.Sim(sir, pars=dict(beta=0.4), **pars).run().to_synthetic_data('cases', resample='week', rand_seed=1)
    sim = ss.Sim(sir, data=data, **pars)

    # On an ODE: the interval and the log of the evidence (with the uniform prior over the bounds) from the exact likelihood on a grid
    grid = np.linspace(0.34, 0.46, 121)
    runner = sim.new().init()
    loglik = np.array([ss.fitting.loglik(runner.restart(pars=dict(beta=b)).run()) for b in grid])
    cdf = np.cumsum(np.exp(loglik - loglik.max()))
    lo, hi = np.interp([0.025, 0.975], cdf/cdf[-1], grid)
    log_evidence = spsp.logsumexp(loglik) + np.log(grid[1] - grid[0]) - np.log(0.9)
    fit = sim.fit(method='smc', samples=200, max_moves=4, workers=1) # Few steps, to be quick: the interval and the evidence are rougher
    t, diag = fit.table, fit.diagnostics
    assert fit.converged and diag.beta == 1 and set(fit.samples.chain) == {0, 1, 2, 3} and len(fit.samples) == 200 # 4 chains by default, sharing the population
    assert t.rhat[0] < 1.05 and 0 < t.ess[0] <= t.distinct[0] <= 200 # An R-hat, and an effective sample size of at most the distinct draws
    assert len(diag.log_evidence_chains) == 4 and np.isclose(diag.log_evidence, spsp.logsumexp(diag.log_evidence_chains) - np.log(4))
    assert abs(t.lower[0] - lo) < 0.003 and abs(t.upper[0] - hi) < 0.003, (t.lower[0], t.upper[0], lo, hi)
    assert abs(fit.diagnostics.log_evidence - log_evidence) < 0.5, (fit.diagnostics.log_evidence, log_evidence)
    assert fit.trajectories is None # An ODE's run at each draw is its trajectory
    draw = fit.samples.iloc[0] # Each draw's log-likelihood, and the log of its posterior density (here, with a uniform prior)
    ll = ss.fitting.loglik(sim.new(pars=dict(beta=draw.beta)).run())
    low, high = fit.table.low[0], fit.table.high[0]
    assert np.isclose(draw.loglik, ll) and np.isclose(draw.logpost, ll - np.log(high - low))

    # Stopped by max_runs= before the likelihood is wholly in: a warning, not an error
    with pytest.warns(ss.errors.NotConverged):
        short = sim.fit(method='smc', samples=50, workers=1, max_runs=200)
    assert not short.converged and short.diagnostics.beta < 1
    with tempfile.TemporaryDirectory() as folder: # Stopped by max_runs= with storage=, and resumed: the same as the fit straight through
        storage = os.path.join(folder, 'smc.obj')
        with pytest.warns(ss.errors.NotConverged):
            sim.fit(method='smc', samples=200, max_moves=4, workers=1, max_runs=700, storage=storage)
        resumed = sim.fit(method='smc', samples=200, max_moves=4, workers=1, storage=storage)
        early = resumed.refit(data.iloc[:8]) # Fitted afresh, not resumed from the storage of the fit to all the data
    assert np.array_equal(resumed.samples.beta, fit.samples.beta) and resumed.diagnostics.log_evidence == fit.diagnostics.log_evidence
    assert not np.array_equal(early.samples.beta, fit.samples.beta)
    with pytest.warns(ss.errors.NotConverged, match='max_time'): # And by max_time=
        short = sim.fit(method='smc', samples=50, workers=1, max_time=0)
    assert not short.converged and short.diagnostics.beta < 1

    # A prior that is not a product of one per parameter, by a penalty (here, ruling out beta > 0.4): the posterior and evidence under the prior it makes, uniform on [0.1, 0.4]
    keep = grid <= 0.4
    cdf = np.cumsum(np.exp(loglik[keep] - loglik.max()))
    lo, hi = np.interp([0.025, 0.975], cdf/cdf[-1], grid[keep])
    log_evidence = spsp.logsumexp(loglik[keep]) + np.log(grid[1] - grid[0]) - np.log(0.3)
    fit = sim.fit(method='smc', samples=200, max_moves=4, workers=1, penalty=lambda pars: np.inf if pars['beta'] > 0.4 else 0)
    t = fit.table
    assert fit.samples.beta.max() <= 0.4
    assert abs(t.lower[0] - lo) < 0.003 and abs(t.upper[0] - hi) < 0.003, (t.lower[0], t.upper[0], lo, hi)
    assert abs(fit.diagnostics.log_evidence - log_evidence) < 0.5, (fit.diagnostics.log_evidence, log_evidence)

    # One chain: no R-hat or effective sample size, only the distinct draws; and the posterior predictive over the draws
    one = sim.fit(method='smc', samples=50, max_moves=3, workers=1, chains=1)
    assert len(one.samples) == 50 and 'rhat' not in one.table and 'ess' not in one.table and one.table.distinct[0] <= 50
    pred = one.check_predictive(n_runs=20).table
    assert len(pred) == len(data) and pred.inside.mean() >= 0.8

    # It needs a likelihood
    with pytest.raises(ValueError):
        sim.fit(method='smc', likelihood=False, samples=50, workers=1)

    # A stochastic sim: the particle filter's estimate, and a run kept with each draw
    stoch = ss.Sim(sir, data=data.iloc[:6], solver='binomial', **pars)
    fit = stoch.fit(method='smc', samples=40, particles=30, workers=1, max_moves=3, chains=1) # One population, since 4 chains of 10 draws are too few to agree
    assert len(fit.trajectories) == len(fit.samples) == 40 and fit.trajectories[0].sir.ti == 42
    assert fit.converged and fit.diagnostics.loglik_sd < 2

    # Too noisy an estimate of the likelihood (one particle): the population sticks at lucky estimates, and the fit says so
    with pytest.warns(ss.errors.NotConverged, match='stuck'):
        noisy = stoch.fit(method='smc', samples=20, particles=1, workers=1, max_moves=2)
    assert not noisy.converged and noisy.diagnostics.loglik_sd > 2
    return fit


@sc.timer()
def test_stochastic_scoring():
    sc.heading('Testing how a stochastic sim is scored: by the particle filter in Optuna\'s search, by the mean of runs (labeled so) otherwise, and by the mean likelihood of runs in compare_models()')
    def make(solver='binomial', data=None):
        beta = ss.par(0.3, bounds=[0.1, 1], name='beta')
        S, I, R = ss.states(3)
        sir = ss.Disease(S >> I @ beta*I, I >> R @ ss.days(6), init_n=dict(I=5), name='sir')
        return ss.Sim(sir, data=data, total_pop=300, unit='day', stop=56, solver=solver, rand_seed=1, verbose=0)
    data = make().new(pars=dict(beta=0.35), rand_seed=7).run().to_synthetic_data('infection', resample='week')
    lik = dict(infection=ss.nbinom(n=5))

    # Optuna scores each point by the filter's estimate of the log-likelihood, with 100 trials for one parameter
    fit = make(data=data).fit(likelihood=lik)
    assert fit.method == 'optuna' and fit.measure == 'negative log-likelihood (estimated by a particle filter of 200 particles)'
    assert len(fit.scores) == 1 and fit.objective == fit.scores[0] and len(fit.study.trials) == 100 == fit.diagnostics.evaluations
    filt = lambda sim: ss.fitting.ParticleFilter(sim, likelihood=lik)(n_particles=50, rand_seed=1)
    assert filt(make(data=data).init()) == filt(make(data=data).run()) # A sim already run is filtered from its start, not from where it ended

    # compare_models() scores a stochastic model by the log of its mean likelihood over runs at the best-fit values, with seeds that are none of those the fit scored points by
    sims = dict(ode=make('ode', data=data), binomial=make(data=data))
    comp = ss.fitting.compare_models(sims, holdout=0.3, likelihood=lik, n_runs=10, method=ss.fitting.method('optuna', n_trials=10))
    train, test = comp.splits[0]
    best = comp.fits.binomial.sim
    p = comp.fits.binomial._problem()
    seeds = ss.fitting.check_seeds(p, 10, np.random.default_rng(p.rand_seed))
    assert min(seeds) > max(p.seeds)
    lls = [ss.fitting.loglik(best.new(rand_seed=seed).run(), data=test, likelihood=lik) for seed in seeds]
    assert np.isclose(comp.table.prediction_error.binomial, -(spsp.logsumexp(lls) - np.log(10))) and 'over 10 runs' in comp.measure
    assert np.isclose(comp.table.prediction_error.ode, -ss.fitting.loglik(comp.fits.ode.sim, data=test, likelihood=lik)) # A deterministic one is run once
    return fit


#%% Run as a script
if __name__ == '__main__':
    test_best_trial()
    test_fit_keywords()
    test_fit_start()
    test_posterior_choices()
    test_pmcmc()
    test_smc()
    test_stochastic_scoring()
