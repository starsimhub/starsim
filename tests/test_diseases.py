"""
Run tests of disease models
"""

# %% Imports and settings
import warnings
import pytest
from unittest import mock
import sciris as sc
import numpy as np
import starsim as ss
import starsim.library as ssl

n_agents = 2_000


@sc.timer()
def test_sir():
    sc.heading('Testing SIR dynamics')

    # The textbook SIR: a duration is the mean of an exponential, and nobody dies (Starsim v3's lognormal and deaths are ssl.AgentSIR's)
    kw = dict(total_pop=1e6, dur=ss.days(365), solver='ode', verbose=0)
    def closed(sir):
        cl = ss.modify(sir.pars.beta, multiply=0.6, when=ss.schedule(start=ss.days(30), stop=ss.days(90)))
        return ss.Sim(sir, interventions=cl, **kw).run().results.sir
    a = closed(ss.SIR(beta=ss.par(ss.perday(2.5/7)), dur_inf=ss.days(7), init_n=dict(I=100)))
    b = closed(ss.SIR(beta=ss.par(ss.perday(2.5/7)), dur_inf=ss.expon(mean=ss.days(7)), init_n=dict(I=100)))
    assert abs(a.infection.sum() - b.infection.sum())/b.infection.sum() < 0.01 # 714,770 each; 785,847 with Starsim v3's lognormal
    assert a.death.sum() == 0
    return a


@sc.timer()
def test_seir():
    sc.heading('Testing SEIR dynamics')

    seir = ss.SEIR(dur_exp=ss.lognormal(mean=ss.days(1)), dur_inf=ss.lognormal(mean=ss.days(10)), beta=ss.perday(0.05))
    sim = ss.Sim(n_agents=n_agents, diseases=seir, networks='random', dur=ss.years(1), dt=ss.days(1), verbose=0).run()
    seir = sim.diseases.seir
    res = sim.results.seir
    assert not (seir.E & seir.I).any(), 'Agents should not be in both E and I'
    assert np.allclose(res.prevalence, (res.E + res.I)/sim.results.alive), 'prevalence should be computed from E plus I'
    assert res.infection.min() >= 0 and res.infection[0] == res.S[0] - res.S[1], 'Seed infections should be excluded from incidence exactly once' # The first step's infections, not the seeds
    assert np.array_equal(res.infection.cum, np.cumsum(res.infection)), 'Cumulative infections should be the running sum of new infections'
    return sim


@sc.timer()
def test_aliases():
    sc.heading('Testing state aliases (of a disease written as code)')

    # A string alias points at another state, and a subclass can replace it with a callable
    class IsolationSIR(ssl.AgentSIR):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.define_states(
                ss.BoolState('isolated', label='Isolated'),
                reset = 'infectious', # Remove the inherited string alias before replacing it
                infectious = lambda self: self.infected & ~self.isolated, # Isolated agents don't transmit
            )
            return

        def set_prognoses(self, uids, sources=None):
            super().set_prognoses(uids, sources)
            self.isolated[uids] = True # Isolate everyone, so nobody transmits
            return

    sir = ssl.AgentSIR()
    assert sir.infectious is sir.infected, 'By default, infectious should be an alias of infected'

    sim = ss.Sim(n_agents=n_agents, diseases=IsolationSIR(init_prev=0.1, beta=ss.perday(0.5)), networks='random',
                 dur=ss.days(50), dt=ss.days(1), verbose=0).run()
    dis = sim.diseases.isolationsir
    res = sim.results.isolationsir
    assert (dis.infectious == (dis.infected & ~dis.isolated)).all(), 'The derived alias should combine the two states'
    assert res.infection.cum[-1] == 0, 'Isolated agents should not transmit'
    assert 'infectious' in res, 'A derived alias should generate an automatic result'
    assert res.infectious.max() == 0, 'Nobody is infectious, since everyone is isolated'

    return sim


@sc.timer()
def test_sis():
    sc.heading('Testing SIS dynamics')

    # The library SIS is declared, so it has an R0 and runs as an ODE when there is no network
    sis = ss.SIS(beta=ss.peryear(0.5), dur_inf=ss.years(5))
    assert np.isclose(sis.R0(), 2.5) # beta × the mean duration
    sis.pars.beta = sis.pars.beta*2 # In terms of its current value
    assert np.isclose(sis.R0(), 5)
    sim = ss.Sim(sis, verbose=0).init()
    sim.diseases.sis.pars.beta = ss.peryear(0.5)
    assert np.isclose(sim.diseases.sis.R0(), 2.5), 'Expected R0() to use a parameter set since the sim was initialized'
    sis.pars.beta = ss.peryear(0.5)
    ode = ss.Sim(sis, stop=100).run()
    assert isinstance(ode.solver, ss.solvers.ode) and np.isclose(ode.results.sis.prevalence[-1], 0.6, atol=0.01) # Endemic at 1 - 1/R0
    rt = ode.diseases.sis.Rt()
    assert np.isclose(rt[0], 2.5, rtol=0.01) and np.isclose(rt[-1], 1, atol=0.01) # R0 at the start, 1 at the endemic state
    year = ss.Sim(ss.SIS(beta=ss.perday(0.01)), unit='year', verbose=0).init().diseases.sis # A rate per day in a sim in years keeps its unit
    year.set_R0(4)
    assert np.isclose(year.R0(), 4) and isinstance(year.pars.beta.raw, ss.perday)
    before = year.pars.beta*1 # Per year, the sim's unit, as code reads it
    year.pars.beta = year.pars.beta*2 # And set back as that
    assert np.isclose(year.R0(), 8) and isinstance(year.pars.beta.raw, ss.perday)
    assert np.isclose(year.pars.beta*1, 2*before), 'Expected the value set to be read back, not one cached from before'
    sis = ss.SIS(beta=ss.peryear(0.5), dur_inf=ss.years(5))
    cut = lambda: ss.modify(sis.pars.beta, multiply=0.3, start=0, stop=1)
    assert np.isclose(ss.Sim(sis, interventions=cut(), stop=10).init().diseases.sis.R0(), 2.5) # An intervention from the start is left out of R0, but a connector is part of the model
    assert np.isclose(ss.Sim(sis, connectors=cut(), stop=10).init().diseases.sis.R0(), 0.75)
    many = ss.Sim(sis, stratify=dict(area=ss.levels([f'a{i}' for i in range(2001)], kind='plain')), stop=10, verbose=0).init() # Too many groups for describe() to work out R0, which takes time with their cube
    assert 'R0: not worked out here' in str(many.describe())
    S, E, R = ss.states('S E R'); I = ss.State('I', infected=True) # E not marked infected: R0 is 0, with a warning saying why
    seir = ss.Disease(S >> E @ 0.3*I, E >> I @ ss.days(5), I >> R @ ss.days(10), name='seir')
    with pytest.warns(RuntimeWarning, match='not marked infected'):
        assert seir.R0() == 0
    areas = dict(area=ss.levels([f'a{i}' for i in range(20)], kind='plain'))
    with ss.options.context(max_compartments=10): # More compartments than the limit: a compartmental solver asked for warns, and auto still runs compartments, with a note
        with pytest.warns(RuntimeWarning, match='max_compartments'):
            ss.Sim(sis, stratify=areas, solver='ode', stop=1, verbose=0).init()
        sim = ss.Sim(sis, stratify=areas, stop=1, verbose=0).init()
        assert not sim.solver.agents and any('max_compartments' in note for note in sim.notes)

    # R over time is R0 × S/N in an SIR, and is lowered by a modifier while it acts
    S, I, R = ss.states(3)
    sir = ss.Disease(infection=S >> I @ ss.par(0.3, name='beta')*I, recovery=ss.Transition(I, R, dur=10), name='sir')
    half = ss.modify(sir.pars.beta, multiply=0.5, when=ss.schedule(start=60, stop=80))
    for solver in ['ode', 'abm']:
        run = ss.Sim(sir, interventions=half, total_pop=10_000, n_agents=2000, stop=100, solver=solver, verbose=0).run()
        rt, res = run.diseases.sir.Rt(), run.results.sir
        expected = 3*res.S/(res.S + res.I + res.R)*np.where((res.timevec >= 60) & (res.timevec < 80), 0.5, 1)
        assert np.allclose(rt, expected, rtol=1e-3), f'Expected R over time of R0 × S/N, halved by the modifier, as {solver}'

    # An error while working out the next-generation matrix leaves the compartments as they were
    eng = ss.Sim(ss.SIR(beta=0.1, init_prev=0.1), total_pop=1000, solver='binomial', verbose=0).init().diseases.sir.engine
    before, calls, flow_base = eng.y.copy(), [0], eng.flow_base
    def failing(flow):
        calls[0] += 1
        if calls[0] == 4: # While the infected are perturbed
            raise RuntimeError('Not a model error')
        return flow_base(flow)
    eng.flow_base = failing
    with pytest.raises(RuntimeError):
        eng.next_generation()
    assert np.array_equal(eng.y, before) and eng.held_n is None
    return run


@sc.timer()
def test_ncd():
    sc.heading('Testing NCDs')

    sim = ss.Sim(n_agents=n_agents, diseases=ssl.NCD(), dt=ss.years(1), verbose=0).run()
    assert sim.results.ncd.affected[-1] > 0

    # Diabetes stays near its equilibrium, with about 10% of adults affected, under any solver; stopping progression halts new cases
    for kw in [dict(total_pop=1e5), dict(n_agents=n_agents)]:
        res = ss.Sim(ssl.Diabetes(), start=2000, stop=2020, verbose=0, **kw).run().results.diabetes
        assert np.allclose(res.prevalence[[0, -1]], 0.066, atol=0.025)

    # Other ages and age groups, as compartments; and with no groups, as agents by their own ages, who start with the same fraction in each state
    onset = ss.peryear(ss.by(age={0:0, 30:0.01, 60:0.03}))
    ode = ss.Sim(ssl.Diabetes(onset=onset, age_groups=[0, 20, 30, 45, 60, 65]), total_pop=1e5, start=2000, stop=2001, verbose=0).run()
    abm = ss.Sim(ssl.Diabetes(onset=onset, age_groups=None), n_agents=50_000, start=2000, stop=2001, verbose=0).run()
    assert not ode.solver.agents and abm.solver.agents
    for key in 'PUD':
        assert np.isclose(abm.results.diabetes[key][0], ode.results.diabetes[key][0]/2, rtol=0.1), f'Expected the same fraction to start in {key}'

    # Depression recurs, more with each episode; stroke follows blood pressure
    count = lambda dis, key: ss.Sim(dis, n_agents=5*n_agents, start=2000, stop=2020, verbose=0).run().diseases[0].results[key].sum()
    assert count(ssl.Depression(rr_episode=3), 'recurrence') > 1.2*count(ssl.Depression(), 'recurrence') > 0
    assert count(ssl.Stroke(sbp_mean=150), 'first_stroke') > 1.5*count(ssl.Stroke(), 'first_stroke') > 0

    # A disease written as code that is not an infection (as Starsim v3's ss.Disease), and an infection with no beta
    class Anemia(ss.Disease):
        def __init__(self, **kwargs):
            super().__init__()
            self.define_pars(p_onset=ss.bernoulli(0.1))
            self.update_pars(**kwargs)
            self.define_states(ss.BoolState('anemic'))

        def step_state(self):
            self.anemic[self.pars.p_onset.filter()] = True

    class Background(ss.AgentDisease): # No beta, so not transmitted
        pass

    sim2 = ss.Sim(diseases=[Anemia(), Background(init_prev=0.1)], networks='random', n_agents=500, verbose=0).run()
    anemia = sim2.diseases.anemia
    assert sim2.results.anemia.anemic[-1] > 400 # Anemia(p_onset=0.1) for 50 years
    assert sim2.results.background.infection.sum() == 0 and sim2.results.background.infected[0] > 0 # Seeded, not transmitted
    assert not hasattr(anemia, 'susceptible') # No states of an infection forced on it

    # An infection written as code with a beta but nothing to transmit it over is an error, not a run with no infections; with beta=0 it is not transmitted by design
    with pytest.raises(ValueError):
        ss.Sim(diseases=ssl.AgentSIR(), n_agents=100, verbose=0).run()
    ss.Sim(diseases=ssl.AgentSIR(beta=0), n_agents=100, verbose=0).run()
    return sim


@sc.timer()
def test_congenital():
    sc.heading('Testing the congenital outcomes of ssl.mnch.CongenitalDisease, through set_congenital(), a hook of ss.AgentDisease')

    sim = ss.Sim(
        n_agents=20_000, # Enough for a stable ratio of outcomes (about 30 of each)
        demographics=[
            ss.Pregnancy(fertility_rate=ss.peryear(0.03), burnin=True),
            ss.Deaths(death_rate=ss.peryear(0.009900990099)),
        ],
        diseases=ssl.mnch.CongenitalDisease(beta=0.2, init_prev=0.2),
        dur=ss.years(5),
        dt=ss.years(1/12),
        rand_seed=1,
        networks=[ss.PrenatalNet(), ss.RandomNet()],
        verbose=0,
    )
    sim.run()
    sb = sim.demographics.pregnancy.results.stillbirth.sum()
    n_congenital = sim.diseases[0].congenital.sum()
    assert sb > 0 and n_congenital > 0 and sim.demographics.pregnancy.results.birth.sum() > 0

    # Stillbirths fire in utero, not after delivery: the outcomes are stillborn, congenital, or normal at 0.3:0.4:0.3, so if stillbirths were
    # scheduled at delivery, they would be logged as neonatal deaths instead, and this ratio would go towards zero
    ratio = sb/n_congenital
    assert 0.3 < ratio < 1.8, f'Stillbirth:congenital ratio {ratio:0.2f} is far from the expected 0.75'

    # The hook on any disease written as code: by default, set_prognoses(); overridden, only those infected before birth reach it
    class Prenatal(ssl.AgentSIR):
        def set_congenital(self, uids, sources=None):
            self.unborn_infected = getattr(self, 'unborn_infected', 0) + len(uids)
            assert (self.sim.people.age[uids] <= 0).all()
            return super().set_congenital(uids, sources)
    kw = dict(n_agents=5000, demographics=ss.Pregnancy(fertility_rate=ss.peryear(0.05)), networks=ss.PrenatalNet(), dur=ss.years(2), dt=ss.years(1/12), verbose=0)
    pre = ss.Sim(diseases=Prenatal(beta=dict(prenatalnet=ss.peryear(5)), init_prev=0.3, dur_inf=ss.constant(ss.years(10)), name='pre'), **kw).run()
    assert pre.diseases.pre.unborn_infected > 0 and pre.diseases.pre.unborn_infected == pre.results.pre.infection.sum()
    return sim


@sc.timer()
def test_current_state():
    sc.heading('Testing current_state(): the index of the state each agent is in')
    S, I, R = ss.states('S I R')
    sir = ss.Disease(name='sir', infection=ss.Transition(S, I, rate=0.3 * I), recovery=ss.Transition(I, R, dur=4), init_prev=0) # Nobody seeded, so only the moves below
    sim = ss.Sim(diseases=sir, n_agents=100, stop=2001, verbose=0).init()
    sir = sim.diseases.sir
    sir.move(sir.I, uids=ss.uids([0, 1])) # From wherever they are
    sir.move(sir.R, uids=ss.uids([2]))
    assert sir.move(sir.S, sir.I, uids=ss.uids([1, 3, 4])) == 2 # Of these, only those in S
    ss.move(sir.I, sir.S, uids=ss.uids([3, 4]))
    cs = sir.current_state()
    assert isinstance(cs, ss.IntArr) and cs.labels == ['S', 'I', 'R']
    assert cs[ss.uids([0, 1, 2, 3])].tolist() == [1, 1, 2, 0]
    assert [cs.labels[i] for i in cs[ss.uids([0, 2])]] == ['I', 'R']
    sub = sir.current_state(['R', sir.I]) # Some of them, by name or as states
    assert sub.labels == ['R', 'I'] and sub[ss.uids([0, 2, 3])].tolist() == [1, 0, -1]
    assert sir.current_state(['R', sir.I], uids=ss.uids([3, 2, 0])).tolist() == [-1, 0, 1] # Some agents only, in the order given
    assert ss.move([sir.S, sir.R], sir.I, uids=ss.uids([2, 3, 5])) == 3 # From several states
    assert sir.current_state(uids=ss.uids([2, 3, 5])).tolist() == [1, 1, 1]
    sir.move(sir.R, uids=ss.uids([2])); sir.move(sir.S, uids=ss.uids([3, 5])) # Back as they were
    with pytest.raises(ValueError): # Read-only
        cs.raw[0] = 2
    with pytest.raises(KeyError, match='"sir" has no state X'):
        sir.current_state(['X'])
    res = sim.run().results.sir
    assert (res.I[0], res.R[0]) == (2, 1) # The start counts the agents moved before the first step

    # A count by group, under every solver
    for kw in [dict(n_agents=2000), dict(solver='ode')]:
        d = ss.Sim(diseases=ss.SIR(init_prev=0.2), stratify=dict(age=[0, 15, 50]), stop=2001, verbose=0, **kw).init().diseases.sir
        by_age = d.count('I', by='age')
        assert by_age.shape == (3,) and np.isclose(by_age.sum(), d.I.n) and np.isclose(d.count([d.I, d.R]), (d.I | d.R).n)
        assert np.isclose(d.count((ss.person.age < 15) & d.I, by=True)[0], by_age[0]) and d.count((ss.person.age < 15) & d.I, by='age')[1:].sum() == 0

    # Only the people for whom a condition holds (where=), under every solver
    for kw in [dict(n_agents=1000), dict(solver='ode')]:
        d = ss.Sim(diseases=ss.SIR(), stratify=dict(age=[0, 15]), stop=2001, verbose=0, **kw).init().diseases.sir
        young = ((ss.person.age < 15) & d.S).n
        assert np.isclose(d.move(d.S, d.R, who=ss.person.age < 15), young) and np.isclose(d.R.n, young)
    S, I, R = ss.states('S I R')
    ode = ss.Sim(diseases=ss.Disease(name='sir', infection=ss.Transition(S, I, rate=0.3 * I), recovery=ss.Transition(I, R, dur=4)), stop=2001, verbose=0).init()
    with pytest.raises(ss.CapabilityError, match='agents'):
        ode.diseases.sir.current_state()
    return cs


@sc.timer()
def test_infect():
    sc.heading('Testing disease.infect(): infections from code are dated and logged as infections')
    class Import(ss.Intervention):
        def step(self):
            if self.ti == 3:
                self.infected = self.sim.diseases.sir.infect(self.sim.people.auids[:50])
    for sir in [ss.SIR(beta=0, init_prev=0), ssl.AgentSIR(name='sir', beta=0, init_prev=0)]: # Declared, and written as code
        sim = ss.Sim(n_agents=1000, diseases=sir, interventions=Import(), analyzers=ss.infection_log(), start=2000, stop=2008, verbose=0).run()
        infected = sim.interventions[0].infected
        log = sim.analyzers[0].to_df()
        ti, new = ('ti_I', 'infection') if sir.graph else ('ti_infected', 'infection')
        assert len(infected) == 50 and (sim.diseases.sir[ti][infected] == 3).all() and sim.results.sir[new][3] == 50
        assert len(log) == 50 and (log.source.to_numpy(dtype=float, na_value=np.nan) == -1).all() # Not NA, which (log.source == -1).all() skips
    return sim


def test_same_transmission():
    sc.heading('Testing that an SIR declared and one written as code transmit the same, by the same code: the same infections, sources, and networks, CRN included')
    seeds = lambda self, sim, uids: (uids % 50 == 0).astype(float) # Every 50th agent, so seeding takes no random numbers

    class CodedSIR(ss.AgentDisease): # Written as code, overriding only what it adds to ss.AgentDisease
        def __init__(self, **kwargs):
            super().__init__()
            self.define_pars(beta=ss.perday(0.1), dur_inf=10, init_prev=ss.bernoulli(seeds))
            self.define_states(ss.BoolState('recovered'), ss.TimeArr('ti_recovered'))
            self.update_pars(**kwargs)
        def step_state(self):
            done = (self.infected & self.ti_recovered.due()).uids # At the start of the step after dur_inf, as a declared dwell time ends
            self.infected[done] = False
            self.recovered[done] = True
        def set_prognoses(self, uids, sources=None):
            super().set_prognoses(uids, sources)
            self.ti_recovered[uids] = self.ti + 1 + self.pars.dur_inf # Infected at the end of the step (the seeds at the start, step 0)

    kw = dict(n_agents=n_agents, stop=50, unit='day', verbose=0, analyzers=ss.infection_log(), networks=[ss.RandomNet(n_contacts=4), ss.RandomNet(n_contacts=2, name='other')],
              connectors=[ss.modify('sir.rel_sus', multiply=0.5, who=lambda sim: sim.people.age > 40), ss.modify('other.pars.n_contacts', multiply=0.5)],
              interventions=ss.vaccinate(ss.Vaccine(efficacy=0.7), when=10, coverage=0.3))
    dec = ss.Sim(diseases=ss.SIR(name='sir', beta=ss.perday(0.1), dur_inf=ss.constant(ss.days(10)), init_prev=lambda sim, uids: seeds(None, sim, uids)), solver='abm', **kw).run()
    cod = ss.Sim(diseases=CodedSIR(name='sir'), **kw).run()
    d, c = dec.results.sir, cod.results.sir
    assert d.infection.sum() > 500
    assert np.array_equal(d.infection, c.infection) and np.array_equal(d.I, c.infected) and np.array_equal(d.R, c.recovered)
    logs = [sim.analyzers[0].to_df().sort_values('target')[['target', 'source', 'network']].fillna('-').astype(str).values for sim in [dec, cod]]
    assert np.array_equal(*logs) # Who infected whom, and over which network
    return dec, cod


@sc.timer()
def test_mixed_disease():
    sc.heading('Testing a disease with declared and coded parts')
    class Mixed(ss.Disease):
        S, I, R   = ss.states('S I R')
        infection = S >> I @ ss.peryear(4) * I
        recovery  = I >> R @ ss.years(0.5)

        def __init__(self, **kwargs):
            super().__init__(init_prev=0.05, **kwargs)
            self.define_states(ss.FloatArr('years_infected', default=0.0)) # A coded per-agent array beside the declared states
            self.define_pars(rate=1.0) # A parameter that only its code reads

        def step(self):
            super().step() # The declared transitions
            self.years_infected[self.I.uids] += self.t.dt_year

    sim = ss.Sim(diseases=Mixed(), n_agents=500, dt=ss.days(7), stop=2003, verbose=0).run()
    mixed = sim.diseases.mixed
    assert isinstance(sim.solver, ss.solvers.abm) # The coded array needs agents
    assert mixed.results.infection.sum() > 0 and mixed.years_infected.sum() > 0 # Both parts ran
    assert np.isclose(mixed.years_infected.sum(), (mixed.results.I[1:].sum() + mixed.I.n)*sim.t.dt_year) # One step for each step spent infected, the last step's included
    fitted, _ = ss.fitting.bounded_pars(ss.Sim(diseases=Mixed(rate=ss.par(1.0, bounds=[0.5, 2])), n_agents=100, verbose=0).init())
    assert list(fitted.keys()) == ['rate'] # Its code's parameter can be fitted too

    return sim


@sc.timer()
def test_code_seams():
    sc.heading('Testing what code reads from a declared disease: parameters, counts, events and their memory, and products of a kind')
    class TPT(ss.Vaccine):
        pass
    def make(**kwargs):
        p = ss.pars(dict(beta=ss.par(ss.peryear(2), bounds=[ss.peryear(0.5), ss.peryear(5)]), dur=ss.years(1), cure=None), beta=3) # As a class's parameters are made
        S, I, T, R = ss.states('S I T R')
        tb = ss.Disease(S, I, T, R, infection=S >> I @ p.beta*I, diagnosis=I >> T @ p.dur, cure=ss.Transition(T, R, rate=ss.peryear(4)),
                        fast=ss.Transition(T, R, rate=ss.peryear(20), who=TPT.held), init=dict(I=0.05), name='tb', eff=ss.par(0.9)).stratify(age=[0, 15])
        give = ss.vaccinate(TPT(efficacy=0.01, name='tpt'), who=tb.diagnosis.since <= ss.years(1), when=ss.schedule(every=1), coverage=0.5)
        return ss.Sim(tb, interventions=give, start=2000, stop=2004, dt=ss.months(1), verbose=0, **kwargs), p
    sim, p = make(n_agents=2000)
    assert p.beta.value == ss.peryear(3) and p.beta.bounds is not None and p.cure is None
    sim.init()
    tb = sim.diseases.tb
    seen = []
    tb.add_callback(tb.diagnosis, seen.append) # Called from code with the agents who went through it
    sim.run()
    assert list(tb.strats.age.edges) == [0, 15]
    assert sum(len(uids) for uids in seen) == tb.results.diagnosis.sum() == tb.count_diagnosis.raw.sum()
    assert tb.results.fast.sum() > 0 and sim.results.give.delivered.sum() > 0 # Those diagnosed in the last year, then cured by holding a product of the kind
    assert np.isclose(tb.I.n, np.count_nonzero(tb.I.raw & sim.people.alive.raw)*ss.results.people_scale(sim)) and np.isclose(sim.people.alive.n, sim.people.alive.raw.sum()*ss.results.people_scale(sim)) # The people in each state now, after the last step
    assert np.allclose(np.ones(2)*(1 - tb.pars.eff), 0.1) # A declared parameter read by code during a run is its number
    return sim


def test_coded_defaults():
    sc.heading('Testing a bare beta, typed parameters, and results in __init__() of a disease written as code')
    class SI(ss.AgentDisease):
        def __init__(self):
            super().__init__()
            self.define_pars(beta=0.02, init_prev=ss.bernoulli(0.05))
            self.define_results(ss.Result('extra', kind='ratio'))
            return
    def infected(dt):
        sim = ss.Sim(SI(), networks=ss.RandomNet(n_contacts=4), n_agents=1000, dur=ss.days(28), dt=dt, verbose=0, rand_seed=1).run()
        assert 'extra' in sim.results.si
        return sim.results.si.infected[-1]
    daily, weekly = infected(ss.days(1)), infected(ss.days(7))
    assert daily < 1.5*weekly, f'A bare beta should be per day whatever the step: {daily}, {weekly}'

    return


@sc.timer()
def test_define_transitions():
    sc.heading('A declared disease whose structure depends on its arguments, declared on self in __init__()')

    class SIRS(ss.Disease):
        def __init__(self, waning=True, **kwargs):
            super().__init__(init_prev=0.01, **kwargs)
            self.define_states(ss.states('S I R'))
            beta = ss.par(0.3)
            self.define_transitions(
                infection = self.S >> self.I @ beta*self.I,
                recovery  = self.I >> self.R @ ss.days(10),
            )
            if waning: # A transition only some versions have
                self.define_transitions(waning=self.R >> self.S @ ss.days(100))
            self.define_results(prevalence=self.I.frac)

    class ClassSIRS(ss.Disease): # The same model in a class body
        S, I, R = ss.states(3)
        beta = ss.par(0.3)
        infection = S >> I @ beta*I
        recovery  = I >> R @ ss.days(10)
        waning    = R >> S @ ss.days(100)
        prevalence = I.frac

    assert list(SIRS(waning=False).transitions) == ['infection', 'recovery']
    kw = dict(unit='day', stop=100, verbose=0)
    sim = ss.Sim(SIRS(name='sirs'), **kw).run()
    ref = ss.Sim(ClassSIRS(init_prev=0.01, name='sirs'), **kw).run()
    assert np.allclose(sim.results.sirs.prevalence, ref.results.sirs.prevalence)

    class Extra(SIRS): # A subclass declares more after its parent's __init__(), including after a parameter for its own code
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.define_pars(code_par=1.0)
            self.define_transitions(extra=self.R >> self.I @ ss.peryear(0.1))
    extra = Extra()
    assert 'extra' in extra.transitions and 'code_par' in extra.code_pars
    with pytest.raises(ss.CapabilityError): # A transition assigned to it after it was made would not be part of it
        extra.waning = extra.R >> extra.S @ ss.days(10)

    class Faster(SIRS): # A copy of a transition, with another rate, replaces it by name; the original is unchanged
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.orig = self.infection
            tr = self.infection.copy()
            tr.rate *= 2
            self.define_transitions(tr, overwrite=True)
    faster = Faster(name='sirs')
    assert list(faster.transitions) == ['infection', 'recovery', 'waning'] and faster.orig.rate is not faster.infection.rate
    sim2 = ss.Sim(faster, **kw).run()
    ref2 = ss.Sim(ClassSIRS(init_prev=0.01, beta=0.6, name='sirs'), **kw).run()
    assert np.allclose(sim2.results.sirs.prevalence, ref2.results.sirs.prevalence)
    return sim


def test_init_in_class():
    """ Starting values in a class body are used, and a count can start from the number of people """
    class Vectors(ss.Disease):
        m = ss.par(3.0)
        S, I = ss.states(2)
        V = ss.State(people=False)
        N = (S + I).n
        init = dict(I=0.2, V=m*N)
        recovery = I >> S @ ss.perday(0.1)

    for solver in ['abm', 'ode']:
        sim = ss.Sim(Vectors(name='vec'), n_agents=1000, total_pop=1000, stop=2, unit='day', dt=1, solver=solver, verbose=0).run()
        res = sim.results.vec
        assert res.I[0] == 200, f'Only {res.I[0]} of 1000 started infected, not 200, under {solver}'
        assert res.V[0] == 3000, f'The count started at {res.V[0]}, not 3 per person, under {solver}'
    sim = ss.Sim(Vectors(name='vec', init=dict(I=0.1)), total_pop=1000, stop=2, unit='day', dt=1, solver='ode', verbose=0).run()
    assert sim.results.vec.I[0] == 100, 'init= given to the disease should replace that of the class'

    return


@sc.timer()
def test_init_forms():
    sc.heading('init= by state or name, "equilibrium", or a function of the sim, and set after the disease is made, with init_prev only a default')
    S, I, R = ss.states('S I R')
    def sir(**kwargs):
        return ss.Disease(infection=S >> I @ ss.perday(1.9)*I, recovery=I >> R @ ss.days(8), births=ss.birth(S, rate=ss.peryear(0.02)), deaths=ss.death(rate=ss.peryear(0.02)), name='sir', **kwargs)
    assert sir(init={S: 0.9, I: 0.1}).init == dict(S=0.9, I=0.1) # By state, as by name
    with pytest.raises(ValueError, match='init_n=dict'):
        sir(init=dict(S=990, I=10)) # A number of people, refused when the disease is made

    # A function giving the share of each group in each compartment: here the equilibrium, worked out by hand, which init='equilibrium' finds too
    mu = 0.02/365
    S_eq = (1/8 + mu)/1.9
    I_eq = mu*(1 - S_eq)/(1/8 + mu)
    start = lambda sim: np.array([S_eq, I_eq, 1 - S_eq - I_eq])
    kw = dict(total_pop=1e6, stop=ss.days(5), verbose=0)
    fn, eq = [ss.Sim(sir(init=init), **kw).init().diseases.sir for init in [start, 'equilibrium']]
    assert fn.graph.init_prev is None and np.allclose(fn.y, eq.y, rtol=1e-9)
    agents = ss.Sim(sir(init=start), n_agents=10_000, **kw).init()
    assert agents.diseases.sir.I.sum() == round(1e4*I_eq)
    with pytest.raises(ValueError, match='init_prev'):
        sir(init=start, init_prev=0.01)

    # Set after the disease is made: replacing the start, with the default init_prev only if nothing else is given
    d = sir()
    d.init = dict(I=0.2)
    assert d.init == dict(I=0.2) and 'init_prev' not in d.pars
    with pytest.raises(ValueError):
        d.init = dict(I=5)
    assert d.init == dict(I=0.2) # A value refused changes nothing
    d.init = {}
    assert d.pars.init_prev.value == 0.01
    for solver in ['ode', 'abm']: # On the sim's copy, taken at the next restart, whether the sim is restarted or built again
        sim = ss.Sim(sir(), solver=solver, n_agents=1000, **kw).run()
        sim.diseases.sir.init = dict(I=0.3)
        assert sim.restart().run().results.sir.I[0] == sim.restart(pars=dict(beta=ss.perday(1.5))).run().results.sir.I[0] == 0.3e6 # (Agents stand for the same 1e6 people)
    return


def test_derived_results():
    sc.heading('Testing the infected states and their results, a list of transitions, and | for sources')

    # A list of transitions and outcomes, and | for several sources; infected and prevalence count the states marked infected, beside the user's own
    S, R = ss.states(2)
    Ia, Iw = ss.states(2, infected=True)
    inf_a = S >> Ia @ 0.1*Ia
    inf_w = S >> Iw @ 0.01*(Ia + Iw)
    rec = (Ia | Iw) >> R @ 0.05
    prev_a = Ia/(S + Ia + Iw + R)
    res = ss.Sim(ss.Disease([inf_a, inf_w, rec, prev_a], init=dict(Ia=0.01), name='d'), n_agents=500, verbose=0).run().results.d
    assert np.array_equal(res.infected, res.Ia + res.Iw) and np.allclose(res.prevalence, res.infected/(res.S + res.Ia + res.Iw + res.R))
    rec = Ia + Iw >> R @ 0.05 # The same as (Ia | Iw) >> R
    same = ss.Sim(ss.Disease(inf_a, inf_w, rec, prev_a, init=dict(Ia=0.01), name='d'), n_agents=500, verbose=0).run().results.d
    assert np.array_equal(res.R, same.R)
    with pytest.raises(TypeError):
        Ia | Iw >> R @ 0.05 # Read by Python as Ia | (Iw >> R)

    # Nothing marked: the states of the force of infection are infected (E and I in S >> E @ beta*I), and each state says so; | on states is + in a result too
    S, E, I, R = ss.states(4)
    dis = ss.Disease(S >> E @ 0.1*I, E >> I @ 0.2, I >> R @ 0.05, init=dict(I=0.01), ever=I | R, frac=(I | R).frac, name='d')
    res = ss.Sim(dis, n_agents=200, verbose=0).run().results.d
    assert [s.name for s in dis.graph.states.values() if s.infected] == ['E', 'I']
    assert np.array_equal(res.infected, res.E + res.I) and np.allclose(res.prevalence, res.infected/(res.S + res.E + res.I + res.R))
    assert np.array_equal(res.ever, res.I + res.R) and np.allclose(res.frac, res.ever/(res.S + res.E + res.ever))

    # Nor what a rate is divided by (the living, beside a state of the dead), nor the states after the sources (R), but those on the way to them (E2)
    S, S2, E1, E2, I1, I2, R, D = ss.states('S S2 E1 E2 I1 I2 R D')
    N = S + S2 + E1 + E2 + I1 + I2 + R
    dis = ss.Disease(S >> E1 @ 0.5*S*(I1 + I2)/N, S2 >> E1 @ 0.05*S2*(I1 + I2)/N, E1 >> E2 @ 0.5, E2 >> I1 @ 0.5, I1 >> I2 @ 0.5, I2 >> R @ 0.5, I2 >> D @ 0.01, name='d')
    assert [s.name for s in dis.graph.infected] == ['E1', 'E2', 'I1', 'I2']
    S, L, I, R = ss.states('S L I R')
    relapse = ss.Disease(S >> L @ 0.3*I, L >> I @ 0.01, I >> R @ 0.1, R >> I @ 0.001, name='relapse')
    assert [s.name for s in relapse.graph.infected] == ['L', 'I'] # Nor R, which is only reached by recovering, though some relapse

    return res


def test_declared_transmit():
    sc.heading('Testing a declared disease with its own transmit(), and functions of self, sim, and uids')
    kw = dict(n_agents=1000, total_pop=1000, start=2000, stop=2003, unit='year', verbose=0)

    class Same(ss.SIR):
        def transmit(self, transition):
            return super().transmit(transition) # What the solver would do

    class Half(ss.SIR):
        def transmit(self): # One transmission: the argument can be left out
            new = super().transmit()
            return new[::2] if isinstance(self.sim.solver, ss.solvers.abm) else new/2

    # As agents, the solver's own transmission is the same run; as an ODE, it is taken once a step, so is first order in dt
    res = {cls.__name__: ss.Sim(cls(beta=ss.peryear(2), dur_inf=ss.years(6), name='sir'), networks='random', solver='abm', **kw).run().results.sir.infection.sum() for cls in [ss.SIR, Same, Half]}
    assert res['SIR'] == res['Same'] > res['Half']
    ode = [ss.Sim(cls(beta=ss.peryear(2), dur_inf=ss.years(6), name='sir'), solver='ode', dt=ss.days(7), **kw).run().results.sir.infection.sum() for cls in [ss.SIR, Same, Half]]
    assert np.isclose(ode[0], ode[1], rtol=0.05) and ode[2] < ode[1]
    binom = ss.Sim(Same(beta=ss.peryear(2), dur_inf=ss.years(6), name='sir'), solver='binomial', **kw).run()
    class Five(ss.SIR):
        def transmit(self):
            return 5
    for solver in ['ode', 'binomial', 'tau', 'gillespie']: # A number given is moved as it is
        five = ss.Sim(Five(init_prev=0, dur_inf=ss.days(1000), name='sir'), solver=solver, total_pop=1000, stop=5, verbose=0).run()
        assert np.array_equal(five.results.sir.infection.values, np.full(6, 5)), solver
    assert any('results depend on the step' in note for note in binom.notes) # Said under every compartmental solver, not only the ODE
    assert np.isclose(binom.diseases.sir.R0(), ss.SIR(beta=ss.peryear(2), dur_inf=ss.years(6)).R0()) # From the declared rate, with a note, rather than 0

    # With strains, or several destinations, the count is split between the flows of each, as compartments too
    class Own(ss.Disease):
        def transmit(self, transition):
            return super().transmit(transition)
    S, I, A, R = ss.states('S I A R')
    split = lambda cls: cls(infection=ss.Transition(S, {I: 0.6, A: None}, rate=ss.peryear(2)*(I + A)), rec=I >> R @ ss.years(6), reca=A >> R @ ss.years(6), init=dict(I=0.01), name='sir')
    strains = lambda cls: cls(beta=ss.peryear(2), dur_inf=ss.years(6), strains=ss.Strains(['a', 'b'], fractions=[0.3, 0.7]), name='sir')
    for make,classes in [(split, [ss.Disease, Own]), (strains, [ss.SIR, Same])]:
        assert np.isclose(*[ss.Sim(make(cls), solver='ode', dt=ss.days(7), **kw).run().results.sir.infection.sum() for cls in classes], rtol=0.05)
    S, I, R = ss.states(3)
    func = ss.Disease(S >> I @ (lambda self, sim: 0.3*self.I.n/(self.S.n + self.I.n + self.R.n)), I >> R @ ss.days(7), name='func')
    with pytest.raises(ss.CapabilityError, match=', a function'): # Rather than a singular matrix
        func.R0()

    return res


@sc.timer()
def test_rel_dists():
    sc.heading('rel_sus= and rel_trans= given as distributions: drawn for each person, or their mean in a compartmental run')
    sir = ss.SIR(rel_trans=ss.gamma(shape=0.5, scale=2), rel_sus=ss.lognormal(mean=1, std=0.5), name='sir')
    sim = ss.Sim(sir, total_pop=2000, stop=10, verbose=0).init()
    assert sim.solver.name == 'abm', 'A distribution across people should make solver="auto" run agents'
    for key, std in [('rel_trans', 2**0.5), ('rel_sus', 0.5)]:
        vals = sim.diseases.sir[key].raw[sim.people.auids]
        assert abs(vals.mean() - 1) < 0.15 and abs(vals.std()/std - 1) < 0.25, f'{key} should be drawn for each person'
    totals = [ss.Sim(ss.SIR(beta=0.1, name='sir', **kw), total_pop=2000, stop=40, solver='ode', verbose=0).run().results.sir.infection.sum() for kw in [dict(), dict(rel_trans=ss.constant(2))]]
    assert totals[1] > 3*totals[0], 'A compartmental run should use the mean of rel_trans'
    with pytest.raises(ss.CapabilityError), ss.options.context(approximations='error'):
        ss.Sim(ss.SIR(rel_sus=ss.gamma(shape=0.5, scale=2)), total_pop=1000, solver='ode', verbose=0).init()
    agent = ssl.AgentSIR(rel_trans=ss.gamma(shape=0.5, scale=2), name='x')
    sim = ss.Sim(agent, n_agents=2000, networks='random', stop=2001, verbose=0).init()
    assert sim.diseases.x.rel_trans.raw[sim.people.auids].std() > 1, 'A disease written as code should draw rel_trans for each person too'
    return


@sc.timer()
def test_R0_staged_groups():
    sc.heading('R0() of a model with Erlang stages and many age groups works out the rates of infection once for each state and group, not each compartment (#1641)')
    S, E, I, R = ss.states('S E I R')
    gamma = lambda mean: ss.gamma(mean=ss.days(mean), std=ss.days(1.5))
    seir = ss.Disease(S >> E @ ss.perday(0.2)*I, E >> I @ gamma(6), I >> R @ gamma(8), init=dict(I=0.001), name='seir')
    seir.stratify(age={a:1/18 for a in range(0, 90, 5)})
    sim = ss.Sim(seir, solver='ode', unit='day', stop=365, aging=True, verbose=0).init()
    with mock.patch.object(ss.solvers.Compartmental, 'flow_base', autospec=True, side_effect=ss.solvers.Compartmental.flow_base) as calls:
        assert np.isclose(sim.diseases.seir.R0(), 1.6)
    assert calls.call_count < len(sim.diseases.seir.engine.comps)*18 # Each perturbation evaluates the rates
    return


@sc.timer()
def test_equilibrium():
    sc.heading("deriv() is the model's right-hand side, and equilibrium() its root, where init='equilibrium' starts: the endemic one of an SIR with births, under every solver")
    def measles(beta=1.9, **kwargs):
        S, I, R = ss.states('S I R')
        return ss.Disease(infection=S >> I @ ss.perday(beta)*I, recovery=I >> R @ ss.days(8), births=ss.birth(S, rate=ss.peryear(0.02)),
                          deaths=ss.death(rate=ss.peryear(0.02)), name='measles', **kwargs)
    sim = ss.Sim(measles(init=dict(I=0.01)), total_pop=1000, stop=ss.days(10), verbose=0).init()
    m = sim.diseases.measles
    mu, S, I, R = 0.02/365, *m.y[:, 0]
    assert np.allclose(m.deriv()[:, 0], [mu*1000 - 1.9*S*I/1000 - mu*S, 1.9*S*I/1000 - I/8 - mu*I, I/8 - mu*R]) # Exact, per day

    sim = ss.Sim(measles(init='equilibrium'), total_pop=1e6, stop=ss.days(100), verbose=0).init()
    m = sim.diseases.measles
    S_eq = (1/8 + mu)/1.9
    assert np.allclose(m.y[:, 0], 1e6*np.array([S_eq, mu*(1 - S_eq)/(1/8 + mu), 1 - S_eq - mu*(1 - S_eq)/(1/8 + mu)]), rtol=1e-9)
    assert np.abs(m.deriv()).max() < 1e-6
    seeded = ss.Sim(measles(init=dict(I=0.01)), total_pop=1e6, stop=ss.days(10), verbose=0).init().diseases.measles
    assert np.allclose(seeded.equilibrium(), m.y, rtol=1e-9) # The same, asked for
    assert np.allclose(measles(init=dict(I=0.01)).equilibrium(), m.y/1e6, rtol=1e-9) # A disease alone: as fractions
    S, I, R = ss.states('S I R')
    dense = ss.Disease(S >> I @ ss.perday(0.3)*I.n/1e4, I >> R @ ss.days(10), births=ss.birth(S, rate=ss.peryear(0.02)), deaths=ss.death(rate=ss.peryear(0.02)), init=dict(I=0.01), name='sir')
    in_sim = ss.Sim(sc.dcp(dense), total_pop=2e4, verbose=0).init().diseases.sir
    assert np.allclose(dense.equilibrium(total_pop=2e4), in_sim.equilibrium()/2e4) # By density, the number of people matters: given, as a sim's
    with pytest.raises(ValueError, match='its own number of people'):
        in_sim.equilibrium(total_pop=1e4)
    agents = ss.Sim(measles(init='equilibrium'), n_agents=10_000, total_pop=1e6, stop=ss.days(1), verbose=0).init()
    assert agents.diseases.measles.I.sum() == round(1e4*m.y[1, 0]/1e6) # The ODE's shares, rounded to agents

    with pytest.warns(RuntimeWarning, match='disease-free'): # R0 < 1: the infection dies out
        sim = ss.Sim(measles(beta=0.1, init='equilibrium'), total_pop=1e6, stop=ss.days(10), verbose=0).init()
    assert sim.diseases.measles.y[1, 0] == 0
    with warnings.catch_warnings(): # Said once for the sim: a fit's restarts often find it, so after the first it is a note
        warnings.simplefilter('error')
        sim.restart() # Solved again
    assert any('disease-free' in note for note in sim.notes)

    strains = ss.Sim(measles(beta=0.35, init='equilibrium', init_prev=1e-3, strains=ss.Strains(['a', 'b'], rel_trans=[1, 1.2], fractions=[0.5, 0.5])), total_pop=1e6, stop=ss.days(5), verbose=0).run()
    S = strains.results.measles.S.values
    assert np.allclose(S, S[0], rtol=1e-9) # The strains' shares are the equilibrium's, not those at the start

    S, I, R = ss.states('S I R')
    beta = ss.par(ss.perday(0.3), name='beta')
    waning = ss.Disease(S >> I @ beta*I, I >> R @ ss.days(10), R >> S @ ss.days(100), init='equilibrium', init_prev=0.01, name='sirs')
    sim = ss.Sim(waning, total_pop=1e6, stop=ss.days(10), verbose=0).init()
    for beta in [0.2, 0.5, 0.05, 0.3]: # From the last equilibrium, across the threshold
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warm, cold = [sim.restart(pars=dict(beta=ss.perday(beta)), warm_start=w).diseases.sirs.y for w in [True, False]]
        assert np.allclose(warm, cold, rtol=1e-7, atol=1e-3)

    def wave(init): # An epidemic from a seed leaves almost nobody infected until immunity wanes, which long steps of the search took to the disease-free equilibrium (issue 25)
        S, Is, Ia, R = ss.states('S Is Ia R')
        R0, dur, sym, cfr = 2.792903800633108, 6.329456272017238, 0.29583518163695294, 0.049137590244930356 # Where an agent's fit found it: whether the trough empties the infection is sensitive to these, so this may stop testing that after unrelated changes to the search (then find another such point)
        rate = R0/dur*ss.perday(1)*(Is + Ia)
        dying, recovering = [ss.Transition(Is, to, rate=ss.perday(p/dur)) for to,p in [(ss.dead, cfr), (R, 1 - cfr)]]
        d = ss.Disease(ss.Transition(S, Is, rate=sym*rate), ss.Transition(S, Ia, rate=(1 - sym)*rate), dying, recovering, Ia >> R @ ss.days(dur), R >> S @ ss.peryear(4.3865*dur/365/(R0 - 1)), init=init, name='d')
        return ss.Sim(d, solver='ode', start=2000, stop=2001 if init == 'equilibrium' else 2500, dt=ss.days(7), verbose=0)
    y = wave('equilibrium').init().diseases.d.y[:, 0]
    r = wave(dict(Is=0.001, Ia=0.003)).run().results.d
    z = np.array([r[k].values[-1] for k in 'S Is Ia R'.split()])
    assert np.allclose(y/y.sum(), z/z.sum(), rtol=1e-6) # The equilibrium the model settles into

    def protected(**kw): # A product whose protection never wanes: those it protects are a set of groups nobody is in until it starts, which is left empty
        S, I, R = ss.states('S I R', infected='I')
        sirs = ss.Disease(S >> I @ ss.perday(0.25)*I, I >> R @ ss.perday(0.1), R >> S @ ss.peryear(1), init='equilibrium', name='sirs')
        return ss.Sim(sirs, interventions=[ss.vaccinate(rate=ss.peryear(0.2), start=2005, name='vx', **kw)] if kw else [], solver='ode', start=2000, stop=2010, verbose=0).run().results.sirs.I.values
    alone = protected()
    for kw in [dict(efficacy=0.9), dict(efficacy=0.9, waning=ss.years(5))]:
        I = protected(**kw)
        assert np.allclose(I[:5], alone[:5], rtol=1e-6) and I[-1] < 0.9*alone[-1] # The same start and steady until it starts, then fewer infected
    return


@sc.timer()
def test_coded_strains_checks():
    sc.heading('A disease written as code with no networks is an error, not silence; strains are only for a declared disease')
    with pytest.raises(ValueError, match='no one'):
        ss.Sim(diseases=ssl.AgentSIR(init_prev=0.05), n_agents=500, stop=3, verbose=0).run()
    with pytest.raises(Exception, match='strains'):
        ssl.AgentSIR(strains=ss.Strains(['a', 'b']))
    return


if __name__ == '__main__':
    test_sir()
    test_seir()
    test_aliases()
    test_sis()
    test_ncd()
    test_congenital()
    test_current_state()
    test_infect()
    test_same_transmission()
    test_mixed_disease()
    test_code_seams()
    test_coded_defaults()
    test_define_transitions()
    test_init_in_class()
    test_init_forms()
    test_derived_results()
    test_declared_transmit()
    test_rel_dists()
    test_R0_staged_groups()
    test_equilibrium()
    test_coded_strains_checks()
