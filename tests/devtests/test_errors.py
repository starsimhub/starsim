"""
Test that each kind of error and warning (each class), and a few notes, is raised, warned, or noted by the smallest model or call that should give it
"""

# %% Imports and settings
import re
import pytest
import pandas as pd
import sciris as sc
import starsim as ss

kw = dict(verbose=0)
triggers = {} # The trigger of each message, by a distinctive part of it
kinds = {} # What each gives: an exception class, a warning class, or 'note' (a note is in sim.notes)


def trigger(match, kind):
    """ Register the function that gives a message containing `match`, of the given kind; for a note, the function returns the sim, whose notes include it """
    def register(func):
        assert match not in triggers, f'Two triggers for "{match}"'
        triggers[match] = func
        kinds[match] = kind
        return func
    return register


# %% Models

def sir(name='sir', beta=0.3, **kwargs):
    """ A simple SIR """
    S, I, R = ss.states('S I R')
    return ss.Disease(infection=ss.Transition(S, I, rate=beta * I), recovery=ss.Transition(I, R, dur=10), name=name, **sc.mergedicts(dict(init_prev=0.01), kwargs))


def ode(*args, **kwargs):
    """ A sim run as compartments (by default, as an ODE) """
    return ss.Sim(*args, **sc.mergedicts(dict(solver='ode'), kw, kwargs))


def fittable(beta=None, **kwargs):
    """ An SIR with a parameter to fit, and data from beta=0.3 (every 10 days) """
    beta = sc.ifelse(beta, ss.par(0.3, bounds=[0.1, 0.5]))
    truth = ode(sir(), unit='day', stop=60).run().results.sir.I
    data = pd.DataFrame(dict(I=truth.values[::10]), index=truth.timevec[::10])
    return ode(sir(beta=beta), unit='day', stop=60, data=data, **kwargs)


# %% Errors

@trigger('a number - a rate (ss.peryear) has no meaning', TypeError)
def _(): 1 - ss.peryear(0.1)

@trigger('is not linear in its states', ValueError)
def _():
    S, I = ss.states('S I')
    ss.Disease(S >> I @ 0.1*I*I)

@trigger('sir.nothing, was not found', KeyError)
def _(): ode(sir(), connectors=ss.modify('sir.nothing', multiply=2)).init()

@trigger('has not been initialized', ss.errors.DistNotInitializedError)
def _(): ss.random(strict=True)(5)

@trigger('you will draw the same random numbers twice', ss.errors.DistSeedRepeatError)
def _():
    dist = ss.random().init(trace='x', sim=ss.Sim(n_agents=100, **kw).init())
    dist.jump(to=10)
    dist.jump(to=3) # Back to a state it has passed

@trigger('has 3 edges (in p1), but 2 values of "p2"', ValueError)
def _(): ss.Sim(sir(), networks=ss.Network(edges=dict(p1=[0, 1, 2], p2=[3, 4])), n_agents=100, **kw).init()

@trigger('Logical operations are only valid on Boolean arrays', ss.errors.BooleanOperationError)
def _(): ss.Sim(n_agents=100, **kw).init().people.age & True


# %% Warnings

@trigger('against a target of 0.7', RuntimeWarning)
def _(): ss.Sim(sir(), networks=ss.DegreeNet(n_contacts=0.7, dur=1000), n_agents=200, stop=10, **kw).run().networks[0].check(n_runs=2)

@trigger('is at one of its bounds', ss.errors.AtBound)
def _(): fittable(beta=ss.par(0.1, bounds=[0.05, 0.15])).fit()

@trigger('the chains disagree about beta', ss.errors.NotConverged)
def _(): fittable(solver='binomial', total_pop=10_000).fit(method=ss.fitting.method('pmcmc', draws=10, warmup=10, chains=2, particles=10, parallel=False), likelihood=dict(I=ss.poisson()), rand_seed=1).summarize() # Warned when the fit is summarized

@trigger('not exported: network', ss.errors.LossyExport)
def _(): ss.export_to(ss.Sim(sir(), networks='random', n_agents=100, **kw), 'odin')

@trigger('season: a time function', ss.errors.ImportIncomplete)
def _():
    src = ss.converters.Source('si', format='test')
    src.add_state('S', init=99); src.add_state('I', init=1); src.add_par('beta', 0.3)
    src.add_flow('S', 'I', rate='beta * I / (S + I)')
    src.skip('season', 'a time function')
    ss.converters.build(src, verbose=0)


# %% Notes

@trigger("unit='day'", 'note')
def _(): return ode(sir(), start='2020-01-01', stop='2020-03-01').init()

@trigger('matter of chance', 'note')
def _(): return ode(sir(init_prev=0.002), total_pop=1000, stop=10).run()


# %% Define the tests

@pytest.mark.parametrize('match', list(triggers))
def test_trigger(match):
    func, kind = triggers[match], kinds[match]
    if kind == 'note':
        sim = func()
        assert any(match in note for note in sim.notes), f'Expected a note with "{match}", not {sim.notes}'
    elif issubclass(kind, Warning):
        with pytest.warns(kind, match=re.escape(match)):
            func()
    else:
        with pytest.raises(kind, match=re.escape(match)) as info:
            func()
        if kind.__module__ == ss.errors.__name__: # One of Starsim's own: that class, not a subclass of it
            assert info.type is kind, f'Expected {kind.__name__}, not {info.type.__name__}: {info.value}'
    return


def test_unknown_pars():
    """ A parameter set before init() that the module never defined raises, unless defined on purpose; a subclass that rebinds a declared parameter raises, since its transitions never read it """
    net = ss.RandomNet()
    net.pars.n_contact = 4
    with pytest.raises(KeyError, match='did you mean n_contacts'):
        ss.Sim(diseases='sis', networks=net, n_agents=100, verbose=0).init()
    net = ss.RandomNet()
    net.pars.update(extra=1, create=True)
    ss.Sim(diseases='sis', networks=net, n_agents=100, verbose=0).init()
    with pytest.raises(ss.CapabilityError, match='as a method'):
        class P(ss.Pregnancy):
            def loss_rate(self, sim, uids):
                return 0
    return


def test_routes_in_messages():
    """ Refusals of modules and products name the route that works instead """
    with pytest.raises(NotImplementedError, match='who=dose1.held'):
        ss.Vaccine(efficacy=0.8, doses=[0.5, 1.0], waning=ss.years(3))
    with pytest.raises(ss.CapabilityError, match='one disease for each strain'):
        import starsim.library as ssl
        ssl.AgentSIS(strains=ss.Strains(['a', 'b']))
    sis = ss.SIS()
    with pytest.raises(TypeError, match='make one modifier each'):
        ss.modify([sis.infection, sis.recovery], multiply=0.5)
    S, I, R = ss.states('S I R')
    strains = ss.Strains(['a', 'b'], immunity=ss.immunity(due_to=R, protection=[[1, 0.3], [0.3, 1]]))
    with pytest.warns(RuntimeWarning, match='lost'):
        ss.Disease(infection=S >> I @ 0.3*I, reinfection=R >> I @ 0.3*I, recovery=I >> R @ ss.days(7), strains=strains, name='d')
    class W(ss.SIR):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.define_transitions(waning=self.R >> self.S @ ss.years(1))
    with pytest.raises(ss.CapabilityError, match=re.escape('class W(ss.SIR): waning = ss.SIR.R >> ss.SIR.S')):
        W()
    return


def test_fit_routes():
    """ A refusal in fitting (and of a second population) names the way to do it by hand """
    import scipy.stats as sps
    sim = fittable()
    with pytest.raises(TypeError, match='fit one and hold the other'):
        sim.fit(pars=[ss.par(0.3, name='beta')*ss.par(2.0, name='c')])
    with pytest.raises(ValueError, match='for another optimizer or sampler, give it the score of a run'):
        sim.fit(method='differential_evolution')
    assert isinstance(ss.par(0.3, bounds=[0.1, 0.5], prior=sps.norm(0.3, 0.1)).prior, ss.Dist) # A prior from SciPy is taken as it is
    with pytest.raises(TypeError, match='not a distribution'):
        ss.par(0.3, prior=[0.1, 0.5])
    with pytest.raises(TypeError, match='a sim has one population of people'):
        ss.Sim(people=[ss.People(100), ss.People(100)], **kw).init()
    return


def test_compartmental_routes():
    """ A compartmental refusal names the compartmental route, and the other diseases by name """
    S, V, I, R = ss.states('S V I R')
    vax = ss.Disease(S, V, I, R, infection=S >> I @ ss.perday(0.1)*I, recovery=I >> R @ ss.perday(0.1), vax=ss.Transition(S, {V: 0.8, S: None}, when=ss.on(ss.person.age >= 0.75)), init=dict(I=0.01), name='sir')
    vax.stratify(age=[0, 0.75, 5, 100])
    with pytest.raises(ss.CapabilityError, match=re.escape('ss.Delivery(S >> V, who=ss.at_age(')):
        ode(vax, unit='day', stop=10).run()
    reg = pd.DataFrame({'date':[5], 'from':[None], 'to':['b'], 'n':[100], 'states':['E']})
    S, E, I, A, R = ss.states('S E I A R')
    d = ss.Disease(S, E, I, A, R, infection=S >> E @ ss.perday(0.3)*(I + A), onset=ss.Transition(E, I, p=0.6, dur=ss.days(3)), onset_a=ss.Transition(E, A, p=None, dur=ss.days(5)),
                   rec=I >> R @ ss.perday(0.1), reca=A >> R @ ss.perday(0.1), init_n=dict(I=20), name='d')
    d.stratify(herd=ss.levels(['a', 'b'], kind='space', mobility=ss.geo.register(reg)))
    with pytest.raises(ss.CapabilityError, match='add them to a state of their own'):
        ode(d, unit='day', stop=10).run()
    a, b = sir('a', init='equilibrium'), sir('b')
    with pytest.raises(ss.CapabilityError, match='tracked jointly with "b".*burn-in'):
        ode(diseases=[a, b], connectors=ss.modify(b.rel_sus, multiply=3, who=a.I), unit='day', stop=10).run()
    return


def test_agent_routes():
    """ Refusals as agents name a route that works: a vaccine in a branching process of agents, and a rate by person where a value is worked out by group """
    S, I, R = ss.states('S I R')
    d = ss.Disease(infection=S >> I @ ss.perday(0.2)*I, recovery=I >> R @ ss.days(10), init=dict(I=0.01), name='sir')
    with pytest.raises(ss.CapabilityError, match='declare a state for the vaccinated'):
        ss.Sim(d, interventions=ss.vaccinate(efficacy=0.9, when=ss.days(2), coverage=0.5), n_agents=500, unit='day', stop=5, branching=True, **kw).run()
    S, I, R = ss.states('S I R')
    d = ss.Disease(infection=S >> I @ ss.perday(0.1)*I, recovery=I >> R @ ss.days(10), importation=ss.outside >> I @ ss.perday(1)*(ss.person.age < 20), name='sir')
    with pytest.raises(ValueError, match='stratify by it'):
        ss.Sim(d, n_agents=500, unit='day', stop=5, solver='abm', **kw).run()
    return


def test_routes_internals():
    """ Refusals that name the route to take instead (hard-edges audit, internals and converters) """
    tf = ss.transfer(dict(patch=('A', 'B')), rate=ss.perday(0.01))
    with pytest.raises(ValueError, match='as a keyword of its own'):
        ss.SIR().stratify(patch=['A', 'B'], transfers=[tf])
    S, I, R = ss.states('S I R')
    with pytest.raises(ValueError, match=re.escape('beta*(I1 + 0.2*I2)')):
        ss.Disease(S >> I @ ss.perweek(1.8)*(I*(I.time_in < ss.weeks(1))), I >> R @ ss.weeks(5), name='d')
    with pytest.raises(ss.CapabilityError, match=r'when=\w+\.recovery'):
        d = ss.SIR()
        ss.Sim(diseases=d, interventions=ss.Event(ss.Transition(d.R, d.S), when=d.R.enter, p=0.2), solver='ode', dur=ss.days(5), verbose=0).run()
    return

def test_engine_routes():
    """ Refusals in the engines that name a route that works: an expression as init_prev, a count of what is not people with strains, an outcome given to the sim """
    S, I, R = ss.states('S I R')
    with pytest.raises(TypeError, match=re.escape('init_prev=ss.by(age={0: 0.05, 20: 0})')):
        ode(ss.SIR(init_prev=0.05*(ss.person.age < 20))).init()
    Sv, Iv = ss.states('Sv Iv', people=False)
    d = ss.Disease(S, I, R, Sv, Iv, infection=S >> I @ ss.perday(0.3)*Iv.n/1000, vinf=Sv >> Iv @ ss.perday(0.3)*I, recovery=I >> R @ ss.perday(0.1), init=dict(I=0.01, Sv=1000), strains=ss.Strains(['a', 'b']), name='den')
    with pytest.raises(ValueError, match='as ssl.Dengue does'):
        ss.Sim(d, n_agents=500, unit='day', stop=10, verbose=0).init()
    a, b = sir('a'), sir('b')
    with pytest.raises(KeyError, match='belongs to one disease'):
        ode([a, b], ili=ss.outcome(0.3*(a.infection + b.infection))).init()
    return

if __name__ == '__main__':
    T = sc.timer()
    for match in triggers:
        test_trigger(match)
    test_unknown_pars()
    test_routes_in_messages()
    test_fit_routes()
    test_compartmental_routes()
    test_agent_routes()
    test_routes_internals()
    test_engine_routes()
    T.toc()
