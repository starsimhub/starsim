"""
Non-communicable diseases: a general example, written as code (`NCD`), and three declared conditions with different dynamics

- `Diabetes`: slow progression that can be reversed, and a long stage before diagnosis; runs as compartments or as agents
- `Depression`: episodes that end and come back, more often with each one
- `Stroke`: sudden events, whose risk comes from a risk factor that varies continuously between people (blood pressure)
"""
# Authorship: Diabetes, Depression, and Stroke were drafted by AI

import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['NCD', 'Diabetes', 'Depression', 'Stroke']

_ = None # Sentinel for "not provided" default arguments


class NCD(ss.Disease):
    """
    Example non-communicable disease

    A risk of developing a condition (e.g. hypertension, diabetes), the condition, and its mortality; written as
    code (see `ss.Disease`), and not transmitted.

    Note: CRN safe.

    Args:
        initial_risk (float/`ss.bernoulli`): initial prevalence of risk factors
        dur_risk (float/`ss.Duration`/`ss.Dist`): how long a person is at risk for
        prognosis (float/`ss.Duration`/`ss.Dist`): time in years between first becoming affected and death
    """
    def __init__(self, pars=None, initial_risk=_, dur_risk=_, prognosis=_, **kwargs):
        super().__init__()
        self.define_pars(
            initial_risk = ss.bernoulli(p=0.3), # Initial prevalence of risk factors
            dur_risk = ss.expon(mean=ss.years(10)),
            prognosis = ss.weibull(shape=2, scale=ss.years(5)), # Time between first becoming affected and death; c is the (dimensionless) shape parameter
        )
        self.update_pars(pars, **kwargs)

        self.define_states(
            ss.BoolState('at_risk', label='At risk'),
            ss.BoolState('affected', label='Affected'),
            ss.FloatArr('ti_affected', label='Time of becoming affected'),
            ss.FloatArr('ti_dead', label='Time of death'),
        )
        return

    @property
    def not_at_risk(self):
        """ Boolean array of agents not currently at risk. """
        return ~self.at_risk

    def init_post(self):
        """ Set who is at risk at the start, and when they become affected """
        super().init_post()
        initial_risk = self.pars['initial_risk'].filter()
        self.at_risk[initial_risk] = True
        self.ti_affected[initial_risk] = self.ti + self.pars['dur_risk'].rvs(initial_risk, round='random')
        return initial_risk

    def step_state(self):
        ti = self.ti
        deaths = (self.ti_dead <= ti).uids # <= since a prognosis that rounds to 0 is only caught on the next step
        self.sim.people.request_death(deaths, cause=self) # Counted once resolved: see record_events()
        if self.infection_log:
            self.infection_log.add_data(deaths, died=True)
        return

    def step(self):
        ti = self.ti
        new_cases = (self.ti_affected == ti).uids
        self.affected[new_cases] = True
        dur_prog = self.pars.prognosis.rvs(new_cases, round='random')
        self.ti_dead[new_cases] = ti + dur_prog
        if self.infection_log:
            self.infection_log.add_entries(new_cases, None, self.now)
        return new_cases

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.StockResult('not_at_risk',   dtype=int,   label='Not at risk'),
            ss.RatioResult('prevalence',    dtype=float, label='Prevalence'),
            ss.FlowResult('death',         dtype=int,   label='Deaths'),
        )
        return

    def record_states(self):
        super().record_states()
        ti = self.ti
        self.results.not_at_risk[ti]   = np.count_nonzero(self.not_at_risk)
        self.results.prevalence[ti]    = self.affected.frac
        return

    def record_events(self):
        super().record_events()
        self.results.death[self.ti] = len(self.sim.people.died_of(self)) # Deaths attributable to this module in this step, once each has one cause
        return


# The values of Diabetes by age: each applies from the age given until the next
data = sc.obj(
    onset = { # Rate of developing prediabetes, per year
        0:  0,
        20: 0.006,
        45: 0.018,
        65: 0.022,
    },
    deaths = { # Death rate without diabetes, per year
        0:  0.002,
        45: 0.008,
        65: 0.05,
    },
    prediabetes = { # Fraction who start with prediabetes
        0:  0,
        20: 0.04,
        45: 0.10,
        65: 0.14,
    },
    undiagnosed = { # Fraction who start with undiagnosed diabetes
        0:  0,
        20: 0.01,
        45: 0.03,
        65: 0.04,
    },
    diagnosed = { # Fraction who start with diagnosed diabetes
        0:  0,
        20: 0.04,
        45: 0.11,
        65: 0.13,
    },
)


class Diabetes(ss.Disease):
    """
    Type 2 diabetes: slow progression through prediabetes, which can be reversed, and a stage before diagnosis

    People with normal blood glucose (`N`) develop prediabetes (`P`), at a rate that rises with age. Each year, some
    of them return to normal and about as many develop diabetes, which is undiagnosed (`U`) for several years before it
    is diagnosed (`D`). People with diabetes die at a higher rate than others of their age. The disease has
    births and deaths of its own (which the sim's take the place of, if it has any).

    Every rate depends only on the state and age, so it runs as compartments or as agents. The values by age are given
    by the youngest age each applies to, so they can be replaced by others with any ages. Compartments need
    an age group (`age_groups`) starting at each of those ages; otherwise, the sim runs as agents, who each have an age.

    The rates of prediabetes by age are illustrative, chosen to give about 10% of adults with diabetes at equilibrium,
    the world's prevalence in 2021 (Sun et al.); the initial values are close to that equilibrium. About a fifth of
    those with diabetes are then undiagnosed, as in high-income countries; for the world it is 45% (Ogurtsova et al.).
    Left out: treatment, remission of diabetes, and complications.

    Sources:

    - Tabak AG et al., "Prediabetes: a high-risk state for diabetes development", *Lancet* 2012;379:2279-2290,
      https://doi.org/10.1016/S0140-6736(12)60283-9. From prediabetes, 5-10% a year develop diabetes, and a similar
      proportion return to normal.
    - Harris MI et al., "Onset of NIDDM occurs at least 4-7 yr before clinical diagnosis", *Diabetes Care*
      1992;15:815-819, https://doi.org/10.2337/diacare.15.7.815. The time before diagnosis.
    - Emerging Risk Factors Collaboration, "Diabetes mellitus, fasting glucose, and risk of cause-specific death",
      *N Engl J Med* 2011;364:829-841, https://doi.org/10.1056/NEJMoa1008862. The hazard ratio of death, 1.80.
    - Sun H et al., "IDF Diabetes Atlas: Global, regional and country-level diabetes prevalence estimates for 2021 and
      projections for 2045", *Diabetes Res Clin Pract* 2022;183:109119, https://doi.org/10.1016/j.diabres.2021.109119.
    - Ogurtsova K et al., "IDF Diabetes Atlas: Global estimates of undiagnosed diabetes in adults for 2021",
      *Diabetes Res Clin Pract* 2022;183:109118, https://doi.org/10.1016/j.diabres.2021.109118.

    Args:
        onset (`ss.by`): the rate of developing prediabetes, by age
        progression (`ss.per`): the rate of developing diabetes from prediabetes
        reversion (`ss.per`): the rate of returning to normal blood glucose from prediabetes
        dur_undiagnosed (`ss.Duration`): the mean time with diabetes before it is diagnosed
        rr_death (float): the death rate with diabetes, relative to people of the same age without it
        birth_rate (`ss.per`): the birth rate
        death_rate (`ss.by`): the death rate without diabetes, by age
        age_groups (list): the youngest age in each age group, for compartments and for results by age (None for no groups)
        kwargs (dict): passed to `ss.Disease`, e.g. `init` or `name`

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(ssl.Diabetes(), total_pop=100_000, start=2000, stop=2050)
        sim.run()
        sim.diabetes.plot()

        # A lifestyle program for people with prediabetes, which more than halves progression
        program = ss.modify('diabetes.progression', multiply=0.42, when=ss.schedule(start=2025))
        sim = ss.Sim(ssl.Diabetes(), total_pop=100_000, start=2000, stop=2050, interventions=program)

        # Other ages of onset, with age groups to match
        onset = {0:0, 30:0.01, 60:0.03}
        sim = ss.Sim(ssl.Diabetes(onset=ss.peryear(ss.by(age=onset)), age_groups=[0, 20, 30, 45, 60, 65]), total_pop=100_000, start=2000, stop=2050)
        ```
    """
    dt = ss.months(1) # The default step, used if the sim is given no dt=

    onset           = ss.par(ss.peryear(ss.by(age=data.onset)), doc='Rate of developing prediabetes, by age', source='Illustrative: chosen for 10% of adults with diabetes')
    progression     = ss.par(ss.peryear(0.05), doc='Rate of developing diabetes from prediabetes', source='Tabak et al. (2012): 5-10% a year')
    reversion       = ss.par(ss.peryear(0.05), doc='Rate of returning to normal blood glucose from prediabetes', source='Tabak et al. (2012): similar to progression')
    dur_undiagnosed = ss.par(ss.years(7), doc='Mean time with diabetes before it is diagnosed', source='Harris et al. (1992): at least 4-7 years')
    rr_death        = ss.par(1.8, doc='Death rate with diabetes, relative to without', source='Emerging Risk Factors Collaboration (2011)')
    birth_rate      = ss.par(ss.peryear(0.014), doc='Birth rate', source='Illustrative')
    death_rate      = ss.par(ss.peryear(ss.by(age=data.deaths)), doc='Death rate without diabetes, by age', source='Illustrative')

    N = ss.State(label='Normal blood glucose')
    P = ss.State(label='Prediabetes', init=ss.by(age=data.prediabetes))
    U = ss.State(label='Undiagnosed diabetes', init=ss.by(age=data.undiagnosed))
    D = ss.State(label='Diagnosed diabetes', init=ss.by(age=data.diagnosed))

    prediabetes  = ss.Transition(N, P, rate=onset, acquisition=True) # Not transmitted
    remission    = P >> N @ reversion
    diabetes     = P >> U @ progression
    diagnosis    = U >> D @ dur_undiagnosed
    excess_death = U + D >> ss.dead @ (rr_death - 1)*death_rate # On top of the deaths of everyone
    births       = ss.birth(N, rate=birth_rate)
    deaths       = ss.death(rate=death_rate)

    prevalence = (U + D).frac

    def __init__(self, *args, age_groups=(0, 20, 45, 65), **kwargs):
        super().__init__(*args, **kwargs)
        if age_groups is not None:
            self.stratify(age=list(age_groups))
        return


class Depression(ss.Disease):
    """
    Major depression: episodes that end and come back, more often with each one

    People aged 15 and over who have never been depressed (`S`) have a first episode (`D`) at a constant rate. Half of
    episodes end within 3 months, but some last for years (a Weibull distribution with a shape below 1, so the longer an
    episode has lasted, the longer it is likely to go on). After one, people are well (`R`), but at higher risk than
    before, and the rate of recurrence rises by 16% with each further episode.

    Since the risk depends on how many episodes each person has had (`recovery.n_times`), it runs as agents.

    With these values, about 1 in 6 adults have an episode by age 75, and under 1% are in one at any time. Surveys find more:
    estimates of incidence vary several-fold with how episodes are asked about, so fit `onset` to the setting. Left out:
    differences by sex and age, treatment, the fall in the risk of recurrence with time spent well, and deaths.

    Sources:

    - Eaton WW et al., "Natural history of Diagnostic Interview Schedule/DSM-IV major depression: the Baltimore
      Epidemiologic Catchment Area follow-up", *Arch Gen Psychiatry* 1997;54:993-999. First episodes: 3 per 1,000 a year.
    - Spijker J et al., "Duration of major depressive episodes in the general population", *Br J Psychiatry*
      2002;181:208-213, https://doi.org/10.1192/bjp.181.3.208. Recovery of 50%, 63%, 76%, and about 80% by 3, 6, 12, and
      24 months, to which the Weibull distribution is matched by eye (50%, 61%, 73%, and 83%).
    - Hardeveld F et al., "Recurrence of major depressive disorder and its predictors in the general population", *Psychol
      Med* 2013;43:39-48, https://doi.org/10.1017/S0033291712002395. Recurrence of 23% by 10 years and 42% by 20 years.
    - Solomon DA et al., "Multiple recurrences of major depressive disorder", *Am J Psychiatry* 2000;157:229-233,
      https://doi.org/10.1176/appi.ajp.157.2.229. The risk of recurrence rising by 16% with each episode (an odds
      ratio, used here as a ratio of rates).

    Note: CRN safe.

    Args:
        onset (`ss.per`): the rate of first episodes, from age 15
        dur_episode (`ss.Dist`): how long an episode lasts
        recurrence_rate (`ss.per`): the rate of recurrence after one episode
        rr_episode (float): how much the rate of recurrence is multiplied by with each further episode
        kwargs (dict): passed to `ss.Disease`, e.g. `init` or `name`

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(ssl.Depression(), n_agents=10_000, start=2000, stop=2030, demographics=[ss.Births(), ss.Deaths()])
        sim.run()
        sim.depression.plot()
        ```
    """
    dt = ss.months(1) # The default step, used if the sim is given no dt=

    onset           = ss.par(ss.peryear(0.003), doc='Rate of first episodes, from age 15', source='Eaton et al. (1997): 3 per 1,000 a year')
    dur_episode     = ss.par(ss.weibull(shape=0.45, scale=ss.months(6.8)), doc='Duration of an episode (a median of 3 months)', source='Spijker et al. (2002)')
    recurrence_rate = ss.par(ss.peryear(0.027), doc='Rate of recurrence after one episode', source='Hardeveld et al. (2013): 23% by 10 years, 42% by 20')
    rr_episode      = ss.par(1.16, doc='Ratio of the rate of recurrence with each further episode', source='Solomon et al. (2000)')

    S = ss.State(label='Never depressed')
    D = ss.State(label='In an episode', init=0.005)
    R = ss.State(label='Recovered', init=0.05) # Taken as after one episode

    first_episode = ss.Transition(S, D, rate=onset*(ss.person.age >= 15), acquisition=True) # Not transmitted
    recovery      = D >> R @ dur_episode
    recurrence    = R >> D @ recurrence_rate*rr_episode**np.maximum(recovery.n_times - 1, 0)

    prevalence = D.frac


class Stroke(ss.Disease):
    """
    Stroke: sudden events, often fatal, whose risk comes from each person's blood pressure and age

    Each person has a systolic blood pressure (`sbp`), which rises with age and differs from the average for their age by
    an amount of their own (`sbp_dev`), kept for life. The rate of a first stroke doubles with every 20 mmHg, with no
    threshold, and with every 10 years of age. A stroke is fatal or not, at once; survivors (`R`) have another at a higher
    rate. There is no state of being ill: what matters is the risk factor before the event, and the history after it.

    Since blood pressure has a value for each person, it runs as agents.

    With these values, 1.6 in 1,000 people a year have a first stroke at age 55-59, and about 50 from age 95 (in Rotterdam: 1.7 for men
    and 1.2 for women at 55-59, and 70 and 33 from age 95). Left out: differences by sex, kinds of stroke, other
    risk factors, the rise of fatality with age, and disability.

    Sources:

    - Hollander M et al., "Incidence, risk, and case fatality of first ever stroke in the elderly population. The
      Rotterdam Study", *J Neurol Neurosurg Psychiatry* 2003;74:317-321, https://doi.org/10.1136/jnnp.74.3.317.
      Incidence by age, to which `incidence` and `age_doubling` are matched by eye, and the fraction who die within 28 days, 32.5%.
    - Prospective Studies Collaboration, "Age-specific relevance of usual blood pressure to vascular mortality", *Lancet*
      2002;360:1903-1913, https://doi.org/10.1016/S0140-6736(02)11911-8. At ages 40-69, a more than twofold difference in stroke
      deaths for 20 mmHg, with no threshold down to 115 mmHg.
    - Wright JD et al., "Mean systolic and diastolic blood pressure in adults aged 18 and over in the United States,
      2001-2008", *Natl Health Stat Report* 2011;35. Blood pressure by age, and its spread (in between that of younger and older adults).
    - Mohan KM et al., "Risk and cumulative risk of stroke recurrence: a systematic review and meta-analysis", *Stroke*
      2011;42:1489-1494, https://doi.org/10.1161/STROKEAHA.110.602615. Recurrence of 39% by 10 years (it is faster at first: 11% in the first year).

    Note: CRN safe.

    Args:
        incidence (`ss.per`): the rate of first strokes at age 60 with a blood pressure of 130 mmHg
        age_doubling (float): the years of age that double the rate, for a given blood pressure
        sbp_doubling (float): the blood pressure (mmHg) that doubles the rate
        sbp_mean (float): the mean systolic blood pressure at age 60 (mmHg)
        sbp_slope (float): how much it rises with each year of age (mmHg)
        recurrence_rate (`ss.per`): the rate of another stroke, for survivors
        p_death (float): the fraction of strokes that are fatal
        kwargs (dict): passed to `ss.Disease`, e.g. `init`, `name`, or `sbp_dev` (the spread of blood pressure, an `ss.attr`)

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        pars = dict(n_agents=10_000, start=2000, stop=2030, demographics=[ss.Births(), ss.Deaths()])
        base = ss.Sim(ssl.Stroke(), label='Baseline', **pars)
        salt = ss.Sim(ssl.Stroke(sbp_mean=125), label='Everyone 5 mmHg lower', **pars)
        msim = ss.parallel(base, salt)
        msim.plot('stroke')
        ```
    """
    dt = ss.months(1) # The default step, used if the sim is given no dt=

    incidence       = ss.par(ss.peryear(0.0017), doc='Rate of first strokes at age 60 and 130 mmHg', source='Matched to Hollander et al. (2003)')
    age_doubling    = ss.par(10, doc='Years of age that double the rate', source='Matched to Hollander et al. (2003)')
    sbp_doubling    = ss.par(20, doc='Blood pressure that doubles the rate (mmHg)', source='Prospective Studies Collaboration (2002)')
    sbp_mean        = ss.par(130, doc='Mean systolic blood pressure at age 60 (mmHg)', source='Wright et al. (2011)')
    sbp_slope       = ss.par(0.5, doc='Rise in blood pressure with each year of age (mmHg)', source='Wright et al. (2011)')
    recurrence_rate = ss.par(ss.peryear(0.05), doc='Rate of another stroke, for survivors', source='Mohan et al. (2011): 39% by 10 years')
    p_death         = ss.par(0.325, doc='Fraction of strokes that are fatal', source='Hollander et al. (2003): 32.5% within 28 days')

    S = ss.State(label='No stroke')
    R = ss.State(label='Survivor of a stroke')

    sbp_dev = ss.attr(ss.normal(0, 15)) # A trait: how far each person is from the mean for their age
    sbp     = sbp_mean + sbp_slope*(ss.person.age - 60) + sbp_dev
    risk    = 2**((ss.person.age - 60)/age_doubling + (sbp - 130)/sbp_doubling) # Relative to age 60 and 130 mmHg

    first_stroke = ss.Transition(S, {ss.dead: p_death, R: None}, rate=incidence*risk, acquisition=True) # Not transmitted
    recurrence   = R >> {ss.dead: p_death, R: None} @ recurrence_rate
