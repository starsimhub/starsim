# Starsim forms for the pieces importers leave out

What to write for the pieces that `ss.import_from()` lists as not translated (`ImportIncomplete`), and for the same constructs when translating by hand. Prefer the first form that says what the source says; use a function or custom code only when no declared form does, and mark it with a `Workaround:` comment.

## Rates and times

| In the source | In Starsim |
|---|---|
| A rate per person | `S >> I @ beta * I` (another state over the total is exposure), `I >> R @ gamma` |
| A total flow (`gamma * I` out of `I`) | Divide by the source: `I >> R @ gamma` |
| Mass action without the total (`beta * S * I`) | Counts: `S >> I @ beta * I.n` |
| A probability per step | The rate that gives it: `E >> I @ -np.log(1 - p)/dt` (with `dt` in the sim's unit) |
| A probability per unit of time | `ss.prob(p, 'day')`, `ss.prob(p, 'year')` |
| A mean duration | `I >> R @ ss.days(10)` (exponential) |
| A fixed duration | `Q >> R @ ss.constant(ss.days(30))` |
| An Erlang or gamma duration, or stages | `E >> I @ ss.erlang(k=3, mean=ss.days(10))`, or `stages=3` on the transition |
| A lognormal or other distribution | `dur=ss.lognormal(mean=ss.days(10), std=ss.days(3))` (agents sample it; compartments use Erlang stages, with a note) |
| "As soon as", probability 1 at the next step | If it happens on entry, a branch with `p=` and no rate on the transition into the state (nobody waits in it, under every solver). If it waits on a condition (`who=`), a rate of a few per step, such as `rate=ss.perday(5)` for a daily step (99% leave within the step); not a very high rate such as `ss.perday(1e9)`, since a compartmental solver takes as many substeps as the fastest rate needs, and hangs |
| A delay that is exact (odin's `delay()`, a lag) | `ss.outcome(source, delay=ss.constant(14, unit='days'))` for a reported quantity (a plain `ss.days(14)` is exponential); for people, a fixed dwell (`ss.constant`), which every solver takes exactly, as a conveyor of whole steps |
| Rates that change in time | `ss.timeseries({'2020-01-01': 1, '2020-04-01': 0.5})` as the value of a parameter, `ss.seasonal(mean=, amplitude=, peak=)`, or `ss.modify(sir.pars.beta, multiply=ss.timeseries({...}), when=ss.schedule(start=...))` |
| A calendar period (on/off) | A parameter that is an `ss.timeseries` of 0 and 1, multiplying the rate (`rate * quarantine_period`); or `ss.modify(..., when=ss.schedule(start=, stop=))` |

## Who it applies to

| In the source | In Starsim |
|---|---|
| A condition on another state machine or disease (`cond: is_A`, `escape: is_I`) | `who=` on the transition: `ss.Transition(NG, G, rate=..., who=lambda sim: sim.diseases.growth.A)` |
| A condition on age, sex, or another property | `who=ppl.age >= 15` (with `ppl = ss.People(n)` in scope); for a compartmental run, a bin edge at 15 in the age stratification |
| A capacity (fewer than K in a state) | A comparison of counts in the rate: `I >> Q @ 0.01 * (Q.n < K)` |
| A minimum stay before the other ways out apply | `min_stay=` on each way out (`ss.Transition(E, I, rate=0.3, min_stay=ss.days(10))`); a way out with no `min_stay=` applies throughout (EMULSION's escape) |
| A variable that is not a flow (odin's `update()` of a lag, a running maximum, a switch) | A module written as code keeps it in its `step()` (a connector with `self.peak = max(self.peak, I.n/N)`), and a function in the rate reads it (`lambda sim: np.exp(-5*sim.connectors.track.peak)`); agents only |
| Groups (age, place, risk) | `dis.stratify(age={0: 0.3, 15: 0.6, 65: 0.1})` (levels and their fractions), with a value by group in a rate (`S >> I @ beta*ss.by(age=[...])*I`); options in `ss.levels(...)` (`states=`, `who=`, `kind=`, `mobility=`); places with `ss.geo.geography(...)` and `ss.levels(..., mobility=ss.geo.Mobility(...))` |

## People coming and going

| In the source | In Starsim |
|---|---|
| Births into a state | `ss.birth(S, rate=ss.perday(mu))` (per person, by the population; a bare number is per year, whatever `unit=`), or `ss.unborn >> S @ mu * (S + I + R).n` |
| Deaths from some states, or from all | `S + R >> ss.dead @ mu`, `ss.death(rate=ss.perday(mu))` (from every state) |
| An absorbing dead state that is removed (`autoremove`) | An outflow to `ss.dead` |
| Immigration and emigration | `ss.immigration(S, n=)`, `ss.emigration(rate=)` |
| Aging between age groups | `aging=True` on the sim with an age stratification; or `ss.transfer` between levels |
| Offspring produced on a transition (EMULSION's `produce_offspring`) | Into one state: a birth driven by the transition, `ss.birth(NB, when=farrowing, children=10)` (under every solver); by prototype across several machines: custom code on the transition's events, see below |
| Scheduled moves, entries, and exits (SimInf's events) | `ss.geo.register(df)` with columns for the time, `from`, `to`, the number, and the states chosen from |

Actions on crossing a transition, such as offspring or a counter, as agents:

```python
class Life(ss.Disease):
    def step(self):
        super().step() # A declared disease takes all its transitions here
        mothers = self.engine.events.get('farrowing', ss.uids()) # Who crossed the transition this step
        if len(mothers):
            new = self.sim.people.grow(len(mothers))
            self.sim.people.age[new] = 0
            self.NG[new] = True
            self.ti_NG[new] = self.ti
```

## Variables of individuals

A numeric variable that only gates transitions (age, a counter) is either a stratification (for a compartmental run) or a state array declared in the class body of a subclass (`nb_abortions = ss.FloatArr(default=0.0)`), updated in `step_state()`. A variable that is a property of people (age, sex) belongs on `ss.People`.

## Contacts

| In the source | In Starsim |
|---|---|
| Homogeneous mixing | Nothing: the default; a bare state in a rate is `I.n / N` |
| A contact matrix by age | `networks=ss.contacts(matrix, ages=[...])`, with the disease stratified by the same bins (or a coarser set; a note says how it was aggregated) |
| A matrix for each of several dimensions | `ss.contacts(age=M1, location=M2)` |
| Coupling between places | `ss.geo.Mobility(M)` (commuting), `ss.geo.Mobility(M, kind='force-of-infection')` (the force of infection moves, weighted by the places' sizes), `ss.contacts(patch=M.T + np.diag(1 - M.sum(axis=1)))` (the same with no sizes, as in LASER), `ss.geo.gravity(scale=, source_power=, dest_power=, distance_power=, kind=)` |
| A dynamic partnership network (ERGM-style targets) | `ss.DegreeNet(n_contacts=, concurrency=, dur=, match=dict(risk=0.9))` (`between=` for two groups), or `ss.SexualNet(n_contacts=, concurrency=, max_contacts=)` for men and women (`between='mm'` for men); `ss.DegreeNet(n_contacts=, dur=)` for lasting partnerships between anyone (`who=` for some people) |
| A random network | `ss.RandomNet(n_contacts=)`, with `method='exact'` for a fixed number of contacts each |

## Interventions

| In the source | In Starsim |
|---|---|
| A change of a parameter at given times | `ss.modify(sir.pars.beta, multiply=ss.timeseries({'2020-03-15': 0.5, '2020-06-01': 1.0}), when=ss.schedule(start='2020-03-15'))` |
| A change for some people or under a condition | `ss.modify(sir.rel_sus, multiply=0.6, who=..., when=ss.schedule(start=, stop=))`, or `when=` a function of the date |
| Vaccination as a move between strata | `sir.stratify(vaccinated=[False, True])` with `ss.modify(sir.infection, multiply=ss.by(vaccinated=[1, 0.15]))`, and `ss.Event(dict(vaccinated=True), p=, when=)` (or `ss.Delivery(dict(vaccinated=True), coverage=, when=)`) |
| A product delivered to people | `ss.vaccinate(efficacy=0.85, who=..., when=[...], coverage=0.7)`, `ss.screen(...)`, `ss.treat(...)` |
| A trigger (start when prevalence passes a threshold) | `who=` a function of the sim (`who=lambda sim: ...`) on a modifier or delivery, or `when=` a condition on the population (`when=sis.I.n > 1000`; no memory); `until=ss.days(30)` on a modifier keeps it on that long once triggered |
| Scenarios | One sim per scenario, run together with `ss.parallel({'baseline': sim, 'vaccine': sim2})` |

## Outputs

| In the source | In Starsim |
|---|---|
| The number in each state | Already a result: `sim.results.<disease>.<state>` (the number at each time point, the start of its step) |
| New entries into a state, per step | Already a result: the transition's name (`res.infection`), with its running total `res.infection.cum` |
| An expression of counts (prevalence, a percentage) | A result on the disease: `prev = I / (S + I + R)`, `pct = 100 * I.frac` |
| A reported quantity with a delay or fraction | `cases = ss.outcome(0.3 * infection, delay=ss.days(5))`; weekly data is compared with the total over each week, so a reporting period needs no translation |
| Data with a likelihood | `ss.outcome(0.6 * infection, likelihood=ss.nbinom(n=k))` (or `ss.poisson()`), then `sim.fit()` with the data |

When comparing with the source, check what time each value is for: Starsim's `X[ti]` is the number at time point `ti` (`X[0]` the start) and a flow at `ti` the number in the step that starts there; a source that labels a flow by the end of its step, or records a stock after its step, needs shifting by one step (see `validate.md`).
