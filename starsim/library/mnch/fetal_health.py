"""
Fetal health connector and treatment intervention examples.

These modules demonstrate how to connect a disease to fetal health outcomes
and how to implement treatment that reverses fetal damage. They are designed
to be extended for real applications.

`fetal_infection` (a connector) applies fetal damage when a pregnant woman is infected, and `treat_pregnant`
(a delivery) treats infected pregnant women and partially reverses it. Both need `ssl.mnch.FetalHealth()` given
to the sim, `ss.Pregnancy()` in demographics, and the disease (by default one named "sir"), declared (e.g. `ss.SIR`) or written as code (e.g. `ssl.AgentSIR`).

Usage::

    import starsim as ss
    import starsim.library as ssl

    sim = ss.Sim(ssl.mnch.FetalHealth(),
        diseases=ss.SIR(beta=ss.perday(0.1)),
        demographics=[ss.Pregnancy(fertility_rate=ss.peryear(0.03)), ss.Deaths()],
        connectors=ssl.mnch.fetal_infection(),
        interventions=ssl.mnch.treat_pregnant(disease='sir', when=ss.schedule(start=2025)),
        networks=[ss.PrenatalNet(), ss.RandomNet()],
    )
    sim.run()

To extend for a different disease, subclass `fetal_infection` and override
`_apply_damage` with disease-specific logic (e.g. stage-dependent penalties).
To extend `treat_pregnant`, give `who=` for other eligibility criteria, or
subclass `PregnancyTreatment` and override `administer()` for other reversal logic.

Used with: agents; declared and coded diseases
"""

import functools
import operator
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['FetalHealth', 'treat_pregnant', 'PregnancyTreatment', 'fetal_infection']


class FetalHealth(ss.Module):
    """
    Track fetal health outcomes during pregnancy.

    Models birth weight outcomes (low birth weight, small for gestational age) from fetal growth restriction, beside
    `ss.Pregnancy`, which classifies preterm births. It is disease-agnostic: other modules (connectors, interventions)
    change fetal health through its methods. Pregnancy calls `on_conception()` and `on_delivery()` (as callbacks:
    `add_callback()`); other modules can register their own on `preg.conception`, after this one's, to act on new
    pregnancies after their baseline is set. During pregnancy, `weight_percentile`, `growth_restriction`, `timing_shift`,
    and `n_exposures` are tracked on the mother; at delivery, `birth_weight`, `lbw`, `vlbw`, `sga`, and `svn` on the newborn.

    Each pregnancy gets a baseline weight percentile drawn at conception.
    Two modification levers are available:

        1. **Delivery timing**: bring the delivery (`ti_exit_P`) forward (preterm birth risk)
        2. **Growth restriction**: accumulate fractional weight reduction

    At delivery: `birth_weight = baseline_for_GA × percentile × (1 - restriction)`

    The results are counts of births and outcomes on each step, and means and rates over a step's births
    (`mean_birth_weight`, `lbw_rate`, ...), which are NaN on a step with no births, and are left out of a
    mean over time (e.g. `res.mean_birth_weight.resample('year')`).

    Note: CRN safe.

    Args:
        weight_by_ga (array):           Nx2 array of [gestational_age_weeks, weight_grams]
        interp_fn (callable):           interpolation function with signature (x, xp, fp) -> array (default np.interp)
        sga_ratio (float):              fraction of GA-appropriate weight below which SGA is declared
        lbw_threshold (float):          birth weight in grams below which LBW is declared
        vlbw_threshold (float):         birth weight in grams below which VLBW is declared
        min_ga (dur):                   floor for timing shifts (delivery can't be brought before this GA)
        percentile_dist (Dist):         distribution for baseline fetal weight percentile
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        import starsim as ss
        import starsim.library as ssl

        sim = ss.Sim(ssl.mnch.FetalHealth(),
            demographics=[ss.Pregnancy(fertility_rate=ss.peryear(0.01)), ss.Deaths(death_rate=ss.peryear(0.01))],
            networks=ss.PrenatalNet(),
        )
        sim.run()
        ```
    """

    # Approximate 50th percentile fetal weight (grams) by gestational age (weeks)
    # Source: Hadlock 1991 / INTERGROWTH-21st
    default_weight_by_ga = np.array([
        [24, 600],  [25, 700],  [26, 800],  [27, 900],  [28, 1000],
        [29, 1150], [30, 1300], [31, 1500], [32, 1700], [33, 1900],
        [34, 2100], [35, 2400], [36, 2600], [37, 2850], [38, 3050],
        [39, 3250], [40, 3400], [41, 3500], [42, 3550],
    ], dtype=float)
    means = ['mean_birth_weight', 'mean_ga_at_birth', 'mean_exposures', 'lbw_rate', 'sga_rate', 'svn_rate'] # The results over the births of a step, which are NaN on a step with none

    def __init__(self, pars=None, **kwargs):
        super().__init__(name='fetal_health')
        self.define_pars(
            weight_by_ga=self.default_weight_by_ga,
            interp_fn=np.interp,  # Interpolation function for mapping gestational age to reference birth weight
            sga_ratio=0.87,  # SGA if birth_weight < baseline_for_ga * sga_ratio; ~10% baseline rate given percentile_dist=N(1,0.1)
            lbw_threshold=2500,
            vlbw_threshold=1500,
            min_ga=ss.weeks(24),  # Earliest possible delivery GA; timing shifts cannot bring delivery before this
            percentile_dist=ss.normal(mean=1.0, std=0.1),
        )
        self.update_pars(pars, **kwargs)

        self.define_states(
            # Pregnancy-time tracking (stored on mothers)
            ss.FloatArr('weight_percentile', label='Fetal weight percentile'),
            ss.FloatArr('growth_restriction', label='Cumulative growth restriction'),
            ss.FloatArr('timing_shift',      label='Accumulated delivery shift (weeks)'),
            ss.FloatArr('n_exposures',       label='Disease exposures during pregnancy'),
            ss.FloatArr('ga_at_delivery',    label='Gestational age at the last delivery (weeks)'),

            # Birth outcomes (stored on newborns at delivery)
            ss.FloatArr('birth_weight', label='Birth weight (grams)'),
            ss.BoolArr('lbw',  label='Low birth weight'),
            ss.BoolArr('vlbw', label='Very low birth weight'),
            ss.BoolArr('sga',  label='Small for gestational age'),
            ss.BoolArr('svn',  label='Small vulnerable newborn'),
        )
        return

    def init_pre(self, sim):
        """ Register callbacks with the Pregnancy module

        Args:
            sim (Sim): the sim being initialized
        """
        super().init_pre(sim)
        preg = sim.get_module(ss.Pregnancy, die=False) # By type, so a subclass with its own name (e.g. FPsim's fp) is found
        if preg is None:
            raise ValueError('FetalHealth requires a Pregnancy module. Add ss.Pregnancy() to demographics.')
        preg.add_callback(preg.birth, self.on_delivery) # Before on_conception(), which resets the mother's states if she conceives again in the step
        preg.add_callback(preg.conception, self.on_conception)
        return

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.FlowResult('birth',          dtype=int, label='Births'),
            ss.FlowResult('lbw',             dtype=int, label='Low birth weight'),
            ss.FlowResult('vlbw',            dtype=int, label='Very low birth weight'),
            ss.FlowResult('sga',             dtype=int, label='Small for gestational age'),
            ss.FlowResult('svn',             dtype=int, label='Small vulnerable newborns'),
            ss.RatioResult('mean_birth_weight', label='Mean birth weight (g)'),
            ss.RatioResult('mean_ga_at_birth',  label='Mean GA at birth (weeks)'),
            ss.RatioResult('mean_exposures',    label='Mean exposures per pregnancy'),
        )
        res = self.results
        self.define_results(*[ss.RatioResult(f'{key}_rate', numerator=res[key], denominator=res.birth, label=f'{key.upper()} rate') for key in ['lbw', 'sga', 'svn']]) # Over a period, of all its births
        for key in self.means:
            self.results[key][:] = np.nan # Undefined on a step with no births, so that it is left out of a mean over time
        return

    def on_conception(self, uids):
        """ Initialize fetal health for new pregnancies (called by Pregnancy)

        Args:
            uids (array): the women who conceived
        """
        self.weight_percentile[uids] = self.pars.percentile_dist.rvs(uids)
        self.growth_restriction[uids] = 0.0
        self.timing_shift[uids] = 0.0
        self.n_exposures[uids] = 0
        return

    def on_delivery(self, newborn_uids):
        """
        Classify birth outcomes (called by Pregnancy), from the mother's states, and store them on the newborns

        Args:
            newborn_uids (array): the newborns
        """
        if not len(newborn_uids):
            return

        # Compute birth weight using mother states (handles twins via parent lookup)
        parents = self.sim.people.parent[newborn_uids]
        unset = np.unique(parents[np.isnan(self.weight_percentile[parents])])
        if len(unset): # Pregnant at the start (ss.Pregnancy's burnin=), so on_conception() was not called for them
            self.on_conception(ss.uids(unset))
        preg = self.sim.get_module(ss.Pregnancy)
        self.ga_at_delivery[parents] = preg.gestation_at_birth[newborn_uids] # Not from the mother's ti_P: she may have conceived again in this step
        birth_weights, ga_wk = self.compute_birth_weight(parents)

        # Store outcomes on newborns
        self.birth_weight[newborn_uids] = birth_weights

        ref = self.pars.weight_by_ga
        sga_threshold = self.pars.interp_fn(ga_wk, ref[:, 0], ref[:, 1]) * self.pars.sga_ratio
        lbw  = birth_weights < self.pars.lbw_threshold
        vlbw = birth_weights < self.pars.vlbw_threshold
        sga  = birth_weights < sga_threshold

        preterm = preg.preterm[newborn_uids]
        svn = preterm | lbw | sga # Small vulnerable newborn
        outcomes = dict(lbw=lbw, vlbw=vlbw, sga=sga, svn=svn)
        for key,values in outcomes.items():
            self.state_dict[key][newborn_uids] = values

        # Results: the means are over the births of the step, which may come in more than one call
        res = self.results
        ti = self.ti
        n, before = len(newborn_uids), res['birth'][ti]
        values = dict(mean_birth_weight=birth_weights, mean_ga_at_birth=ga_wk, mean_exposures=self.n_exposures[parents], lbw_rate=lbw, sga_rate=sga, svn_rate=svn)
        for key in self.means:
            total = values[key].sum() + (res[key][ti]*before if before else 0)
            res[key][ti] = total/(before + n)
        res['birth'][ti] += n
        for key,values in outcomes.items():
            res[key][ti] += values.sum()
        return

    def apply_timing_shift(self, uids, shift_weeks):
        """
        Bring delivery forward for pregnant women (never back), tracking the shift applied in `timing_shift`

        Args:
            uids: UIDs of pregnant women
            shift_weeks (float/array): shift in weeks; positive = earlier delivery
        """
        if not len(uids):
            return

        preg = self.sim.get_module(ss.Pregnancy)
        weeks_per_ts = self.dt.weeks
        shifts_ts = shift_weeks / weeks_per_ts

        min_ga_ts = self.pars.min_ga.weeks / weeks_per_ts
        current_delivery = np.ceil(preg.ti_exit_P[uids]) # The step each delivery is due in
        new_delivery = current_delivery - shifts_ts
        min_delivery = preg.ti_P[uids] + min_ga_ts
        new_delivery = np.maximum(new_delivery, min_delivery)

        actually_shifted_ts = np.maximum(0, current_delivery - new_delivery)
        preg.set_delivery(uids, np.minimum(current_delivery, new_delivery))
        self.timing_shift[uids] += actually_shifted_ts * weeks_per_ts
        return

    def apply_growth_restriction(self, uids, penalty):
        """
        Apply fractional growth restriction: a positive penalty with diminishing returns, `current + (1-current) * penalty`,
        and a negative one (a growth boost, e.g. GDM macrosomia) added

        Args:
            uids: UIDs of pregnant women
            penalty (float): fractional weight reduction; negative = growth boost
        """
        if not len(uids):
            return

        current = self.growth_restriction[uids]
        positive = penalty >= 0
        new_val = np.where(positive, current + (1 - current) * penalty, current + penalty)
        self.growth_restriction[uids] = new_val
        return

    def reverse_timing_shift(self, uids, fraction):
        """
        Recover a fraction of the accumulated delivery timing shift.

        Args:
            uids: UIDs of pregnant women
            fraction (float/array): fraction to recover (0-1)
        """
        if not len(uids):
            return

        preg = self.sim.get_module(ss.Pregnancy)
        current_shift = self.timing_shift[uids]
        recover_weeks = current_shift * fraction

        has_shift = recover_weeks > 0
        if not has_shift.any():
            return

        recover_uids = uids[has_shift]
        recover_wk   = recover_weeks[has_shift]
        recover_ts   = recover_wk / self.dt.weeks

        current_delivery = np.ceil(preg.ti_exit_P[recover_uids])
        preg.set_delivery(recover_uids, current_delivery + recover_ts)
        self.timing_shift[recover_uids] -= recover_wk
        return

    def reverse_growth_restriction(self, uids, amount):
        """
        Reverse a specific amount of growth restriction.

        Args:
            uids: UIDs of pregnant women
            amount (float/array): amount to reverse
        """
        if not len(uids):
            return

        current = self.growth_restriction[uids]
        self.growth_restriction[uids] = np.maximum(0, current - amount)
        return

    def compute_birth_weight(self, uids):
        """
        Compute birth weight at delivery; override this to change the formula (or give `interp_fn=` to change the interpolation)

        Args:
            uids (array): the mother of each newborn

        Returns:
            tuple: (birth_weights, ga_weeks) arrays
        """
        ga_wk = self.ga_at_delivery[uids] # Set by on_delivery()

        ref = self.pars.weight_by_ga
        baseline    = self.pars.interp_fn(ga_wk, ref[:, 0], ref[:, 1])
        percentile  = self.weight_percentile[uids]
        restriction = self.growth_restriction[uids]

        return baseline * percentile * (1 - restriction), ga_wk

    def step(self):
        pass  # All logic is driven by Pregnancy callbacks


class treat_pregnant(ss.Delivery):
    """
    Treat infected pregnant women and partially reverse fetal damage.

    A delivery, as `ss.treat()` is: by default each pregnant woman infected with the
    target disease is offered treatment once, with the probability `coverage`. Treatment
    cures the infection, and reverses a fraction of the fetal damage accumulated so far
    (growth restriction and timing shift). `who=` restricts who among them is offered it,
    and `when=` when, as for any delivery (e.g. `when=ss.schedule(start=2025)`).

    Note: CRN safe.

    Args:
        disease (str):           name of the target disease (default: 'sir'), declared (e.g. `ss.SIR`) or written as code (e.g. `ssl.AgentSIR`)
        cure_to (str):           for a declared disease, the state the cured move to (default: 'R')
        coverage (float):        the probability that each woman eligible is treated
        who (Cond/func):         who among the infected pregnant women is offered it
        when (various):          when it is offered, as for any delivery (default: on every step, once to each woman when she becomes eligible)
        growth_reversal (float): the fraction of the growth restriction reversed (0-1)
        timing_reversal (float): the fraction of the timing shift reversed (0-1)
        kwargs (dict):           passed to `ss.Delivery` (e.g. `capacity=`, `name=`)

    Attributes:
        ti_treated (FloatArr):  timestep when each agent was treated

    Example — treatment from 2025, of half the women eligible::

        ssl.mnch.treat_pregnant(disease='sir', start=2025, coverage=0.5)
    """

    def __init__(self, disease='sir', coverage=0.9, who=None, when=None, growth_reversal=0.7, timing_reversal=0.7, cure_to='R', name=None, **kwargs):
        self.disease_name = disease
        self.cure_to = cure_to
        self.growth_reversal = growth_reversal
        self.timing_reversal = timing_reversal
        eligible = self.eligible if who is None else ss.internals.conditions.Cond('&', who, self.eligible)
        super().__init__(PregnancyTreatment(self, name=f'{name or "treat_pregnant"}_drug'), who=eligible, when=when, coverage=coverage, disease=disease, name=name, **kwargs)
        self.define_states(
            ss.FloatArr('ti_treated', label='Time of treatment'),
        )
        return

    def init_pre(self, sim):
        """ Check that the sim has the disease and `ssl.mnch.FetalHealth`

        Args:
            sim (Sim): the sim being initialized
        """
        if self.disease_name not in sim.diseases:
            raise ValueError(f'treat_pregnant requires disease "{self.disease_name}" but it was not found in the sim.')
        if 'fetal_health' not in sim.custom:
            raise ValueError('treat_pregnant requires a FetalHealth module. Give it to the sim, e.g. ss.Sim(ssl.mnch.FetalHealth(), ...).')
        dis = sim.diseases[self.disease_name]
        if dis.graph is not None and self.cure_to not in dis.graph.states:
            raise ValueError(f'treat_pregnant moves the cured to the state "{self.cure_to}", which "{self.disease_name}" does not have (it has {sc.strjoin(dis.graph.states.keys())}); give cure_to=, e.g. treat_pregnant(cure_to="{list(dis.graph.states.keys())[-1]}")')
        super().init_pre(sim)
        return

    def eligible(self, sim):
        """ The pregnant women infected with the disease """
        preg = sim.get_module(ss.Pregnancy)
        return preg.P & _infected(sim.diseases[self.disease_name])


class PregnancyTreatment(ss.Product):
    """ What `treat_pregnant` delivers: a cure of the infection, and a partial reversal of the fetal damage """
    def __init__(self, delivery, **kwargs):
        super().__init__(**kwargs)
        self.delivery = delivery
        return

    def administer(self, uids):
        tx      = self.delivery
        sim     = self.sim
        disease = sim.diseases[tx.disease_name]
        fh      = sim.custom['fetal_health']
        uids    = uids[_infected(disease)[uids]]

        # Cure infection
        if disease.graph is not None: # Declared: move them to the cured state
            disease.move(disease[tx.cure_to], uids=uids)
        else:
            disease.infected[uids]  = False
            disease.recovered[uids] = True
            disease.ti_dead[uids]   = np.nan # Cancel any scheduled death from the disease
        tx.ti_treated[uids]     = sim.ti

        # Partially reverse fetal damage from the infection
        fh.reverse_growth_restriction(uids, fh.growth_restriction[uids] * tx.growth_reversal)
        fh.reverse_timing_shift(uids, tx.timing_reversal)
        return


def _infected(dis):
    """ Who is infected with a disease: `infected` if written as code, or anyone in one of its infected states if declared """
    if dis.graph is None:
        return dis.infected
    return functools.reduce(operator.or_, [dis[s.name] for s in dis.graph.people_states if s.infected])


class fetal_infection(ss.Connector):
    """
    Connect a disease to fetal health outcomes during pregnancy.

    Each infection of a pregnant woman brings delivery forward (a timing shift drawn for each pregnancy, raising the risk
    of preterm birth) and reduces birth weight by a fixed fraction. Damage is applied at conception, if the mother is
    already infected (a callback on conception, after FetalHealth's), and in `step()` on a new infection in pregnancy.

    Requires `ssl.mnch.FetalHealth()` given to the sim and the disease (by default, one named "sir") in `diseases`: written as
    code with the states `infected` and `ti_infected` (as `ssl.AgentSIR`), or declared, when the infected are those in its infected
    states (e.g. E and I of `ss.SEIR`), and a new infection is one through a transition that infects (e.g. `infection`).

    Note: CRN safe.

    Args:
        pars (dict): the parameters below, as a dict
        disease (str): the name of the disease (default: 'sir')
        timing_shift (Dist):    weeks to shift delivery forward per infection (default: lognormal mean=3, std=1)
        growth_penalty (float): fractional birth weight reduction per infection (default: 0.15 = 15%)

    Example::

        ss.Sim(diseases=ss.SEIR(name='seir'), connectors=ssl.mnch.fetal_infection(disease='seir'), custom=ssl.mnch.FetalHealth(), ...)

    For other damage (e.g. by stage)::

        class my_fetal_connector(fetal_infection):
            def _apply_damage(self, uids):
                # Custom damage logic, e.g. stage-dependent penalties
                fh = self.fh
                severe = self.disease.severe[uids]
                mild_uids   = uids[~severe]
                severe_uids = uids[severe]
                fh.apply_growth_restriction(mild_uids, 0.05)
                fh.apply_growth_restriction(severe_uids, 0.25)
                ...
    """

    def __init__(self, pars=None, disease='sir', **kwargs):
        super().__init__()
        self.disease_name = disease
        self.define_pars(
            timing_shift   = ss.lognormal(mean=3.0, std=1.0),
            growth_penalty = 0.15,
        )
        self.update_pars(pars, **kwargs)
        self._new = [] # As agents, those newly infected by a declared disease, since the last step (see _on_infection())
        return

    @property
    def disease(self):
        """ The disease whose infections damage the fetus """
        return self.sim.diseases[self.disease_name]

    @property
    def fh(self):
        """ Shortcut to the FetalHealth module """
        return self.sim.custom['fetal_health']

    def init_pre(self, sim):
        """ Check that the sim has what the connector needs

        Args:
            sim (Sim): the sim being initialized
        """
        super().init_pre(sim)

        # Validate that the required modules exist
        if 'fetal_health' not in sim.custom:
            raise ValueError('fetal_infection requires a FetalHealth module. Give it to the sim, e.g. ss.Sim(ssl.mnch.FetalHealth(), ...).')
        if self.disease_name not in sim.diseases:
            raise ValueError(f'fetal_infection requires the disease "{self.disease_name}", which is not in the sim; name yours with disease=, e.g. ssl.mnch.fetal_infection(disease="{next(iter(sim.diseases.keys()), "hiv")}")')
        dis = sim.diseases[self.disease_name]
        if dis.graph is None and not all(hasattr(dis, key) for key in ('infected', 'ti_infected')):
            raise ValueError(f'fetal_infection reads the states infected and ti_infected of "{self.disease_name}", which is written as code without them; define them, as ss.AgentDisease does')
        return

    def init_post(self):
        """ Register a callback so we can apply damage at conception for women who are already infected when they become pregnant: after FetalHealth's (registered in its init_pre()), which sets the baseline """
        super().init_post()
        preg = self.sim.get_module(ss.Pregnancy)
        preg.add_callback(preg.conception, self._on_conception)
        dis = self.disease
        if dis.graph is not None: # A declared disease: told of each new infection
            for tr in dis.graph.transitions.values():
                if getattr(tr, 'acquisition', False):
                    dis.add_callback(tr, self._on_infection)
        return

    def _on_infection(self, uids):
        """ Called by a declared disease at the end of a step with those it infected in it """
        self._new.append(uids)
        return

    def _newly_infected(self):
        """ The people infected on the previous step (transmission happens after connectors) """
        dis = self.disease
        if dis.graph is None:
            return (dis.ti_infected == self.ti - 1).uids
        uids = ss.uids(np.unique(np.concatenate(self._new))) if self._new else ss.uids()
        self._new = []
        return uids

    def _on_conception(self, uids):
        """ Called by Pregnancy when new pregnancies begin, after FetalHealth's baseline — damage if already infected """
        self.expose(uids[_infected(self.disease)[uids]])
        return

    def expose(self, uids):
        """ Count an exposure for each pregnancy, and apply the damage """
        if len(uids):
            self.fh.n_exposures[uids] += 1
            self._apply_damage(uids)
        return

    def _apply_damage(self, uids):
        """ Apply fetal damage to pregnancies of infected women; override this for a different disease (e.g. damage by stage or trimester) """
        fh = self.fh
        shifts = self.pars.timing_shift.rvs(uids)
        fh.apply_timing_shift(uids, shifts)
        fh.apply_growth_restriction(uids, self.pars.growth_penalty)
        return

    def step(self):
        """ Each timestep, check for new infections in pregnant women and apply damage """
        preg = self.sim.get_module(ss.Pregnancy)
        uids = self._newly_infected()

        # Of those infected on the previous timestep, the pregnant women, excluding new pregnancies (handled at conception)
        uids = uids[preg.P[uids] & (preg.ti_P[uids] < self.ti)]
        self.expose(uids)
        return
