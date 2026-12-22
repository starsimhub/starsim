"""
Not for the user: the contact rates between groups that the networks become (`sim.contact_rates`)

It exists so that the networks of a model, usually written as code, can run without agents: who meets whom in a compartmental run. A run as agents uses it too, for the contact matrices of mixing pools and the movement between places.

Used with: agents and compartments; declared and coded modules
"""
import numpy as np
import sciris as sc
import starsim as ss
from .engine import convert
sps = sc.lazyimport('scipy.sparse') # Imported when first used, since most runs never use it

__all__ = ['ContactRates']


class ContactRates:
    """
    Who meets whom in a compartmental run

    With no networks, mixing is homogeneous with one contact per unit time, so
    exposure to a state is the fraction of the population in it. A mixing pool
    sets the contact rate; mixing pools between age groups give a contact matrix;
    an individual-level network is approximated by its mean number of contacts,
    and lasting partnerships by the partner-change model (see `partnerships()`).

    Args:
        sim (`ss.Sim`): the sim
    """
    def __init__(self, sim):
        self.sim = sim
        self.terms = [sc.obj(kind='homogeneous', contacts=1.0, name=None)]
        self.pool_terms = sc.obj() # As agents: the contact matrices of mixing pools, within each place (see init_pools())
        self.regrouped = {} # The contact matrices given over other age groups than the model's, by how they were regrouped: see note_regrouped()
        self.init_space()
        return

    def init_space(self):
        """ Find the spatial dimension, if there is one, and the movement between its levels """
        sim = self.sim
        spaces = [d for d,strat in enumerate(sim.groups.strats) if strat.kind == 'space']
        if len(spaces) > 1:
            errormsg = f'The model has more than one spatial dimension ({sc.strjoin(sim.groups.strats[d].name for d in spaces)}); a person is in one place at a time, so combine them into one'
            raise ValueError(errormsg)
        self.space = spaces[0] if spaces else None # The position of the spatial dimension
        self.time_frac = None # For commuting and visiting: the fraction of their time that people from each place spend in each place (a sparse array)
        self.present = False # Whether the time fraction also changes who is present in each place (for commuting)
        self.migration = None # For migration: the rate of moving from each place to each place
        self.register = None # For a movement register: the mobility that holds it; its events are worked out once the sim has a timeline
        self._events = None
        if spaces:
            strat = sim.groups.strats[self.space]
            self.places = sim.groups.group_coords[:, self.space] # The place of each group
            if strat.mobility is not None and strat.mobility.guessed:
                ss.note(f'the movement between the levels of "{strat.name}": {strat.mobility.guessed}', sim=sim)
        self.init_movement()
        if self.time_frac is not None: # Movement acts on exposure to the states (beta*I), and to a count that a contact matrix acts on (see within_places()), not on another count in a rate, which is of the same place
            matrices = any(isinstance(net, ss.networks.MixingPools) for net in sim.pars.networks.values())
            counts = [f'{leaf} in "{mod.name}.{tr.name}"' for mod in sim.declared for tr in mod.graph.acquisitions if isinstance(tr.rate, ss.internals.expressions.Expr)
                      for leaf in tr.rate.leaves if isinstance(leaf, ss.internals.expressions.Count) and leaf.kind != 'total' and not (matrices and any(leaf is met for met in mod.graph.met_counts))]
            if counts:
                ss.warn(f'the movement between the levels of "{strat.name}" ({strat.mobility.kind}) does not act on a count in a rate ({sc.strjoin(dict.fromkeys(counts))}), which is of the people (or amount) in the same place, so infection by it does not spread between places; '
                        f'write the rate with the state (e.g. beta*I), or move what is counted with ss.transfer(..., states=[...])')
        return

    def init_movement(self, amount=None):
        """
        The movement between places, from the current values of its parameters (again on a restart with new ones: see `ss.Sim.restart()`),
        or with the amount of movement given (see `varying_amount()`)

        Args:
            amount (float): the fraction of time away (`away=`), or for migration the scale of its rates, if not the movement's own
        """
        self._varying_known = False # Worked out when first asked, once the modifiers are known (see varying_amount())
        self.shaping = None # The parameters of the movement other than its amount that change during the run, as agents (see reshape())
        self._shaped = None
        mobility = self.sim.groups.strats[self.space].mobility if self.space is not None else None
        if mobility is not None:
            raw = self.amount_par().raw if self.amount_par() is not None else None
            amount = 1.0 if amount is None and raw is not None and not sc.isnumber(raw) and not isinstance(raw, ss.TimePar) else amount # Its value at a step is set in varying_amount(); a typed one is converted in migration_at()
            n = self.sim.groups.strats[self.space].n
            later = any(callable(p.raw) for p in mobility.fitted().values() if p is not self.amount_par()) # A shape that is a function: worked out at each step (see reshape()), so no one moves until then
            if mobility.kind in ['commute', 'visit', 'force-of-infection']:
                self.time_frac = sps.eye_array(n, format='csr') if later else self.time_frac_at(amount)
                self.present = mobility.kind == 'commute' # Visitors are exposed to the residents of a place, and do not expose anyone there
            elif mobility.data is not None:
                self.register = mobility
            else:
                self.migration = np.zeros((n, n)) if later else self.migration_at(amount)
        self.frac = self.time_frac # Sparse, since most pairs of places share no one
        return

    def amount_par(self):
        """ The parameter that sets how much people move between places: `away=`, or for migration by a movement model, its `scale=` (see `ss.Graph.stratify()`), or None """
        mobility = self.sim.groups.strats[self.space].mobility if self.space is not None else None
        if mobility is None or mobility.data is not None:
            return None
        out = mobility.model.scale if mobility.kind == 'migrate' and mobility.model is not None else mobility.away if mobility.kind != 'migrate' else None
        return out if isinstance(out, ss.par) else None

    def varying_amount(self):
        """
        The parameter that sets how much people move between places (`amount_par()`), if it changes during the run (an `ss.timeseries`, or the
        target of a modifier, e.g. `ss.modify('sir.pars.away', multiply=0.2, start='2020-03-15')` for a lockdown); else None

        The movement is then worked out from it at each step: by the kernels in a compartmental run (`sh_par` and `mov_par` of the program),
        and by `step_movement()` as agents. The time fraction between places is linear in it, as its `base` (with 1 added on the diagonal),
        and so are the rates of migration.
        """
        if not self._varying_known:
            par = self.amount_par()
            owner = getattr(par, 'module', None)
            pars = {} if self.space is None or self.sim.groups.strats[self.space].mobility is None else self.sim.groups.strats[self.space].mobility.fitted()
            varies = lambda p: callable(p.raw) or bool(self.sim.modifiers.get((getattr(p.module, 'name', None), 'par', p.name)))
            changing = [key for key,p in pars.items() if varies(p) and p is not par]
            strat = self.sim.groups.strats[self.space] if self.space is not None else None
            if changing: # Its shape changes: worked out again at each step as agents (see reshape()), which the compartments, holding its entries for the run, cannot
                if getattr(self.sim.solver, 'agents', False) and all(getattr(pars[key].module, 'engine', None) is not None for key in changing):
                    self.shaping = {key:pars[key] for key in changing}
                else:
                    amount = 'scale' if strat.mobility.kind == 'migrate' else 'away'
                    if getattr(self.sim.solver, 'agents', False):
                        why, how = 'which a stratification given to the sim cannot follow', f'stratify the disease instead (sir.stratify({strat.name}=..., mobility=...))'
                    else:
                        why, how = f'which a compartmental run cannot follow (only its amount, {amount}=, can change)', 'run with solver="abm"'
                    errormsg = f'{sc.strjoin(changing)} of the movement between the levels of "{strat.name}" changes during the run, {why}: {how}'
                    raise ss.CapabilityError(errormsg)
            self._varying_known = True
            self._varying = None
            if par is not None and varies(par):
                if owner is None or getattr(owner, 'engine', None) is None:
                    errormsg = f'the movement between the levels of "{strat.name}" changes during the run, which a stratification of a declared disease can do (sir.stratify(patch=..., mobility=...)), not one given to the sim'
                    raise ss.CapabilityError(errormsg)
                self._varying = par
                self.amount = None
                if self.time_frac is not None: # The time fraction at an amount of 1, less one on the diagonal: see moved()
                    one = self.time_frac_at(1.0)
                    n = one.shape[0]
                    coo = (one - sps.eye_array(n)).tocoo()
                    base = sps.csr_array((np.append(coo.data, np.zeros(n)), (np.append(coo.row, np.arange(n)), np.append(coo.col, np.arange(n)))), shape=(n, n)) # Every place's own entry kept, as the kernels take it
                    base.sort_indices()
                    self.base = base
                    self.diag = np.repeat(np.arange(n), np.diff(base.indptr)) == base.indices
                else:
                    self.base = np.asarray(self.migration_at(1.0))
                self.step_movement()
        return self._varying

    def time_frac_at(self, amount):
        """ The time fraction (or moving force) between places with an amount of movement """
        strat = self.sim.groups.strats[self.space]
        mobility = strat.mobility
        return mobility.coupling(strat, away=amount) if mobility.kind == 'force-of-infection' else mobility.time_frac(strat, away=amount)

    def migration_at(self, amount):
        """ The rates of migration between places with an amount of movement, per unit of the sim's time """
        strat = self.sim.groups.strats[self.space]
        scale = getattr(strat.mobility.model, 'scale', None)
        scale = scale.raw if isinstance(scale, ss.par) else scale
        if amount is None and isinstance(scale, ss.Rate): # A movement model's scale with its own unit, e.g. ss.peryear(2e-5)
            amount = ss.solvers.engine.convert(scale, self.sim.unit_base)
        out = strat.mobility.matrix(strat, scale=amount)
        out = out.toarray() if sps.issparse(out) else out
        rate = strat.mobility.rate
        if rate is not None: # Given with its own unit, e.g. ss.peryear(M)
            out = ss.solvers.engine.convert(type(rate)(out, unit=rate.unit), self.sim.unit_base)
        return out

    def moved(self, amount):
        """ The time fraction between places with an amount of movement (see `varying_amount()`), as the kernels work it out: `1 + base*amount` (at least 0) for a place's own, else `base*amount` """
        out = self.base.copy()
        vals = out.data*amount
        out.data = np.where(self.diag, np.maximum(1 + vals, 0), vals)
        return out

    @staticmethod
    def value_now(par):
        """ The value a parameter of the movement has this step, as its module's engine works it out: called if it is a function (or varies in time), then modified """
        engine = par.module.engine
        raw = par.raw
        value = engine.call(raw) if callable(raw) else engine.convert(raw)
        return float(np.mean(engine.modified(par, value)))

    def reshape(self, par):
        """
        As agents, the movement between places worked out again from the values its parameters have this step, when one other than its amount changes
        during the run (see `varying_amount()`), e.g. gravity's `distance_power` raised from a date, so that a lockdown cuts long trips more than short ones
        """
        mobility = self.sim.groups.strats[self.space].mobility
        values = {key:self.value_now(p) for key,p in self.shaping.items()}
        amount = None if par is None else self.value_now(par)
        if (values, amount) == self._shaped:
            return
        self._shaped = (values, amount)
        holders = {key:(mobility if key == 'away' else mobility.model) for key in values}
        held = {key:getattr(obj, key) for key,obj in holders.items()}
        try:
            for key,obj in holders.items():
                setattr(obj, key, values[key])
            if self.time_frac is not None:
                self.time_frac = self.frac = self.time_frac_at(amount)
            else:
                self.migration = self.migration_at(amount)
        finally:
            for key,obj in holders.items():
                setattr(obj, key, held[key])
        return

    def step_movement(self):
        """ At the start of each step (see `ss.Sim.start_step()`): the movement between places with the amount it has now, if it changes during the run (see `varying_amount()`), or as agents with the shape it has now (see `reshape()`) """
        par = self.varying_amount()
        if self.shaping:
            return self.reshape(par)
        if par is None:
            return
        value = self.value_now(par)
        if value != self.amount:
            self.amount = value
            if self.time_frac is not None:
                self.time_frac = self.frac = self.moved(value)
            else:
                self.migration = self.base*value
        return

    def spread(self, v, block=1, by_columns=False):
        """ The product of the time fraction between places with values by place, or by place and level (`block` levels in each place): `v @ frac` if `by_columns`, else `frac @ v` """
        v = np.reshape(v, (-1, block))
        out = self.frac.T @ v if by_columns else self.frac @ v
        return out.ravel()

    def events(self):
        """ The events of the movement register, on the sim's timeline: see `ss.geo.Mobility.events()` """
        if self._events is None:
            self._events = self.register.events(self.sim.groups.strats[self.space], self.sim)
        return self._events

    def by_place(self, places, infectious, n, n_places):
        """
        The chance that a contact is infectious, for the residents of each place

        People mix where they are: at home, or, if they commute, in each place in
        proportion to the time they spend there.

        Args:
            places (array): the place of each entry of the other arrays
            infectious (array): the (infectiousness-weighted) number in the infectious state
            n (array): the number of people
            n_places (int): the number of places
        """
        num = np.bincount(places, weights=infectious, minlength=n_places)
        den = np.bincount(places, weights=n, minlength=n_places)
        if self.frac is not None and self.present: # Who is present in each place
            num, den = self.spread(num, by_columns=True), self.spread(den, by_columns=True)
        prev = np.divide(num, den, out=np.zeros(n_places), where=den>0)
        return prev if self.frac is None else self.spread(prev)

    @staticmethod
    def carries(beta, unit):
        """ Whether a beta for a network can be above 0: a probability per act if any direction's can, and anything that is not a number (e.g. an expression) """
        if isinstance(beta, ss.peract):
            return any(ContactRates.carries(val, unit) for val in beta.values)
        val = convert(beta, unit)
        if not sc.isnumber(val) and not isinstance(val, np.ndarray):
            return True
        return bool(np.any(np.asarray(val) > 0))

    @staticmethod
    def mean(val, unit):
        """ The mean of a number of contacts, given as a number or a distribution; one given as a rate (e.g. `ss.perday(10)`) is per unit of the sim's time, as a bare number is """
        if isinstance(val, ss.Dist):
            pars = val.pars
            for key in ['value', 'mean']:
                if key in pars and (sc.isnumber(pars[key]) or isinstance(pars[key], ss.Rate)):
                    return float(convert(pars[key], unit))
            return ss.internals.transitions.dwell_stats(val, lambda x: convert(x, unit))[0]
        return float(convert(val, unit))

    @staticmethod
    def edge_dur(net, sim):
        """
        How long each edge of a network transmits over before it is drawn again, in units of the sim's time, for its approximation
        by homogeneous mixing: the network's own step (a disease that steps less often uses its own: see
        `ss.solvers.Compartmental.saturation()`); None for a network whose edges never change (`dynamic=False`)

        As agents, an edge transmits at most once to its susceptible end over a step D, with probability 1 − e^(−b·D) for a
        rate b, so the force of infection over K contacts per unit time is K·(1 − e^(−b·D))/D, not the K·b of mass action. The
        two agree as K → ∞ with K·b held fixed, but on a sparse network with long steps the difference matters, most of all
        near the epidemic threshold. Edges that last several steps (`ss.RandomNet(dur=)`) are taken a step at a time: within a lasting
        edge, the partners' states change (recovery, reinfection), which is the partner-change model's concern (`ss.DegreeNet`).
        """
        if not net.pars.get('dynamic', True):
            return None
        dt = net.dt if net.dt is not None else sim.t.dt
        return float(convert(dt, sim.unit_base))

    def init(self, solver=None):
        """ Turn the sim's networks into contact rates between groups, for the sim's solver (or the one given: the ODE, when the mixing is laid out to choose the solver, see `ss.solvers.choose.lay_out()`) """
        sim = self.sim
        self.solver = solver or sim.solver
        self.laid_out = (sim.groups, sim.groups.version) # The groups it is laid out for, as for an engine (see ss.solvers.Compartmental.current())
        nets = list(sim.pars.networks.values())
        if not nets:
            return
        coefs = [getattr(coef, 'raw', coef) for mod in sim.declared for tr in mod.graph.transmissions for coef in (tr.terms or {}).values()]
        named = all(isinstance(coef, dict) for coef in coefs) # Every transmission names its routes
        used = []
        for net in nets:
            betas = [beta for coef in coefs if (beta := ss.networks.route_beta(coef, net.name)) is not None] if named else None
            if betas and not any(self.carries(val, sim.unit_base) for val in betas): # Named by transmissions, but none over it
                ss.note(f'"{net.name}" carries no transmission (every beta for it is 0), so it adds no contacts', sim=sim)
            else:
                used.append(net)
        self.add_age_groups(used)
        self.terms = [term for net in used for term in self.net_terms(net)]
        self.note_regrouped()
        if not self.terms: # Every network skipped (each carries no contacts here): none, under a network's name, so a beta by route finds it
            self.terms = [sc.obj(kind='homogeneous', contacts=0.0, name=nets[-1].name)]
        self.place_terms(self.terms)
        return

    def net_terms(self, net):
        """ The terms of the mixing that one network becomes (one, or one for each side of a partnership) """
        sim = self.sim
        if isinstance(net, (ss.networks.MixingPools, ss.MixingPool)): # A pool of some people (source= or target=) is refused by its capability record: see ss.solvers.init_capabilities()
            return [self.pool_term(net)]
        elif isinstance(net, ss.DegreeNet): # Lasting partnerships (ss.DegreeNet, ss.SexualNet): the partner-change model
            terms = self.partnerships(net)
            what = f'"{net.name}" ({type(net).__name__}) uses the partner-change model: partnerships formed at {terms[0].partnership.formed:.3g} per person per {sim._unit_name} with people drawn from the population, each with the chance it transmits over its whole length, plus the partners people have when infected and, for a curable infection, reinfection within a partnership. It does not follow who is partnered with whom: for an infection that confers immunity it is close to agents, but for a curable one in long partnerships it runs high with several partners at a time and low (up to 2 to 3 times) with one at a time, as it does wherever many people do not take part (e.g. before their debut)'
            ss.note(f'{what}; solver="abm" runs it as agents', sim=sim, approx=True)
            return terms
        elif isinstance(net, ss.Network):
            kind = type(net).__name__
            if net.pars.get('who') is not None: # Homogeneous mixing is among everyone: contacts among some people only would need a group of its own
                raise ss.CapabilityError(f'cannot run "{net.name}" with solver="{self.solver}": {kind} with who= has contacts among some people only, which homogeneous mixing between compartments does not follow. Run with solver="abm", or leave who= out.')
            contacts, source = net.mean_contacts(sim)
            if contacts is None:
                raise ss.CapabilityError(f'cannot run with solver="{self.solver}": {kind} has no compartmental approximation yet{source}; give it one, its mean contacts per person per unit of the sim\'s time, e.g. def mean_contacts(self, sim): return 10.0, "about 10 contacts a day"')
            lasts = net.pars.get('dynamic', True) # Edges that change, each of which transmits at most once in a step (see edge_dur())
            what = f'{kind} approximated by homogeneous mixing with {contacts:n} contacts per {sim._unit_name} ({source}){", each transmitting at most once in a step" if lasts else ""}'
            ss.note(f'{what}; solver="abm" runs it as agents', sim=sim, approx=True)
            return [sc.obj(kind='homogeneous', contacts=contacts, name=net.name, edges=net if lasts else None)]
        return []

    def pool_term(self, net):
        """ The term of a mixing pool (of everyone), or of mixing pools between groups: a matrix over the model's dimensions (`ss.contacts()`), or by age """
        if isinstance(net, ss.MixingPool):
            return sc.obj(kind='homogeneous', contacts=self.mean(net.pars.n_contacts, self.sim.unit_base), name=net.name)
        elif net.dims or net.full is not None:
            return self.dim_matrices(net)
        return self.age_matrix(net)

    def place_terms(self, terms):
        """ In a model with places, make each contact matrix act within each place (see `within_places()`) """
        if self.space is not None:
            for term in terms:
                if term.kind == 'matrix':
                    self.within_places(term)
        return

    def add_age_groups(self, nets):
        """
        In a model with no age groups, give it those of the first contact matrix by age with its own age groups (`ss.contacts(matrix, ages=...)`, or mixing pools by age), before any term of the mixing is made from its groups (see `regroup_ages()`)

        Args:
            nets (list): the networks the terms will be made from
        """
        sim = self.sim
        if any(strat.kind == 'age' for strat in sim.groups.strats):
            return
        for net in nets:
            if not isinstance(net, ss.networks.MixingPools):
                continue
            elif net.dims or net.full is not None:
                edges = net.age_edges # A matrix by age with its own age groups, in a product with others (None if it has none)
            else:
                bands = [ss.networks.age_band(g) for g in net.pars.source.values()]
                edges = None if any(band is None for band in bands) else sorted(band[0] for band in bands) # Mixing pools on anything but age are refused by age_matrix()
            if edges is not None:
                sim.pars.stratify = dict(sim.pars.stratify or {}, age=[float(e) for e in edges])
                sim.groups.init()
                ss.note(f'stratified by the age groups of "{net.name}" ({sc.strjoin(sim.groups.strats[-1].labels)}), since no age groups were given', sim=sim)
                self.init_space() # The groups changed
                return
        return

    def partnerships(self, net):
        """
        Lasting partnerships (`ss.DegreeNet`, `ss.SexualNet`) under the partner-change model: a matrix of the
        partnerships formed per unit time by one person in each cell (a side, by a level of a dimension) with people in each
        other, `φ_i·m_ij`, with `φ_i = n_i/D̄` (partners at a time over how long partnerships last), split by the side of the
        partner, since the chance a partnership transmits differs by direction (see `Compartmental.partnership_infections()`)

        Each term also has the partners someone has when infected, besides the one who infected them (`excess`), and the
        time between new partnerships of someone who takes part (`gap`), as a mean over the cells of the partner's side:
        `ss.solvers.Compartmental.partnership_infections()` adds these partnerships to those formed, for each disease.

        The sides of the network and the property of people it matches or counts partners by must be dimensions of the
        model. Partners are drawn from the population at random, in proportion to the partners each person has, within
        the other side for a network between men and women, and with `match=`, the fraction at the same level that it gives.
        """
        sim = self.sim
        p = net.pars
        strats = sim.groups.strats
        names = [s.name for s in strats]
        coords = sim.groups.group_coords
        unit = sim.unit_base
        fix = 'Run with solver="abm".'
        if p.get('who') is not None:
            raise ss.CapabilityError(f'cannot run "{net.name}" with solver="{self.solver}": the partner-change model takes partnerships between everyone, or by sex (ss.SexualNet), not among some people (who=). {fix}')

        # The side of each group: by sex on a network between men and women (between='mf') or men ('mm')
        if net.own_step:
            raise ss.CapabilityError(f'cannot run "{net.name}" with solver="{self.solver}": {type(net).__name__} has a step() of its own, which only agents follow. {fix}')
        sexual = net.groups is not None
        if sexual and not set(net.groups) <= {'male', 'female'}:
            raise ss.CapabilityError(f'cannot run "{net.name}" with solver="{self.solver}": the partner-change model takes partnerships by sex (between="mf" or "mm"), not between {net.groups[0]} and {net.groups[1]}. {fix}')
        two_sided = sexual and net.sides is not None # Each partnership has one person of each side
        side = np.zeros(sim.groups.n_groups, dtype=int) # The position in net.sides of each group's side, -1 for neither
        n_sides = 1
        if sexual:
            d = next((d for d,s in enumerate(strats) if s.female is not None), None)
            if d is None:
                raise ss.CapabilityError(f'"{net.name}" has partnerships by sex, which with solver="{self.solver}" must be a dimension of the model: add sim.stratify(sex=["female", "male"]). Or {fix[0].lower() + fix[1:]}')
            female = coords[:, d] == strats[d].female
            side = np.where(female, net.groups.index('female'), net.groups.index('male')) if two_sided else np.where(female == (net.groups[0] == 'female'), 0, -1) # Its sides are m (0) and f (1); within one sex, the other takes no part
            n_sides = 2 if two_sided else 1

        # The property of people partners are counted or matched by, which must be a dimension too
        by = p.n_contacts if isinstance(p.get('n_contacts'), ss.by) else None
        keys = ([by.dim] if by is not None else []) + (list(p.match) if p.get('match') else [])
        if len(set(keys)) > 1:
            raise ss.CapabilityError(f'"{net.name}" counts partners by {keys[0]} and matches them by {keys[1]}, which the partner-change model does not combine yet. {fix}')
        lev = np.zeros(sim.groups.n_groups, dtype=int)
        n_lev = 1
        if keys:
            if keys[0] not in names:
                raise ss.CapabilityError(f'"{net.name}" counts or matches partners by "{keys[0]}", which with solver="{self.solver}" must be a dimension of the model: add e.g. sim.stratify({keys[0]}=[...]). Or {fix[0].lower() + fix[1:]}')
            dl = names.index(keys[0])
            self.check_ragged(dl, net)
            lev, n_lev = coords[:, dl], strats[dl].n

        # The cells, and the people and partners at a time in each
        size = n_sides*n_lev
        inside = side >= 0
        cells = np.where(inside, side*n_lev + lev, size) # People on neither side are in a cell of their own, which has no partners
        n = np.bincount(cells[inside], weights=sim.groups.group_split[inside], minlength=size) # The fraction of the population in each cell
        cell_side = np.repeat(np.arange(n_sides), n_lev)
        cell_lev = np.tile(np.arange(n_lev), n_sides)
        values = [None] if p.get('n_contacts') is None else net._row_values() # The target for each level (n_contacts=ss.by(...)), side (a dict), or everyone; with none, at most one partner
        row = cell_lev if by is not None else cell_side if len(values) > 1 else np.zeros(size, dtype=int)
        k = np.array([1.0 if v is None else self.mean(v, unit) for v in values])[row] # Partners at a time, for someone who takes part
        if sexual: # Among people who take part, after their debut (on ss.SexualNet)
            part = p.participation.pars.get('p', 1.0) if isinstance(p.get('participation'), ss.bernoulli) else 1.0
            debut = self.mean(p.debut, ss.years) if 'debut' in p else 0 # An age, in years
            older = 1 - ss.data.younger_than(*ss.data.age_pyramid(sim))(debut)
            k = float(part)*older*k
        stubs = n*k # Partners at a time in each cell, per person in the population

        # Who partners whom: the fraction of the partners of each cell in each other cell
        if two_sided: # One of each side; the side with fewer partners in all sets how many partnerships there are
            per_side = np.bincount(cell_side, weights=stubs, minlength=2)
            total = per_side.min()
            k = k*np.divide(total, per_side, out=np.zeros(2), where=per_side>0)[cell_side]
            other = cell_side[:, None] != cell_side[None, :]
            mix = other*stubs[None, :]
        else:
            mix = np.broadcast_to(stubs[None, :], (size, size)).copy()
        mix = np.divide(mix, mix.sum(axis=1, keepdims=True), out=np.zeros((size, size)), where=mix.sum(axis=1, keepdims=True)>0)
        if p.get('match'): # A fraction at the same level, as ss.DegreeNet pairs them (see its match_pairs())
            frac = list(p.match.values())[0]
            same = cell_lev[:, None] == cell_lev[None, :]
            fracs = [np.bincount(cell_lev[cell_side == s], weights=stubs[cell_side == s], minlength=n_lev) for s in range(n_sides)]
            fracs = [v/max(v.sum(), 1e-300) for v in fracs]
            by_chance = fracs[0] @ fracs[-1] # Between the two sides, or within one
            within = np.clip((frac - by_chance)/(1 - by_chance), 0, 1) if by_chance < 1 else 1.0
            local = same*mix
            local = np.divide(local, local.sum(axis=1, keepdims=True), out=np.zeros((size, size)), where=local.sum(axis=1, keepdims=True)>0)
            mix = within*local + (1 - within)*mix

        # How long partnerships last: their mean, and for any distribution but a constant rate, 32 points of it, scaled to the mean
        dur = self.mean(p.dur, unit) if isinstance(p.dur, (ss.Dist, ss.TimePar)) else float(p.dur)
        durs = None
        if isinstance(p.dur, ss.Dist) and not isinstance(p.dur, ss.expon):
            dist = ss.internals.transitions.numeric_dist(p.dur, lambda v: convert(v, unit))
            dist.init(force=True)
            durs = np.asarray(dist._ppf((np.arange(32) + 0.5)/32), dtype=float)
            durs = durs*dur/durs.mean()
        # When someone is infected, the partners they have besides the one who infected them, E[k(k−1)]/E[k] of each row of the target, and the time between new partnerships for someone who takes part (see Compartmental.partnership_infections())
        excess, gap = np.zeros(size), np.full(size, dur)
        for r,v in enumerate(values):
            if v is not None:
                dist = ss.DegreeNet.degree_dist(v, p.concurrency if len(values) == 1 else None, p.max_contacts) # With several rows, one concurrency for everyone, which agents meet once the mix of rows is known: approximated by none
                deg = np.arange(len(dist))
                excess[row == r] = (dist @ (deg*(deg - 1)))/max(dist @ deg, 1e-300)
                gap[row == r] = dur/max(dist @ deg, 1e-300)
        acts = p.get('acts')
        formed = k/dur # Partnerships formed per person per unit time, in each cell
        info = sc.obj(net=net, dur=dur, durs=durs, acts=None if acts is None else self.mean(acts, unit), group_side=np.where(inside, side, -1), formed=float(np.sum(n*formed)/max(n.sum(), 1e-300)))
        terms = []
        for s in range(n_sides): # One term for each side of the partner, whose direction to each cell is its own
            matrix = np.zeros((size + 1, size + 1))
            matrix[:size, :size] = formed[:, None]*mix*(cell_side[None, :] == s)
            w = stubs*(cell_side == s) # Of the partners on this side, as a mean over its cells
            w = w/w.sum() if w.sum() > 0 else w
            term = sc.obj(kind='matrix', cells=cells, matrix=matrix, name=net.name, dim=names.index(keys[0]) if keys else 0, partnership=info, src_side=s, excess=float(w @ excess), gap=float(w @ gap))
            if np.any(matrix):
                terms.append(term)
        return terms or [term]

    def within_places(self, term):
        """
        Make a contact matrix act within each place

        The cells of the matrix become pairs of a place and a level, and the movement
        between places applies to each level: people mix by the matrix with the people
        present where they are. A matrix that is given over the places themselves already says who
        meets whom across them, so it is used as it is.

        The mixing is the product of the time fraction between places and the matrix between levels
        (`np.kron(frac, matrix)`), but is kept as the two factors, which is much smaller and faster
        with many places: see `term_exposure()`.
        """
        if self.space in term.get('dims', []):
            return
        n_places = self.sim.groups.strats[self.space].n
        levels = term.cells if 'cells' in term else self.sim.groups.group_coords[:, term.dim]
        size = term.matrix.shape[0]
        term.cells = self.places*size + levels
        term.size = n_places*size
        term.pre = self.frac is not None and self.present # Who is present in each place
        term.post = self.frac is not None # Mixing between places
        return

    def age_matrix(self, net):
        """ Aggregate the contact matrix of age-based mixing pools to the model's age groups """
        sim = self.sim
        pars = net.pars
        bands, target_bands = [[ss.networks.age_band(g) for g in groups.values()] for groups in [pars.source, pars.target]] # The last group is open: everyone older than its lower edge
        if any(band is None for band in bands + target_bands):
            raise ss.CapabilityError(f'cannot run "{net.name}" with solver="{self.solver}": only mixing pools between age groups (conditions on ss.person.age, e.g. ss.person.age < 15) have a compartmental form so far. Run with solver="abm".')
        bands, target_bands = np.array(bands, dtype=float), np.array(target_bands, dtype=float)
        net.to_unit(sim)
        contacts = net.mean_matrix(sim.unit_base) # [target band, source band], as a contact survey
        d, matrix = self.regroup_ages(net, bands, target_bands, contacts)
        return sc.obj(kind='matrix', dim=d, matrix=matrix, name=net.name)

    def regroup_ages(self, net, bands, target_bands, contacts):
        """
        A contact matrix over age bands of its own, as one over the model's age groups, weighted by population (see
        `add_age_groups()` for a model with none); returns the index of the age dimension and the matrix

        Args:
            net (ss.networks.MixingPools): the contacts, for messages
            bands (array): the lower and upper edge of each source band (np.inf for the last)
            target_bands (array): the same for each target band
            contacts (array): the contacts per unit time of one person in each target band (rows) with people in each source band, as a contact survey
        """
        sim = self.sim
        top = np.inf
        d = [strat.kind for strat in sim.groups.strats].index('age') # The model has age groups: its own, or those of the first matrix by age (see add_age_groups())
        self.check_ragged(d, net)
        strat = sim.groups.strats[d]
        levels = np.column_stack([strat.edges, np.append(strat.edges[1:], top)])
        cdf = self.age_cdf(strat)

        def overlap(a, b):
            """ The fraction of the population in the overlap between each pair of age ranges """
            return np.clip(cdf(np.minimum(a[:, None, 1], b[None, :, 1])) - cdf(np.maximum(a[:, None, 0], b[None, :, 0])), 0, None)

        def frac(a, b):
            """ The fraction of the people in each range of `a` who are in each range of `b` """
            size = (cdf(a[:, 1]) - cdf(a[:, 0]))[:, None]
            return np.divide(overlap(a, b), size, out=np.zeros((len(a), len(b))), where=size>0)

        to_target = frac(levels, target_bands) # The fraction of each model group that is in each band
        from_source = frac(bands, levels) # The fraction of each band that is in each model group
        matrix = to_target @ contacts @ from_source # Contacts per unit time of one person in model group i with people in model group j
        if len(bands) != len(levels) or not np.allclose(bands, levels):
            how = 'aggregated from {} age groups to' if len(bands) > strat.n else 'split from {} age groups into' if len(bands) < strat.n else 'regrouped from {} age groups into'
            self.regrouped.setdefault((how, len(bands)), []).append(net.name) # Said once for all the matrices (e.g. the layers of a country's), in note_regrouped()
        if net.ref is None and (net.edges is not None or net.age_edges is not None): # A matrix given with its age groups, checked over them as ss.contacts(age=matrix) is over the model's
            self.check_bands(net, bands, contacts, cdf)
        return d, matrix

    def check_bands(self, net, bands, contacts, cdf):
        """ `check_reciprocal()` for a contact matrix over age bands of its own (`contacts`, rows as the contacts of a person in each band), with the fraction of people in each from `cdf` (see `age_cdf()`) """
        whole = lambda x: x == int(x)
        labels = [f'{lo:g}+' if hi == np.inf else f'{lo:g}-{hi-1:g}' if whole(lo) and whole(hi) else f'{lo:g}-{hi:g}' for lo,hi in bands] # As the model's age groups are labeled
        own = sc.obj(name='age', labels=labels, fractions=cdf(bands[:, 1]) - cdf(bands[:, 0]))
        self.check_reciprocal(net, own, contacts)
        return

    def note_regrouped(self):
        """ Say which contact matrices were given over other age groups than the model's, once for all of them """
        strat = next((s for s in self.sim.groups.strats if s.kind == 'age'), None)
        for (how,n),names in self.regrouped.items():
            which = f'contact matrix "{names[0]}"' if len(names) == 1 else 'contact matrices ' + sc.strjoin(f'"{name}"' for name in names)
            ss.note(f'{which} {how.format(n)} the model\'s {strat.n} ({sc.strjoin(strat.labels)})', sim=self.sim)
        self.regrouped = {}
        return

    def age_cdf(self, strat):
        """ The fraction of people younger than each age: from a named population (or, for a guessed age split, the world's), or from the age split, with ages uniform within each 5-year group or age group """
        pyramid = ss.data.age_pyramid(self.sim, strat)
        if pyramid is not None:
            return ss.data.younger_than(*pyramid)
        ends = np.append(strat.edges, max(100, strat.edges[-1] + 10)) # As in ss.internals.dimensions.Strat: the last group ends at 100
        below = np.append(0, np.cumsum(strat.fractions))
        return lambda x: np.interp(x, ends, below)

    def check_ragged(self, d, net):
        """ Contacts by a dimension need everyone who transmits or is infected to have a level of it """
        sim = self.sim
        strat = sim.groups.strats[d]
        if not sim.groups.group_inside[:, d].all():
            who = strat.who_given or ', '.join(f'{k}={sc.strjoin(sc.tolist(v))}' for k,v in strat.who.items())
            raise ValueError(f'the contacts "{net.name}" are given by "{strat.name}", but only people for whom {who} holds have a level of it, so there is no level for the others to mix as.\n'
                                                 f'     Fix: leave out who=, or use contacts that do not depend on "{strat.name}".')
        for mod in sim.declared:
            own = [s for s in mod.graph.strats if s.name == strat.name and s.states is not None]
            if not own:
                continue
            mixing = [s.name for tr in mod.graph.transmissions for s in tr.source] + [s.name for s in mod.graph.infectious]
            missing = [name for name in dict.fromkeys(mixing) if name not in own[0].states]
            if missing:
                raise ValueError(f'the contacts "{net.name}" are given by "{strat.name}", but "{mod.name}" is stratified by it in {sc.strjoin(own[0].states)} only, so there is no level of it for the people in {sc.strjoin(missing)} to mix as.\n'
                                                     f'     Fix: leave out states= to stratify every state, or use contacts that do not depend on "{strat.name}".')
        return

    def check_reciprocal(self, net, strat, mat):
        """
        Say if a contact matrix is not reciprocal for the dimension's split: the contacts of the people in level i with level j should equal those of j with i, N_i·C_ij = N_j·C_ji;
        or, for a matrix that acts only on counts (`beta*I.n`, `beta*I.frac`: see `count_terms()`), whose entries are for pairs of people, C_ij = C_ji
        """
        split = getattr(strat, 'fractions', None)
        if split is None or np.ndim(split) != 1 or len(split) != len(mat):
            return
        sim = self.sim
        coded = any(isinstance(mod, ss.Disease) and getattr(mod, 'graph', None) is None for mod in sim.pars.diseases.values()) # Which transmit by exposure
        counts = any(mod.graph.met_counts for mod in sim.declared) and not coded and not any(mod.graph.transmissions for mod in sim.declared)
        flows = mat if counts else np.asarray(split, dtype=float)[:, None]*mat # Contacts from level i to level j, per person in the population (or per pair, on counts)
        scale = np.maximum(np.maximum(flows, flows.T), 1e-300)
        gap = np.abs(flows - flows.T)/scale
        if np.max(gap[scale > 1e-12*flows.max()], initial=0) > 0.05:
            i, j = np.unravel_index(np.argmax(np.where(scale > 1e-12*flows.max(), gap, 0)), gap.shape)
            if counts:
                ss.note(f'the contact matrix of "{net.name}" for "{strat.name}" acts on counts (e.g. beta*I.n), so is for pairs of people, but is not symmetric: {mat[i, j]:.3g} for {strat.labels[i]} with {strat.labels[j]}, '
                        f'and {mat[j, i]:.3g} for {strat.labels[j]} with {strat.labels[i]}; it is used as given, with rows as the people infected', sim=self.sim)
            else:
                ss.note(f'the contact matrix of "{net.name}" for "{strat.name}" is not reciprocal for its split: {strat.labels[i]} have {mat[i, j]:.3g} contacts each with {strat.labels[j]} ({flows[i, j]:.3g} per person of the population), '
                        f'but {strat.labels[j]} have {mat[j, i]:.3g} each with {strat.labels[i]} ({flows[j, i]:.3g}); it is used as given, with rows as the contacts of a person in each level', sim=self.sim)
        return

    def dim_matrices(self, net):
        """ A contact matrix for each of one or more of the model's dimensions: the contacts between two groups are the product of the entries; or one matrix over several dimensions together (`ss.contacts(matrix, dims=[...])`) """
        sim = self.sim
        net.to_unit(sim)
        full = getattr(net, 'full', None)
        if full is not None:
            net.check_full(sim)
            names = [strat.name for strat in sim.groups.strats]
            cells = np.zeros(sim.groups.n_groups, dtype=int)
            for dim in full.dims:
                d = names.index(dim)
                self.check_ragged(d, net)
                cells = cells*sim.groups.strats[d].n + sim.groups.group_coords[:, d]
            return sc.obj(kind='matrix', cells=cells, matrix=full.matrix, name=net.name, dim=names.index(full.dims[0]), dims=[names.index(dim) for dim in full.dims])
        mats = dict(net.dims)
        edges = getattr(net, 'age_edges', None)
        if edges is not None: # A matrix by age with its own age groups (ss.contacts(matrix, ages=..., area=...)): over the model's age groups, first, since it can add them
            bands = np.column_stack([edges, np.append(edges[1:], np.inf)])
            mats['age'] = self.regroup_ages(net, bands, bands, np.asarray(mats['age'], dtype=float))[1]
        matrix = np.ones((1, 1))
        cells = np.zeros(sim.groups.n_groups, dtype=int) # Which row of the combined matrix each group is in
        for dim,mat in mats.items():
            names = [strat.name for strat in sim.groups.strats]
            if dim not in names:
                raise sc.KeyNotFoundError(f'the contacts "{net.name}" are given by "{dim}", but the model is not stratified by it. Add e.g. sim.stratify({dim}=[...]).')
            strat = sim.groups.strats[names.index(dim)]
            if len(mat) != strat.n:
                raise ValueError(f'the contact matrix of "{net.name}" for "{dim}" has {len(mat)} rows, but "{dim}" has {strat.n} levels ({sc.strjoin(strat.labels)}).')
            self.check_ragged(names.index(dim), net)
            if not (dim == 'age' and edges is not None): # Checked over its own age groups already
                self.check_reciprocal(net, strat, np.asarray(mat, dtype=float))
            cells = cells*strat.n + sim.groups.group_coords[:, names.index(dim)]
            matrix = np.kron(matrix, mat)
        return sc.obj(kind='matrix', cells=cells, matrix=matrix, name=net.name, dim=names.index(list(net.dims)[0]), dims=[names.index(dim) for dim in net.dims])

    @staticmethod
    def counts(term):
        """ Whether a term of the mixing acts on counts as well as fractions: a contact matrix, not homogeneous mixing or partnerships (see `count_terms()`) """
        return term.kind == 'matrix' and 'partnership' not in term

    def count_terms(self, terms=None):
        """
        The contact matrices that act on a count in a rate (`I.n`, `I.frac`: see `ss.internals.graph.Graph.met_counts`), of the terms given or the
        sim's; with none, a count is the number in the same place

        A matrix acts on what the rate says: `beta*I` is exposure to the fraction of each group (`beta·Σ_j C_ij·I_j/N_j`), `beta*I.n` to the
        number in each (`beta·Σ_j C_ij·I_j`), and `beta*I.frac` to that number over everyone in the same place (`beta·Σ_j C_ij·I_j/N`).
        Other networks do not act on a count, as without a matrix.
        """
        terms = list(self.terms if terms is None else terms)
        out = [term for term in terms if self.counts(term)]
        if out and any(term.get('partnership') for term in terms):
            errormsg = f'a count in a rate (e.g. beta*I.n) is mixed by the contact matrix "{out[0].name}", but the sim also has partnerships ("{next(t.name for t in terms if t.get("partnership"))}"), which do not act on a count; write the transmission as exposure (beta*I), or leave out one of them'
            raise ss.CapabilityError(errormsg)
        return out

    def exposure(self, infectious, n, mults=None, counts=False):
        """
        Exposure of each group to an infectious state: contacts per unit time, times the chance that a contact is infectious; or, with
        `counts`, a count met through the contact matrices: contacts per unit time, times the number of people in the state (see `count_terms()`)

        Args:
            infectious (array): the (infectiousness-weighted) number in the state, in each group
            n (array): the number of people in each group
            mults (list): a multiplier on the contacts of each term (a number, or one for each group), from the modifiers of its network
            counts (bool): whether the matrices act on the number in the state rather than its fraction
        """
        out = 0.0
        for t,term in enumerate(self.terms):
            if counts and not self.counts(term):
                continue
            mult = 1.0 if mults is None else mults[t]
            out = out + mult*self.term_exposure(term, infectious, n, counts)
        return out

    def term_exposure(self, term, infectious, n, counts=False):
        """ Exposure of each group through one term of the mixing (with `counts`, to the number in the state): see `exposure()` """
        if term.kind == 'homogeneous' and self.space is not None: # People mix within their own place
            n_places = self.sim.groups.strats[self.space].n
            return term.contacts*self.by_place(self.places, infectious, n, n_places)[self.places]
        elif term.kind == 'homogeneous':
            total = n.sum()
            return term.contacts*infectious.sum()/total if total else 0.0
        levels = term.cells if 'cells' in term else self.sim.groups.group_coords[:, term.dim]
        block = term.matrix.shape[0]
        size = term.get('size', block)
        num = np.bincount(levels, weights=infectious, minlength=size)
        den = np.bincount(levels, weights=n, minlength=size)
        if term.get('pre'): # Who is present in each place
            num, den = self.spread(num, block, by_columns=True), self.spread(den, block, by_columns=True)
        prev = num if counts else np.divide(num, den, out=np.zeros(size), where=den>0)
        prev = term.matrix @ prev if size == block else (prev.reshape(-1, block) @ term.matrix.T).ravel() # Mixing between the levels (in each place)
        if term.get('post'): # ... and between places
            prev = self.spread(prev, block)
        return prev[levels]

    def init_pools(self):
        """
        As agents: the contact matrices of mixing pools from counts in each group, in a model with places (within each
        place), and for a matrix over the model's own dimensions (`ss.contacts()`), which is then exact

        A mixing pool's hazard is worked out from the fraction of each group that is infectious,
        so the contact matrix is used as in a compartmental run, from the agents' counts in
        each group (see `ss.solvers.Agents.transmit()`), with any movement between places. Over the
        model's dimensions, everyone in a group has the same contacts, so this is what a pool for
        each pair of groups would give, without making one.
        """
        sim = self.sim
        self.solver = sim.solver
        self.pool_terms = sc.obj()
        def by_dims(net): # A matrix from ss.contacts() over the model's dimensions
            return isinstance(net, ss.networks.MixingPools) and (net.dims or net.full is not None)
        nets = sim.pars.networks.values()
        if self.space is None:
            pools = [net for net in nets if by_dims(net)]
        else:
            pools = [net for net in nets if isinstance(net, ss.networks.MixingPools) or (isinstance(net, ss.MixingPool) and net.pars.source is None and net.pars.target is None)]
        self.add_age_groups(pools)
        for net in pools: # A pool of everyone is within each place
            self.pool_terms[net.name] = self.pool_term(net)
        for net in nets: # A matrix given with its own age groups and used by them (see ss.networks.MixingPools.band_exposure()): checked over them, as in a compartmental run
            if isinstance(net, ss.networks.MixingPools) and net.name not in self.pool_terms and net.edges is not None and net.ref is None and not isinstance(net.pars.n_contacts, ss.Dist):
                strat = next((strat for strat in sim.groups.strats if strat.kind == 'age'), None)
                self.check_bands(net, np.column_stack([net.edges, np.append(net.edges[1:], np.inf)]), np.asarray(net.pars.n_contacts, dtype=float), self.age_cdf(strat))
        self.note_regrouped()
        self.place_terms(self.pool_terms.values())
        return
