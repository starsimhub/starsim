"""
Products: vaccines, treatments, and diagnostics, and the protection people hold from them

A product says what something does (e.g. its efficacy), and a delivery (`ss.vaccinate()`, `ss.treat()`, `ss.screen()`) says who gets it and when. They are kept apart so that one product can be delivered in several ways. A product written as code (`administer()`) runs as agents.

Used with: agents and compartments; declared and coded modules
"""
import starsim as ss
import sciris as sc
import numpy as np

__all__ = ['Product', 'boxcar', 'Vaccine', 'Treatment', 'Diagnostic'] # The public names, shown in the API reference; the rest are helpers


def disease_module(sim, name):
    """ The disease of this name in a sim, whether written as code or declared (whose engine runs it) """
    return ss.solvers.deliveries.coded_disease(sim, name) or sim._declared_module(name)


class EventSource:
    """
    What a delivery and a product share as events: the people it reached on the step (`screening`), its outcomes (`screening.positive`), and their memory

    Each is a condition that triggers a delivery (`ss.treat(when=screening.positive)`), and remembers per person whether
    (`.ever`), how often (`.n_times`), and how long ago (`.since`) it happened, including on the current step once the delivery
    that fired it has run. As agents, the memory of every event of a delivery is kept (two numbers per agent each), so it can be
    read after a run too, e.g. `sim.interventions.screening.ever.uids`; a product's, and in a compartmental run (only `.ever`) any
    event's, only if something in the sim reads it.
    """
    # Set before a run by _init_events(); declared here, since __getattr__() is reached for any attribute not found
    _live = None # Outcome (None for the event itself): the selections fired on the last step it was fired
    _pending = None # Fired, not yet in the memory: (outcome, entry)
    _needs = None # The memory each of its events needs
    _mem = None # As agents, the arrays of each person's last time and count of each event
    _ti_step = None # Its last step, set by its deliveries (see ss.Event.step())

    def outcome_names(self):
        """ The names of its outcomes, e.g. ['positive', 'negative'] for a test """
        return []

    def __getattr__(self, attr):
        """ An outcome, as an event, e.g. `screening.positive` or `hiv_rdt.positive` (over all the product's deliveries); called for an attribute that is not otherwise found """
        out = self._outcome_attr(attr)
        if out is not None:
            return out
        try:
            return super().__getattr__(attr)
        except AttributeError:
            if not attr.startswith('_') and self.outcome_names():
                raise self._no_outcome(attr) from None
            raise

    @property
    def event(self):
        """ The event itself (the people it reached on the step), as a condition """
        return ss.internals.conditions.Cond('event', self, None)

    @property
    def ever(self):
        """ Whether it has happened to each person, as a condition """
        return self.event.ever

    @property
    def n_times(self):
        """ How many times it has happened to each person """
        return self.event.n_times

    @property
    def since(self):
        """ The time since it last happened to each person (infinite if never) """
        return self.event.since

    def __or__(self, other): return self.event | other
    def __ror__(self, other): return other | self.event
    def __and__(self, other): return self.event & other
    def __rand__(self, other): return other & self.event
    def __invert__(self): return ~self.event

    def _outcome_attr(self, attr):
        """ An outcome as an event, e.g. `screening.positive`; called for an attribute that is not otherwise found """
        if attr.startswith('_'):
            return None
        try:
            names = self.outcome_names()
        except AttributeError: # During __init__(), before what outcome_names() reads is set
            names = []
        return ss.internals.conditions.Cond('event', self, attr) if attr in names else None

    def _no_outcome(self, attr):
        """ The error for a misspelled outcome """
        names = self.outcome_names()
        name = self.__dict__.get('name') # Not self.name, which can recurse into __getattr__() before it is set
        return AttributeError(f'"{name}" has no attribute or outcome "{attr}"; its outcomes (events) are {sc.strjoin(names) if names else "none"}{ss.internals.expressions.did_you_mean(attr, names)}')

    def _init_events(self, sim):
        """ Before a run: the people of each event on the current step, and the memory the sim needs (as agents, arrays of each person's last time and count) """
        self._live = {} # Outcome (None for the event itself): the selections fired on the last step it was fired, as (time index, selection, people in each state and group then, engine)
        self._pending = [] # Fired, not yet in the memory: (outcome, entry)
        needs = ss.solvers.deliveries.memory_needs(sim)
        every = sim.solver.agents and isinstance(self, ss.Event) # As agents, every event of a delivery, for reading after a run; a product's (any of its deliveries) only if read
        self._needs = {o:needs.get((self.name, o), set()) for o in [None] + self.outcome_names() if every or (self.name, o) in needs}
        self._mem = {}
        if sim.solver.agents:
            for o in self._needs:
                key = 'event' if o is None else o
                last, count = ss.FloatArr(f'last_{key}', label=f'Time index of the last {key}'), ss.FloatArr(f'count_{key}', default=0, label=f'Number of times: {key}')
                for arr in [last, count]:
                    if arr.name not in self.__dict__:
                        self.define_states(arr)
                self._mem[o] = (getattr(self, last.name), getattr(self, count.name))
        return

    def _fire(self, outcome, sel, eng=None, before=None):
        """ Record that an event happened to some people now: a boolean per agent, or the fraction of each state and group (as they were in `before`, if given) """
        sim = self.sim
        ti = sim.ti
        if sim.solver.agents:
            entry = [ti, ss.uids(np.flatnonzero(sel)) if not isinstance(sel, ss.uids) else sel, None, None]
        else:
            entry = [ti, np.array(sel, dtype=float), eng.state_counts() if before is None else before, eng] # Carried along later moves: see ss.solvers.CompartmentalDelivery.carry_events()
        live = self._live.setdefault(outcome, [])
        if live and live[-1][0] != ti: # The step before is kept too, for delayed deliveries that ran before it (see current())
            live[:] = [e for e in live if e[0] == live[-1][0]]
        live.append(entry)
        if outcome in self._needs:
            self._pending.append((outcome, entry))
        ss.solvers.deliveries.trigger_moves(self, outcome, entry[1], eng, entry[2])
        return

    def _current(self, outcome, selector):
        """
        The people an event happened to on this step, as a selection for a module's selector

        While a delayed delivery reads its trigger (see `ss.Event._delayed_arrivals()`), `selector.reading` is (step, marks, new):
        the people of that step (this one or the one before) that it has not read yet, as `marks` says, with what it has now read put in `new`.
        """
        reading = selector.__dict__.get('reading')
        ti = self.sim.ti if reading is None else reading[0]
        entries = [e for e in (self._live or {}).get(outcome, []) if e[0] == ti]
        if reading is not None:
            key = (self.name, outcome)
            t, n = reading[1].get(key, (None, 0))
            reading[2][key] = (ti, len(entries))
            entries = entries[n:] if t == ti else entries
        if not selector.abm:
            return ss.solvers.current_groups(self, outcome, entries, selector)
        out = selector.nobody()
        for e in entries:
            out[e[1]] = True
        return out

    def reached(self, outcome=None):
        """
        The UIDs of the people it reached on its last step (agents only), or of those with one of its outcomes (e.g. `screening.reached('positive')`)

        Its last step is the current one once it has run in it, and otherwise the one before: so code that runs after the
        interventions (a disease or an analyzer) reads the people of the step just taken, as for an event.

        Args:
            outcome (str): the outcome (default: everyone reached)
        """
        if not self.sim.solver.agents:
            raise ss.CapabilityError(f'"{self.name}".reached() is the UIDs of the people it reached, which exist only per agent; with solver="{self.sim.solver}", read its results')
        if outcome is not None and outcome not in self.outcome_names():
            raise self._no_outcome(outcome)
        entries = [e[1] for e in (self._live or {}).get(outcome, []) if e[0] == self._ti_step]
        return ss.uids.concatenate(entries).unique() if entries else ss.uids()

    def _flush(self, ti):
        """ Put the people events happened to, up to and including time index ti, into the memory """
        keep = []
        for outcome,entry in self._pending:
            t, sel, before, eng = entry
            if t > ti:
                keep.append((outcome, entry))
            elif self.sim.solver.agents:
                last, count = self._mem[outcome]
                last[sel] = t
                count[sel] = count[sel] + 1
            else:
                ss.solvers.remember_levels(self, outcome, sel, before, eng)
        self._pending = keep
        return

    def shrink(self):
        """ Shrink it for saving, leaving out the people of the last step's events, which as agents can be many (each person's memory of them is kept with the states) """
        super().shrink()
        self._live, self._pending = {}, []
        return


class Product(EventSource, ss.Module):
    """
    Generic product base class: see `ss.Vaccine`, `ss.Diagnostic`, and `ss.Treatment`

    Products represent diagnostic tests, treatments, or vaccines, delivered by `ss.vaccinate()`,
    `ss.screen()`, and `ss.treat()`. A product is an event too: the people any delivery of it reached on the
    step (`cytology`), with its outcomes (`cytology.positive`), and their memory (`cytology.since`): see `ss.products.EventSource`.
    A product whose effect is code of your own defines `administer()`.
    """
    holds = False # Whether people hold it (see ss.products.Held)
    take = None # For an all-or-nothing vaccine, the fraction fully protected (see ss.Vaccine)
    cost = None
    disease = None # Set by its delivery
    linked = False # Whether it has been initialized, once for all its deliveries (see init_pre())
    diseases = () # The names of the diseases its values are keyed by, where they are given as modules (see the subclasses)

    def administer(self, uids):
        """
        The effect of a product written as code: called with the UIDs of the people a delivery gave it to on the step, after
        what a product of its kind does (agents only). Override it in a subclass of `ss.Product` (or of `ss.Vaccine` etc.).

        It may return the UIDs with each of its outcomes, as a dict (e.g. `dict(positive=uids)`): they are then results and
        events of the delivery, as a test's are, which can trigger the steps that follow. The outcomes are those that
        `outcome_names()` lists.

        Args:
            uids (array): the people who were given the product

        Keep what it does as a state of its own, and apply its effect with `ss.modify()`, rather than setting an array of the
        disease directly (which would overwrite what any other module did).

        Examples:
            ```python
            class Bednet(ss.Product):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    self.define_states(ss.BoolArr('has_net'))

                def administer(self, uids):
                    self.has_net[uids] = True

            net = Bednet(name='net')
            nets = ss.Delivery(net, coverage=0.6, when=2025)
            protection = ss.modify(malaria.rel_sus, multiply=0.5, who=net.has_net) # Half the risk for those with a net
            ```
        """
        return None

    def step_waning(self):
        """ Called by its deliveries at the start of each step, before anyone is offered it: see `ss.products.Held` """
        return

    @property
    def coded(self):
        """ Whether it is written as code: it has an `administer()` of its own """
        return type(self).administer is not Product.administer

    def agent_reasons(self, sim):
        """ The reasons, if any, that this product needs agents """
        if self.coded:
            return [f'the product "{self.name}" has an administer() of its own, which acts on agents']
        return []

    def key_by(self, mods):
        """ For a delivery with `disease=` several diseases (a list or an `ss.Strains`): the product's values as keyed by each, if they are not already (see the subclasses) """
        return

    @staticmethod
    def keyed_by(vals, mods):
        """ Whether a dict of values is keyed by diseases """
        names = [mod.name for mod in mods]
        return isinstance(vals, dict) and any(isinstance(k, ss.Module) or k in names for k in vals)

    def init_pre(self, sim):
        """ Initialize the product, and its events, once: both the sim and its deliveries initialize it

        Args:
            sim (Sim): the sim being initialized
        """
        if self.linked:
            return
        self.linked = True
        self._init_events(sim)
        super().init_pre(sim)
        return


#%% Products for declared models: what is delivered by ss.vaccinate(), ss.screen(), and ss.treat()

class Effect(sc.prettyobj):
    """ The effect of a product on one quantity, for the people who hold it: a multiplier of `1 - efficacy`

    Args:
        product (Product): the product
        key (str): what it acts on, e.g. `'acquisition'`
        efficacy (float): the fraction of the quantity it removes
    """
    op = 'multiply'
    active = True

    def __init__(self, product, key, efficacy):
        self.product = product
        self.key = key
        self.efficacy = efficacy
        self.name = product.name
        return

    @property
    def tabulated(self):
        """ Whether the engines can work out the effect for every step before a run (see `ss.solvers.Compartmental.tables()`): unless the efficacy is a function of the sim """
        eff = self.efficacy
        return not callable(eff) or isinstance(eff, (ss.by, ss.Dist))

    @property
    def constant(self):
        """ Whether the effect is the same at every step (so the tables need not be worked out step by step): a number for each group (also as a parameter, e.g. to fit or sweep, or an expression of parameters) """
        eff = self.efficacy.raw if isinstance(self.efficacy, ss.par) else self.efficacy
        return sc.isnumber(eff) or ss.internals.gradients.is_jax(eff) or ss.internals.expressions.of_pars(eff) or (isinstance(eff, ss.by) and not any(isinstance(v, ss.internals.parameters.TimeValue) for v in eff.items))

    def apply(self, value, engine):
        """ The quantity (e.g. `rel_sus`, per agent or per state and group) scaled by `1 - efficacy` for those who hold the product """
        product = self.product
        selector = engine.selector
        level = selector.dim(product.dim)
        holds = level > 0
        if product.during is not None: # Only while in some states
            holds = holds*selector.select(product.during)
        efficacy = selector.per_person(self.efficacy)
        if product.doses: # Relative efficacy after each dose
            efficacy = efficacy*np.concatenate([[0.0], product.doses])[np.clip(np.nan_to_num(level).astype(int), 0, len(product.doses))]
        fn = product.waning_for(self.key)
        if fn is not None and selector.abm: # Scaled by how much protection is left, given the time since it was delivered (as agents; in a compartmental run, a boxcar is levels of holding it: see Held.boxcar_form)
            efficacy = efficacy*product.remaining(fn, np.asarray(holds, dtype=bool), engine)
        return value*getattr(engine, 'xp', np).where(holds, 1 - efficacy, 1.0) # (JAX's while the model is traced)

    def describe(self):
        mult = f'{1 - self.efficacy:.12g}' if sc.isnumber(self.efficacy) else self.efficacy # At the precision given: 0.1, not 0.09999999999999998
        return f'{self.name:<16s} multiply={mult}   who={self.product.dim} ({self.key} efficacy of {type(self.product).__name__.lower()})'


class StrainEffect(Effect):
    """ The effect of a product against acquiring each strain of a disease with shared states, for the people who hold it: on each strain's force of infection (see `ss.solvers.Engine.strain_effect()`) """
    tabulated = False # Worked out for each strain as the force of infection is
    constant = False

    def for_strain(self, strain):
        """ The effect against one strain, as for any product """
        return Effect(self.product, self.key, self.efficacy[strain])

    def apply(self, value, engine):
        return value # It acts only through for_strain()

    def describe(self):
        return f'{self.name:<16s} multiply=1 − efficacy of each strain {self.efficacy}   who={self.product.dim} (acquisition, by strain)'


class held_cond:
    """ The condition `vx.held` (whether each person holds this product), which on a class is whether they hold any product of that kind (`who=ss.Vaccine.held`), for a model built before its products """
    def __get__(self, obj, cls):
        if obj is None:
            return ss.internals.conditions.Cond('kind', cls)
        return ss.internals.conditions.Cond('dim', obj) > 0


class boxcar:
    """
    Protection that is full for a time (a plateau), then lost at once, or (with `decay=`) fading exponentially: the `waning=` of a product

    As agents, it is the fraction of protection left, `t` after delivery (1 for `t < plateau`, then `exp(-(t - plateau)/decay)`, or 0).
    In a compartmental run, holding the product has levels: the plateau, as `stages` levels each left at `stages/plateau` (Erlang
    stages, so the end of the plateau is spread over about `plateau/sqrt(stages)`), then a level left at the rate `1/decay`, so the
    fraction holding it falls as the protection of agents does.

    Args:
        plateau (dur): how long protection is full
        decay (dur): then, the e-folding time of its exponential decline (the mean time it lasts after the plateau); None (the default) for none: it ends with the plateau
        stages (int): the number of levels of the plateau in a compartmental run

    Examples:
        ```python
        rtss = ss.Vaccine(efficacy=0.8, waning=ss.boxcar(plateau=ss.days(180), decay=ss.days(730)))
        net = ss.Vaccine(efficacy=0.9, waning=ss.boxcar(plateau=ss.years(3))) # Full for three years, then none
        ```
    """
    def __init__(self, plateau, decay=None, stages=10):
        for key,val in [('plateau', plateau), ('decay', decay)]:
            if val is not None and not isinstance(val, ss.Duration):
                errormsg = f'{key}= of ss.boxcar() is a duration, e.g. ss.days(180), not {val!r}'
                raise TypeError(errormsg)
        if not isinstance(stages, (int, np.integer)) or isinstance(stages, bool) or stages < 1:
            errormsg = f'stages= of ss.boxcar() is a whole number of at least 1, not {stages!r}'
            raise ValueError(errormsg)
        self.plateau = plateau
        self.decay = decay
        self.stages = int(stages)
        return

    def __call__(self, t):
        """ The fraction of protection left, `t` after delivery (a duration; a bare number is in years) """
        t = np.asarray(t.years if isinstance(t, ss.Duration) else t, dtype=float)
        plateau = self.plateau.years
        if self.decay is None:
            return (t < plateau).astype(float)
        return np.where(t < plateau, 1.0, np.exp(-np.maximum(t - plateau, 0)/self.decay.years))

    def __eq__(self, other):
        return isinstance(other, boxcar) and repr(self) == repr(other)

    __hash__ = object.__hash__

    def __repr__(self):
        decay = '' if self.decay is None else f', decay={self.decay!r}'
        stages = '' if self.stages == 10 else f', stages={self.stages}'
        return f'ss.boxcar(plateau={self.plateau!r}{decay}{stages})'

    def levels(self):
        """ The levels of holding the product in a compartmental run, after "False": the stages of the plateau, then decaying (if it does) """
        return [f'plateau {i+1}' for i in range(self.stages)] + (['decaying'] if self.decay is not None else [])

    def moves(self, dim):
        """ The moves between those levels, each at a rate (as `dur=`, the mean time at a level) """
        k = self.stages
        out = [sc.obj(dim=dim, src=i, dst=i+1, dur=self.plateau/k) for i in range(1, k)]
        last = k + 1 if self.decay is not None else 0
        out.append(sc.obj(dim=dim, src=k, dst=last, dur=self.plateau/k))
        if self.decay is not None:
            out.append(sc.obj(dim=dim, src=last, dst=0, dur=self.decay))
        return out


class Held(Product):
    """
    Base class for products that change rates for the people who hold them

    Holding the product is a property of people, named after the product (e.g. `has_bcg`):
    a boolean per agent in an agent-based run, and a stratification in a compartmental one.

    Args:
        efficacy (float/dict): protection; see `ss.Vaccine`
        waning (dur/boxcar/func/dict): how protection is lost; see `ss.Vaccine`
        doses (list): the relative efficacy after each dose; see `ss.Vaccine`
        during (Cond): if given, it is held only while people are in these states
        cost (float): the cost of each delivery
        name (str): the name; if not given, taken from the variable it is assigned to
        label (str): the label, for plots and printing
        kwargs (dict): passed to `ss.Product`
    """
    compartmental = True
    default_key = 'acquisition'

    def __init__(self, efficacy=None, waning=None, doses=None, during=None, cost=None, name=None, label=None, **kwargs):
        super().__init__(name=name, label=label, **kwargs)
        for fn in (waning.values() if isinstance(waning, dict) else [waning]):
            if isinstance(fn, ss.internals.parameters.TimeValue): # Called with the sim, for the value at the current time
                errormsg = f'waning= is a duration or a function of the time since delivery, not {type(fn).__name__}, which varies with the time of the sim; for protection that fades by a table, give e.g. waning=lambda t: np.interp(t.years, [0, 1, 2], [1, 0.5, 0])'
                raise TypeError(errormsg)
        if isinstance(waning, dict): # One for each effect: functions of time, or None for none
            bad = [k for k,fn in waning.items() if fn is not None and not callable(fn)]
            if bad:
                errormsg = f'waning= by effect gives each a function of the time since delivery (e.g. ss.boxcar(...)) or None, not {sc.strjoin(f"{k}={waning[k]!r}" for k in bad)}; protection lost after a duration is lost for every effect at once, so give it as waning= alone'
                raise TypeError(errormsg)
        self.efficacy = efficacy
        self.waning = waning
        self.doses = None if doses is None else list(doses)
        if self.doses and waning is not None:
            errormsg = 'A product given in doses (doses=) cannot wane yet; give a vaccine for each dose instead, each with its own waning=, e.g. ss.vaccinate(dose2, who=dose1.held)'
            raise NotImplementedError(errormsg)
        self.during = None if during is None else ss.internals.conditions.as_cond(during)
        self.cost = cost
        self.disease = None # Set by the delivery
        self.define_states(ss.FloatArr('ti_delivered', label='Time of delivery'))
        self.rng_wane = ss.random()
        self._ti_waned = None # The last step protection was lost on: it acts once per step, however many deliveries give it (see step_waning())
        return

    @property
    def holds(self):
        """ Whether people hold this product, as opposed to it acting once when delivered """
        return True

    @property
    def dim(self):
        """ The name of the property of people that says whether they hold the product """
        return f'has_{self.name}'

    held = held_cond() # Whether each person holds it now (until it is lost, or none of its protection is left), as a condition: `ss.modify(..., who=vx.held)`; or any product of a kind: `who=ss.Vaccine.held`

    @property
    def held_frac(self):
        """ The fraction of the people in the same place who hold it, as a quantity in a rate, each counted by the protection they have left, e.g. `itn.held_frac`, or `itn.held_frac(fn)` by a function of the time since delivery (see `ss.internals.expressions.HeldFrac`) """
        return ss.internals.expressions.HeldFrac(self)

    @property
    def effects(self):
        """ The efficacy against each thing, as a dict """
        eff = self.efficacy
        return dict(eff) if isinstance(eff, dict) else {self.default_key:eff}

    @property
    def diseases(self):
        """ The names of the diseases the efficacy is keyed by, where they are given as modules (by name, they are known only in a sim: see `disease_effects()`) """
        eff = self.efficacy
        return [k.name for k in eff if isinstance(k, ss.Module)] if isinstance(eff, dict) else []

    def key_by(self, mods):
        """ The same efficacy against each disease, e.g. a bivalent vaccine delivered with disease=[hpv16, hpv18] """
        if self.efficacy is not None and not self.keyed_by(self.efficacy, mods):
            self.efficacy = {mod.name:self.efficacy for mod in mods}
        return

    def disease_effects(self, sim):
        """
        The efficacy against each thing, for each disease it acts on, as {disease name: {key: efficacy}}

        The efficacy is keyed by disease (`dict(hpv16=0.95, hpv18=dict(cin=0.5))`, each a number or a dict as for one
        disease), or is for the delivery's disease.
        """
        eff = self.efficacy
        names = [mod.name for mod in sim.declared]
        keyed = [isinstance(k, ss.Module) or k in names for k in eff] if isinstance(eff, dict) else []
        if not any(keyed):
            return {self.disease:self.effects}
        if not all(keyed):
            others = [k for k,ok in zip(eff, keyed) if not ok]
            raise sc.KeyNotFoundError(f'the efficacy of "{self.name}" is keyed by diseases and by {sc.strjoin(others)}, which is not a declared disease; the diseases are {sc.strjoin(names)}. '
                                   f'Give the efficacy against each thing within each disease, e.g. dict(hpv16=dict(acquisition=0.9)).')
        return {ss.internals.conditions.modname(k):(dict(v) if isinstance(v, dict) else {self.default_key:v}) for k,v in eff.items()}

    @property
    def tabulated(self):
        """ In a compartmental run, a product has no step of its own (its deliveries move people between levels of holding it), so it does not stop a whole run in the kernels """
        return not isinstance(self.sim.solver, ss.solvers.abm)

    @property
    def loses(self):
        """ Whether protection is lost at a random time (exponential waning, given as a duration), as opposed to fading by a function of time """
        return self.waning is not None and not self.fades

    @property
    def fades(self):
        """ Whether protection fades by a function of the time since delivery (or one for each effect) """
        return callable(self.waning) or isinstance(self.waning, dict)

    def waning_for(self, key):
        """ The function of the time since delivery by which the protection of one effect fades, or None """
        fn = self.waning.get(key) if isinstance(self.waning, dict) else self.waning
        return fn if callable(fn) else None

    @property
    def boxcar_form(self):
        """ The `ss.boxcar` that holding the product follows in a compartmental run (its waning, or the one waning of every effect that fades), or None """
        fns = [self.waning.get(key) for key in self.effects] if isinstance(self.waning, dict) else [self.waning] # Each effect's: one that does not wane cannot share the boxcar's levels
        if fns and all(isinstance(fn, boxcar) and fn == fns[0] for fn in fns):
            return fns[0]
        return None

    def remaining(self, fn, holds, engine):
        """
        As agents: the fraction of protection left for each agent (by UID) who holds the product, by a function of the time since
        delivery: `fn(t)` or `fn(t, sim, uids)`, with `t` a duration in the sim's unit (e.g. `ss.days`, so `t < ss.days(180)` and
        `t.years` read the same in any sim), for the agents `uids` who hold it (so `sim.people.age[uids] - t.years` is their age when it was given)

        Args:
            fn (func): the function of the time since delivery
            holds (array): whether each agent holds the product
            engine (Engine): the engine running the disease
        """
        uids = ss.uids(np.flatnonzero(holds))
        out = np.zeros(len(holds))
        if not len(uids):
            return out
        elapsed = (self.sim.ti - self.ti_delivered.raw[uids])*engine.dt
        unit = self.sim.unit_base
        t = elapsed if unit is None else ss.internals.time.get_dur_class(unit)(elapsed) # Time in steps, if the sim has no unit
        if isinstance(fn, boxcar):
            vals = fn(t)
        else: # A function of the time since delivery, fn(t), and of any of self, sim, and uids, the agents who hold it (by name; by position, fn(t, sim, uids))
            vals = ss.utils.call_fn(fn, names=('t', 'self', 'sim', 'uids'), positions={1:('t',), 3:('t', 'sim', 'uids')}, t=t, self=self, sim=self.sim, uids=uids)
        out[uids] = np.broadcast_to(np.asarray(vals, dtype=float), len(uids))
        return out

    def agent_reasons(self, sim):
        out = super().agent_reasons(sim)
        if self.fades and self.boxcar_form is None:
            out.append(f'the protection of "{self.name}" fades by a function of the time since delivery, which only agents keep' + (' (an ss.boxcar() has a compartmental form)' if not isinstance(self.waning, dict) else ' (a boxcar for each effect has a compartmental form if they are the same)'))
        elif self.fades and ss.options.approximations == 'error': # A boxcar: in a compartmental run its plateau is approximated by levels, with a note (see ss.Delivery.init_pre())
            b = self.boxcar_form
            out.append(f'the protection of "{self.name}" wanes as {b!r}, whose plateau compartments approximate by {b.stages} levels, each left at a rate, and ss.options.approximations="error"')
        return out

    def init_pre(self, sim):
        """ Work out what the product acts on, once: both the sim and its deliveries initialize it

        Args:
            sim (Sim): the sim being initialized
        """
        if self.linked:
            return
        super().init_pre(sim)
        if not self.holds:
            return
        for disname,effects in self.disease_effects(sim).items(): # One modifier per disease and quantity, all keyed on holding it
            coded = ss.solvers.deliveries.coded_disease(sim, disname)
            if coded is not None: # Written as code: its rel_sus and rel_trans, as for ss.modify()
                for key,eff in effects.items():
                    sim.modifiers[(disname, self._coded_target(key, disname), None)].append(Effect(self, key, eff))
                continue
            dis = sim._declared_module(disname)
            for key,eff in effects.items():
                by_strain = self.by_strain(eff, key, dis)
                if by_strain is not None: # Against acquiring each strain, on each strain's force of infection
                    sim.modifiers[(dis.name, 'strain_sus', None)].append(StrainEffect(self, key, by_strain))
                    continue
                targets, states = self._targets(key, dis)
                self.check_dims(eff, key, dis, states)
                for kind,name in targets:
                    sim.modifiers[(dis.name, kind, name)].append(Effect(self, key, eff))
        return

    def _coded_target(self, key, disname):
        """ What an efficacy acts on in a disease written as code: acquisition on its rel_sus, and transmission on its rel_trans """
        kind = dict(acquisition='rel_sus', transmission='rel_trans').get(key)
        if kind is None:
            raise sc.KeyNotFoundError(f'the efficacy of "{self.name}" has the key "{key}", but "{disname}" is written as code, so a product acts only on its acquisition (rel_sus) and transmission (rel_trans)')
        return kind

    def _targets(self, key, dis):
        """
        What an efficacy acts on in a declared disease, as (kind of modifier, transition name or None), and the states of the people it acts on:
        acquisition (rel_sus), transmission (rel_trans), mortality (the death transitions), a transition, or one destination of a transition with several ('progression.C')
        """
        graph = dis.graph
        deaths = [name for name,tr in graph.transitions.items() if tr._outflow and tr.people]
        if key == 'acquisition':
            return [('rel_sus', None)], [s for tr in graph.transitions.values() if tr.contact for s in tr.source]
        elif key == 'transmission':
            return [('rel_trans', None)], graph.infectious
        elif key == 'mortality' and deaths:
            return [(graph.modifier_kind(name), name) for name in deaths], [s for name in deaths for s in graph.transitions[name].source]
        elif key in graph.transitions or graph.destination(key) is not None:
            return [(graph.modifier_kind(key), key)], (graph.transitions.get(key) or graph.destination(key)).source
        options = ['acquisition', 'transmission'] + ['mortality']*bool(deaths) + list(graph.transitions) + graph.destinations()
        raise sc.KeyNotFoundError(f'the efficacy of "{self.name}" has the key "{key}", which is not something it can act on in "{dis.name}". Valid keys are {sc.strjoin(options)}{ss.internals.expressions.did_you_mean(key, options)}')

    def by_strain(self, eff, key, dis):
        """ An efficacy against acquisition by the strains of a disease with shared states (`ss.by(strain=[...])`, one per strain, or a dict by name): one for each strain, or None (for anything else) """
        strat = next((strat for strat in dis.graph.strats if strat.strains is not None), None)
        if key != 'acquisition' or not isinstance(eff, ss.by) or strat is None or eff.dims != [strat.name] or eff.table is not None or eff.array is not None: # Others act on people who carry a strain, by its level, as for any dimension
            return None
        names = strat.strains.names
        vals = eff.given[strat.name]
        vals = [vals[name] for name in names] if isinstance(vals, dict) else list(vals)
        if len(vals) != len(names):
            errormsg = f'the acquisition efficacy of "{self.name}" is by the strains of "{dis.name}", against acquiring each strain, so it takes one value per strain ({sc.strjoin(names)}), not {len(vals)}'
            raise ValueError(errormsg)
        return [float(val) if sc.isnumber(val) else val for val in vals] # A number, or a value that varies in time (e.g. ss.timeseries)

    def check_dims(self, eff, key, dis, states):
        """ An efficacy by a dimension (`ss.by(genotype=...)`) that the people it acts on have no level of, such as a strain, which susceptibles do not carry, is an error """
        if not isinstance(eff, ss.by):
            return
        for strat in dis.graph.strats:
            missing = [s.name for s in states if s.people and s.name not in strat.states] if strat.states is not None and strat.name in eff.dims else []
            if missing:
                raise ValueError(f'the {key} efficacy of "{self.name}" is by "{strat.name}", but people in {sc.strjoin(missing)} of "{dis.name}" have no level of it (as agents, they would be read at the level of their last infection). '
                                           f'For an efficacy against each genotype, make each a disease and key the efficacy by disease: ss.Vaccine(efficacy=dict(hpv16=0.95, hpv18=0.95)).')
        return

    def step_waning(self):
        """
        Called by its deliveries at the start of each step (it acts once per step): holders stop holding it once they leave the
        states of `during=` (under every solver); and as agents, they lose protection at a constant rate (`waning=` a duration),
        or stop holding it once none is left (`waning=` a shape or function of time)
        """
        sim = self.sim
        if not self.holds or self._ti_waned == sim.ti:
            return
        self._ti_waned = sim.ti
        if self.during is not None: # The delivery that gives it, whose selector evaluates during=
            delivery = next(d for d in sim.interventions() if isinstance(d, ss.Delivery) and d.product is self)
            selector = delivery._selector
        if not sim.solver.agents:
            if self.during is not None: # In a compartmental run, the fraction of each group not in those states stops holding it
                gone = (selector.dim(self.dim) > 0)*selector.everyone()*(1 - selector.select(self.during))
                if np.any(gone):
                    delivery._shift(gone, {sim.groups.dim_index(self.dim):0})
            return
        arr = sim.people[self.dim]
        def lose(uids):
            if len(uids):
                arr[uids] = 0
                sim.groups.groups_changed(uids)
            return
        if self.during is not None:
            gone = (arr.raw > 0) & ~np.asarray(selector.select(self.during), dtype=bool)
            lose(ss.uids(np.flatnonzero(gone[:len(arr.raw)])))
        if self.fades: # Held until no protection is left (e.g. the end of a boxcar), unless an effect does not wane
            keys = {key for effects in self.disease_effects(sim).values() for key in effects}
            fns = [self.waning.get(key) for key in keys] if isinstance(self.waning, dict) else [self.waning]
            uids = (arr > 0).uids
            if len(uids) and all(callable(fn) for fn in fns):
                holds = np.zeros(len(arr.raw), dtype=bool)
                holds[uids] = True
                eng = disease_module(sim, self.disease).engine
                left = np.max([self.remaining(fn, holds, eng)[uids] for fn in fns], axis=0)
                lose(uids[left <= 0])
        elif self.loses:
            uids = (arr == 1).uids
            if len(uids):
                eng = disease_module(sim, self.disease).engine
                p = -np.expm1(-eng.dt/eng.convert(self.waning))
                lose(uids[self.rng_wane.rvs(uids) < p])
        return

    def describe(self):
        eff = sc.strjoin([f'{ss.internals.conditions.modname(key)} {val}' for key,val in self.effects.items()])
        waning = '' if self.waning is None else f'; protection lost after a mean of {self.waning!r}' if self.loses else f'; wanes as {self.waning!r}' if isinstance(self.waning, boxcar) else '; fades by a function of time since delivery'
        during = '' if self.during is None else f'; held while {self.during}'
        return f'{self.name}: {type(self).__name__.lower()} with efficacy against {eff}{waning}{during}'


class Vaccine(Held):
    """
    A vaccine: what `ss.vaccinate()` delivers

    How protection is lost, `waning=` (by default, never):

    - A duration (e.g. `ss.years(5)`): lost all at once, after a time drawn from an exponential distribution with that mean.
    - `ss.boxcar(plateau=..., decay=...)`: full protection for a time, then (optionally) an exponential decline; under every solver.
    - A function of the time since delivery, returning the fraction of protection that remains: `fn(t)` or `fn(t, sim, uids)`, with
      `t` a duration (e.g. `t < ss.days(180)`, `t.years`) and `uids` the agents who hold it (e.g. `sim.people.age[uids] - t.years`
      is their age when it was given); agents only.
    - A dict, giving each effect its own of these (e.g. `dict(acquisition=ss.boxcar(plateau=ss.years(1)), transmission=None)`).

    A vaccine that fades by a shape or function is held (`vx.held`) until no protection is left (as agents, e.g. at the end of a
    boxcar), and a delivery gives it again to those who hold it, restarting it. For other shapes under every solver (two rates in
    turn), write the protection as states and move people into them: see `ss.Event`.

    Note: CRN safe as agents.

    Args:
        efficacy (float/dict): protection against acquisition (required); or a dict of efficacy against each of 'acquisition' (scales
            `rel_sus`), 'transmission' (scales `rel_trans`), 'mortality' (scales the death transitions), or any named transition
        waning (dur/boxcar/func/dict): how protection is lost, as above
        doses (list): for a vaccine given in doses, the relative efficacy after each (e.g. `[0.85, 1.0]`); holding it then has a
            level per dose, and each delivery to someone who holds it gives them the next dose; not with `waning=` or `leaky=False` (yet)
        leaky (bool): if True (the default), everyone who receives it is partly protected (by `efficacy`); if False, a fraction `efficacy` of them are fully protected and the rest not at all ("all or nothing"). The two give the same protection on average, but differ once people are exposed again and again: all or nothing leaves some never infected. With `leaky=False`, only those protected hold it (`vx.held`), so to reach everyone who received it, use the delivery's `ever` (e.g. `who=dose1.ever`)
        during (Cond): if given, it is held only while people are in these states (e.g. `during=sir.I`): they stop holding it when they leave them
        cost (float): the cost of each delivery
        name (str): the name; if not given, taken from the variable the vaccine is assigned to

    Examples:
        ```python
        bcg = ss.Vaccine(efficacy=0.85, waning=ss.years(5), cost=12.50)
        ss.Vaccine(efficacy=dict(acquisition=0.85, transmission=0.3))
        mcv = ss.Vaccine(efficacy=0.85, leaky=False) # 85% fully protected
        hpv = ss.Vaccine(efficacy=0.95, doses=[0.85, 1.0]) # The first dose gives 85% of the protection of two
        bivalent = ss.Vaccine(efficacy=dict(hpv16=0.9975, hpv18=0.9975)) # Against two diseases
        rtss = ss.Vaccine(efficacy=0.8, waning=ss.boxcar(plateau=ss.days(180), decay=ss.days(730))) # Full for 180 days, then declining
        linear = ss.Vaccine(efficacy=0.9, waning=lambda t: np.clip(1 - t.years/5, 0, 1)) # Fading to nothing over 5 years
        ```
    """
    def __init__(self, efficacy=None, leaky=True, **kwargs):
        if efficacy is None:
            errormsg = 'ss.Vaccine() needs efficacy=: the protection against acquisition (e.g. ss.Vaccine(efficacy=0.9)), or a dict of efficacy against each thing'
            raise ValueError(errormsg)
        take = None # With leaky=False: the fraction of those who receive it who are protected, fully
        if not leaky:
            val = efficacy.raw if isinstance(efficacy, ss.par) else efficacy # A parameter, e.g. to fit or sweep, checked at its value now
            if not (sc.isnumber(val) and 0 <= val <= 1):
                errormsg = f'With leaky=False, the efficacy= of ss.Vaccine() is the fraction of those who receive it who are fully protected, a number from 0 to 1, not {efficacy}'
                raise ValueError(errormsg)
            if kwargs.get('doses'): # Each dose would need its own take among those the last left unprotected, which a level of holding it does not keep
                errormsg = 'An all-or-nothing vaccine (leaky=False) cannot be given in doses (doses=) yet. Give a leaky vaccine in doses, or a separate all-or-nothing vaccine for each dose (each with its own ss.vaccinate()), whose efficacy is the fraction that dose protects of those it reaches'
                raise ValueError(errormsg)
            take, efficacy = efficacy, 1.0
        super().__init__(efficacy=efficacy, **kwargs)
        self.leaky = leaky
        self.take = take
        return

    @property
    def p_take(self):
        """ With leaky=False, the fraction of those who receive it who are fully protected, at its value now (for a parameter, as set by a restart or a fit); None if leaky """
        return self.take.raw if isinstance(self.take, ss.par) else self.take

    def describe(self):
        out = super().describe()
        return out if self.take is None else f'{out}; all or nothing: {self.p_take:n} of those who receive it are fully protected'


def _reach(start, links, stop):
    """ The ids of the states reached from some states along the links between them, not going on past the states in `stop` """
    seen = set()
    todo = list(start)
    while todo:
        state = todo.pop()
        if id(state) in seen:
            continue
        seen.add(id(state))
        if not any(state is s for s in stop):
            todo += links.get(id(state), [])
    return seen


class Treatment(Held):
    """
    A treatment: what `ss.treat()` delivers

    A treatment can cure (`cure=`, once, when it is given), change rates for as long as it is held
    (`efficacy=`), or both. By default it is given to the people who are infected: those in any state of
    `disease.graph.infected`, the latent (E) as well as the infectious, so it cures people who are still exposed, as
    prophylaxis after exposure does. For a drug given on symptoms, deliver it on their onset, e.g.
    `ss.treat(drug, when=ss.on(seir.onset))`, or for one branch of an onset, `ss.on(seir.onset.to(seir.I))`. A treatment that cures
    has the outcomes `cured`, `failed` (infected, and not cured), and `unneeded` (not in a state it cures: not
    infected, or in no source of the transitions it cures along), which are results and events of its deliveries.

    A cure is a probability (`cure=0.9`): the person leaves whichever infected state they are in for the state the
    disease's recovery leads to. It can instead be a dict of probabilities, keyed in one of two ways:

    - By state (`cure=dict(I=0.9)`, or `cure={hpv.CIN: 0.9}`): the people in those states are cured, to the state the
      recovery leads to, and people in other states are not.
    - By what cured people move along: transitions of the disease, usually ones with a rate of 0 (`cure = A + C >> S @ 0`),
      whose flows count the people moved (`cure={syph.cure_early: 0.98, syph.cure_late: 0.95}`); or a move
      written with the states (`cure={I + CIN >> S: 0.9}`), which no flow counts, e.g. for a cure to one of several
      states that recoveries lead to. Each person treated who is in a source of one of them moves along it with its
      probability (cured), or does not (failed); one in no source is unneeded. The transitions can be of several
      diseases (`cure={ng.cure: 0.95, ct.cure: 0.95}`); a modifier of such a transition
      (`ss.modify(ng.cure, multiply=0.5, who=...)`) multiplies the probability for the people it applies to.
      It is then given to the people in their sources.

    A name as a key (`cure=dict(cure=0.9)`) is a state of the disease, or else one of its transitions (it is an error
    if it is both); `'ng.cure'` is the transition `cure` of `ng`. What happens at failure (resistance) is a
    transition of the disease triggered by the outcome: `ss.Transition(I, R_res, when=drug.failed, p=0.05)`.

    Not every move a treatment makes is a cure: `moves=` names what it moves people along, for a treatment that, say,
    starts care or protects (`moves=hiv.start_art`, `moves={sir.protect: 0.5}`), with the probability `cure=` (1 by default) or
    one for each in a dict. It works as a cure by transition does, with the same outcomes.

    Note: CRN safe as agents.

    Args:
        cure (float/dict): the probability that treatment cures (1 if neither `cure` nor `efficacy` is given); or a dict of
            probabilities (each a number, an `ss.by`, a time series, or a function of the sim), by state or by transition, as above.
            For a disease written as code, the keys are its boolean states (e.g. `dict(precin=0.9, cin=0.9)`), each cured by its `clear_infection()`
        efficacy (dict): the effects while it is held, as for `ss.Vaccine` (e.g. `dict(transmission=0.96, mortality=0.9)`)
        moves (Transition/str/list/dict): what it moves people along, instead of a cure by the disease's recovery: transitions of the disease
            (by name too), or a move written with the states (e.g. `I + CIN >> S`); or a dict of the probability for each (otherwise `cure`, a number);
            a person must not be in the sources of two of one disease's
        waning (dur/boxcar/func/dict): as for `ss.Vaccine`, for the effects while held
        during (Cond): as for `ss.Vaccine`: held (and its effects acting) only while people are in these states, e.g. `during=typhoid.acute`
        cost (float): the cost of each delivery
        name (str): the name; if not given, taken from the variable the treatment is assigned to

    Examples:
        ```python
        drug = ss.Treatment(cure=0.95, cost=120.0)
        ablation = ss.Treatment(cure=dict(infected=0.936, cin=0.936)) # By state
        drug = ss.Treatment(efficacy=dict(transmission=0.5), during=typhoid.acute) # Half as infectious while acute
        art = ss.Treatment(efficacy=dict(transmission=0.96, mortality=0.9))
        both = ss.Treatment(cure=0.3, efficacy=dict(transmission=0.9))
        bpg = ss.Treatment(cure={syph.cure_early: 0.98, syph.cure_late: 0.95}) # A destination for each stage
        ablation = ss.Treatment(cure={hpv.I + hpv.CIN >> hpv.S: 0.9}) # Cured to S, though its recoveries lead to S and R
        kit = ss.Treatment(cure={ng.cure: 0.95, ct.cure: 0.95}) # Two diseases, one product
        art = ss.Treatment(moves=hiv.start_art) # A move that is not a cure
        ```
    """
    cure = None # Declared here, since outcome_names() reads them during __init__() (see ss.products.EventSource)
    moves = None

    def __init__(self, cure=None, efficacy=None, moves=None, **kwargs):
        if efficacy is not None and not isinstance(efficacy, dict):
            errormsg = f'The efficacy= of ss.Treatment() is its effects while it is held, as a dict (e.g. efficacy=dict(transmission=0.96)); the probability that it cures is cure= (e.g. ss.Treatment(cure={efficacy}))'
            raise ValueError(errormsg)
        if isinstance(cure, (ss.Transition, str, list, tuple)):
            example = cure[0] if isinstance(cure, (list, tuple)) and len(cure) else cure
            errormsg = f'cure= of ss.Treatment() is a probability, or a dict of them by state or by transition: give what it cures along as a key, with its probability (e.g. cure={{{example!r}: 1.0}}), or as moves= (moves={example!r})'
            raise TypeError(errormsg)
        if moves is not None and isinstance(cure, dict):
            errormsg = 'ss.Treatment() takes moves= with one probability (cure=0.9), or a dict of probabilities in either; not both as dicts'
            raise ValueError(errormsg)
        if cure is None and efficacy is None and moves is None:
            cure = 1.0
        super().__init__(efficacy=efficacy, **kwargs)
        if moves is not None:
            p = 1.0 if cure is None else cure
            self.cure, self.moves = None, dict(moves) if isinstance(moves, dict) else {tr:p for tr in sc.tolist(moves)}
        else:
            self.cure, self.moves = self.split(cure)
        self.cure_note = None # What a cure does, once the disease is known: see recovery()
        self.members = None # The diseases it cures, if a delivery gives several (disease=[...]): see key_by()
        return

    @staticmethod
    def split(cure):
        """
        A cure as (by state, by transition): a number or a dict by state name, or None; and a dict by transition (or move
        written with the states, or a name with its disease), or None. A name alone is a state until the disease is known (see `along()`)
        """
        if not isinstance(cure, dict):
            return cure, None
        states, moves, names = {}, {}, {}
        for key,p in cure.items():
            if isinstance(key, ss.Transition) or (isinstance(key, str) and '.' in key):
                moves[key] = p
            elif isinstance(key, ss.State):
                states[key.name] = p
            elif isinstance(key, str):
                names[key] = p
            else:
                errormsg = f'The keys of cure= in ss.Treatment() are states or transitions of the disease (or their names), not {key!r}'
                raise TypeError(errormsg)
        if moves and states:
            errormsg = f'cure= of ss.Treatment() is keyed by states ({sc.strjoin(states)}) or by transitions, not both: use a transition for each (e.g. cure={{I + CIN >> S: 0.9}})'
            raise ValueError(errormsg)
        if moves:
            return None, moves | names # A name beside transitions is a transition
        return states | names, None

    def along(self, graph):
        """ With a cure by name only, those that are transitions of the disease rather than states: then what it moves people along """
        if self.moves is not None or not isinstance(self.cure, dict):
            return
        trs = [k for k in self.cure if k in graph.transitions]
        both = [k for k in trs if k in graph.states]
        if both:
            errormsg = f'cure= of the treatment "{self.name}" names {sc.strjoin(both)}, which {"is" if len(both) == 1 else "are"} both a state and a transition of the disease; use the state or the transition itself as the key'
            raise ValueError(errormsg)
        if trs:
            self.cure, self.moves = None, dict(self.cure)
        return

    def key_by(self, mods):
        """ A cure of each disease's infected (and an efficacy against each, if it is held) """
        super().key_by(mods)
        if self.moves is None:
            self.members = [mod.name for mod in mods]
        return

    @property
    def holds(self):
        return self.efficacy is not None

    @property
    def curing(self):
        """ Whether it moves people out of a state when given (a cure, or moves=), and so has the outcomes cured, failed, and unneeded """
        return self.cure is not None or self.moves is not None

    def outcome_names(self):
        return ['cured', 'failed', 'unneeded'] if self.curing else []

    @staticmethod
    def is_arrow(tr):
        """ Whether a key of cure= is a move written with the states (e.g. `I + CIN >> S`), rather than a transition of the disease """
        return isinstance(tr, ss.Transition) and tr.name is None

    @staticmethod
    def edge_disease(tr):
        """ The name of the disease a transition (as given) belongs to, if it says: for a move written with the states, the disease of its destination """
        if isinstance(tr, str):
            return tr.rpartition('.')[0] or None
        if Treatment.is_arrow(tr):
            tr = (tr.dest or [None])[0]
        mod = getattr(tr, 'module', None)
        return None if mod is None else mod.name

    @property
    def diseases(self):
        """ The names of the diseases whose transitions the treatment names (or, for one that changes rates, that its efficacy is keyed by) """
        if self.moves is None:
            return super().diseases
        return list(dict.fromkeys(name for tr in self.moves if (name := self.edge_disease(tr)) is not None))

    def refs(self):
        """ The source states of the transitions it moves people along, as (disease, state), for tracking diseases jointly (see `ss.solvers.JointStates`) """
        out = []
        for tr in (self.moves or {}):
            name = self.edge_disease(tr)
            if name is not None and not isinstance(tr, str):
                out += [(name, s.name) for s in tr.source]
        return out

    def resolve(self, sim, disease):
        """
        What a treatment that cures moves people along in a sim: for each move, its disease, transition (or None, if no flow
        counts it), destination, source states, and probability (a number, or a dict by state). Empty for one that does not cure.

        Args:
            sim (`ss.Sim`): the sim
            disease (str): the disease of a transition given by name alone, and of a cure by state
        """
        if not self.curing:
            return []
        if self.moves is not None:
            return self._resolve_moves(sim, disease)
        if self.members and disease in self.members: # Each disease's infected, for a delivery with disease=[...]
            return [move for name in self.members for move in self._resolve_cure(sim, name)]
        return self._resolve_cure(sim, disease)

    def _resolve_cure(self, sim, disease):
        """ A cure of one disease's infected (or of the states named): by its `clear_infection()`, for a disease written as code; else along its recovery """
        coded = ss.solvers.deliveries.coded_disease(sim, disease)
        if coded is not None: # Written as code: its infected, or the people in each state named, are cured by its clear_infection()
            cures = self.cure if isinstance(self.cure, dict) else {'infected':self.cure}
            states = list(coded_states(coded)) + list(coded._state_aliases) # Or an alias of them, e.g. infected = exposed | infectious
            unknown = [name for name in cures if name not in states]
            if unknown:
                raise sc.KeyNotFoundError(f'the treatment "{self.name}" has a cure for {sc.strjoin(unknown)}, which {"is" if len(unknown) == 1 else "are"} not a state of "{disease}" (written as code, so its boolean states). Its states are {sc.strjoin(states)}.')
            self.cure_note = f'from {sc.strjoin(cures)} with {disease}.clear_infection()'
            return [sc.obj(dis=disease, tr=None, dst=None, srcs=[sc.obj(name=name, people=True)], eff=p) for name,p in cures.items()]
        dis = sim._declared_module(disease)
        self.along(dis.graph)
        if self.moves is not None: # The names were transitions
            return self._resolve_moves(sim, disease)
        tr, dst, srcs = self.recovery(dis)
        return [sc.obj(dis=dis.name, tr=tr, dst=dst, srcs=list(srcs), eff=self.cure)]

    def _resolve_moves(self, sim, disease):
        """ The moves of `moves=` (or of a cure by transition): along transitions, or written with the states (counted in no flow); each person treated moves along at most one transition of each disease """
        out = []
        for spec,eff in self.moves.items():
            name = self.edge_disease(spec) or disease
            dis = sim._declared_module(name)
            graph = dis.graph
            if self.is_arrow(spec): # A move written with the states, counted in no flow
                if len(spec.dest or []) != 1 or not spec.source or spec.rate is not None or spec.dur is not None or spec.p is not None:
                    raise ValueError(f'cure= of the treatment "{self.name}" takes a move from one state (or several) to another, written with the states (e.g. cure={{I + CIN >> S: 0.9}}), not {spec!r}')
                names = [st.name for st in spec.source + spec.dest]
                unknown = [n for n in names if n not in graph.states or not graph.states[n].people]
                if unknown:
                    raise sc.KeyNotFoundError(f'the treatment "{self.name}" moves people with {sc.strjoin(unknown)}, which {"is" if len(unknown) == 1 else "are"} not a state of people of "{dis.name}". Its states are {sc.strjoin(k for k,v in graph.states.items() if v.people)}.')
                out.append(sc.obj(dis=dis.name, tr=None, dst=graph.states[spec.dest[0].name], srcs=[graph.states[st.name] for st in spec.source], eff=eff))
                continue
            trname = spec.rpartition('.')[2] if isinstance(spec, str) else spec.name
            if trname not in graph.transitions:
                raise sc.KeyNotFoundError(f'the treatment "{self.name}" moves people along "{trname}", which "{dis.name}" does not have. Its transitions are {sc.strjoin(graph.transitions.keys())}.')
            tr = graph.transitions[trname]
            if len(tr.dest) != 1 or not tr.people:
                hint = f' "{trname}" has per_strain=, so trigger it by the delivery instead, e.g. when="tx.given" for a delivery named "tx" (as agents).' if getattr(tr, 'per_strain', False) else ''
                raise ValueError(f'the treatment "{self.name}" moves people along "{trname}" ({tr._arrow}), which has to go from states of people to one state of people.{hint}')
            out.append(sc.obj(dis=dis.name, tr=tr, dst=tr.dest[0], srcs=[s for s in tr.source if s.people], eff=eff))
        for i,a in enumerate(out): # Each person treated moves along at most one transition of each disease
            for b in out[i+1:]:
                both = [s.name for s in a.srcs if a.dis == b.dis and s in b.srcs]
                if both:
                    raise ValueError(f'the treatment "{self.name}" moves people in {sc.strjoin(both)} along both "{a.tr.name}" and "{b.tr.name}" of "{a.dis}"; '
                                                f'each person treated can move along only one transition of a disease, so give the sources of each once.')
        return out

    def recovery(self, dis):
        """
        How a cured person leaves: the transition whose flow counts them (or None), the state they go to, and the states they leave

        A cure takes people out of whichever infected state they are in (the states counted in prevalence, and those that
        people infected reach on the way to the state cured people go to), never only the sources of one transition (a cure
        by transition moves people along transitions, from their own sources).
        """
        graph = dis.graph
        infected = [s for s in graph.infected if s.people]
        options = {name:tr for name,tr in graph.transitions.items() if tr.people and not tr._outflow and not tr.contact and len(tr.dest) == 1
                   and any(s in infected for s in tr.source) and tr.dest[0] not in infected}
        dsts = {id(t.dest[0]):t.dest[0] for t in options.values()}
        if len(dsts) != 1:
            reached = [d for t in graph.transitions.values() if t.people and any(s in infected for s in t.source or []) for d in t.dest or [] if d.people and d not in infected] # Where infected people go, by any transition
            ends = [d for d in reached if d is not graph.default_state and not any(t.people and any(s is d for s in t.source or []) for t in graph.transitions.values())] # Where they stay, e.g. R
            example = next((d for d in dsts.values() if d is graph.default_state), None)
            example = example if example is not None else next(iter(ends + reached), graph.default_state)
            srcs = ' + '.join(s.name for s in infected) or 'I'
            raise sc.KeyNotFoundError(f'the treatment "{self.name}" cures, so it needs the state that cured people of "{dis.name}" go to, and its recoveries lead to {"none" if not dsts else "several: " + sc.strjoin(s.name for s in dsts.values())} ({sc.strjoin(options.keys()) or "no transition"}).\n'
                                   f'     Say what it moves people along with moves= (or as the key of cure=): a transition (e.g. moves={dis.name}.{next(iter(options), "recovery")}), or a move written with the states (e.g. moves={srcs} >> {example.name}); or give efficacy as a dict for a treatment that changes rates without curing.')
        dst = list(dsts.values())[0]
        into = [t for t in options.values() if t.dest[0] is dst and getattr(t, '_who_now', None) is None] # The flow that counts the cured: the one recovery into that state, if there is one, and if it is for everyone (not, say, only men)
        tr = into[0] if len(into) == 1 else None

        # The states cured people leave: the infected ones, and those that people reach from them on the way to the state they are cured to
        links = {id(s):[d for t in graph.transitions.values() if t.people and any(src is s for src in t.source or []) for d in t.dest or [] if d.people] for s in graph.people_states}
        reach = lambda start, stop: _reach(start, links, stop)
        contact = [s for t in graph.transmissions for s in t.source or []]
        onward = reach(infected, [dst] + contact)
        srcs = [s for s in graph.people_states if (id(s) in onward and s is not dst and id(dst) in reach([s], contact)) or any(s is i for i in infected)]
        srcs = [s for s in srcs if s is not dst]
        if isinstance(self.cure, dict): # By state: exactly the states named are cured
            named = []
            for name in self.cure:
                state = graph.states.get(name)
                if state is None or not state.people:
                    raise sc.KeyNotFoundError(f'the treatment "{self.name}" has a cure for "{name}", which is not a state of people or a transition of "{dis.name}". Its states are {sc.strjoin(k for k,v in graph.states.items() if v.people)}, and its transitions {sc.strjoin(graph.transitions.keys())}.')
                if state is not dst:
                    named.append(state)
            srcs = named
        self.cure_note = f'from {sc.strjoin(s.name for s in srcs)} to {dst.name}' + (f' (counted in {tr.name})' if tr is not None else '')
        return tr, dst, srcs

    def describe(self):
        if self.moves is not None:
            name = lambda tr: tr if isinstance(tr, str) else f'{" + ".join(st.name for st in tr.source)} >> {tr.dest[0].name}' if self.is_arrow(tr) else f'{self.edge_disease(tr)}.{tr.name}' if self.edge_disease(tr) else tr.name
            moves = sc.strjoin([f'{name(tr)} (probability {eff})' for tr,eff in self.moves.items()])
            out = f'{self.name}: treatment that moves people along {moves}'
            return (super().describe() + '; ' + out.split(': ', 1)[1]) if self.holds else out
        prob = sc.strjoin(f'{k} {ss.internals.expressions.value_str(v)}' for k,v in self.cure.items()) if isinstance(self.cure, dict) else f'with probability {self.cure}'
        cures = f'cures {prob}' + (f', {self.cure_note}' if self.cure_note else '') if self.cure is not None else ''
        if self.holds:
            return super().describe() + (f'; {cures}' if cures else '')
        return f'{self.name}: treatment that {cures}'


def coded_states(dis):
    """ The states of a disease written as code, by name: its boolean states that are results (`ss.BoolState`), e.g. `cin` """
    return {arr.name:arr for arr in dis.state_list if isinstance(arr, ss.BoolState)}


class Diagnostic(Product):
    """
    A diagnostic test: what `ss.screen()` delivers

    A test gives each person one of its results: by default `positive` or `negative`, from `sensitivity` and
    `specificity`; or one of `outcomes=`, each with its probability given the state a person is in. Each outcome is a
    result of each delivery of it, and an event (`screening.positive` for one delivery, `hiv_rdt.positive` for any
    delivery of the product), which triggers the steps that follow.

    Note: CRN safe as agents.

    Args:
        sensitivity (float/dict): the probability that someone with the condition tests positive; a dict gives one for each state (each a number or an `ss.by`),
            and the test then detects being in those states. The states can be of several diseases (`{hpv16.I: 0.9, 'hpv18.CIN': 0.95}`), and the boolean
            states of a disease written as code (`'hpv16.cin'`); delivered with `disease=[...]`, a state with no disease (`'cin'`) is that state of each
        specificity (float): the probability that someone without it tests negative
        outcomes (dict): instead of sensitivity and specificity, the outcomes in order of severity, most severe first, each with its
            probability for people in each state (a dict by state, of any disease, as for `sensitivity`; a number is for those with what
            `detects=` says); the last is `None`, everyone the others do not take. A key `None` in a result's dict is for people in
            none of the states keyed in any result (of any disease the test is keyed by), e.g. a false positive: it is counted once,
            whereas a result for a state (`susceptible=0.1`) is one for each disease. For someone in states of several diseases, there is a
            result for each disease, and the most severe of them is theirs (for a positive and a negative result, each disease is detected independently)
        result_delay (dur/dict): the time from the test to its result (agents only); a dict gives one for each outcome. (The delay of a delivery's `when=ss.on(event, delay=...)` is the time from its trigger to the test.)
        detects (Cond/func): the condition the test detects (default: being in an infected state of the disease)
        cost (float): the cost of each delivery
        name (str): the name; if not given, taken from the variable the test is assigned to
        label (str): the label, for plots and printing
        kwargs (dict): passed to `ss.Product`

    Examples:
        ```python
        pcr = ss.Diagnostic(sensitivity=0.9, specificity=0.98, cost=4.00, result_delay=ss.days(2))
        xpert = ss.Diagnostic(sensitivity=dict(symptomatic=0.91, asymptomatic=ss.by(age=[0.73, 0.78]))) # By state, and by age group within a state
        hpv_dna = ss.Diagnostic(sensitivity={hpv16.I: 0.9, hpv16.CIN: 0.95, hpv18.I: 0.9}, specificity=0.97) # Across diseases
        cytology = ss.Diagnostic(outcomes=dict(high_grade=dict(cin=0.9, cancer=1.0), ascus={'cin': 0.1, None: 0.1}, normal=None)) # ASCUS for 10% of people with neither CIN nor cancer
        ```
    """
    compartmental = True
    waning = None
    doses = None
    outcomes = None # Declared here, since outcome_names() reads it during __init__() (see ss.products.EventSource)

    def __init__(self, sensitivity=1.0, specificity=1.0, outcomes=None, result_delay=None, detects=None, cost=None, name=None, label=None, **kwargs):
        super().__init__(name=name, label=label, **kwargs)
        if outcomes is not None:
            names = list(outcomes)
            if len(names) < 2 or outcomes[names[-1]] is not None or any(v is None for v in list(outcomes.values())[:-1]):
                errormsg = f'outcomes= is a dict of the outcomes, most severe first, with the probability of each for people in each state; the last is None, everyone the others do not take, e.g. dict(abnormal={{"cin": 0.8}}, normal=None), not {outcomes}'
                raise ValueError(errormsg)
            bad = [k for k in names if k in ['ever', 'n_times', 'since', 'event']]
            if bad:
                errormsg = f'outcomes= of a test cannot be called {sc.strjoin(bad)}, which is how an event\'s memory is read'
                raise ValueError(errormsg)
            clash = [k for k in names if k in ['positive', 'negative']]
            if clash:
                errormsg = f'outcomes= of a test cannot be called {sc.strjoin(clash)}: every test has the outcomes positive (any but the last) and negative (the last); name the others otherwise, e.g. abnormal and normal'
                raise ValueError(errormsg)
            if sensitivity != 1.0 or specificity != 1.0:
                errormsg = 'sensitivity= and specificity= are another way of giving outcomes=: give one or the other'
                raise ValueError(errormsg)
        self.sensitivity = sensitivity
        self.specificity = specificity
        self.outcomes = outcomes
        self.result_delay = result_delay
        self.detects = None if detects is None else ss.internals.conditions.as_cond(detects)
        self.cost = cost
        self.disease = None
        return

    def key_by(self, mods):
        """ Each disease's states: a value for its infected (or for detects=) becomes one for the infected of each, and one by state, for that state of each that has it; a person's result is the worst over the diseases """
        if self.detects is not None:
            return
        states = lambda mod: mod.graph.states if mod.graph is not None else coded_states(mod) # Declared, or written as code
        infected = lambda mod: [st.name for st in mod.graph.infected if st.people] if mod.graph is not None else ['infected']
        def expand(vals):
            if not isinstance(vals, dict): # For the infected
                return {f'{mod.name}.{name}':vals for mod in mods for name in infected(mod)}
            bare = {k:v for k,v in vals.items() if k is not None and self.key_ref(k)[0] is None}
            keyed = {k:v for k,v in vals.items() if k not in bare} # By disease already (None is people in none of the states)
            return keyed | {f'{mod.name}.{k}':v for k,v in bare.items() for mod in mods if k in states(mod)}
        if self.outcomes is not None:
            self.outcomes = {k:(None if v is None else expand(v)) for k,v in self.outcomes.items()}
        else:
            self.sensitivity = expand(self.sensitivity)
        return

    def outcome_names(self):
        results = self.outcomes
        return ['positive', 'negative'] if results is None else list(results) + ['positive', 'negative'] # With several results, positive is any but the last, and negative the last

    @property
    def result_names(self):
        """ The names of its results from the least severe to the most (the order of `tails()`): for a positive and a negative result, negative first """
        results = self.outcomes
        return ['negative', 'positive'] if results is None else list(results)[::-1]

    def tables(self):
        """ The probability of each result but the least severe, from the next to the most severe, as {key: value}: a key is a state, None (people in none of the states), or 'detects' (people with what `detects=` says) """
        if self.outcomes is not None:
            return [dict(v) if isinstance(v, dict) else {'detects':v} for v in list(self.outcomes.values())[-2::-1]]
        sens = self.sensitivity
        rest = {None:1 - self.specificity} if sc.isnumber(self.specificity) else {None:self.specificity} # A specificity that is not a number is worked out when it is used: see tails()
        return [(dict(sens) if isinstance(sens, dict) else {'detects':sens}) | rest]

    @property
    def tabulated(self):
        """ A test has no step of its own (its deliveries give it), so it does not stop a whole run in the kernels """
        return not isinstance(self.sim.solver, ss.solvers.abm)

    def agent_reasons(self, sim):
        out = super().agent_reasons(sim)
        detects = self.detects
        if ss.interventions.takes_uids(detects):
            out.append(f'what the test "{self.name}" detects is a function of uids')
        if self.result_delay is not None:
            out.append(f'the results of the test "{self.name}" come after a delay, which only agents wait for')
        return out

    @staticmethod
    def key_ref(key):
        """ A key of a dict by state, as (disease name, or None for the delivery's; state name): a declared state, a state of a disease written as code (`hpv16.cin`, an `ss.BoolArr`), or text (`'hpv16.cin'`) """
        if isinstance(key, ss.State):
            return ss.internals.conditions.modname(key.module), key.name
        if isinstance(key, ss.Arr):
            return ss.internals.conditions.modname(getattr(key, 'mod', None)), key.name
        mod, _, name = key.rpartition('.')
        return mod or None, name

    def state_keys(self):
        """ The states it is keyed by, as given """
        return list(dict.fromkeys(key for table in self.tables() for key in table if key not in [None, 'detects']))

    @property
    def diseases(self):
        """ The names of the diseases whose states it is keyed by """
        return list(dict.fromkeys(mod for mod,_ in self.refs()))

    def refs(self):
        """ The states of named diseases it is keyed by, as (disease, state), for tracking diseases jointly (see `ss.solvers.JointStates`) """
        return [ref for key in self.state_keys() if (ref := self.key_ref(key))[0] is not None]

    def layout(self, sim, home):
        """
        The probability of each result but the least severe, as rows that each hold for some people: grouped by disease, whose
        states are exclusive, as {disease: [(state, [values])]} (and 'detects': [(None, [values])]); and the values for
        people in none of them. A state with no disease is one of `home`
        """
        tables = self.tables()
        groups = {}
        for key in self.state_keys() + ['detects']*any('detects' in t for t in tables):
            if key == 'detects':
                name, state = 'detects', None
            else:
                name, state = self.key_ref(key)
                name = name or home
                if name not in sim.diseases:
                    raise sc.KeyNotFoundError(f'the test "{self.name}" has a {"sensitivity" if self.outcomes is None else "result"} for "{name}.{state}", but "{name}" is not a disease in the sim; its diseases are {sc.strjoin(sim.diseases.keys())}.')
                coded = ss.solvers.deliveries.coded_disease(sim, name)
                states = coded_states(coded) if coded is not None else sim._declared_module(name).graph.states # Written as code: its boolean states
                if state not in states:
                    raise sc.KeyNotFoundError(f'the test "{self.name}" has a {"sensitivity" if self.outcomes is None else "result"} for "{state}", which is not a state of "{name}". Its states are {sc.strjoin(states.keys())}.')
            vals = [t.get(key, 0.0) for t in tables]
            if all(sc.isnumber(v) for v in vals) and (sum(vals) > 1 + 1e-9 or min(vals) < 0):
                errormsg = f'The results of the test "{self.name}" for {name if state is None else name + "." + state} have probabilities {vals}, which have to be between 0 and 1 and sum to at most 1'
                raise ValueError(errormsg)
            groups.setdefault(name, []).append((state, vals))
        rest = [t.get(None, 0.0) for t in tables]
        return groups, rest

    def tails(self, selector, home, infected, together=None):
        """
        The probability that each person's result is each one or a more severe one, for each but the least severe (so for a
        positive and a negative result, the probability of a positive one). For each disease, from the state they are in;
        combined over diseases as the worst result (P(worst ≥ k) = 1 − ∏(1 − P_d(≥ k)))

        Args:
            selector (`ss.internals.conditions.Selector`): the selector of the delivery's disease
            home (str): the delivery's disease, for states given without one
            infected (func): returns the infected states of `home`, which a test with no `detects=` detects
            together (list): the names of diseases written as code that a delivery gives it for (`disease=[...]`), which are tested together (see `test_together()`)
        """
        sim = selector.sim
        groups, rest = self.layout(sim, home)
        groups = self.test_together(groups, together)
        none = 1.0
        combined = [1.0]*len(rest) # The probability of no result this severe or more, from any disease
        for name,rows in groups.items():
            inside = 0.0
            tail = [0.0]*len(rest)
            coded = isinstance(name, str) and name != 'detects' and ss.solvers.deliveries.coded_disease(sim, name) is not None
            if coded: # A disease written as code, whose states need not be exclusive (e.g. infected and cin): each person in the most severe state they are in
                rows = sorted(rows, key=lambda row: self.severity(row[1]), reverse=True)
            for state,vals in rows:
                if isinstance(name, tuple): # Diseases tested together: the people in the state in any of them, unless in a more severe one (see test_together())
                    sel = np.maximum.reduce([selector.select(ss.internals.conditions.Cond('state', m, state))*1.0 for m in name])*(1 - inside)
                elif coded:
                    sel = selector.select(ss.internals.conditions.Cond('state', name, state))*(1 - inside)
                elif name != 'detects':
                    sel = selector.select(ss.internals.conditions.Cond('state', name, state))
                elif self.detects is not None:
                    sel = selector.select(self.detects)
                else:
                    sel = selector.in_states(infected())*selector.everyone()
                sel = sel*1.0
                inside = inside + sel
                vals = [selector.per_person(v) for v in vals]
                for k in range(len(rest)):
                    tail[k] = tail[k] + sel*sum(vals[k:])
            none = none*(1 - inside)
            combined = [c*(1 - t) for c,t in zip(combined, tail)]
        rest = [1 - selector.per_person(self.specificity) if v is self.specificity else selector.per_person(v) for v in rest]
        return [1 - c + none*sum(rest[k:]) for k,c in enumerate(combined)]

    @staticmethod
    def severity(vals):
        """ How severe the results of a row are, for ordering: the probability of each result or a more severe one, summed """
        return sum(sum(v for v in vals[k:] if sc.isnumber(v)) for k in range(len(vals)))

    @staticmethod
    def test_together(groups, together=None):
        """
        Diseases written as code that one delivery gives the test for (`together`, e.g. HPVsim's genotypes), given the same values by
        state (a test keyed by a state's name, e.g. `{'CIN': 0.9}`), are one group, keyed by their names: a person is tested once, in the state
        that gives the most severe results (a woman with CIN of one genotype and susceptible to the others is tested as with CIN), rather than
        once for each disease
        """
        names = [n for n in together or [] if n in groups]
        if len(names) < 2:
            return groups
        rows = [[(state, [repr(v) for v in vals]) for state,vals in groups[n]] for n in names]
        if any(r != rows[0] for r in rows[1:]): # Values of their own for some diseases: each is tested on its own
            return groups
        out = dict(groups)
        merged = sorted(out[names[0]], key=lambda row: Diagnostic.severity(row[1]), reverse=True) # The most severe first
        for n in names:
            del out[n]
        out[tuple(names)] = merged
        return out

    def delays(self):
        """ The delay of each result, from the least severe to the most (None for none) """
        names = self.result_names
        if isinstance(self.result_delay, dict):
            unknown = [k for k in self.result_delay if k not in names]
            if unknown:
                errormsg = f'The test "{self.name}" has a delay for {sc.strjoin(unknown)}, which is not one of its results ({sc.strjoin(names)})'
                raise ValueError(errormsg)
            return [self.result_delay.get(k) for k in names]
        return [self.result_delay]*len(names)

    def describe(self):
        label = lambda key: '.'.join(n for n in self.key_ref(key) if n)
        delay = '' if self.result_delay is None else f', result after {self.result_delay!r}'
        if self.outcomes is not None:
            return f'{self.name}: test with results {sc.strjoin(self.outcome_names())}, by {sc.strjoin(label(k) for k in self.state_keys()) or "what it detects"}{delay}'
        detects = sc.strjoin(label(k) for k in self.sensitivity) if isinstance(self.sensitivity, dict) else 'infection' if self.detects is None else self.detects
        return f'{self.name}: test for {detects} (sensitivity {self.sensitivity}, specificity {self.specificity}{delay})'
