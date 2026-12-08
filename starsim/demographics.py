"""
Births, deaths, migration, and pregnancy

These exist so that the population can change during a run. Births and deaths are given with
`ss.birth()` and `ss.death()`, which declare them for the whole population and take every kind
of rate: a number, a typed rate, a time series, a table, or a place by name. `ss.Births` and
`ss.Deaths` are the same births and deaths written as code: `ss.death()` makes an `ss.Deaths` for
death rates by year, sex, and age, which need agents, and both are there to subclass. `ss.Pregnancy`
is declared, so that conception and delivery are transitions that other modules can modify or
respond to.

Used with: agents and compartments; declared and coded modules
"""
# Authorship: written by humans, heavily rewritten by AI, reviewed by humans

import numpy as np
import starsim as ss
import sciris as sc
import pandas as pd

__all__ = ['Demographics', 'Births', 'Deaths', 'preterm', 'Pregnancy'] # The public names, shown in the API reference; the rest are helpers

ss_float = ss.dtypes.float
_ = None # For function signatures


def rate_size(rates):
    """
    The typical size of rates of births, deaths, fertility, or migration, per year: the value of one rate (a typed rate per
    year, e.g. 0.03 for `ss.peryear(0.03)`), or the median of several (a time series or a table), which a few large rates
    (e.g. deaths at the oldest ages) don't sway; None if there are none to read (e.g. a function). Used only to warn about
    rates that look too large to be per person (see `rate_per_of()`).

    Args:
        rates (number/rate/timeseries/series/dataframe): the rates
    """
    if isinstance(rates, ss.timeseries):
        sizes = [rate_size(v) for v in rates.values]
        sizes = [v for v in sizes if v is not None]
        return float(np.median(sizes)) if sizes else None
    raw = getattr(rates, 'raw', rates)
    if isinstance(raw, ss.Rate):
        vals = raw.to('year').value if raw.unit is not None else raw.value
    elif isinstance(rates, (pd.Series, pd.DataFrame)):
        vals = rates.select_dtypes('number').to_numpy(dtype=float) if isinstance(rates, pd.DataFrame) else rates.to_numpy(dtype=float)
    elif sc.isnumber(rates) or isinstance(rates, (list, np.ndarray)):
        vals = rates
    else:
        return None
    vals = np.abs(np.asarray(vals, dtype=float))
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if vals.size else None


def per_year(rate):
    """ A crude rate of births or deaths as a number per year: a bare number is per year, and a typed rate is converted """
    if isinstance(rate, ss.Rate):
        return rate.value if type(rate) is ss.peryear else rate.to('year').value # The usual case, without making a new rate each step
    return rate


def check_rate_per(per, name):
    """ Check `rate_per` as given: None (per person), or the number of people the rates are per, e.g. 1000; returns it

    Args:
        per (float): `rate_per` as given
        name (str): what the rates are, for the error (e.g. "birth_rate of ss.Births")
    """
    if per is not None and (not sc.isnumber(per) or per < 1):
        errormsg = f'rate_per is the number of people the {name} is per, e.g. 1000 for per 1,000 or 1 for per person, not {per!r}'
        raise ValueError(errormsg)
    return per


def named_rate_per(per, known, what):
    """ How many people the data that a place name loads are per, which is known (e.g. 1000 for the UN's crude birth rates); a different `rate_per` given with them is an error

    Args:
        per (float): `rate_per` as given
        known (float): how many people the data are per
        what (str): what the data are, for the error
    """
    if per is not None and per != known:
        errormsg = f'{what} are per {"person" if known == 1 else f"{known:n} people"}, which Starsim knows, so rate_per={per!r} would misread them; leave rate_per out'
        raise ValueError(errormsg)
    return known


def rate_per_of(per, rates, name):
    """
    How many people the rates of `ss.Births`, `ss.Deaths`, `ss.Pregnancy`, `ss.birth()`, `ss.death()`, or
    `ss.migration()` are per: `rate_per` as given, or else 1 (per person). The unit is never guessed from the size of
    the rates. But rates of births, deaths, conceptions, and migration are well below 1 per person per year, so if
    `rate_per` is not given and the rates are above 1 per year (the median, for a table or time series), this raises,
    since they are almost certainly per 1,000 people (which would otherwise kill or make a thousand times too many): give
    `rate_per=1000` if they are per 1,000 people, or `rate_per=1` if per person is meant.

    Data that a place name loads are not read by this: the module says how many people they are per (the UN's crude
    rates and fertility rates are per 1,000, and its death rates by age, `mx`, per person).

    Args:
        per (float): `rate_per` as given: None for per person (checked), 1000 for per 1,000, 1 for per person
        rates (number/rate/timeseries/dataframe): the rates, or rate data, to check
        name (str): what the rates are, for the error (e.g. "birth_rate of ss.Births")
    """
    check_rate_per(per, name)
    if per is not None:
        return per
    size = rate_size(rates)
    if size is not None and size > 1:
        many = not (sc.isnumber(rates) or isinstance(getattr(rates, 'raw', rates), ss.Rate))
        unit = getattr(getattr(rates, 'raw', rates), 'base', None) # E.g. per day, as a bare number is with unit='day'
        hint = 'If it is per 1,000 people, give rate_per=1000; if per person is meant, give rate_per=1.'
        if unit not in [None, 'years']:
            hint += f' It is a rate per {unit[:-1]} (a bare number is in the unit= of the sim): if it is per year, give a typed rate, ss.peryear(...).'
        errormsg = f'The {name} is {size:.4g} per person per year{" (the median)" if many else ""}, more than 1, which is far too high for a rate per person. {hint}'
        raise ValueError(errormsg)
    return 1


def bare_rate(rate, name, rate_per=None):
    """
    A crude rate of births or deaths of everyone (`ss.birth()`, `ss.death()`), as a typed rate per person: a bare number
    is a rate per year, and the rate is per `rate_per` people (by default 1, per person, with a warning if it is above
    1 per year: see `rate_per_of()`). A time series is read value by value. Anything else (e.g. a function) is returned
    as it is.

    Returns the rate, per person, and a note saying how a bare number was read (else None), which is said with
    `say_bare()` once the module is in a sim

    Args:
        rate (any): the rate as given
        name (str): what it is, for the note and the warning (e.g. "rate of ss.birth()")
        rate_per (float): how many people the rate is per: None (per person), 1000, or 1

    Examples:
        ```python
        rate, note = ss.demographics.bare_rate(0.03, 'rate') # ss.peryear(0.03): 30 per 1,000 people per year
        rate, note = ss.demographics.bare_rate(30, 'rate', rate_per=1000) # The same
        rate, note = ss.demographics.bare_rate(ss.timeseries({2000: 0.04, 2030: 0.02}), 'rate') # ss.peryear(0.04) falling to ss.peryear(0.02)
        ```
    """
    series = isinstance(rate, ss.timeseries) and len(rate.values)
    if series and not all(sc.isnumber(v) or isinstance(v, ss.Rate) for v in rate.values):
        return rate, None
    if not (series or sc.isnumber(rate) or isinstance(rate, ss.Rate)):
        return rate, None
    per = rate_per_of(rate_per, rate, name)
    def per_person(v):
        return ss.peryear(v/per) if sc.isnumber(v) else v/per if per != 1 else v
    if series:
        out = ss.timeseries(rate.times, [per_person(v) for v in rate.values], interpolation=rate.interpolation, period=rate.period)
    else:
        out = per_person(rate)
    if not (sc.isnumber(rate) or series and any(sc.isnumber(v) for v in rate.values)):
        return out, None
    what = f'the values of the {name} are' if series else f'the {name}, {rate:n}, is'
    return out, f'{what} a bare number, so taken as per {"person" if per == 1 else f"{per:n} people"} per year'


def say_bare(note, sim):
    """ Say the note from `bare_rate()`, if any: kept in `sim.notes`, and printed at `verbose=2` """
    unit = sim.pars.unit
    if note is not None and unit is not None and unit.removesuffix('s') != 'year': # In the unit given instead (see ss.solvers.build.bare_units())
        note = note.removesuffix(' per year') + f' per {unit.removesuffix("s")}, the unit given'
    if note is not None:
        ss.note(note, sim=sim, verbose=None if sim.pars.verbose >= 2 else 0)
    return


def data_columns(defaults, columns=None, sex_keys=None):
    """
    Which columns of a table of rates are which, for `ss.utils.standardize_data()`: the defaults, updated by `columns=`
    of `ss.Births`, `ss.Deaths`, or `ss.Pregnancy`

    Args:
        defaults (dict): the column of each standard key (`year`, `age`, `sex`, `value`)
        columns (dict): the columns given, which replace the defaults of the same keys; `sex_keys` in it is the data's label of each sex
        sex_keys (dict): the default labels of the sexes, if the table has a sex column
    """
    columns = dict(columns or {})
    given_sex = columns.pop('sex_keys', None)
    out = sc.obj(data_cols=sc.mergedicts(defaults, columns))
    if sex_keys is not None or given_sex is not None:
        out.sex_keys = sc.ifelse(given_sex, sex_keys)
    return out


def period_year(years, year):
    """
    The year of the data that applies at `year`: the latest at or before it, as `ss.timeseries` holds each value until the next

    Rates labeled by the start of their period (e.g. the UN's "2010" for 2010 to 2014) apply from that year until the next
    label. Before the first label, the first applies.

    Args:
        years (array): the years of the data (may repeat, e.g. once per sex)
        year (float): the year now
    """
    years = np.unique(years)
    return years[max(np.searchsorted(years, year + 1e-9, side='right') - 1, 0)] # A small tolerance, so a step starting on a label uses it


def rate_rows(data):
    """
    Rates by year (or year and sex), and by age, as NumPy, so that no step reads a dataframe

    Returns a dict of the rows (a number, or an array by age) by the index of each row, e.g. (2010, 'f'), the
    years, and the ages (the columns, if any); None if the rates are not a dataframe or series
    """
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        return None
    years = np.unique(data.index.get_level_values('year') if 'year' in data.index.names else data.index)
    ages = data.columns.to_numpy(dtype=float) if isinstance(data, pd.DataFrame) else None
    return dict(zip(data.index, data.to_numpy(dtype=float))), years, ages


def yearly_rows(found):
    """ Rates from `rate_rows()` that are estimates for single years some years apart (a named place's UN rates, every ten years), as a row for each year between, linearly interpolated, so none is held for a decade """
    if found is None:
        return None
    rows, years, ages = found
    labels = np.unique(years)
    keys = {key[1:] if isinstance(key, tuple) else () for key in rows} # e.g. ('f',) and ('m',) by sex, or () with none
    out = {}
    for rest in keys:
        get = lambda y: rows[(y, *rest) if rest else y]
        for a,b in zip(labels[:-1], labels[1:]):
            for y in range(int(a), int(b)):
                w = (y - a)/(b - a)
                out[(y, *rest) if rest else y] = (1 - w)*np.asarray(get(a)) + w*np.asarray(get(b))
        out[(labels[-1], *rest) if rest else labels[-1]] = np.asarray(get(labels[-1]))
    new_years = np.unique([key[0] if isinstance(key, tuple) else key for key in out])
    return out, new_years, ages


def note_sparse(found, run_years, sim, name):
    """ A note when rates by year from `rate_rows()` that apply during the run (`run_years`) are further apart than 5 years: each holds until the next label (see `period_year()`), which is right for data by period (the UN's 5-year labels) but not for estimates for single years """
    if found is None:
        return
    labels = found[1]
    gaps = np.diff(labels)
    used = (labels[1:] > run_years[0]) & (labels[:-1] < run_years[-1]) # The gaps that the run's years fall in
    if used.any() and gaps[used].max() > 5:
        i = np.flatnonzero(used)[np.argmax(gaps[used])]
        ss.note(f'the {name} by year are up to {gaps[i]:n} years apart during the run, and each holds until the next label (the rate for {labels[i]:n} applies until {labels[i+1]:n}); '
                f'if they are estimates for single years rather than periods, give a row for each year (e.g. interpolated)', sim=sim)
    return


def birth_series(rate, columns=None, rate_per=None):
    """
    Crude birth rates by year, as `ss.birth()` takes them: a place by name (its UN rates, per 1,000, linearly interpolated
    to each year, as `ss.Births` reads them) or a table (columns `Year` and `CBR`, or those `columns=` names), as an
    `ss.timeseries` whose rates each hold until the next year given; returns it and how many people the rates are per

    Args:
        rate (str/dataframe/series): the place, or the table
        columns (dict): the table's column for each standard key, where they differ from the defaults (`year='Year'`, which may also be `Time`, and `value='CBR'`)
        rate_per (float): how many people the rates are per, as given
    """
    metadata = data_columns(dict(year='Year', value='CBR'), columns)
    named = isinstance(rate, str)
    if named:
        rate_per = named_rate_per(rate_per, 1000, 'the UN crude birth rates of a place')
        rate = ss.data.rates(rate, 'births')
    data = ss.utils.standardize_data(data=rate, metadata=metadata).xs(0, level='age')
    rows, years, _ = yearly_rows(rate_rows(data)) if named else rate_rows(data)
    return ss.timeseries({float(y):float(rows[y]) for y in years}), rate_per


class Demographics(ss.Module):
    """
    Base class for demographic modules.

    A demographic module typically handles births/deaths/migration and takes
    place at the start of the timestep, before networks are updated and before
    any disease modules are executed. See `ss.Births`, `ss.Deaths`, and
    `ss.Pregnancy` for built-in implementations. Demographic modules modify
    the `ss.People` population and can interact with `ss.Network` objects
    (e.g. to add newborns to contact networks).
    """
    sets_unit = False # Its typed defaults (e.g. rates per year) do not set the unit of the model's bare numbers: see ss.solvers.build.init_unit()


class Flows(Demographics):
    """
    Births, deaths, and migration declared for the whole population, as `ss.Sim(demographics=[ss.birth(...), ss.death(...)])` gives them

    Every declared disease's people are born and die by them, once, under every solver: they become
    transitions of the first declared disease (or the first with the state that births name), whose
    people are everyone's, since as agents the diseases share the people, and in a compartmental run
    with several declared diseases, their states are tracked jointly (see `ss.solvers.build.init_flows()`).
    With no declared disease, the sim adds one of everyone alive to hold them (`ss.SimPars.population()`), so
    they are a declared model like any other. This class is not usually used directly.

    Note: CRN safe as agents.

    Args:
        transitions (list): births (`ss.birth()`), deaths of everyone (`ss.death()` with no state), and migration (`ss.immigration()`, `ss.emigration()` with no state)
    """
    compartmental = True
    tabulated = True # Its step does nothing, so a compartmental run need not be taken a step at a time for it (see ss.Sim.describe())

    def __init__(self, transitions, **kwargs):
        super().__init__(**kwargs)
        for tr in transitions:
            if not (tr._inflow or getattr(tr, 'every_state', False)):
                errormsg = f'demographics= takes births, deaths, and migration of everyone; "{tr._arrow}" is a transition of some people, so it goes in the disease, e.g. ss.Disease(..., deaths=ss.death(I, rate=...))'
                raise ValueError(errormsg)
        self.transitions = list(transitions)
        return

    def init_pre(self, sim):
        """ Note any rates given as bare numbers

        Args:
            sim (Sim): the sim being initialized
        """
        super().init_pre(sim)
        for tr in self.transitions:
            say_bare(getattr(tr, 'rate_note', None), sim) # Births and deaths given as bare numbers
        return

    def step(self):
        pass # The disease that holds the transitions runs them


def adds_agents(mod, sim):
    """ Why `ss.Births` and `ss.Deaths` (and their subclasses) need agents: they add and remove them, unless the class says it works on groups (`compartmental = True`); see `ss.Module.agent_reasons()` """
    return [] if getattr(mod, 'compartmental', None) else [f'"{mod.name}" ({type(mod).__name__}) adds and removes agents; ss.birth() and ss.death() in the disease are its compartmental form']


def crude_rate(mod, counts):
    """ A crude rate of a module's events (births or deaths), per 1,000 people per year: the events of each step, over the people alive at its start; None if the sim does not record the number alive """
    if 'alive' not in mod.sim.results:
        return None
    n_alive = mod.sim.results.alive[mod.match_time_inds()]
    return sc.safedivide(counts, n_alive, default=0)*1000/mod.t.dt_year


class Births(Demographics):
    """
    Births at a crude birth rate, without modeling pregnancy, written as code: the module to subclass for births of your own (to give births, use `ss.birth()`, which takes the same rates and runs under every solver; for pregnancies, `ss.Pregnancy`)

    The birth rate can vary by year. The number of births in each step is the birth rate times the number of people alive;
    each newborn's parent (`people.parent`) is a woman of reproductive age (`min_age` to `max_age`).

    Note: CRN safe.

    Args:
        birth_rate (float/rate/timeseries/dataframe/str): the crude birth rate: a bare number (per year) or a typed rate, per person (e.g. `0.02`, or `ss.peryear(0.02)`, the default) unless `rate_per` says otherwise, or a time series of either; birth rate data (also per person unless `rate_per` says otherwise); or a place by name, for its UN rates (e.g. 'Kenya', per 1,000, which is known, so `rate_per` is not needed)
        rel_birth (float): constant used to scale all birth rates
        min_age (float): the youngest age of a mother (default 15)
        max_age (float): the age that mothers are younger than (default 50)
        rate_per (float): how many people the rates are per, e.g. 1000 for per 1,000; by default 1 (per person), with a warning if the rates are above 1 per year (see `ss.demographics.rate_per_of()`). The crude birth rate result (`cbr`) is per 1,000 people per year.
        columns (dict): if `birth_rate` is a table, its column for each standard key, where they differ from the defaults (`year='Year'`, which may also be `Time`, and `value='CBR'`), e.g. `columns=dict(value='rate')`
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        ss.Births(birth_rate=ss.peryear(0.035)) # 35 per 1,000 people per year
        ss.Births(birth_rate=0.035) # The same: a bare number is per year
        ss.Births(birth_rate=35, rate_per=1000) # The same, per 1,000
        ss.Births(birth_rate='Kenya') # Kenya's UN crude birth rates
        ```
    """
    def __init__(self, pars=None, birth_rate=_, rel_birth=_, min_age=_, max_age=_, rate_per=_, columns=None, **kwargs):
        self.named_data = isinstance(birth_rate, str) # A named place's UN rates, which are every ten years: see note_sparse()
        if self.named_data: # A named place: its UN crude birth rates, per 1,000
            birth_rate = ss.data.rates(birth_rate, 'births')
            rate_per = named_rate_per(rate_per, 1000, 'the UN crude birth rates of a place')
        super().__init__()
        self.define_pars(
            birth_rate = ss.peryear(0.02), # 20 per 1,000 people per year
            rel_birth = 1,
            min_age = 15, # The ages of the women who are the newborns' parents
            max_age = 50,
            rate_per = None,  # The number of people the rates are per, e.g. 1000; by default 1, per person (see ss.demographics.rate_per_of())
        )
        given = dict(birth_rate=birth_rate, rel_birth=rel_birth, min_age=min_age, max_age=max_age, rate_per=rate_per) # The rates as loaded, for a place by name
        self.update_pars(pars, **{k:v for k,v in given.items() if v is not None}, **kwargs)
        check_rate_per(self.pars.rate_per, 'birth_rate of ss.Births')

        # The columns of a table of rates. The year column may equivalently be labeled "Time" (as in UN data); see ss.utils.col_synonyms
        self.metadata = data_columns(dict(year='Year', value='CBR'), columns)
        self.load_rates() # Here, so that errors in the data show at once; again in init_pre(), for any change to the parameters since
        self.n_births_this_step = 0 # For results tracking
        self.dist = ss.bernoulli(p=0) # Per-agent birth draw (CRN path); set to the birth rate each step
        # Count-based birth draw, used only on the non-CRN fast path (ss.options.crn=False):
        # n_dist draws the number of births directly, parent_dist picks that many parents.
        self.n_dist = ss.poisson(mean=1.0)
        self.parent_dist = ss.randint(low=0, high=2)
        return

    agent_reasons = adds_agents

    def standardize_birth_data(self):
        """ Standardize/validate birth rates; see `ss.utils.standardize_data()` (a time series is read each step, as a rate is) """
        if isinstance(self.pars.birth_rate, ss.timeseries):
            return self.pars.birth_rate
        birth_rate = ss.utils.standardize_data(data=self.pars.birth_rate, metadata=self.metadata)
        if isinstance(birth_rate, (pd.Series, pd.DataFrame)):
            return birth_rate.xs(0,level='age')
        return birth_rate

    def load_rates(self):
        """ Read the birth rates from the parameters: a rate is read each step from `pars.birth_rate`; data (a table) as rows by year (`birth_rows`) """
        self.birth_rate_data = self.standardize_birth_data()
        self.birth_rows = rate_rows(self.birth_rate_data)
        if self.named_data: # Estimates for single years, every ten years: interpolated between them
            self.birth_rows = yearly_rows(self.birth_rows)
        return

    def init_pre(self, sim):
        """ Read the birth rates from the parameters, which may have changed since the module was made, and note if they are far apart in time

        Args:
            sim (Sim): the sim being initialized
        """
        super().init_pre(sim)
        self.load_rates()
        self.pars.rate_per = rate_per_of(self.pars.rate_per, self.pars.birth_rate if self.birth_rows is None else self.birth_rate_data, 'birth_rate of ss.Births')
        if not self.named_data:
            note_sparse(self.birth_rows, self.t.yearvec, sim, 'birth rates')
        return

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.FlowResult('birth', dtype=int,   scale=True,  label='New births'),
            ss.RatioResult('cbr',   dtype=float, scale=False, unit='year', label='Crude birth rate'),
        )
        return

    def get_births(self):
        """ The mothers of the step's births: the birth rate of this year, as a chance over the step, drawn among women of reproductive age so that there are as many births as at that rate for everyone """
        sim = self.sim
        p = self.pars

        if self.birth_rows is not None:
            rows, years, _ = self.birth_rows
            this_birth_rate = rows[period_year(years, sim.t.now('year'))]
        else: # A rate, or a time series of rates, read now
            this_birth_rate = per_year(p.birth_rate.at(sim.t.now('year'), sim) if isinstance(p.birth_rate, ss.timeseries) else p.birth_rate)
        this_birth_rate = this_birth_rate / p.rate_per * p.rel_birth
        scaled_birth_prob = np.asarray(this_birth_rate, dtype=float)*self.t.dt_year # The expected births per person over the step, as for ss.birth()

        # The rate is per person, but the parents are women of reproductive age: the same number of births, from them
        ppl = sim.people
        mothers = ss.solvers.numba.passes.women(ppl.auids, ppl.female.raw, ppl.age.raw, p.min_age, p.max_age).view(ss.uids)
        if not len(mothers):
            return ss.uids()

        if ss.options.crn:
            # CRN-safe path: scan every woman with a per-agent Bernoulli draw (reproducible across scenarios)
            self.dist.set(p=np.clip(scaled_birth_prob*ppl._n_agents_alive()/len(mothers), a_min=0, a_max=1)) # Update the distribution with the probabilities for this timestep
            birth_uids = self.dist.filter(mothers)
        else:
            # Fast non-CRN path: draw the number of births directly rather than scanning every
            # agent -- O(1) draws instead of O(n_alive) (see issue #404). Statistically equivalent
            # to the per-agent Bernoulli scan for the small per-step probabilities typical of birth
            # rates, but not CRN-safe across scenarios (which is inherent to ss.options.crn=False).
            birth_uids = self._get_births_count(float(np.squeeze(np.clip(scaled_birth_prob, a_min=0, a_max=1))), mothers)
        return birth_uids

    def _get_births_count(self, prob, mothers):
        """
        Non-CRN count-based birth draw

        Draws the number of new births from a Poisson distribution (mean = n_alive*prob,
        matching the expected count of the per-agent Bernoulli scan) and then samples that
        many parents uniformly from the women of reproductive age (`mothers`). Used only when
        `ss.options.crn` is False; see `get_births()`.
        """
        n_alive = self.sim.people._n_agents_alive()
        self.n_dist.set(mean=n_alive*prob)
        n_new = min(int(self.n_dist.rvs(1)[0]), len(mothers)) # Cannot have more births than mothers
        if n_new == 0:
            return ss.uids()
        self.parent_dist.set(high=len(mothers))
        idx = self.parent_dist.rvs(n_new) # Uniform indices into the mothers
        return ss.uids(mothers[idx])

    def step(self):
        new_uids = self.add_births()
        self.n_births_this_step = len(new_uids)
        return new_uids

    def add_births(self):
        """ Add the step's newborns to the population, each with their mother as `parent` """
        people = self.sim.people
        birth_uids = self.get_births()
        new_uids = people.grow(len(birth_uids), parent=birth_uids, age=0)
        people.born(new_uids)
        return new_uids

    def record_events(self):
        """ The births of the step (already counted) """
        self.results.birth[self.ti] = self.n_births_this_step
        return

    def finalize(self):
        """ The crude birth rate, per 1,000 people per year: the births of each step, over the people alive at its start """
        super().finalize()
        cbr = crude_rate(self, self.results.birth[:])
        if cbr is not None:
            self.results.cbr[:] = cbr
        return


def lifetable_rates(tables):
    """ Life tables (`ss.lifetable`), by year and sex (see `ss.Deaths(lifetable=)`), as a death rate per person for each age band of each: a table, and its columns """
    def by_sex(tables, year):
        if isinstance(tables, ss.lifetable):
            return [(year, None, tables)]
        if not isinstance(tables, dict) or not tables or not all(isinstance(t, ss.lifetable) for t in tables.values()):
            errormsg = f'lifetable= takes an ss.lifetable, a dict of one for each sex (dict(female=..., male=...)), or a dict of either for each year ({{2000: ..., 2010: ...}}), not {tables}'
            raise TypeError(errormsg)
        sexes = {str(k).lower()[0]:t for k,t in tables.items()}
        if sorted(sexes) != ['f', 'm']:
            errormsg = f'A life table for each sex is given for female and male, e.g. dict(female=..., male=...), not for {list(tables)}'
            raise ValueError(errormsg)
        return [(year, 'female' if k == 'f' else 'male', t) for k,t in sexes.items()]
    if isinstance(tables, dict) and tables and all(sc.isnumber(k) for k in tables):
        rows = [row for year,t in tables.items() for row in by_sex(t, year)]
    else:
        rows = by_sex(tables, None)
    if len({sex is None for _,sex,_ in rows}) > 1:
        errormsg = 'Give a life table for each sex in every year, or one for both sexes in every year'
        raise ValueError(errormsg)
    out = sc.ddict(list)
    for year,sex,table in rows:
        ages = table.edges[:-1]
        for key,vals in dict(year=[year]*len(ages), sex=[sex]*len(ages), age=ages, value=table.hazards(ages)).items():
            out[key] += list(vals)
    cols = {key:key for key in ['year', 'sex', 'age', 'value'] if not all(v is None for v in out[key])}
    return {key:out[key] for key in cols}, cols


class Deaths(Demographics):
    """
    Background deaths: deaths from causes other than the diseases modeled, written as code; `ss.death()` makes this module for death rates by year, sex, and age (a table, a place by name, or life tables by sex or year), and it is the module to subclass for deaths of your own (to give deaths, use `ss.death()`)

    Each agent's chance of dying in each step comes from `death_rate` and the length of the step. By default, this is
    `ss.peryear(0.01)` (10 per 1,000 people per year), so everyone faces about a 1% chance of death per year. For more
    realism, give rates that vary by year, sex, and age (a table, a life table, or a place by name, for its UN rates);
    `columns=` says which columns of a table are which.

    Note: CRN safe.

    Args:
        rel_death (float): constant used to scale all death rates
        death_rate (float/rate/timeseries/dict/dataframe/series/str): the death rate: a bare number (per year) or a typed rate, per person (e.g. `0.01`, or `ss.peryear(0.01)`, the default) unless `rate_per` says otherwise, or a time series of either; mortality data by year, sex, and age (also per person, as the UN's `mx` are, unless `rate_per` says otherwise); or a place by name, for its UN rates (e.g. 'Kenya')
        lifetable (`ss.lifetable`/dict): instead of `death_rate`, life tables (`ss.lifetable`): one, one for each sex (`dict(female=..., male=...)`), or one (or one for each sex) for each year from which it holds (`{2000: ..., 2010: ...}`); each is the death rate of each of its age bands, per person, so deaths follow the table of the year and each person's sex and age as time goes on (`ss.death(lifetable=)` instead draws each person's age at death once, from one table)
        rate_per (float): how many people the rates are per, e.g. 1000 for per 1,000; by default 1 (per person), with a warning if the rates are above 1 per year (see `ss.demographics.rate_per_of()`). The crude mortality rate result (`cmr`) is per 1,000 people per year.
        columns (dict): if `death_rate` is a table, its column for each standard key, where they differ from the defaults, those of UN data (`year='Time'`, `sex='Sex'`, `age='AgeGrpStart'`, `value='mx'`), e.g. `columns=dict(value='rate')`; and `sex_keys`, the data's label for each sex, if not `Female` and `Male` (e.g. `sex_keys=dict(F='f', M='m')`)
        pars (dict): the same parameters, as a dict
    """
    def __init__(self, pars=None, rel_death=_, death_rate=_, rate_per=_, columns=None, lifetable=None, **kwargs):
        self.named_data = isinstance(death_rate, str) # A named place's UN rates, which are every ten years: see note_sparse()
        if self.named_data: # A named place: its UN death rates by year, sex, and age, per person
            death_rate = ss.data.rates(death_rate, 'deaths')
            rate_per = named_rate_per(rate_per, 1, 'The UN death rates of a place')
        if lifetable is not None: # The death rate of each age band of each table, by year and sex, per person
            if death_rate is not _:
                errormsg = 'ss.Deaths() takes death_rate= or lifetable=, not both'
                raise ValueError(errormsg)
            death_rate, cols = lifetable_rates(lifetable)
            rate_per = named_rate_per(rate_per, 1, 'The death rates of a life table')
            defaults = cols
            sex_keys = dict(female='f', male='m')
        else: # The labels of UN data
            defaults = dict(year='Time', sex='Sex', age='AgeGrpStart', value='mx')
            sex_keys = {'Female':'f', 'Male':'m'}
        super().__init__()
        self.define_pars(
            rel_death = 1,
            death_rate = ss.peryear(0.01),  # Default = a fixed rate of 1%/year (10 per 1000), overwritten if data provided
            rate_per = None,  # The number of people the rates are per, e.g. 1000; by default 1, per person (see ss.demographics.rate_per_of())
        )
        given = dict(rel_death=rel_death, death_rate=death_rate, rate_per=rate_per) # The rates as loaded, for a place by name or a life table
        self.update_pars(pars, **{k:v for k,v in given.items() if v is not None}, **kwargs)
        check_rate_per(self.pars.rate_per, 'death_rate of ss.Deaths')
        self.metadata = data_columns(defaults, columns, sex_keys) # The columns of a table of rates
        self.load_rates() # Here, so that errors in the data show at once; again in init_pre(), for any change to the parameters since
        self._p_death = ss.bernoulli(p=0) # Set to the chances from make_p_death() each step
        self._p_death_born = ss.bernoulli(p=0) # The same for those born later in the step (see on_birth()), with a stream of its own so others' draws are unchanged
        self._stepped_ti = None # The last step this module chose who dies in
        self.n_deaths = 0 # For results tracking
        return

    agent_reasons = adds_agents

    def standardize_death_data(self):
        """ Standardize/validate death rates; see `ss.utils.standardize_data()` (a time series is read each step, as a rate is) """
        if isinstance(self.pars.death_rate, ss.timeseries):
            return self.pars.death_rate
        death_rate = ss.utils.standardize_data(data=self.pars.death_rate, metadata=self.metadata)
        if isinstance(death_rate, (pd.Series, pd.DataFrame)):
            death_rate = death_rate.unstack(level='age')
            if death_rate.isna().any(axis=None):
                errormsg = f'Death rate data has missing values; age bins must be consistent across all years. Data:\n{death_rate}'
                raise ValueError(errormsg)
        return death_rate

    def load_rates(self):
        """ Read the death rates from the parameters: a rate is read each step from `pars.death_rate`; data (a table) as rows by year (`death_rows`) """
        self.death_rate_data = self.standardize_death_data()
        self.death_rows = rate_rows(self.death_rate_data)
        if self.named_data: # Estimates for single years, every ten years: interpolated between them
            self.death_rows = yearly_rows(self.death_rows)
        return

    def make_p_death(self, uids=None):
        """ The chance that each agent alive (or each of `uids`) dies in this step: one number if it is the same for everyone, else one for each, by age, sex, and year """
        sim = self.sim
        drd = self.pars.death_rate if self.death_rows is None else self.death_rate_data # A rate is read from the parameters, so a change to them counts
        if isinstance(drd, ss.timeseries): # A time series of rates: the rate now
            drd = drd.at(sim.t.now('year'), sim)

        if sc.isnumber(drd): # A rate per year
            death_rate = drd / self.pars.rate_per * self.pars.rel_death
            if death_rate < 0:
                raise ValueError(f'A death rate must be >= 0, not {death_rate}; a negative rate is only net migration, ss.migration()')
        elif isinstance(drd, ss.Rate): # A typed rate (or probability per unit time), over the step
            return drd.to_prob(self.t.dt, scale=self.pars.rel_death / self.pars.rate_per)
        else: # Rates by year, sex, and age
            ppl = sim.people
            uids = ppl.auids if uids is None else uids

            rows, years, ages = self.death_rows
            year = period_year(years, sim.t.now('year')) # Each period's rate holds until the next
            binned_ages = ppl.age_bins(ages)[uids]-1 # Negative ages will be in the first bin - do *not* subtract 1 so that this bin is 0
            if (year, 'f') in rows:
                death_rate = np.where(ppl.female.raw[uids], rows[year, 'f'][binned_ages], rows[year, 'm'][binned_ages])
            else:
                death_rate = rows[year][binned_ages]
            death_rate = death_rate.astype(ss_float)
            death_rate *= self.pars.rel_death / self.pars.rate_per

        return -np.expm1(-death_rate*self.t.dt_year) # A rate per year, as a probability over the step (as ss.peryear(death_rate).to_prob(dt), without making a rate each step)

    def init_pre(self, sim):
        """ Read the death rates from the parameters, which may have changed since the module was made, and note if they are far apart in time

        Args:
            sim (Sim): the sim being initialized
        """
        super().init_pre(sim)
        self.load_rates()
        self.pars.rate_per = rate_per_of(self.pars.rate_per, self.pars.death_rate if self.death_rows is None else self.death_rate_data, 'death_rate of ss.Deaths')
        if not self.named_data:
            note_sparse(self.death_rows, self.t.yearvec, sim, 'death rates')
        return

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.FlowResult('death', dtype=int,   scale=True,  label='Deaths', auto_plot=False), # Use sim deaths instead
            ss.RatioResult('cmr',   dtype=float, scale=False, unit='year', label='Crude mortality rate'),
        )
        return

    def step(self):
        """ Select people to die """
        self._stepped_ti = self.ti
        self._p_death.set(p=self.make_p_death())
        death_uids = self._p_death.filter()
        ppl = self.sim.people
        if ppl.has_unborn: # Fetuses as agents (e.g. ss.Pregnancy(fetal_agents=True)) die only with their mother or by the pregnancy's own losses
            death_uids = death_uids[ppl.age.raw[death_uids] >= 0]
        ppl.request_death(death_uids, cause=self)
        return death_uids

    def on_birth(self, parents, children):
        """
        Children born later in a step than this module chose who dies (by a module after it, or by declared births, which come with the
        diseases) face that step's deaths too, as those born before it do: so each child faces its first year at the rate for age 0,
        whatever the order of the modules or the kind of births
        """
        if self._stepped_ti != self.ti or not len(children):
            return
        self._p_death_born.set(p=self.make_p_death(children))
        death_uids = self._p_death_born.filter(children)
        self.sim.people.request_death(death_uids, cause=self)
        return

    def record_events(self):
        self.n_deaths = len(self.sim.people.died_of(self)) # Once each death has one cause: someone another module killed in the same step may have died of that instead
        self.results.death[self.ti] = self.n_deaths
        return

    def finalize(self):
        super().finalize()
        cmr = crude_rate(self, self.results.death[:]) # Per 1,000 people per year
        if cmr is not None:
            self.results.cmr[:] = cmr
        return


class preterm(sc.objdict):
    """
    The risk of preterm birth in `ss.Pregnancy` (`preterm=ss.preterm(...)`), for the options that are rarely changed

    At conception, each woman's relative risk of preterm birth (`rel`, drawn for her once, times the risk at her age, `by_age`)
    multiplies the probability of a duration of pregnancy below `threshold` (see `ss.Pregnancy.preterm_risk()`). Newborns
    below `threshold` are preterm (`preg.preterm`), and below `very_threshold` very preterm.

    Args:
        threshold (dur): the gestational age below which a birth is preterm (default 37 weeks)
        very_threshold (dur): the gestational age below which a birth is very preterm (default 32 weeks)
        rel (float/Dist): each woman's baseline relative risk, from factors other than her age (default `ss.normal(mean=1, std=0.1)`)
        by_age (array): the relative risk by the mother's age: the upper edge of each age group (not in the group), and the risk in it (default `[[18, 35, 1000], [1.2, 1, 1.2]]`: 1.2 below 18 and from 35)

    Example:
        ```python
        preg = ss.Pregnancy(preterm=ss.preterm(rel=ss.constant(1), by_age=[[18, 35, 1000], [1.5, 1, 1.3]]))
        ```
    """
    def __init__(self, threshold=None, very_threshold=None, rel=None, by_age=None):
        super().__init__() # A dict, so that a parameter of ss.Pregnancy can hold it (preg.pars.preterm.threshold)
        self.threshold = sc.ifelse(threshold, ss.weeks(37))
        self.very_threshold = sc.ifelse(very_threshold, ss.weeks(32))
        self.rel = ss.normal(mean=1, std=0.1) if rel is None else rel
        self.by_age = np.array([[18, 35, 1000], [1.2, 1, 1.2]]) if by_age is None else np.asarray(by_age, dtype=float)
        return

    def __repr__(self):
        return f'preterm(threshold={self.threshold}, very_threshold={self.very_threshold}, rel={self.rel}, by_age={self.by_age.tolist()})'


def as_dur_pregnancy(dur):
    """ The duration of pregnancy given to `ss.Pregnancy`, as a distribution: a number is in weeks, as its default is, and one value is a constant """
    if sc.isnumber(dur):
        dur = ss.weeks(dur)
    if isinstance(dur, ss.Duration):
        return ss.constant(dur)
    if isinstance(dur, ss.choice) and np.ndim(dur.pars.a) == 0:
        return ss.constant(dur.pars.a)
    return dur


#%% Pregnancy, declared: its states and transitions are the same objects as a disease's, so it runs as agents or as
# compartments, and other modules can use its events (`preg.conception`, `preg.delivery`) and states (`preg.P`)

class Pregnancy(Demographics, ss.Disease):
    """
    Pregnancy, as declared states and transitions

    Everyone is in `NP` (not pregnant: men and children too) or `P` (pregnant). Gestational age is `P.time_in`.
    Conception is one transition, so contraception, HIV, or LAM are modifiers of it
    (`ss.modify(preg.conception, multiply=...)`). A pregnancy ends in an abortion (at once, with `p_abortion`), a
    miscarriage or stillbirth (a hazard before or after `loss_threshold`), a maternal death (`antepartum`, with `maternal_death_rate`), or a
    delivery at the end of a dwell of `dur_pregnancy`. Each delivery gives `children` children (`birth`):
    as agents, new agents whose `parent` is the mother, placed in each declared module's state given by its own
    `ss.birth(when=preg.delivery)` (or else its first state). Children die before the age of 1 at `infant_death_rate`
    (`infant_mortality`; 0 by default). It runs as agents under `solver='auto'`; a compartmental
    solver named explicitly runs a small approximate form (see `compartmental_form()`).

    For other modules, `preg.delivery` happens to the mother, and to her fetuses (if they are agents: see `_init_fetus()`)
    before they are born, so a death of a fetus `when=preg.delivery` is a stillbirth; `preg.birth` happens to the newborns,
    so a neonatal death is `when=preg.birth`. Code reads a step's newborns and their mothers in that step, before the
    diseases' step, with `on_birth(parents, children)` in any module (see `ss.Module.on_birth()`), which is called at the
    delivery; the mothers delivered in the step are also `preg.ti_delivered == sim.ti`.

    As agents, a live birth starts breastfeeding (`lactating`, with `p_breastfeed`), or restarts it for a woman breastfeeding
    already; it ends after `dur_breastfeed`, or at once if a child of hers dies before the age of 1. It is a state of each
    woman rather than one of the module's exclusive states (`NP`, `P`), since it overlaps the next pregnancy. A
    `BreastfeedingNet` pairs each newborn with a mother who breastfeeds, and ends the pair when she stops.

    As agents, a woman who leaves `P` (a delivery, a loss, or an abortion) faces conception again in the same step, for
    what is left of it (half a step); the children and records of a delivery (`ti_delivered`, `since_birth`, `lactating`)
    are made first, so a rate or a modifier that reads them sees this delivery. A rate given as a function (e.g. an
    override of `conception_rate()`) can be called more than once a step, for those who arrive in `NP` within it, so it
    should not draw random numbers.

    Its parameters are listed in `__init__()`; code reacts to its events with `add_callback()`, e.g. `preg.add_callback(preg.birth, fn)`.
    Its states and results are `P` (pregnant), `ti_P`, the scheduled delivery `ti_exit_P` (`set_delivery()` reschedules it),
    and the flows `conception`, `birth`, `miscarriage`, `stillbirth`, and `abortion`; as agents, `lactating` (breastfeeding).

    Note: CRN safe as agents.

    Args:
        fertility_rate (rate/dataframe/str/func): one rate, a bare number (per year) or typed, per woman (e.g. `0.1`, or `ss.peryear(0.1)`, the default) unless `rate_per` says otherwise; age-specific fertility rates (a table, also per woman unless `rate_per` says otherwise: the UN's are per 1,000, so `rate_per=1000`); or a country by name, for its UN rates (e.g. 'Nigeria'), turned into the hazard of conception by `conception_rate()`; or a function of `(sim)` or `(sim, uids)` giving the hazard of conception itself (as `conception_rate()` does)
        rate_per (float): how many women the rates of `fertility_rate` are per, e.g. 1000 for per 1,000; by default 1 (per woman), with a warning if the rates are above 1 per year (see `ss.demographics.rate_per_of()`); not needed for a country by name
        rel_fertility (float): multiplier on the fertility rate
        p_infertile (bernoulli): primary infertility
        fertility_age (str): which age the fertility rates, `min_age`, and `max_age` are by: 'delivery' (the default, as published age-specific fertility rates are, e.g. the UN's), so that a woman conceiving at age x has the rate of age x plus the mean duration of pregnancy; or 'conception'
        min_age (float): the youngest age of a mother (at delivery, or at conception: see `fertility_age`)
        max_age (float): the age that mothers are younger than (at delivery, or at conception: see `fertility_age`)
        dur_pregnancy (dur/Dist): duration of pregnancy; a number is in weeks
        loss_rate (rate/func): hazard of a spontaneous loss, or a function of `(sim, uids)`
        loss_threshold (dur): gestational age that separates a miscarriage from a stillbirth
        maternal_death_rate (rate/func): hazard of a maternal death while pregnant (`antepartum`), e.g. `ss.peryear(0.002)`
        p_maternal_death (float/bernoulli): chance of a maternal death at delivery, e.g. `0.001` (agents only); can be given with `maternal_death_rate`, and set later, e.g. `preg.pars.p_maternal_death.set(p=0.002)`
        infant_death_rate (rate/func): hazard of death before the age of 1, for the children (a function of the sim and the agents is called only for the children aged 0 to 1); `ss.mother(x)` in it reads each child's mother (so fetuses need not be agents)
        p_breastfeed (bernoulli): chance a mother breastfeeds a newborn
        dur_breastfeed (dur/Dist): duration of breastfeeding
        p_abortion (float): chance a pregnancy ends in an abortion, at conception
        burnin (bool): whether women are pregnant at the start, at the gestational ages they would have reached (default True; see `burnin_plan()`); agents only
        fetal_agents (bool/str): whether fetuses are agents from conception: 'auto' (the default), if something reads them (a prenatal network, or `ss.mother()` in a module); agents only
        p_female (float/bernoulli): the fraction of babies born female (default: the people's, at birth: 0.5 unless `ss.People(p_female=)` or a named population says otherwise)
        children (int/Dist): the number of children of each delivery: a number, or a distribution (e.g. `ss.choice(a=[1, 2], p=[0.98, 0.02])` for twins)
        preterm (`ss.preterm`): the risk of preterm birth (see `ss.preterm()`): the thresholds, each woman's relative risk, and the relative risk by her age
        columns (dict): if `fertility_rate` is a table, its column for each standard key, where they differ from the defaults (`year='Time'`, `age='AgeGrp'`, `value='ASFR'`)
        pars (dict): the same parameters, as a dict

    Examples:
        ```python
        preg = ss.Pregnancy(fertility_rate=ss.peryear(0.08)) # 80 conceptions per 1,000 women a year
        preg = ss.Pregnancy(fertility_rate=80, rate_per=1000) # The same
        sim = ss.Sim(demographics=preg, n_agents=5000, start=2000, stop=2010, dt=ss.months(1)).run()
        sim.results.pregnancy.conception.sum()

        # Nigeria's age-specific fertility rates, from the UN
        preg = ss.Pregnancy(fertility_rate='Nigeria')

        # Lactational amenorrhea: fewer conceptions while breastfeeding, in the first 6 months
        lam = ss.modify(preg.conception, multiply=0.1, who=preg.lactating & (preg.since_birth < ss.months(6)))
        ```
    """
    NP, P = ss.states('NP P')
    default_state = 'NP' # Where people start, and are born into
    fertility_rate = ss.par(None, doc='The hazard of conception for each woman: by default conception_rate(), from the fertility rates given')
    p_abortion     = ss.par(0.0, doc='Chance a pregnancy ends in an abortion, at conception')
    loss_rate      = ss.par(ss.peryear(0.0), doc='Hazard of a spontaneous loss')
    loss_threshold = ss.par(ss.weeks(20), doc='Gestational age below which a loss is a miscarriage, and above which a stillbirth')
    maternal_death_rate = ss.par(ss.peryear(0.0), doc='Hazard of a maternal death while pregnant (antepartum)')
    infant_death_rate    = ss.par(ss.peryear(0.0), doc='Hazard of death before the age of 1, for the children (infant mortality)')
    dur_pregnancy  = ss.par(ss.choice(a=ss.weeks(np.arange(32, 43)), p=np.array([0.001, 0.002, 0.005, 0.012, 0.026, 0.05, 0.087, 0.134, 0.188, 0.226, 0.269])), doc='Duration of pregnancy: the gestational age at birth, 32-42 weeks, with probabilities that approximate CDC/WHO preterm birth data')

    conception  = ss.Transition(NP, P, rate=fertility_rate)
    abortion    = ss.Transition(P, NP, p=p_abortion) # At once; the rest face the dwell and the hazards
    miscarriage = ss.Transition(P, NP, rate=loss_rate*(P.time_in < loss_threshold))
    stillbirth  = ss.Transition(P, NP, rate=loss_rate*(P.time_in >= loss_threshold))
    antepartum  = ss.Transition(P, ss.dead, rate=maternal_death_rate)
    delivery    = ss.Transition(P, NP, dur=dur_pregnancy, p=None) # The rest (those not aborted); P.time_in is gestational age
    birth       = ss.birth(NP, when=delivery) # Children, linked to the mother (agents only, for now): children= of them (see __init__())
    infant_mortality = ss.Transition(NP, ss.dead, rate=infant_death_rate) # The children (not fetuses), until the age of 1: see _gate_infant()

    def __init__(self, pars=None, fetal_agents='auto', columns=None, **kwargs):
        given = self._split_given(pars, kwargs)
        kwargs.setdefault('name', 'pregnancy')
        super().__init__(**kwargs)
        self.define_pars( # The parameters its code reads rather than its graph (so they are in code_pars: see ss.Disease.define_pars())
            rel_fertility = 1, # Scales all fertility rates, useful if a dataframe is used
            p_infertile = ss.bernoulli(p=0), # Primary infertility
            fertility_age = 'delivery', # Which age the fertility rates, min_age, and max_age are by: 'delivery' (as published rates are) or 'conception'
            min_age = 15, # The youngest age of a mother, at delivery by default (see fertility_age)
            max_age = 50, # The age that mothers are younger than, at delivery by default
            rate_per = None, # The number of women the rates are per, e.g. 1000; by default 1, per woman (see ss.demographics.rate_per_of())
            dur_breastfeed = ss.lognormal(mean=ss.years(0.75), std=ss.years(0.5)),
            p_breastfeed = ss.bernoulli(p=1),
            children = ss.choice(a=np.array([1, 2]), p=np.array([1.0, 0.0])), # The number of children of each delivery
            p_female = None, # Fraction of babies born female; by default the people's, at birth (see ss.solvers.p_female_birth())
            burnin = True, # Whether women are pregnant at the start: see burnin_plan()
            preterm = preterm(), # The risk of preterm birth: see ss.preterm
            p_maternal_death = ss.bernoulli(p=0), # The chance of a maternal death at delivery (agents only); the hazard while pregnant is maternal_death_rate
        )
        self._check_given(given)
        fertility, defaults, is_function = self._fertility(given)
        self.fertility_data = None if is_function else fertility # The fertility rates as given; see standardize_fertility_data()
        own = self.code_pars
        self.update_pars({k:v for k,v in given.items() if k in own})
        graph = {k:v for k,v in given.items() if k not in own}
        if 'dur_pregnancy' in graph:
            graph['dur_pregnancy'] = as_dur_pregnancy(graph['dur_pregnancy'])
        self.pars.update(**({'fertility_rate':fertility if is_function else self.conception_rate} | graph)) # Each of the three rates (fertility_rate, loss_rate, infant_death_rate) is a parameter, which can be a function of (sim, uids); conception_rate() makes the hazard of conception from the fertility rates given
        birth = self.graph.transitions.birth
        birth.n_born = self.pars.children
        birth.p_female = self.pars.p_female
        self.metadata = data_columns(defaults, columns) # The columns of a table of fertility rates
        self.fertility_rate_data = None # Set in init_pre()
        self.fertility_rows = None # The fertility rates by year and age, from rate_rows() (set in init_pre())
        self.mean_dur_pregnancy = None # In years; set in init_pre()
        self.define_states(
            ss.BoolState('infertile', label='Infertile (primary infertility)', default=self.pars.p_infertile),
            ss.FloatArr('parity', label='Parity', default=0),
            ss.FloatArr('ti_live_birth', label='Time of the last live birth'),
            ss.BoolState('fetal', label='A fetus, as an agent'),
            ss.FloatArr('gestation_at_birth', label='Gestational age at birth, in weeks (on the newborn)'),
            ss.BoolArr('preterm', label='Preterm birth (on the newborn)'),
            ss.BoolArr('very_preterm', label='Very preterm birth (on the newborn)'),
            ss.FloatArr('rel_preterm_base', default=self.pars.preterm.rel, label='Baseline relative risk of preterm birth'),
            ss.FloatArr('rel_preterm', default=1.0, label='Relative risk of preterm birth (set at conception: see preterm_risk())'),
            ss.FloatArr('n_pregnancies', default=0, label='Number of pregnancies'),
            ss.FloatArr('ti_delivered', label='The step of the last delivery'),
            ss.FloatArr('dur_gestation', label='The duration of the current (or last) pregnancy as drawn, in weeks'),
            ss.BoolState('lactating', label='Breastfeeding'),
            ss.FloatArr('ti_weaned', label='The step breastfeeding ends'),
        )
        self.rng_dur = ss.random() # For the durations of pregnancies with a relative risk of preterm birth: see preterm_risk()
        self.fetal_agents = fetal_agents # Whether fetuses are agents, from conception: see _init_fetus()
        self._nnd = 0 # Neonatal deaths in the step
        self._mothers = [] # The ages of the women who delivered in the step, for the ASFR (agents)
        self.asfr_bins = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 100])
        self.asfr_width = self.asfr_bins[1] - self.asfr_bins[0]
        self.asfr = None # Age-specific fertility rates per 1000 women, by bin and time point (rolling annual sums once finalized)
        self.fetus_reason = None
        self._gate_infant() # Before the solver is chosen, which reads the rate
        return

    @classmethod
    def _split_given(cls, pars, kwargs):
        """ The parameters given (in `pars=` and by keyword), taken out of `kwargs`, which keeps those of the module itself (its name, timeline, and a declared parameter given as an `ss.par`) """
        declared = [k for k,v in ss.transitions.class_members(cls).items() if isinstance(v, ss.par)]
        own = lambda k: k in ss.Timeline.keywords + ['label', 'strains'] or (k in declared and isinstance(kwargs[k], ss.par))
        return sc.mergedicts(pars, {k:kwargs.pop(k) for k in list(kwargs) if not own(k)})

    def _check_given(self, given):
        """ Check the parameters given (Starsim 3's, `p_maternal_death`, `preterm`, and unknown names); a number given as `p_maternal_death` becomes an `ss.bernoulli` """
        ss.v3_deprecations.check(type(self), '__init__', given)
        p_md = given.get('p_maternal_death')
        if p_md is not None and not (isinstance(p_md, ss.bernoulli) or (sc.isnumber(p_md) and 0 <= p_md <= 1)):
            errormsg = f'p_maternal_death= of ss.Pregnancy() is the chance of a maternal death at delivery, a probability (e.g. 0.001) or an ss.bernoulli; not {p_md!r}. For a hazard while pregnant, give maternal_death_rate= (e.g. ss.peryear(0.002))'
            raise TypeError(errormsg)
        if sc.isnumber(p_md): # Held as a bernoulli, so it can be set later as Starsim 3's was: preg.pars.p_maternal_death.set(p=...)
            given['p_maternal_death'] = ss.bernoulli(p=p_md)
        if 'preterm' in given and not isinstance(given['preterm'], preterm):
            errormsg = f'preterm= of ss.Pregnancy() is an ss.preterm(threshold=, very_threshold=, rel=, by_age=), not {type(given["preterm"]).__name__}'
            raise TypeError(errormsg)
        unknown = [k for k in given if k not in self.pars]
        if unknown:
            raise sc.KeyNotFoundError(f'"{self.name}" has no parameter named {sc.strjoin(unknown)}. Its parameters are {sc.strjoin(self.pars.keys())}{ss.expressions.did_you_mean(unknown[0], self.pars.keys())}{ss.v3_deprecations.hint(keys=unknown, call=f"ss.{type(self).__name__}")}')
        return

    def _fertility(self, given):
        """
        The fertility rates given (taken out of `given`): a rate, a table, or a place by name (its UN rates, loaded now, with their `rate_per`), for
        `conception_rate()`; or the hazard of conception as a function. Returns them, the default columns of a table of them, and whether they are a function
        """
        fertility = given.pop('fertility_rate', ss.peryear(0.1)) # 100 per 1,000 women per year
        defaults = dict(year='Time', age='AgeGrp', value='ASFR')
        if isinstance(fertility, str): # A named place: its UN age-specific fertility rates, per 1,000 women, by year and 5-year age group
            fertility = ss.data.rates(fertility, 'fertility')
            defaults = dict(year='Time', age='AgeGrpStart', value='ASFR')
            given['rate_per'] = named_rate_per(given.get('rate_per'), 1000, 'The UN fertility rates of a place')
        check_rate_per(given.get('rate_per'), 'fertility_rate of ss.Pregnancy')
        is_function = callable(fertility) and not isinstance(fertility, (ss.TimePar, ss.Dist, ss.timeseries, pd.Series, pd.DataFrame))
        return fertility, defaults, is_function

    # Events the pregnancy records on the mother, besides its transitions (agents only)
    def _event(self, name):
        """ An event by name, as a condition: for the properties below (e.g. `preg.live_birth`), which are not transitions """
        return ss.conditions.Event('tr', ss.conditions.Named(self, name))

    @property
    def live_birth(self):
        """ On the mother: at least one child born alive """
        return self._event('live_birth')

    @property
    def infant_death(self):
        """ On the mother: a child of hers died before the age of 1 """
        return self._event('infant_death')

    @property
    def loss(self):
        """ On the mother: an abortion, miscarriage, stillbirth, or infant death """
        return self._event(('abortion', 'miscarriage', 'stillbirth', 'infant_death'))

    @property
    def since_birth(self):
        """ Time since the last live birth (inf if never); survives later losses """
        return self.live_birth.since

    def attr(self, name, dist, when='conception'):
        """
        A value drawn for each woman each time a transition of the pregnancy happens to her, e.g. the gestational age of
        her first antenatal visit, for conditions such as `preg.P & (preg.P.time_in >= anc_ga)`: an `ss.attr(dist, when=)` of
        the pregnancy

        Args:
            name (str): the name of the value, an array of the module
            dist (Dist): what it is drawn from (durations are in the sim's unit when read)
            when (str/Transition): the transition, by name (e.g. 'conception' or 'delivery') or as itself (`preg.delivery`)
        """
        graph = self.graph
        key = getattr(when, 'name', when)
        if key not in graph.transitions:
            errormsg = f'preg.attr() is drawn on a transition of the pregnancy ({sc.strjoin(graph.transitions.keys())}), not {when!r}'
            raise ValueError(errormsg)
        a = ss.attr(dist, when=graph.transitions[key], name=name)
        graph.attrs[name] = a
        graph.resolve_attrs()
        return a

    def init_pre(self, sim):
        """ Prepare the fertility rates, then initialize as a disease

        Args:
            sim (Sim): the sim being initialized
        """
        declared = [tr for mod in sim.modules if isinstance(mod, Flows) for tr in mod.transitions]
        if any(isinstance(mod, Births) for mod in sim.modules) or any(tr.per_capita and not tr.migration for tr in declared):
            ss.warn(f'{self.name} makes births, and so does the sim\'s ss.Births or ss.birth(): the two add up. Keep only one, unless both are meant.')
        pars = self.pars
        if pars.fertility_age not in ('delivery', 'conception'):
            errormsg = f'fertility_age of {self.name} must be "delivery" or "conception", not {pars.fertility_age!r}'
            raise ValueError(errormsg)
        if sc.isnumber(pars.p_maternal_death): # Set to a number after the module was made (preg.pars.p_maternal_death = 0.002): a bernoulli, as one given when it is made is
            pars.p_maternal_death = ss.bernoulli(p=pars.p_maternal_death)
        if self.fertility_data is not None:
            self.fertility_rate_data = self.standardize_fertility_data()
            pars.rate_per = rate_per_of(pars.rate_per, self.fertility_rate_data, 'fertility_rate of ss.Pregnancy')
            self.fertility_rows = rate_rows(self.fertility_rate_data)
        infants_die = self._gate_infant()
        if 'parity' in [strat.name for strat in sim.groups.strats] and self.graph.transitions.delivery.increment is None: # Parity as a counter: up one at each delivery
            self.graph.transitions.delivery.increment = dict(parity=1)
        dist = self.graph.pars.dur_pregnancy.raw
        self.mean_dur_pregnancy = ss.transitions.dwell_stats(dist, lambda v: ss.solvers.convert(v, 'year'))[0]
        super().init_pre(sim)
        self._init_fetus()
        if self.abm and self.t.dt_year > 28/365.25 and (infants_die or self._newborns_die(sim)): # Children face half their birth step's rates, and are a step old at the next, so neonatal deaths are counted only in that half step
            ss.note(f'"{self.name}" runs with a step of {self.t.dt}, longer than 28 days: children face death rates for half the step they are born in, and are {self.t.dt} old at the next, so neonatal_death (deaths within 28 days) counts only the deaths in that first half step. Use a step of a week or less for neonatal and infant deaths', sim=sim)
        return

    def _newborns_die(self, sim):
        """ Whether another module can kill newborns: ss.Deaths, a disease written as code, or a declared death (not an inflow, or migration) """
        for mod in sim.modules:
            graph = getattr(mod, 'graph', None)
            if mod is self:
                continue
            elif isinstance(mod, Deaths) or (isinstance(mod, ss.Disease) and graph is None):
                return True
            elif graph is not None and any(tr.people and (tr.may_die or not (tr.dest or tr._inflow or tr.migration)) for tr in graph.transitions.values()):
                return True
        return False

    def _gate_infant(self):
        """ Infant mortality is `infant_death_rate` for the children (age 0 to 1, not fetuses); when it is 0, ages are not read (which is faster, and lets a compartmental run have no age group ending at 1). Returns whether it is not 0 """
        rate = self.graph.pars.infant_death_rate
        unborn = [node for node in ss.expressions.nodes(rate.raw) if isinstance(node, ss.expressions.mother) and not node.include_born]
        if unborn: # Read on the mothers of the children, who are born, so it needs no fetuses as agents
            rate.value = ss.expressions.substitute(rate.raw, {id(node):ss.expressions.mother(node.x, include_born=True) for node in unborn})
        zero = isinstance(rate.raw, ss.TimePar) and not np.any(np.asarray(rate.raw.value) > 0)
        self.graph.transitions.infant_mortality.rate = rate if zero else rate*((ss.person.age >= 0) & (ss.person.age < 1))
        return not zero

    def burnin_plan(self, engine):
        """
        `burnin=True` (the default): women pregnant at the start. Each woman who could conceive is pregnant with the chance
        of the steady state, her conception hazard times the mean duration of a pregnancy (`h*dur`, at most 1), having
        conceived at a step uniform over that duration before the start, and is run forward by the pregnancy's own transitions
        (abortion, losses, and delivery, with no births), so the start has the gestational ages and the first steps
        their deliveries. In the compartmental form, the same fraction
        of each group, less the abortions and the losses on the way, is spread evenly over gestation (see `ss.solvers.Compartmental.backfill_burnin()`).

        Args:
            engine (Engine): the engine running this module
        """
        if not self.pars.burnin:
            return None
        dt = engine.dt
        dur = ss.solvers.convert(ss.years(self.mean_dur_pregnancy), engine.sim.unit_base) # In the sim's unit, as the rates are converted
        steps = max(1, int(round(dur/dt)))
        p_kept = 1.0 # The share of pregnancies not lost before the start
        if not self.abm: # Compartments place people directly, so those lost before the start are taken off: abortions at once, and losses at their constant rate over the time since conception
            g = self.graph
            loss = ss.solvers.convert(g.pars.loss_rate.raw, 'year')*self.mean_dur_pregnancy
            p_kept = (1 - g.pars.p_abortion.raw)*(-np.expm1(-loss)/loss if loss > 0 else 1.0)
        def frac():
            sim = engine.sim
            fertility = self.graph.pars.fertility_rate.raw # conception_rate() unless a function was given
            if not callable(fertility):
                rate = np.full(len(sim.people.uid.raw), float(engine.convert(fertility)))
            elif ss.utils.takes_uids(fertility): # A function of the agents given (e.g. sim, uids): put in place by UID
                uids = sim.people.auids
                rate = np.zeros(len(sim.people.uid.raw))
                rate[uids] = engine.convert(ss.utils.call_fn(fertility, self=self, sim=sim, uids=uids))
            else:
                rate = np.asarray(engine.convert(ss.utils.call_fn(fertility, self=self, sim=sim)), dtype=float)
            return np.minimum(rate*dur, 1)*p_kept # The share pregnant in a steady state, the rate times the mean duration
        def after(kept, before): # A delivery before the start (then a new pregnancy) counts in the parity of the woman, and in her pregnancies with the one she has at the start (a loss before the start counts in neither, so deliveries plus losses are pregnancies); and the fetuses of those pregnant at the start are there at the start
            delivered = np.maximum(self.sim.people.parity.raw[kept] - before['parity'], 0) if 'parity' in before else 0
            self.parity[kept] += delivered
            self.n_pregnancies[kept] += delivered + self.P.raw[kept]
            if self.fetal_agents and self.abm:
                self._conceive(kept, self.ti)
                for mod in self.sim.declared: # The start is counted again, with them in each module's first state
                    if mod is not self and mod.abm:
                        mod.engine.live = None
                        mod.engine.count_stocks()
        note = f'{self.name}: women pregnant at the start, conceived over the {"step" if steps == 1 else f"{steps} steps"} before it (burnin=True)'
        return sc.obj(frac=frac, steps=steps, tr=self.graph.transitions.conception, target=['P'], note=note, after=after)

    def compartmental_form(self, sim):
        """
        The small compartmental form, used only when a compartmental solver is named (`solver='auto'` runs a pregnancy as
        agents): the states `NP` and `P`, conception, abortion, maternal deaths, and the delivery at the end of
        `dur_pregnancy` (a fixed delay, or Erlang stages for a distribution), with `n` children per delivery
        (`ss.birth(when=preg.delivery)`). The losses do not read the gestational age (`P.time_in`): the loss rate is split
        between miscarriage and stillbirth by the fraction of the mean gestation below `loss_threshold`. It has no fetuses,
        no links between mothers and children, no breastfeeding, no preterm risk, and no deaths at delivery (`p_maternal_death`). Returns the note that says so

        Args:
            sim (Sim): the sim being initialized
        """
        g = self.graph
        trs = g.transitions
        convert = lambda v: ss.solvers.convert(v, 'year')
        dur = ss.transitions.dwell_stats(g.pars.dur_pregnancy.raw, convert)[0]
        early = float(np.clip(convert(g.pars.loss_threshold.raw)/dur, 0, 1))
        trs.miscarriage.rate = g.pars.loss_rate*early
        trs.stillbirth.rate = g.pars.loss_rate*(1 - early)
        note = (f'"{self.name}" runs in its small compartmental form: losses at a constant rate, {early:.0%} of them miscarriages (the fraction of the mean gestation below loss_threshold); '
                f'no fetuses, links between mothers and children, breastfeeding, preterm risk, or deaths at delivery. Run with solver="abm" for these')
        return note

    def step(self):
        """ The pregnancy's transitions, at the start of the step, before the diseases' """
        if self.ti == 0 and self.abm and self.fetal_agents: # On the first step: women pregnant at the start (burnin=) carry fetuses too
            moms = self.P.uids
            self._conceive(moms[~np.isin(moms, self.sim.people.parent.raw[self._unborn(moms)])], 0)
        if self.abm: # Weaning
            lact = self.lactating.uids
            self.lactating[lact[self.ti_weaned[lact] <= self.ti]] = False
        self._react()
        super().step() # Disease.step(): the declared transitions
        self._react()
        return

    def run_callbacks(self):
        """ The callbacks (see `add_callback()`) see the step's new pregnancies once their fetuses and preterm risk are set, so a callback's `set_delivery()` is kept """
        self._react()
        return super().run_callbacks()

    def _init_fetus(self):
        """
        Whether fetuses are agents from conception (`fetal_agents='auto'`): if something reads them, i.e. a prenatal network,
        or `ss.mother()` in a module; otherwise children are made at delivery. Agents only.
        """
        sim = self.sim
        reasons = []
        if self.fetal_agents == 'auto' and self.abm:
            nets = {**dict(sim.pars.networks), **dict(getattr(sim, 'networks', None) or {})} # Wherever they are in the sim's initialization
            reasons += [f'{name} is a prenatal network' for name,net in nets.items() if isinstance(net, ss.PrenatalNet)]
            for mod in sim.declared:
                for name,tr in mod.graph.transitions.items():
                    if ss.expressions.mothers_in([tr.rate, tr.dur, getattr(tr, '_who_now', None), tr._trigger] + sc.tolist(tr.p)):
                        reasons.append(f'ss.mother in {mod.name}.{name}')
            for key in ['interventions', 'connectors']:
                for mod in sim.pars[key].values():
                    if ss.expressions.mothers_in([v for k,v in vars(mod).items() if k not in ['sim', 'pars']]):
                        reasons.append(f'ss.mother in {mod.name}')
        self.fetal_agents = bool(reasons) if self.fetal_agents == 'auto' else bool(self.fetal_agents)
        if self.fetal_agents and not self.abm:
            raise ss.CapabilityError(f'"{self.name}" cannot have fetuses (fetal_agents=True) with solver="{sim.solver}": fetuses are agents, and the compartmental form of a pregnancy has none. Run with solver="abm".')
        self.fetus_reason = sc.strjoin(reasons) if reasons else None
        if self.fetal_agents: # Not counted among the people until they are born
            sim.people.has_unborn = True
        return

    def _unborn(self, moms):
        """ The living fetuses of some mothers (not those already due to die) """
        ppl = self.sim.people
        fetuses = np.flatnonzero(self.fetal.raw) # Few, against the agents
        keep = np.isin(ppl.parent.raw[fetuses], moms) & ~(ppl.ti_dead.raw[fetuses] <= self.sim.ti) & ~(ppl.ti_removed.raw[fetuses] <= self.sim.ti)
        return ss.uids(fetuses[keep])

    def also_happened(self, name, uids):
        """ A delivery happens to the fetuses as well as the mother, before they are born, so ss.on(preg.delivery) can remove a fetus as a stillbirth

        Args:
            name (str): the name of the transition
            uids (array): the agents it happened to
        """
        return self._unborn(uids) if self.fetal_agents and name == 'delivery' else None

    def _conceive(self, moms, ti):
        """ As agents, with fetuses as agents: the embryos of new pregnancies, in each module's first state, aged so they are born at 0 """
        engine = self.engine
        tr = self.graph.transitions.birth
        moms = moms[self.P.raw[moms]] # Not those who had an abortion at once
        if not len(moms):
            return
        steps = np.ceil(np.asarray(self.ti_exit_P.raw[moms], dtype=float)) - ti # To the delivery, as scheduled
        counts = engine.n_children(tr, moms)
        age = -np.repeat((steps + 0.5)*self.t.dt_year, counts) # Still below 0 at the delivery, when it is set to 0
        new = engine.grow_children(tr, moms, ti, counts=counts, age=age, into=False)
        self.fetal[new] = True
        for mod in self.sim.declared: # Each module's first state, whatever its arrays' defaults (as people placed at the start would be)
            if mod is not self and mod.abm:
                mod.engine.put_first(new)
        for net in self.sim.networks.values():
            if isinstance(net, ss.PrenatalNet):
                net.add_pairs(self.sim.people.parent.raw[new], new)
        return

    def _react(self):
        """ As agents, once for each event: make the fetuses of new pregnancies, and draw the values recorded at events (see attr()) """
        if not self.abm:
            return
        self.engine.new_round() # A way in from code, so its draws are its own (see ss.solvers.Agents.new_round())
        new = self.engine.fresh('ptb', 'conception', unique=False) # Before the fetuses are made, since their ages count down to the delivery
        if len(new):
            np.add.at(self.n_pregnancies.raw, new, 1) # Each conception, including a second in a step after an abortion at once
            self.preterm_risk(new.unique())
        if self.fetal_agents:
            lost = self.engine.fresh('lost', 'miscarriage').concatenate(self.engine.fresh('lost_late', 'stillbirth'))
            if len(lost): # The fetuses of a pregnancy lost by a rate die with it (all of them, for twins), before those of a new pregnancy in the step are made
                self.sim.people.request_death(self._unborn(lost))
            new = self.engine.fresh('fetus', 'conception')
            if len(new):
                self._conceive(new, self.engine.ti)
        return

    def preterm_risk(self, uids, rel=None):
        """
        At conception: each woman's relative risk of preterm birth (`rel_preterm`), her baseline (`rel_preterm`) times the risk at her
        age (`preterm.by_age`), multiplies her probability of a preterm duration (below `preterm.threshold`), capped at 1; the
        durations within the preterm and the term ones keep their fractions. For `dur_pregnancy` as an `ss.choice` (the
        default), each duration is drawn so (one uniform number, by inverse transform), kept in weeks (`dur_gestation`, the
        gestational age at birth), and the delivery scheduled by it, as the engine schedules a dwell time (agents only)

        Called again during a pregnancy, it draws the duration again: with `rel`, a relative risk for this draw on top of
        hers (e.g. an infection acquired while pregnant), which her baseline for later pregnancies does not keep. A
        delivery it would schedule in a step already past is taken in the next step (see `set_delivery()`).

        Args:
            uids (uids): the women
            rel (float/array): a relative risk for this draw only, one number or one per woman

        Example:
            ```python
            preg.preterm_risk(uids, rel=2.0) # Twice the risk of preterm birth, for the pregnancies these women have now
            ```
        """
        uids = ss.uids(uids)
        if self.abm:
            self.engine.new_round() # It can be called from code (e.g. a callback), so its draws are its own (see ss.solvers.Agents.new_round())
        bins, rr = self.pars.preterm.by_age
        age_ind = np.searchsorted(np.asarray(bins, dtype=float), self.sim.people.age.raw[uids], side='right') # Each edge is the upper edge of its group, so an age at an edge is in the next group
        rel = self.rel_preterm_base.raw[uids]*np.asarray(rr)[np.minimum(age_ind, len(rr) - 1)]*(1.0 if rel is None else np.asarray(rel, dtype=float))
        self.rel_preterm[uids] = rel
        dist = self.graph.pars.dur_pregnancy.raw
        if not isinstance(dist, ss.choice):
            return
        a = np.asarray(dist.pars.a, dtype=float)
        p = np.ones(len(a)) if dist.pars.p is None else np.asarray(dist.pars.p, dtype=float)
        p = p/p.sum()
        weeks = dist.unit(a).weeks if dist.unit is not None else a
        p_pre = p[weeks < self.pars.preterm.threshold.weeks].sum() # The preterm probability as given
        q = np.clip(rel*p_pre, 0, 1)
        u = self.rng_dur.rvs(uids)
        pre = u < q
        w = np.where(pre, np.divide(u, q, out=np.zeros(len(u)), where=q>0)*p_pre, p_pre + np.divide(u - q, 1 - q, out=np.zeros(len(u)), where=q<1)*(1 - p_pre)) # Where in the given distribution
        inds = np.minimum(np.searchsorted(np.cumsum(p), w, side='right'), len(a) - 1)
        steps = np.asarray(ss.weeks(weeks[inds])/self.t.dt, dtype=float)
        self.set_delivery(uids, self.ti_P.raw[uids] + self.engine.whole_steps(uids, steps, dt=1.0), weeks=weeks[inds]) # Rounded up or down at random, as the engine rounds a dwell time (see ss.solvers.Agents.whole_steps())
        return

    def lactate(self, moms, ti):
        """ At a live birth (agents): each mother breastfeeds, or breastfeeds again, with `p_breastfeed`, for `dur_breastfeed` from step `ti`

        Args:
            moms (array): the mothers who gave birth
            ti (int): the step of the birth
        """
        fed = self.pars.p_breastfeed.rvs(moms)
        self.lactating[moms] = fed
        self.ti_weaned[moms[fed]] = ti + self.pars.dur_breastfeed.rvs(moms[fed])
        return

    def _classify_births(self, newborns, ti):
        """ The gestational age at birth of each newborn (weeks since the mother conceived), and whether preterm or very preterm """
        if not len(newborns):
            return
        moms = self.sim.people.parent.raw[newborns]
        drawn = self.dur_gestation.raw[moms]
        ga = np.where(np.isfinite(drawn), drawn, (ti - self.ti_P.raw[moms])*self.t.dt.weeks) # As drawn; otherwise the steps since conception
        self.gestation_at_birth[newborns] = ga
        pre, very = ga < self.pars.preterm.threshold.weeks, ga < self.pars.preterm.very_threshold.weeks
        self.preterm[newborns] = pre
        self.very_preterm[newborns] = very
        scale = self.sim.current_scale
        self.results.preterm[self.ti] += pre.sum()*scale # At the step's index, as the flows are (ti is the engine's, the step's start)
        self.results.very_preterm[self.ti] += very.sum()*scale
        return

    def make_children(self, tr, parents, ti):
        """ As agents, at a delivery: the children of the mothers (see `ss.solvers.Agents.step_per()`), and the events on the mothers

        Args:
            tr (Transition): the transition that makes the children
            parents (array): the mothers
            ti (int): the step of the delivery
        """
        engine = self.engine
        ppl = self.sim.people
        self.parity[parents] += 1
        self.ti_delivered[parents] = engine.index_of(ti) # The step's index, as ti_P is
        if self.fetal_agents: # Born; a mother whose fetuses were all removed at the delivery (ss.on(preg.delivery)) had a stillbirth
            new = self._unborn(parents)
            ppl.age[new] = 0
            self.sim.groups.groups_changed(new)
            self.fetal[new] = False
            for net in self.sim.networks.values():
                if isinstance(net, ss.PrenatalNet):
                    net.remove_uids(new)
            still = parents[~np.isin(parents, ppl.parent.raw[new])]
            if len(still):
                engine.flowcounts['stillbirth'] += engine.n_of(still)
                engine.record_event('stillbirth', still)
            ppl.born(new) # Without fetuses as agents, grow_children() does this
        else:
            new = engine.grow_children(tr, parents, ti)
        moms = ss.uids(np.unique(ppl.parent.raw[new]))
        self._mothers.append(ppl.age.raw[parents])
        self.ti_live_birth[moms] = engine.index_of(ti)
        self.lactate(moms, engine.index_of(ti))
        for net in self.sim.networks.values():
            if isinstance(net, ss.PostnatalNet): # A BreastfeedingNet pairs each newborn with a mother who breastfeeds
                kids = new[self.lactating.raw[ppl.parent.raw[new]]] if isinstance(net, ss.BreastfeedingNet) else new
                net.add_pairs(ppl.parent.raw[kids], kids)
        self._classify_births(new, ti)
        engine.record_event('live_birth', moms)
        p_md = self.pars.p_maternal_death # At delivery (agents only): an ss.bernoulli (see init_pre())
        if np.any(np.asarray(p_md.pars.p) > 0):
            dead = p_md.filter(parents)
            ppl.request_death(dead)
            self._md_delivery[self.ti] += len(dead)*self.sim.current_scale
        return new

    def set_delivery(self, uids, ti, weeks=None):
        """
        Reschedule the deliveries of some pregnant women to a step (its index, as `ti_exit_P` reads; each scheduled exit of P is the delivery: losses are
        rates, which compete with it), with the gestational age they will have then (`dur_gestation`): `weeks` if given,
        otherwise the weeks from conception to that step. A step already past is the next step, the first a delivery can be taken in.

        Args:
            uids (array): the women to reschedule
            ti (int/array): the step of the delivery, for all of them or for each
            weeks (float/array): the gestational age at delivery, in weeks
        """
        uids = ss.uids(uids)
        ti = np.broadcast_to(np.asarray(ti, dtype=float), (len(uids),))
        keep = self.P.raw[uids] & (self.exit_P.raw[uids] >= 0)
        uids, ti = uids[keep], ti[keep]
        past = ti < self.ti + 1 # A step already past (e.g. a duration drawn again during the pregnancy, shorter than she has been pregnant): the next step, the first it can be taken in
        ti = np.where(past, self.ti + 1, ti)
        steps = (ti - self.ti_P.raw[uids])*self.t.dt.weeks # From the engine's times: the exit is taken at the start of step ti, time point ti
        self.ti_exit_P[uids] = ti
        self.dur_gestation[uids] = steps if weeks is None else np.where(past, steps, np.broadcast_to(np.asarray(weeks, dtype=float), keep.shape)[keep])
        return

    def init_results(self):
        super().init_results()
        kw = dict(dtype=float, scale=False)
        self.define_results(
            ss.FlowResult('maternal_death', label='Maternal deaths', auto_plot=False, **kw),
            ss.FlowResult('preterm', label='Preterm births', auto_plot=False, **kw),
            ss.FlowResult('very_preterm', label='Very preterm births', auto_plot=False, **kw),
            ss.StockResult('unborn', label='Unborn (fetuses as agents; not counted among the people)', auto_plot=False, **kw),
            ss.FlowResult('neonatal_death', label='Neonatal deaths (within 28 days of birth)', auto_plot=False, **kw),
            ss.RatioResult('cbr', label='Crude birth rate', unit='year', **kw),
            ss.RatioResult('tfr', label='Total fertility rate', unit='year', **kw), # A rate per year, not a count of events, so averaged rather than summed
        )
        self.define_results( # Ratios of two flows (given their parts once the births are a result: see finalize_results())
            ss.RatioResult('preterm_rate', label='Preterm birth rate', auto_plot=False, **kw),
            ss.RatioResult('mmr', label='Maternal mortality ratio (per 100,000 births)', auto_plot=False, **kw),
        )
        self.asfr_step = np.zeros((len(self.asfr_bins) - 1, self.t.npts)) # The ASFR of each step; self.asfr is its rolling annual sum
        self.asfr = self.asfr_step.copy()
        self._md_delivery = np.zeros(self.t.npts) # Maternal deaths at delivery, by step (agents)
        return

    def record_states(self):
        super().record_states()
        if self.abm and self.fetal_agents:
            self.results.unborn[self.ti] = np.count_nonzero(self.fetal.raw & self.sim.people.alive.raw)*self.sim.current_scale
        return

    def record_events(self):
        super().record_events()
        self.results.neonatal_death[self.ti] = self._nnd*self.sim.current_scale
        self._nnd = 0
        self.results.maternal_death[self.ti] = self._md_delivery[self.ti] + self.results.antepartum[self.ti] # Deaths at delivery and while pregnant
        self.compute_asfr()
        return

    def compute_asfr(self):
        """
        The age-specific fertility rates of the step (per 1000 women: deliveries by the mother's age, over the women of
        that age), and the TFR from them. As compartments, by the age of each group, so it needs an age
        stratification (otherwise NaN)
        """
        ti = self.ti
        sim = self.sim
        bins = self.asfr_bins
        ppl = sim.people
        if self.abm:
            ages = np.concatenate(self._mothers) if self._mothers else np.zeros(0)
            births = np.histogram(ages, bins=bins)[0]
            auids = ppl.auids
            women = np.bincount(ppl.age_bins(bins)[auids][ppl.female.raw[auids]], minlength=len(bins) + 1)[1:len(bins)] # As np.histogram(), which sorts them
        elif (d := next((i for i,strat in enumerate(sim.groups.strats) if strat.kind == 'age' and strat.edges is not None), None)) is not None: # The rate of each age group, for each bin within it
            ng = sim.groups.n_groups
            engine = self.engine
            strat = sim.groups.strats[d]
            level = sim.groups.group_coords[:, d]
            female = np.broadcast_to(engine.selector.select(ss.person.female)[0], (ng,))
            delivered = np.broadcast_to(engine.flow_groups.get('delivery', 0.0), (ng,))
            pop = np.broadcast_to(sum(engine.stock_groups.get(s.name, 0.0) for s in self.graph.people_states), (ng,))
            n_women = np.bincount(level, weights=pop*female, minlength=strat.n)
            by_group = np.divide(np.bincount(level, weights=delivered, minlength=strat.n), n_women, out=np.zeros(strat.n), where=n_women > 0)
            mids = (bins[:-1] + bins[1:])/2
            births, women = by_group[np.clip(np.searchsorted(strat.edges, mids, side='right') - 1, 0, strat.n - 1)], np.ones(len(mids))
        else:
            births, women = np.full(len(bins) - 1, np.nan), np.ones(len(bins) - 1)
        self._mothers = []
        self.asfr_step[:, ti] = np.divide(births, women, out=np.zeros(len(births)), where=women > 0)*1000
        self.asfr[:, ti] = self.asfr_step[:, ti]
        self.results.tfr[ti] = self.asfr_step[:, ti].sum()*self.asfr_width/1000/self.t.dt_year # Per year, whatever the step
        return

    def finalize_results(self):
        super().finalize_results()
        res = self.results
        res.maternal_death[:] = self._md_delivery + res.antepartum[:] # Set, not added, so that finalizing again gives the same (and the same as during the run, unless the engine fills in flows only now)
        res.mmr[:] = sc.safedivide(res.maternal_death[:], res.birth[:], default=0)*100e3 # Antepartum deaths and deaths at delivery, per 100,000 births
        res.preterm_rate[:] = sc.safedivide(res.preterm[:], res.birth[:], default=0)
        res.mmr.parts = (1e5*res.maternal_death, res.birth) # Ratios of two flows, so over a period (summarize(), resample()) each is totaled, then divided
        res.preterm_rate.parts = (res.preterm, res.birth)
        inds = self.match_time_inds()
        res.cbr[:] = sc.safedivide(res.birth[:], self.sim.results.alive[inds], default=0)*1000/self.t.dt_year if 'alive' in self.sim.results else 0 # Per 1,000 people per year
        tdim = min(int(1/self.t.dt_year), self.t.npts) # The ASFR as rolling annual sums
        cs = np.cumsum(self.asfr_step, axis=1)
        asfr = np.zeros_like(self.asfr_step)
        asfr[:, tdim-1:] = cs[:, tdim-1:] - np.hstack([np.zeros((len(cs), 1)), cs[:, :-tdim]])
        self.asfr = asfr
        return

    def on_death(self, uids):
        """
        As agents: take the dead out of the states. The death of the last fetus of a pregnancy is a miscarriage or a
        stillbirth for the mother, by gestational age; a mother who dies while pregnant loses her fetuses, counted the
        same way; and a death before the age of 1 is an infant death for the mother.

        Args:
            uids (array): the agents who died
        """
        if not self.abm or not len(uids):
            return super().on_death(uids)
        ppl = self.sim.people
        engine = self.engine
        ti = engine.ti # Dated as the engine dates people's moves (see ss.solvers.Engine.ti)
        if self.fetal_agents:
            orphans = self._unborn(uids) # The fetuses of mothers who die while pregnant (who may have left P by antepartum already)
            pregnant = ss.uids(np.unique(ppl.parent.raw[orphans]))
            moms = ss.uids(np.unique(ppl.parent.raw[uids][self.fetal.raw[uids]])) # The mothers whose last fetus died, found before the deaths are taken out of the states
            moms = moms[self.P.raw[moms] & ppl.alive.raw[moms]]
            moms = moms[~np.isin(moms, ppl.parent.raw[self._unborn(moms)])]
        else:
            pregnant = uids[self.P.raw[uids]] # Without fetuses as agents, the mothers who die while pregnant
            moms = ss.uids()
        super().on_death(uids)
        thr = ss.solvers.convert(self.graph.pars.loss_threshold.raw, self.sim.unit_base)
        def lose(moms, force):
            ga = (ti - np.asarray(self.ti_P.raw[moms], dtype=float))*engine.dt
            late = ga >= thr
            for name,sel in [('stillbirth', late), ('miscarriage', ~late)]:
                these = moms[sel]
                if not len(these):
                    continue
                if force: # Back to NP, along the transition, so it is an event like any other
                    engine.force(these, self.graph.transitions[name], self.graph.states.NP)
                else:
                    engine.flowcounts[name] += engine.n_of(these)
                    engine.record_event(name, these)
            return
        if len(pregnant):
            if self.fetal_agents:
                ppl.request_death(orphans)
            lose(pregnant, force=False)
        if len(moms):
            lose(moms, force=True)
        age, parent = ppl.age.raw[uids], ppl.parent.raw[uids]
        self._nnd += np.count_nonzero((age >= 0) & (age <= 28/365) & ~self.fetal.raw[uids])
        infant = (age >= 0) & (age < 1) & (parent != ppl.parent.nan) & ~self.fetal.raw[uids]
        moms = ss.uids(np.unique(parent[infant]))
        moms = moms[ppl.alive.raw[moms]]
        engine.record_event('infant_death', moms)
        lact = moms[self.lactating.raw[moms]]
        self.ti_weaned[lact] = np.minimum(self.ti_weaned[lact], self.ti) # Breastfeeding stops, at the start of the next step (see step())
        if self.callbacks and engine._started: # The events of these deaths (losses, infant deaths) are recorded after the step's callbacks, and are no longer news by the next step's
            self.run_callbacks()
        return

    def conception_rate(self, sim):
        """
        The hazard of conception, per year, for each agent (by UID) or each group: the fertility rate (in the year a
        pregnancy starting now would end, if given by year, and by default at the age it would end: see `fertility_age`),
        rescaled from all fecund women to those not pregnant; 0 for anyone not fecund

        An override can instead take `(sim, uids)` and return a rate for each of those agents (as agents only), e.g.
        `ss.peryear(table[self.method[uids]])`, rather than one for every slot of the raw arrays.

        Args:
            sim (Sim): the sim
        """
        return self._conception_agents(sim) if self.abm else self._conception_groups(sim)

    def _fertility_now(self):
        """ The fertility rate of each age group, per woman-year, in the year a pregnancy starting now would end (the nearest year of a table, which is interpolated to every year: see `standardize_fertility_data()`), and the edges of the age groups (None for one rate for everyone) """
        frd = self.fertility_rate_data
        if isinstance(frd, ss.Rate): # One rate, as data with one value: per woman-year (the hazard, for a probability), rescaled as the data are
            return np.array([ss.solvers.convert(frd, 'year')], dtype=float), None
        year = self.t.now('year') + self.mean_dur_pregnancy
        rows, years, ages = self.fertility_rows
        return rows[years[sc.findnearest(years, year)]], ages

    def _age_shift(self):
        """ How much older than now the rates' ages are, in years: the mean duration of pregnancy for rates by age at delivery (`fertility_age='delivery'`), else 0 """
        return self.mean_dur_pregnancy if self.pars.fertility_age == 'delivery' else 0.0

    def _conception_agents(self, sim):
        """ `conception_rate()` as agents: for each slot of the arrays, by the woman's age group (at delivery or at conception: see `fertility_age`) """
        pars = self.pars
        ppl = sim.people
        age = ppl.age.raw
        shift = self._age_shift()
        fecund = ppl.female.raw & (age >= pars.min_age - shift) & (age < pars.max_age - shift) & ppl.alive.raw
        fertile = fecund & ~self.infertile.raw
        idx = np.flatnonzero(fecund) # Those who can conceive: few, against the slots of the arrays
        vals, edges = self._fertility_now()
        bins = np.zeros(len(idx), dtype=int) if edges is None else np.clip(ppl.age_bins(edges - shift)[idx] - 1, 0, len(vals) - 1) # The age groups at delivery (age + shift) are those of age against edges - shift
        total = np.bincount(bins, minlength=len(vals)) # From all fecund women to those not pregnant, by age group
        preg = np.bincount(bins[self.P.raw[idx]], minlength=len(vals))
        vals = vals*np.divide(total, total - preg, out=np.zeros(len(vals)), where=total > preg)
        out = np.zeros(len(age))
        out[idx] = vals[bins]*(pars.rel_fertility/pars.rate_per)*fertile[idx]
        return ss.peryear(out)

    def _conception_groups(self, sim):
        """ `conception_rate()` as compartments: for each group, by its age (at delivery or at conception: see `fertility_age`), with the mean of infertility (which is not a dimension) """
        pars = self.pars
        engine = self.engine
        age = np.asarray(sim.people.age.raw, dtype=float)[:sim.groups.n_groups] + self._age_shift()
        female = engine.selector.select(ss.person.female)[0]
        fecund = female*((age >= pars.min_age) & (age < pars.max_age))
        n_np, n_p = engine.count([self.graph.states.NP], total=False), engine.count([self.graph.states.P], total=False)
        p_inf = pars.p_infertile.pars.p if isinstance(pars.p_infertile, ss.bernoulli) else pars.p_infertile
        fertile = fecund*(1 - p_inf)
        vals, edges = self._fertility_now()
        bins = np.zeros(len(age), dtype=int) if edges is None else np.clip(np.digitize(age, edges) - 1, 0, len(vals) - 1)
        rate = vals[bins]*(pars.rel_fertility/pars.rate_per)*np.divide(n_np + n_p, n_np, out=np.zeros(len(age)), where=n_np > 0) # From all women to those not pregnant
        return ss.peryear(rate*fertile)

    def standardize_fertility_data(self):
        """ The fertility rates (`fertility_rate=` as given, with `columns=` for a table): a rate, or by year and age, with 1-year steps (interpolated between the years given) and a 0 past the last age group """
        fertility_rate = ss.utils.standardize_data(data=self.fertility_data, metadata=self.metadata)
        if isinstance(fertility_rate, (pd.Series, pd.DataFrame)):
            fertility_rate = fertility_rate.unstack()
            fertility_rate = fertility_rate.reindex(np.arange(fertility_rate.index.min(), fertility_rate.index.max() + 1)).interpolate() # Interpolate to 1-year steps (unlike the tables of ss.Births and ss.Deaths, which hold: see period_year())
            ages = np.sort(fertility_rate.columns.values)
            width = ages[-1] - ages[-2] if len(ages) > 1 else 1 # The last group is as wide as the one before it (e.g. 45-49 in 5-year groups)
            fertility_rate[ages[-1] + width] = 0
            if fertility_rate.isna().any(axis=None):
                errormsg = f'Fertility rate data has missing values; age bins must be consistent across all years. Data:\n{fertility_rate}'
                raise ValueError(errormsg)
        if sc.isnumber(fertility_rate): # A bare number: per woman per year (or per rate_per women), divided by rate_per in conception_rate()
            return ss.peryear(fertility_rate)
        return fertility_rate
