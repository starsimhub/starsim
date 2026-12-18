"""
Data by place: ages, populations, birth and death rates, contact matrices, and administrative units

The model objects that take a place by name read their tables from here: `ss.population('Kenya')`,
`ss.contacts('Kenya')`, `ss.geo.geography('Kenya', level=1)`, `ss.Births(birth_rate='Kenya')`,
`ss.Deaths(death_rate='Kenya')`, and `ss.Pregnancy(fertility_rate='Kenya')`; those are the way in, and this module is
internal. The data comes from `starsim_data` (https://github.com/starsimhub/starsim_data), which bundles what is
small and common and fetches the rest on demand. Each lookup returns the data with a
record of where it came from (`ref`; for a table, in `.attrs['ref']`), which `sim.describe()` shows.

Used with: agents and compartments; declared and coded modules
"""
# Authorship: written by AI, reviewed by humans

import re
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss

__all__ = ['age', 'population_table', 'rates', 'contacts_table', 'geography_table', 'world', 'age_split', 'younger_than', 'age_labels', 'age_edges', 'starsim_data']

layers = ['all', 'home', 'school', 'work', 'community'] # The settings of the contact matrices
studies = ['prem', 'prem2021', 'prem2017', 'mistry2021', 'mistry2021_us'] # The studies of the contact matrices (see contacts_table())


# The default ages of the people of a declared model, as a guess: the world's population in 2024 by 5-year age group
# (the last is 100 and over), in millions; the sum of the 187 countries of the UN World Population Prospects 2024 in starsim_data
world = sc.obj(
    ages   = np.arange(0, 101, 5, dtype=float),
    counts = np.array([664.2, 666.0, 663.6, 647.4, 625.3, 609.7, 601.1, 566.7, 530.8, 498.0, 452.7,
                       410.7, 353.9, 296.2, 219.8, 154.3, 98.6, 49.7, 19.8, 4.7, 0.6]),
    guess  = "ages as the world's population in 2024",
)


def age_labels(edges):
    """ The label of each age group from its lower edge, as a stratification by age labels them, e.g. '0-4', '5-9', and '75+' (a single year is '3') """
    ends = list(edges[1:]) + [None]
    return [f'{lo:n}+' if hi is None else f'{lo:n}' if hi - lo <= 1 else f'{lo:n}-{hi-1:n}' for lo,hi in zip(edges, ends)]


age_label = r'\d+(\.\d+)?(-\d+(\.\d+)?|\+)?|\[\d+(\.\d+)?,\s*(\d+(\.\d+)?|Inf)\)' # '0-4', '75+', '3', or as an interval, '[0,5)' and '[65,Inf)' (as R's cut() and socialmixr label them)


def age_edges(labels):
    """ The lower edge of each age group from its label ('0-4', '75+', '3', or '[0,5)'), as floats: the inverse of `age_labels()` """
    return [float(re.split(r'[-,+]', str(label).strip().lstrip('['))[0]) for label in labels]


def is_age_index(index):
    """ Whether a table's index is by age group: named "age", or labeled as `age_labels()` labels them ('0-4', '75+', or '3') or as intervals ('[0,5)', '[65,Inf)'), and not just the positions of the rows (a RangeIndex) """
    if index.name == 'age':
        return True
    return not isinstance(index, pd.RangeIndex) and len(index) > 0 and all(re.fullmatch(age_label, str(label).strip()) for label in index)


def age_pyramid(sim, strat=None):
    """
    The people by 5-year age group (their lower edges, and the number in each) that a sim's ages come from:
    a named population's, or, as a guess, the world's; None if there is no named population and the split of
    the age groups was given

    Args:
        sim (Sim): the sim
        strat (Strat): the age stratification, if any
    """
    named = metadata_of(sim) # Set when the sim is initialized (see ss.solvers.build.init_named_people()), as is given_pyramid
    if named is not None:
        return named.ages, named.counts
    if sim.given_pyramid is not None:
        return sim.given_pyramid
    if strat is None or strat.guessed.get('fractions') == world.guess:
        return world.ages, world.counts
    return None


def metadata_of(sim):
    """ Where a sim's population came from, if it is a place's (`ss.population('Kenya')`), and its data: `sim.people.metadata`, or that of the people given until the sim has made its own; not for the user """
    people = sim.__dict__.get('people')
    if people is None:
        people = sim.pars.get('people')
    return getattr(people, 'metadata', None)


def pyramid_of(people, edges=None):
    """ The ages that people given to a sim (`ss.People(age_data=...)`) are drawn from, by age group (their lower edges, by default 5-year groups to the oldest, and the number in each); not for the user """
    dist = sc.dcp(people.age.default)
    dist.init(force=True)
    ages = np.asarray(dist.rvs(100_000))
    edges = np.arange(0, ages.max()//5*5 + 5, 5) if edges is None else np.asarray(edges) # Not only to 100, as the world's are, so that people over 100 stay as old
    counts = np.histogram(ages, bins=np.append(edges, np.inf))[0]
    return edges, counts


def end_of(ages):
    """ Where the last, open-ended age group (e.g. 100 and over) is taken to end: as wide as the group before it (5 years, or 1 for single years) """
    return ages[-1] + (ages[-1] - ages[-2] if len(ages) > 1 else 5)


def to_age_data(ages, counts):
    """ The `age_data` of `ss.People` for counts by age group (the last, e.g. 100 and over, taken to end one group on: see `end_of()`); not for the user """
    return np.column_stack([np.append(ages, end_of(ages)), np.append(counts, 0)])


def age(place='world', year=None):
    """
    The ages of a place's people, as the `age_data` of `ss.People`: counts by 5-year age group

    Args:
        place (str): a country, by name or code, or 'world' (the world's population in 2024, which needs no download)
        year (int): the year (default: the year of the data); not for 'world'

    Examples:
        ```python
        ppl = ss.People(10_000, age_data=ss.internals.data.age('Kenya', year=2020))
        ```
    """
    if place == 'world':
        if year is not None:
            errormsg = f"year={year} is not available for the world's ages, which are those of 2024; give a country for another year"
            raise ValueError(errormsg)
        return to_age_data(world.ages, world.counts)
    df = population_table(place, year=year)
    return to_age_data(np.array(age_edges(df.index)), (df.female + df.male).values)


def age_split(edges, ages, counts):
    """
    The fraction of people in each age group, from counts by 5-year age group, with ages uniform within each

    Args:
        edges (array): the lower edge of each age group; the last is open-ended
        ages (array): the lower edge of each 5-year group of the counts
        counts (array): the number of people in each
    """
    out = np.diff(younger_than(ages, counts)(np.append(edges, np.inf)))
    return out/out.sum() # Of the people the groups hold (none younger than the first)


def younger_than(ages, counts):
    """
    The fraction of people younger than an age, as a function of the age, from counts by age group (e.g. by 5 years), with ages uniform within each group (the last taken to end one group on)

    Args:
        ages (array): the lower edge of each group
        counts (array): the number of people in each

    Example:
        ```python
        frac = ss.internals.data.younger_than(ss.internals.data.world.ages, ss.internals.data.world.counts)
        frac(15) # The fraction of the world's people under 15
        ```
    """
    ends = np.append(ages, end_of(ages))
    cum = np.append(0, np.cumsum(counts))
    return lambda x: np.interp(x, ends, cum/cum[-1])


def starsim_data():
    """ The `starsim_data` package, which has the data by place, imported when it is first used """
    try:
        import starsim_data as ssd
    except ImportError as E:
        errormsg = 'Data by place (ss.internals.data, ss.population("Kenya"), ss.contacts("Kenya")) comes from the starsim_data package: pip install starsim_data'
        raise ImportError(errormsg) from E
    return ssd


def unknown(place, E, what='place'):
    """ The `KeyError` to raise for a place that starsim_data cannot resolve, with its suggestions, e.g. `raise unknown(place, E) from E` """
    msg = str(E).strip('"\'')
    return sc.KeyNotFoundError(f'the {what} "{place}" was not found in starsim_data: {msg}.')


def subnational(ssd, place):
    """ Whether a place is a unit within a country, such as a US state ('United States:Massachusetts'), whose data are its own datasets """
    try:
        return ssd.locations.SEP in ssd.resolve(place)
    except KeyError as E:
        raise unknown(place, E) from E


def fetch(ssd, place, which, **kwargs):
    """ Data that starsim_data does not bundle, downloaded on first use into its cache; a KeyError (an unknown place) is left to the caller """
    try:
        return ssd.fetch(place, which=which, **kwargs)
    except OSError as E: # No connection, or the file is not where the registry says
        errormsg = f'The data "{which}" for "{place}" is not bundled with starsim_data, and could not be downloaded into its cache ({ssd.cache_dir()}): {E}'
        raise ConnectionError(errormsg) from E


def ref(ssd, df, **kwargs):
    """ Where the data came from: the package, its version, and the dataset's own provenance """
    prov = df.attrs.get('provenance', {})
    out = dict(provider='starsim_data', version=ssd.__version__, **kwargs)
    for key,name in dict(source='study', license='license', population_source='population', population_year='population_year').items():
        if prov.get(key) is not None:
            out[name] = str(prov[key])
    return out


def nodes(ssd, place, level, year):
    """ The node table of one place at one level: bundled where it can be, else fetched """
    bundled = level in ssd.registry.dataset('nodes').levels
    try:
        if year is None and bundled:
            df = ssd.load_nodes(place, level=level)
            missing = df.population.isna().values
            if missing.any(): # WorldPop has no population for these (e.g. Kiribati): the rest of the national total, shared by area
                national = float(ssd.load_nodes(place, level=0).population.iloc[0])
                rest = max(national - df.population[~missing].sum(), 0)
                df = df.copy()
                df.loc[missing, 'population'] = rest*df.area_km2[missing]/df.area_km2[missing].sum()
                ss.warn(f'starsim_data has no population for {missing.sum()} of the {len(df)} units of {place} at level {level}; they share the rest of the national total by area, which is a guess: give populations= by hand if it matters')
        else: # Another year, or a finer level: fetched (this needs starsim_data's geospatial extra)
            df = ssd.fetch_nodes(place, level=level, year=year)
    except KeyError as E:
        raise unknown(place, E) from E
    if not len(df):
        raise unknown(place, f'it has no administrative units at level {level}')
    return df


def geography_table(place, level=1, year=None, places=None):
    """
    The administrative units of a place, for `ss.geo.geography('Kenya', level=1)`

    Args:
        place (str/list): a country, by name or code ('Kenya', 'KE', 'KEN'), or several
        level (int/str): the administrative level: 0 for each country, 1 for its first-level units (counties, provinces, states), 2 for the next
        year (int): the year of the populations (default: those bundled, without a download)
        places (list): only these units, by name, `dot_name` ('Kenya:Nairobi'), or p-code

    Returns:
        A dict of `names`, `pop`, `lat`, `lon`, `area` (km²), `codes` (p-codes), `adjacency` (or None), and `ref`
    """
    ssd = starsim_data()
    level = ssd.parse_level(level)
    many = isinstance(place, (list, tuple))
    frames = [nodes(ssd, p, level, year) for p in sc.tolist(place)]
    df = sc.dataframe.cat(*frames) if many else frames[0]
    if places is not None:
        wanted = set(sc.tolist(places))
        keep = df.name.isin(wanted) | df.dot_name.isin(wanted) | df.pcode.isin(wanted)
        missing = wanted - set(df.name) - set(df.dot_name) - set(df.pcode)
        if missing:
            raise unknown(sc.strjoin(sorted(missing)), f'not among the {len(df)} units of {sc.strjoin(sc.tolist(place))} at level {level}', what='unit')
        df = df[keep.values]
    if many: # Each with its country, e.g. 'Kenya:Busia' and 'Uganda:Busia'
        names = list(df.dot_name)
    elif df.name.is_unique:
        names = list(df.name)
    else: # The path below the country, e.g. 'Nairobi:Westlands'
        names = [n.split(':', 1)[-1] for n in df.dot_name]
    adjacency = None
    if level > 0 and hasattr(ssd, 'adjacency'): # Which units share a border, where starsim_data has it (within each country)
        pos = {key:i for i,key in enumerate(df.dot_name)}
        adjacency = np.zeros((len(df), len(df)), dtype=bool)
        try:
            for p,frame in zip(sc.tolist(place), frames):
                a = ssd.adjacency(p, level=level, nodes=frame) # A fetched table carries its own borders
                for src,dst in zip(*np.nonzero(a.values)):
                    i, j = pos.get(a.index[src]), pos.get(a.columns[dst])
                    if i is not None and j is not None:
                        adjacency[i, j] = True
        except ValueError: # Not available at this level
            adjacency = None
    info = ref(ssd, frames[0], place=place, level=level, year=year, places=None if places is None else list(names), boundaries=sc.strjoin(sorted(set(df.source))))
    return dict(names=names, pop=df.population.values.astype(float), lat=df.lat.values.astype(float), lon=df.lon.values.astype(float),
                area=df.area_km2.values.astype(float), codes=list(df.pcode), adjacency=adjacency, ref=info)


def rates(place, which, revision=None):
    """
    The UN World Population Prospects birth, death, fertility, or net migration rates of a named place, for `ss.Births(birth_rate='Kenya')`, `ss.Deaths(death_rate='Kenya')`, and `ss.Pregnancy(fertility_rate='Kenya')`

    The rates are:

    - 'births': crude birth rates per 1,000 people, by year
    - 'deaths': death rates per person, by year, sex, and age
    - 'fertility': age-specific fertility rates per 1,000 women, by year and 5-year age group
    - 'migration': crude net migration rates per 1,000 people, by year (arrivals less departures)

    Args:
        place (str): a country, by name or code
        which (str): 'births', 'deaths', 'fertility', or 'migration' (see above)
        revision (str): the WPP revision (default: the latest bundled)
    """
    ssd = starsim_data()
    if which not in ssd.list_datasets(): # A series added in a later version, e.g. fertility (2.1.0)
        errormsg = f'The data "{which}" are not in starsim_data {ssd.__version__}; a newer version has them: pip install -U starsim_data'
        raise ImportError(errormsg)
    try:
        return ssd.load(place, which=which, revision=revision)
    except KeyError as E:
        raise unknown(place, E) from E


def population_table(place, year=None, revision=None, single_years=False):
    """
    The population of a named place by age and sex, for `ss.population('Kenya', year=2024)`

    For a country, the UN World Population Prospects give it every ten years (1950 to 2100); a year in
    between is interpolated along birth cohorts (the people aged 30 in 2005 are between those aged 25 in
    2000 and those aged 35 in 2010), so that a large or small cohort keeps its place in the pyramid. For a US state, the US Census gives it for 2023
    only, by single year of age to 84+, and not by sex: it is grouped by 5 years (the last group, 80+,
    is taken to end at 85, as `ss.People` reads it), and split evenly between women and men.

    With `single_years=True`, the counts are by single year of age instead: a country's 5-year groups are split smoothly
    (a monotone cubic through the cumulative counts, which keeps each group's total), to 104 (the last, 100 and over, is
    taken to end at 105); a US state's are the Census's own, to 84+.

    Args:
        place (str): a country, by name or code; or a US state, e.g. 'United States:Massachusetts' (downloaded on first use)
        year (int): the year (default: the year of the WPP revision, e.g. 2024); a US state has only 2023, which is used with a note for any other
        revision (str): the WPP revision (default: the latest bundled); not for a US state
        single_years (bool): by single year of age, rather than by 5-year age group

    Returns:
        A dataframe of the number of women and of men (columns `female` and `male`) in each 5-year age group (the index, labeled '0-4', '5-9', ..., '100+', or '80+' for a US state), or each year of age ('0', '1', ..., '104+'), with where it came from in `.attrs['ref']`

    Examples:
        ```python
        pop = ss.internals.data.population_table('Kenya', year=2024)
        pop.loc['0-4'].sum() # Children under 5
        pop.attrs['ref']['study'] # The source
        ss.internals.data.population_table('Kenya', year=2024, single_years=True).loc['15'] # Women and men aged 15
        ```
    """
    ssd = starsim_data()
    if subnational(ssd, place):
        return subnational_population(ssd, place, year, revision, single_years)
    return national_population(ssd, place, year, revision, single_years)


def subnational_population(ssd, place, year=None, revision=None, single_years=False):
    """ The population of a place within a country, for `population_table()`: one year (any other is noted), by single year of age, grouped by 5 years and split evenly by sex (starsim_data has these only for US states, from the US Census) """
    if revision is not None:
        errormsg = f'revision={revision} is a revision of the UN World Population Prospects, which are national; the population of {place} is from the US Census'
        raise ValueError(errormsg)
    try:
        df = fetch(ssd, place, 'population_us')
    except KeyError as E:
        raise unknown(place, E) from E
    data_year = int(df.Time.iloc[0])
    if year is not None and year != data_year:
        ss.note(f'the population of {place} is that of {data_year}, the only year starsim_data has for it, not {year}')
    single = df.sort_values('AgeGrp').Value.values.astype(float)
    ages = np.arange(0, len(single), 1 if single_years else 5, dtype=float)
    both = single if single_years else np.add.reduceat(single, ages.astype(int)) # By 5-year age group
    info = ref(ssd, df, place=place, year=data_year, location=df.attrs.get('location'))
    return by_age(ages, dict(female=both/2, male=both/2), info)


def national_population(ssd, place, year=None, revision=None, single_years=False):
    """ The population of a country, from the UN World Population Prospects, for `population_table()`: by 5-year age group (or single year of age) and sex, interpolated between its years along birth cohorts """
    try:
        df = ssd.load(place, which='population', revision=revision)
    except KeyError as E:
        raise unknown(place, E) from E
    rev = df.attrs.get('provenance', {}).get('revision')
    year = int(sc.ifelse(year, int(rev) if rev else 2024))
    years = np.array(sorted(set(df.Time)))
    if not years[0] <= year <= years[-1]:
        errormsg = f'year={year} is outside the years of the UN World Population Prospects ({years[0]} to {years[-1]})'
        raise ValueError(errormsg)
    ages = np.array(sorted(set(df.AgeGrp)), dtype=float)
    counts = {}
    for sex in ['Female', 'Male']:
        table = df[df.Sex == sex].pivot(index='Time', columns='AgeGrp', values='Value').loc[years, ages.astype(int)].values.astype(float) # float64, so that the cumulative counts are exact
        counts[sex] = along_cohorts(year, years, ages, table, single_years)
    info = ref(ssd, df, place=place, year=int(year), location=df.attrs.get('location'), revision=rev)
    edges = np.arange(len(counts['Female']), dtype=float) if single_years else ages
    return by_age(edges, dict(female=counts['Female'], male=counts['Male']), info)


def along_cohorts(year, years, ages, table, single_years=False):
    """
    Counts by 5-year age group (or single year of age) in a year, from those in the years of the data (each a row of `table`), interpolated along birth cohorts

    The counts are split into single years of age, smoothly (a monotone cubic through the cumulative counts, which keeps each
    group's total), and each cohort is followed between the years of the data on either side: in 2005, the people aged 30 are
    between those aged 25 in 2000 and those aged 35 in 2010, not between those aged 30 in both. Interpolating each age group in
    place instead misses cohorts larger or smaller than those around them. Those born since the year before are taken from the
    year after alone, and those too old to follow to it are interpolated in place. Not for the user.
    """
    from scipy.interpolate import PchipInterpolator # Imported here, since only a named population between the years of the data needs it
    j = min(np.searchsorted(years, year, side='right') - 1, len(years) - 2) # The year of the data before (or at) this one
    k, gap = year - years[j], years[j+1] - years[j]
    end = int(end_of(ages)) # The last group (100 and over) is taken to end one group on, as ss.People reads it
    single = lambda counts: np.diff(PchipInterpolator(np.append(ages, end), np.append(0, np.cumsum(counts)))(np.arange(end + 1)))
    if k == 0:
        return single(table[j]) if single_years else table[j].astype(float)
    before, after = single(table[j]), single(table[j+1])
    w = k/gap
    age = np.arange(end)
    age_before, age_after = age - k, age + gap - k # The ages of this year's people in the years of the data before and after
    out = (1 - w)*before + w*after # In place, for those too old to follow
    follow = age_after < end
    born = follow & (age_before < 0)
    both = follow & (age_before >= 0)
    out[born] = after[age_after[born]]
    out[both] = (1 - w)*before[age_before[both]] + w*after[age_after[both]]
    return out if single_years else np.add.reduceat(out, (ages - ages[0]).astype(int))


def by_age(edges, cols, info):
    """ A table by age group, labeled from the lower edges, with where it came from in `.attrs['ref']`; not for the user """
    df = pd.DataFrame(cols, index=pd.Index(age_labels(edges), name='age'))
    df.attrs['ref'] = info
    return df


def contacts_table(place, study=None, layer='all'):
    """
    A contact matrix by age for a named place, for `ss.contacts('Kenya')`

    The studies (all but the first are downloaded on first use):

    - 'prem2021': Prem et al. 2021, bundled; 177 places
    - 'prem': Prem 2021, with Prem 2017 for the places it lacks; 187 places
    - 'prem2017': Prem et al. 2017; 152 places
    - 'mistry2021': Mistry et al. 2021, by single year of age; 36 places
    - 'mistry2021_us': Mistry et al. 2021 for the 50 US states and DC, by single year of age

    Args:
        place (str): a country, by name or code; or a US state, e.g. 'United States:Massachusetts'
        study (str): the study the matrix is from (see above); by default, for a country, Prem 2021 where it has the country (bundled, so no download), else Prem 2017 (e.g. for Japan and Australia); for a US state, 'mistry2021_us'
        layer (str): the setting: 'all', 'home', 'school', 'work', or 'community', e.g. 'school' to model school closures

    Returns:
        A dataframe of the contacts a day that a person in each age group (a row) has with people in each (a column), with the groups labeled '0-4', '5-9', ..., '75+' (or by single year of age), and where it came from in `.attrs['ref']`; `ss.contacts()` takes it

    Examples:
        ```python
        school = ss.internals.data.contacts_table('Kenya', layer='school')
        school.loc['10-14', '10-14'] # Contacts a day of a child aged 10-14 at school with children aged 10-14
        mixing = ss.contacts(school) # The same as ss.contacts('Kenya', layer='school')
        ```
    """
    ssd = starsim_data()
    source = study # The dataset's key in starsim_data
    if source is None and subnational(ssd, place):
        source = 'mistry2021_us'
    elif source is None: # Prem 2021, bundled, where it has the place; else Prem 2017, fetched
        try:
            key = ssd.resolve(place)
        except KeyError as E:
            raise unknown(place, E) from E
        source = 'prem2021' if key in ssd.list_locations('prem2021') else 'prem'
    if layer not in layers:
        errormsg = f'layer="{layer}" is not one of the settings of the contact matrices: {sc.strjoin(layers)}'
        raise ValueError(errormsg)
    try:
        ds = ssd.registry.dataset(source)
    except ValueError as E:
        errormsg = f'study="{source}" is not a contact matrix in starsim_data: {E}'
        raise ValueError(errormsg) from E
    try:
        df = ssd.load(place, which=source, kind=layer) if ds.tier == 0 else fetch(ssd, place, source, kind=layer)
    except KeyError as E:
        try:
            key = ssd.resolve(place)
        except KeyError:
            raise unknown(place, E) from E
        others = [s for s in studies if s != source and key in ssd.list_locations(s)]
        hint = f'; it is in {sc.strjoin(others)}, e.g. ss.contacts("{place}", study="{others[0]}")' if others else ''
        raise sc.KeyNotFoundError(f'"{source}" has no contact matrix for {key}{hint}.')
    labels = age_labels([float(a) for a in df.index])
    out = pd.DataFrame(df.values.astype(float), index=pd.Index(labels, name='age'), columns=pd.Index(labels, name='contact age'))
    out.attrs['ref'] = ref(ssd, df, place=place, source=source, layer=layer, location=df.attrs.get('location'))
    return out
