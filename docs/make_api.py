"""
Generate a machine-readable index of the Starsim API.

The whole public Starsim API fits in a single file, which makes it possible for a
tool (an IDE, a documentation search, or an LLM agent) to load the entire map of
the library in one shot. This script introspects `starsim` and `starsim.library`
and projects them into three artifacts, all generated from the same data and all
published with the docs (e.g. <https://docs.starsim.org/llms.txt>):

- `api.json`: the canonical index, as structured data
- `llms.txt`: a compact Markdown index (name, signature, summary, default parameters, aliases, and each class's own public methods; for the entries for extending Starsim, only the name, signature, and summary)
- `llms-full.txt`: as above, plus the canonical example for each entry

This is a docs build tool: nothing here is part of the Starsim package itself.

The artifacts are not committed to the repository: they are generated when the
docs are built. To generate them manually:

    cd docs && python make_api.py
"""

import re
import inspect
import textwrap
import warnings
import sciris as sc
import starsim as ss
import starsim.library as ssl

__all__ = ['make_index', 'load', 'write']

thisdir = sc.thispath(__file__)
jsonfile = thisdir / 'api.json'
llmsfile = thisdir / 'llms.txt'
llmsfullfile = thisdir / 'llms-full.txt'

max_summary = 300 # Maximum number of characters in a summary
max_par = 80 # Maximum number of characters in a default parameter value
max_example = 12 # Maximum number of lines in an example
max_method = 90 # Maximum number of characters in the summary of a method
skip_methods = ['disp', 'brief', 'show', 'to_str'] # Display methods, which every class has

description = 'A fast, flexible disease modeling framework, from compartments to agents'
notes = [
    'Starsim is a framework for modeling the spread of disease, as compartments (deterministic or stochastic, in one place or many) or as agents on dynamic transmission networks, including co-transmission of multiple diseases and the effect of interventions. A sim with `solver="auto"` (the default) runs as compartments if it can, and as agents if it needs them.',
    'This index is for the version in its title, and each version of Starsim differs from the others: check each name against it before using it. If the version installed (`ss.__version__`) is another, use its own guide and lookup instead: `starsim ai show` prints the guide for AI agents (and lists the skills), and `starsim help <name>` gives a name\'s docs from the installed version.',
    'Everything in the core package is available from the top level: `import starsim as ss`, then e.g. `ss.Sim()`. Do not import submodules directly.',
    'Example and reference modules (e.g. `ssl.Cholera`) are in the library: `import starsim.library as ssl`. They are illustrative rather than validated.',
    'Signatures are as introspected from the current version; summaries are the first paragraph of each docstring.',
    'Module arguments default to `None` in the signature; the actual defaults are listed as "Default pars", and can be overridden by keyword or via `pars=dict(...)`.',
    'Entries marked "for extending Starsim" are for writing modules as code or extending Starsim itself (base classes, arrays, and helpers); a model declared from states and transitions does not need them. Their default pars and methods are in llms-full.txt.',
    'Aliases are alternative names for the same object; the canonical name is the one listed, and is the one to prefer when writing new code.',
    'Methods are listed under the class that defines them (e.g. `ss.Result.select()` under `ss.Result`), not under each subclass that inherits them, and only those that the documentation uses; the others are internal.',
    'To upgrade code written for Starsim v3, run `python -m starsim.converters.migrate <path>` (`--check` only lists the changes), then follow the [migration guide](https://raw.githubusercontent.com/starsimhub/starsim/main/docs/migration/v3_v4.md), which also lists what runs without an error but gives different numbers; `starsim ai show migrate-starsim3` prints the skill for AI agents.',
    'Any model that is not in the library (an SIRS, an SEIRS, a model with more states) is written as a declared disease: `S, I, R = ss.states(3)`, then `ss.Disease(S >> I @ beta * I, I >> R @ ss.days(7), R >> S @ ss.days(90))`. There a duration alone (`ss.days(7)`) is the mean of an exponential. The names for declaring a model are in "Declaring a model", below.',
    'A branch is one transition with several destinations, `I >> {R: None, ss.dead: 0.01} @ ss.days(10)` (1% die and the rest, `None`, recover; results `<name>.R` and `<name>.dead`), or, for branches with durations of their own, separate transitions with `p=`: `ss.Transition(I, H, dur=ss.days(4), p=0.1)` and `ss.Transition(I, R, dur=ss.days(8), p=None)`. `ss.dead` is where deaths go, `ss.unborn` where births come from, and `ss.outside` where people arrive from and leave to alive.',
    'β is a rate per contact. With no network, everyone mixes with one contact per unit of time (a day, in a model in days), so R0 = β × the infectious period; a network or contact matrix multiplies R0 by its mean contacts (`ss.RandomNet()` has 10 at a time). `sim.describe()` gives the resulting R0.',
    'To match a model written in discrete daily steps (a chain binomial, or a discrete-time odin model), use `solver=ss.solvers.binomial(substeps=1)`, or `ss.solvers.ode(integrator="discrete")` for its expected value; the default substeps give the continuous-time answer, which differs.',
    'The library `ss.SIR`, `ss.SIS`, and `ss.SEIR` are the textbook models: a duration is the mean of an exponential, and nobody dies of the infection unless `p_death` is given. Starsim v3\'s versions (lognormal `dur_inf`, `p_death=0.01`) are `ssl.AgentSIR`, `ssl.AgentSIS`, and `ssl.AgentSEIR`.',
    '`init_prev=` seeds the state a new infection enters (`E` in an SEIR, so nobody starts infectious); `init=dict(I=0.001)` starts a fraction of people in a named state, and `init_n=dict(I=10)` a number. A disease is named after its variable (`measles = ss.Disease(...)` gives `sim.results.measles`), unless given `name=`.',
    'The population of a sim is `total_pop=`, under every solver. `n_agents=` is the number of agents: giving it makes `solver="auto"` run as agents, and a compartmental run uses it as `total_pop` if that is not given.',
    'Many runs (`ss.parallel(sim, n_runs=10)`) give an `ss.MultiSim`, whose results have a run axis first: `msim.results.sir.infection.values` has one row per run, and `.median()` and `.quantiles()` summarize over the runs. `msim.sims` has the sim of each run.',
]

def _converters():
    """ A note listing the formats that can be read and written, from their registries, so that it can't go stale """
    importers, exporters = sorted(ss.converters.importers), sorted(ss.converters.exporters)
    return (f'Models from other frameworks are read into a sim with `ss.import_from(filename)` ({", ".join(importers)}; the code it wrote is `sim.imported.code`), '
            f'and a sim is written out with `ss.export_to(sim, format)` ({", ".join(exporters)}; `"python"` is a NumPy script with no Starsim). '
            'In a terminal, `starsim help <term>` looks a name or term up in the docs, and `starsim ai install` installs the skills for AI coding agents.')

links = [ # Extra pointers, following the llms.txt convention
    ('Documentation', 'https://docs.starsim.org', 'tutorials, user guide, and API reference'),
    ('Source', 'https://github.com/starsimhub/starsim', 'the Starsim repository'),
    ('Style guide', 'https://github.com/starsimhub/styleguide', 'the Starsim style guide'),
    ('Sciris', 'https://docs.sciris.org/llms.txt', 'the equivalent index for Sciris (`sc`), which Starsim uses extensively'),
]

source_url = 'https://raw.githubusercontent.com/starsimhub/starsim/main/docs'
guide_sections = ['tutorials', 'user_guide'] # The parts of the site to list, by sidebar and folder; a page's source is Markdown, so that is what agents are linked to

# The order the modules are listed in, from most to least commonly used; anything else is appended alphabetically
module_titles = sc.obj(
    sim           = 'Simulations',
    declaring     = 'Declaring a model',
    solvers       = 'Solvers',
    people        = 'People',
    modules       = 'Modules',
    diseases      = 'Diseases',
    networks      = 'Networks',
    demographics  = 'Demographics',
    interventions = 'Interventions',
    products      = 'Products',
    connectors    = 'Connectors',
    analyzers     = 'Analyzers',
    time          = 'Time, durations, and rates',
    dates         = 'Dates',
    timeline      = 'Timelines',
    distributions = 'Distributions',
    dists         = 'How distributions work',
    parameters    = 'Parameters',
    results       = 'Results',
    run           = 'Running multiple simulations',
    fitting       = 'Fitting to data',
    geo           = 'Places and movement',
    data          = 'Data by place',
    arrays        = 'Arrays and agent indexing',
    loop          = 'Integration loop',
    utils         = 'Utilities',
    debugtools    = 'Debugging tools',
    settings      = 'Settings',
    other         = 'Other',
)
module_order = list(module_titles.keys())

# The supported API under ss: what a modeler writes, and what someone extending Starsim (a module written as code, a
# distribution, a plotting function) also uses. Anything else that `import starsim as ss` exports is internal, so a callable
# at the top level that is in neither list is an error here, as is a listed name that no longer exists: add each new export
# to one list (or move it to its submodule), so that what the index presents as Starsim is chosen, not whatever dir(ss) has
modeling = '''
    Sim MultiSim parallel demo
    People population
    Disease SIR SIS SEIR State states pars par Transition move birth death lifetable immigration emigration migration outcome
    on attr mother ref transfer levels by timeseries seasonal now Strains immunity
    RandomNet DegreeNet SexualNet PrenatalNet PostnatalNet BreastfeedingNet MixingPool contacts
    Births Deaths Pregnancy preterm
    Event Delivery at_age capacity vaccinate screen treat Vaccine Diagnostic Treatment boxcar modify infection_log
    Result FlowResult StockResult RatioResult Results SimData
    years months weeks days Duration per prob freq peract perday perweek permonth peryear
    probperday probperweek probpermonth probperyear freqperday freqperweek freqpermonth freqperyear date schedule
    uniform normal truncnorm lognormal expon poisson nbinom binom beta_dist weibull gamma erlang constant randint
    bernoulli choose_n choice histogram random
    options style show save load import_from export_to diff_sims
'''.split()
objects = 'person dead outside unborn'.split() # Names that are not callable, but are what a declaration is written with
declaring = '''
    State states Transition par pars birth death immigration emigration migration lifetable outcome on attr mother ref
    transfer levels by move person dead outside unborn
'''.split() # Listed together, as "Declaring a model", whatever file each is in
extension = '''
    Module Network DynamicNetwork AgentDisease Demographics Intervention Product Connector Analyzer
    Arr FloatArr IntArr BoolArr BoolState CatArr TimeArr uids DateArray Timeline Dist multi_random
    register_modules compile jit plot_args return_fig ndict Pars SimPars TimePar Rate warn note CapabilityError AlreadyRunError
'''.split()

# The library subpackages, each listed after the core modules
libraries = sc.obj(
    diseases = 'Library: diseases',
    econ     = 'Library: health economics',
    mnch     = 'Library: maternal, newborn, and child health',
    networks = 'Library: networks',
)


def _getdoc(obj):
    """ Get an object's own docstring (not an inherited one, which may be from e.g. numpy) """
    doc = getattr(obj, '__doc__', None)
    if not isinstance(doc, str) and inspect.isclass(obj): # Some classes document themselves in __init__
        doc = getattr(getattr(obj, '__init__', None), '__doc__', None)
    if not isinstance(doc, str):
        return ''
    return inspect.cleandoc(doc) # Dedent, since Python ≥3.13 does this automatically but earlier versions do not


def _getsummary(obj, doc):
    """ Extract the first paragraph of a docstring, collapsed onto a single line """
    if not doc:
        if inspect.isclass(obj) and obj.__base__.__module__.startswith('starsim'): # e.g. ss.peryear, a subclass of ss.per
            return f'Subclass of `ss.{obj.__base__.__name__}`; see that entry for details.'
        return ''
    paragraphs = re.split(r'\n\s*\n', doc.strip())
    summary = ' '.join(paragraphs[0].split())
    if len(summary) > max_summary:
        summary = summary[:max_summary].rsplit(' ', 1)[0] + ' […]'
    return summary


def _getsignature(obj):
    """ Get the call signature of a function or class, falling back gracefully """
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError): # pragma: no cover # e.g. some C-implemented callables
        return '(...)'


def _getpars(obj):
    """ Get the default parameters of a module (or sim), by creating one with no arguments """
    if not (inspect.isclass(obj) and issubclass(obj, (ss.Module, ss.Sim))):
        return {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pars = obj().pars
    except Exception: # Some modules need arguments, e.g. a product for a vaccination intervention
        return {}

    out = {}
    for key,val in pars.items():
        if isinstance(val, ss.par): # A declared parameter: its value
            val = val.value
        if inspect.ismethod(val): # A default worked out by a method of the module, e.g. ss.Pregnancy's fertility_rate
            valstr = f'self.{val.__name__}()'
        else:
            valstr = ' '.join(repr(val).split()) # Collapse e.g. multiline array reprs
        valstr = re.sub(r' at 0x[0-9a-f]+', '', valstr) # Remove memory addresses, e.g. from functions, so the output is reproducible
        if type(val).__module__.startswith('starsim') and re.match(r'\w+\(', valstr): # A call, e.g. peryear(0.1) -> ss.peryear(0.1), but not a reference to another parameter (dur_imm)
            valstr = 'ss.' + valstr
        if len(valstr) > max_par:
            valstr = valstr[:max_par] + ' […]'
        out[key] = valstr
    return out


def _docnames():
    """ The names that the tutorials, user guide, and examples use as attributes (`.name`) or define as methods (`def name(self`), which are what is public """
    text = '\n'.join(path.read_text() for folder in ['tutorials', 'user_guide', 'examples'] for path in (thisdir/folder).rglob('*.qmd'))
    return set(re.findall(r'\.(\w+)', text)) | set(re.findall(r'def (\w+)\(self', text))


def _getmethods(obj, public):
    """ The public methods (with `()`) and properties that a class defines itself (of `public`, the names to keep), each with the first sentence of its docstring """
    if not inspect.isclass(obj):
        return {}
    out = {}
    for name,attr in vars(obj).items():
        if name.startswith('_') or name in skip_methods or name not in public:
            continue
        if isinstance(attr, (staticmethod, classmethod)):
            attr = attr.__func__
        if isinstance(attr, property):
            func, sig = attr.fget, ''
            if inspect.isfunction(getattr(func, '__self__', None)): # A method that Sciris makes a property (sc.objdict), e.g. ss.Results.append
                func, sig = func.__self__, '()'
        elif inspect.isfunction(attr):
            func, sig = attr, '()' # The signature is left out, to keep the file short
        else:
            continue
        doc = inspect.cleandoc(func.__doc__) if isinstance(getattr(func, '__doc__', None), str) else ''
        if not doc:
            continue
        summary = ' '.join(re.split(r'\n\s*\n', doc.strip())[0].split())
        summary = re.split(r'(?<=[a-z0-9)`])(?<!e\.g)(?<!i\.e)\. ', summary)[0].rstrip('.') # The first sentence
        if len(summary) > max_method:
            summary = summary[:max_method].rsplit(' ', 1)[0] + ' […]'
        out[f'{name}{sig}'] = summary
    return out


def _getexample(doc):
    """ Extract the canonical example: the first code block, preferring one under an "Example" heading """
    if not doc:
        return ''
    blocks = [(m.start(), m.group(1)) for m in re.finditer(r'```(?:python)?\n(.*?)```', doc, flags=re.DOTALL)]
    if not blocks:
        return ''
    heading = re.search(r'(?m)^\s*(?:\*\*)?Examples?(?:\*\*)?:', doc)
    example = None
    if heading:
        for start, block in blocks:
            if start > heading.start():
                example = block
                break
    if example is None:
        example = blocks[0][1]
    example = textwrap.dedent(example)
    lines = [line for line in example.strip('\n').rstrip().splitlines()]
    if len(lines) > max_example:
        lines = lines[:max_example] + ['# [...]']
    return '\n'.join(lines)


_deprecated = re.compile(r'(?i)^(?:\*{0,2}note:?\*{0,2}\s*)?(?:this (?:function|class|method) is deprecated|deprecated\b)')

def _isdeprecated(doc):
    """ Whether the docstring marks the object as deprecated (in the summary, or in a paragraph of its own) """
    if not doc:
        return False
    if 'deprecat' in _getsummary(None, doc).lower():
        return True
    paragraphs = re.split(r'\n\s*\n', doc.strip())
    return any(_deprecated.match(' '.join(paragraph.split())) for paragraph in paragraphs)


def _modulekey(module, prefix):
    """ Key for grouping entries by module, e.g. 'diseases' or 'library.diseases' """
    if prefix == 'ss.solvers': # The solvers to choose from, whichever file they are in
        return 'solvers'
    if prefix == 'ssl':
        parts = module.split('.') # e.g. starsim.library.diseases.cholera
        sub = parts[2] if len(parts) > 2 else 'other'
        return f'library.{sub}'
    if module.startswith('starsim.fitting.'): # Its files are one namespace, ss.fitting
        return 'fitting'
    short = module.rsplit('.', 1)[-1] if module else 'other'
    if short not in module_titles:
        short = 'other'
    return short


def _getnames(prefix):
    """ Get the public names to index for a namespace """
    if prefix == 'ss':
        exported = {name for name in dir(ss) if not name.startswith('_') and callable(getattr(ss, name)) and not inspect.ismodule(getattr(ss, name))}
        listed = set(modeling + extension)
        unlisted, missing = sorted(exported - listed), sorted(listed - exported)
        if unlisted or missing:
            errormsg = 'The supported API in make_api.py does not match what starsim exports:'
            errormsg += f'\n  exported but in neither list (add it to modeling or extension, or move it to its submodule): {unlisted}' if unlisted else ''
            errormsg += f'\n  listed but not exported (remove it): {missing}' if missing else ''
            raise ValueError(errormsg)
        return modeling + extension + objects
    elif prefix == 'ssl':
        return [name for name in ssl.__all__ if name not in libraries]
    elif prefix == 'ss.solvers': # Only the solvers to choose from; the engines are internal
        return [name for name in ss.solvers.solver_names if name != 'auto']
    return getattr(ss, prefix.removeprefix('ss.')).__all__ # e.g. ss.fitting


def make_index():
    """
    Introspect Starsim and return the API index as a dictionary.

    The index has the keys `version`, `description`, `notes`, `links`, `n_entries`,
    `aliases` (a mapping of alias name to canonical name), and `entries` (a list of
    records, each with `name`, `kind`, `module`, `signature`, `summary`, `pars`,
    `methods`, `example`, `aliases`, `deprecated`, and `extension`, whether it is for extending Starsim rather than modeling). Names include the namespace, e.g.
    `ss.SIR` or `ssl.Cholera`.

    Examples:
        ```python
        import make_api
        index = make_api.make_index()
        print(index['entries'][0])
        ```
    """
    entries = []
    aliasmap = {}
    public = _docnames()
    for prefix, namespace in [('ss', ss), ('ss.solvers', ss.solvers), ('ss.fitting', ss.fitting), ('ss.geo', ss.geo), ('ssl', ssl)]:

        # Group names by object, so aliases collapse into one entry
        groups = {} # Map id(obj) to the list of names pointing at it
        objs = {}
        for name in _getnames(prefix):
            obj = getattr(namespace, name)
            isobject = prefix == 'ss' and name in objects
            if inspect.ismodule(obj) or not (callable(obj) or isobject): # Skip submodules and data (e.g. ss.options)
                continue
            key = id(obj)
            groups.setdefault(key, []).append(name)
            objs[key] = obj

        for key, group in groups.items():
            obj = objs[key]
            realname = getattr(obj, '__name__', None)
            canonical = realname if realname in group else sorted(group, key=len)[0] # Prefer the object's own name
            aliases = sorted(f'{prefix}.{name}' for name in group if name != canonical)
            canonical = f'{prefix}.{canonical}'
            for alias in aliases:
                aliasmap[alias] = canonical
            doc = _getdoc(obj)
            isobject = prefix == 'ss' and canonical.removeprefix('ss.') in objects
            entries.append(dict(
                name       = canonical,
                kind       = 'object' if isobject else 'class' if inspect.isclass(obj) else 'function',
                module     = 'declaring' if prefix == 'ss' and canonical.removeprefix('ss.') in declaring else _modulekey(getattr(obj, '__module__', ''), prefix),
                signature  = '' if isobject else _getsignature(obj),
                summary    = _getsummary(obj, doc),
                pars       = _getpars(obj),
                methods    = _getmethods(obj, public),
                example    = _getexample(doc),
                aliases    = aliases,
                deprecated = _isdeprecated(doc),
                extension  = prefix == 'ss' and canonical.removeprefix('ss.') in extension,
            ))

    entries = sorted(entries, key=lambda entry: entry['name'].lower())
    index = dict(
        version     = ss.__version__,
        description = description,
        notes       = notes + [_converters()],
        links       = [dict(title=title, url=url, description=desc) for title,url,desc in links],
        guide       = make_guide(),
        n_entries   = len(entries),
        aliases     = dict(sorted(aliasmap.items())),
        entries     = entries,
    )
    return index


def _sortmodules(index):
    """ Return the module keys present in the index: core modules in order, then the library """
    present = {entry['module'] for entry in index['entries']}
    modules = [mod for mod in module_order if mod in present]
    modules += [f'library.{lib}' for lib in libraries.keys() if f'library.{lib}' in present]
    modules += sorted(present - set(modules))
    return modules


def _moduletitle(module):
    """ The section heading for a module, e.g. 'Diseases (ss.diseases)' """
    if module.startswith('library.'):
        lib = module.split('.', 1)[1]
        return f'{libraries.get(lib, module)} (ssl.{lib})'
    elif module in module_titles and module not in ['declaring', 'other']:
        where = 'ss' if module in dir(ss) else 'ss.internals' # The machinery's modules are reached as ss.internals.X
        return f'{module_titles[module]} ({where}.{module})'
    else:
        return module_titles.get(module, module) # e.g. 'Declaring a model', whose names are in several files


def _pagetext(path):
    """ The title and summary of a page: its `description` if it has one, or else its first sentence """
    text = path.read_text(encoding='utf-8')
    _, front, body = text.split('---\n', 2)
    meta = sc.loadyaml(string=front)
    summary = meta.get('description', '')
    body = re.sub(r'^(```|:::).*?^\1.*?$', '', body, flags=re.M | re.S) # Without code and callouts
    if not summary:
        paragraph = next((line for line in body.splitlines() if re.match(r'[A-Za-z`*\[]', line) and not line.startswith('* ')), '')
        paragraph = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', paragraph) # Links, as their text
        summary = re.split(r'(?<=[.:?!])\s', paragraph)[0].rstrip(':') # Up to the end of the first sentence
    return meta.get('title', path.stem), summary


def _guidepages(contents, folder):
    """ The pages within a sidebar's contents, in order, including those in nested sections """
    pages = []
    for item in sc.tolist(contents):
        if isinstance(item, dict):
            pages += _guidepages(item.get('contents', []), folder)
            item = item.get('href', '')
        if isinstance(item, str) and item.startswith(f'{folder}/') and item.endswith('.qmd') and item not in pages:
            pages.append(item)
    return pages


def make_guide():
    """ List the tutorials and user guide, from the site's sidebars, so that the index is a map of the prose docs as well as of the API """
    sidebars = sc.loadyaml(thisdir/'_quarto.yml')['website']['sidebar']
    guide = []
    for section in guide_sections:
        sidebar = next(bar for bar in sidebars if bar['id'] == section)
        pages = []
        for page in _guidepages(sidebar['contents'], section):
            title, summary = _pagetext(thisdir/page)
            pages.append(dict(title=title, url=f'{source_url}/{page}', summary=summary))
        guide.append(dict(title=section.replace('_', ' ').capitalize(), pages=pages))
    return guide


def make_llms_txt(index=None, examples=False):
    """
    Render the API index as an llms.txt-style Markdown document.

    Args:
        index (dict): the index from `make_index()` (default: generate it)
        examples (bool): whether to include the canonical example for each entry (i.e. llms-full.txt)

    Returns:
        The document, as a string.
    """
    index = sc.ifelse(index, make_index())
    filename = 'llms-full.txt' if examples else 'llms.txt'

    lines = [f'# Starsim v{index["version"]}', '', f'> {index["description"]}', '']
    for note in index['notes']:
        lines += [f'- {note}']
    if not examples:
        lines += ['- A version of this file including a usage example for each function is available at llms-full.txt.']
    lines += ['', f'This file lists all {index["n_entries"]} public Starsim functions and classes. It is generated from the source '
              f'by `python make_api.py`; do not edit it by hand.', '']

    lines += ['## Links', '']
    for link in index['links']:
        lines += [f'- [{link["title"]}]({link["url"]}): {link["description"]}']
    lines += ['']

    for section in index['guide']:
        lines += [f'## {section["title"]}', '']
        lines += [f'- [{page["title"]}]({page["url"]}): {page["summary"]}' for page in section['pages']]
        lines += ['']

    bymodule = {}
    for entry in index['entries']:
        bymodule.setdefault(entry['module'], []).append(entry)

    for module in _sortmodules(index):
        lines += [f'## {_moduletitle(module)}', '']
        entries = bymodule[module]
        if module == 'declaring': # In the order of the list, the most used first, rather than alphabetically
            entries = sorted(entries, key=lambda entry: declaring.index(entry['name'].removeprefix('ss.')))
        for entry in entries:
            extras = []
            if entry['aliases']:
                extras.append('aliases: ' + ', '.join(f'{alias}()' for alias in entry['aliases']))
            if entry['deprecated']:
                extras.append('DEPRECATED')
            brief = entry.get('extension') and not examples # Entries for extending Starsim are listed briefly here, and in full in llms-full.txt, to keep this file short
            if entry.get('extension'):
                extras.append('for extending Starsim' + ('; methods in llms-full.txt' if brief and entry.get('methods') else ''))
            suffix = f' [{"; ".join(extras)}]' if extras else ''
            summary = entry['summary'] or '(no description available)'
            lines += [f'- `{entry["name"]}{entry["signature"]}`: {summary}{suffix}']
            if brief:
                continue
            if entry['pars']:
                pars = ', '.join(f'`{key}={val}`' for key,val in entry['pars'].items())
                lines += [f'  - Default pars: {pars}']
            if entry.get('methods'):
                methods = '; '.join(f'`.{name}`: {summary}' for name,summary in entry['methods'].items())
                lines += [f'  - Methods: {methods}']
            if examples and entry['example']:
                lines += ['', '  ```python']
                lines += [f'  {line}'.rstrip() for line in entry['example'].splitlines()]
                lines += ['  ```', '']
        lines += ['']

    lines += [f'<!-- Generated by `python make_api.py` for Starsim v{index["version"]}: {filename} -->', '']
    return '\n'.join(lines)


def load():
    """
    Load the generated API index (`docs/api.json`).

    Examples:
        ```python
        import make_api
        index = make_api.load()
        print(index['n_entries'])
        ```
    """
    return sc.loadjson(jsonfile)


def write(verbose=True):
    """
    Regenerate all the API artifacts: `api.json`, `llms.txt`, and `llms-full.txt`.

    Args:
        verbose (bool): whether to print progress

    Returns:
        The list of files written.
    """
    index = make_index()
    sc.savejson(jsonfile, index)
    written = [jsonfile]

    for path,examples in [(llmsfile, False), (llmsfullfile, True)]:
        sc.savetext(path, make_llms_txt(index, examples=examples))
        written.append(path)

    if verbose:
        for path in written:
            print(f'  Wrote {path.name} ({path.stat().st_size/1e3:0.1f} kB)')
        print(f'Indexed {index["n_entries"]} Starsim functions and classes for v{index["version"]}')
    return written


if __name__ == '__main__':
    write()
