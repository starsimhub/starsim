"""
Not for the user: building a declared model, before its solver is chosen (`init_model()`) and once it is (`init_lifetables()`, and the checks of `check_model()`): triggers by path, births and deaths of the population, `who=`, the values of parameters by name, a named population, the unit, and life tables

It exists so that what a model means is settled once, whichever solver then runs it (see `ss.solvers.choose_solver()`).

Used with: agents and compartments; declared and coded modules
"""
import operator
import functools
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['set_par_values', 'flows_of', 'init_group_values', 'settle_start', 'group_people']


def init_model(sim):
    """ Build the declared model, before the solver is chosen: triggers by path, births and deaths of the population, `who=`, the values of parameters by name, a named population, the groups, the mixing, and the unit """
    pars = sim.pars
    resolve_path_triggers(sim) # A trigger on another module's transition by path is its event
    init_flows(sim)
    init_where(sim)
    pars.solver = ss.solvers.as_solver(pars.solver) # Checked
    sim.unit = None # e.g. 'day'; None means time is counted in timesteps
    sim.unitless = False # Whether time is counted in timesteps, with no unit: set in init_unit()
    sim.unit_base = 'year' # The unit that bare numbers are in; with no unit, this is whatever the timestep is
    sim.unit_source = None
    sim.modifiers = sc.ddict(list) # The modifiers on each quantity: ss.modify(), and the efficacy of products
    sim.overlaps = [] # Pairs of modifiers that set the same quantity at once, which is noted
    sim.clipped = set() # Quantities whose modifiers took them out of their range, which were clipped to it
    sim.joint_states = [] # Diseases whose states are tracked jointly in a compartmental run: see init_joint_states()
    sim.layouts = {} # The engines of the declared modules, laid out as compartments to choose the solver, by name: see lay_out()
    sim.groups = ss.internals.dimensions.Groups(sim) # The groups of people that the stratifications give: see ss.internals.dimensions.Groups
    for key in [key for key in pars.keys() if key not in ss.SimPars.names()]: # A module parameter assigned on the sim's parameters, e.g. sim.pars.beta = 0.1, is a value by name
        if any(key in mod.pars for mod in sim.declared):
            sim._par_values = sc.mergedicts(sim._par_values, {key:pars.pop(key)})
    set_par_values(sim)
    for mod in sim.declared: # A level left out of a starting value by label starts at 0
        mod.graph.resolve_starting()
    init_named_people(sim)
    sim.groups.init()
    init_unit(sim)
    sim.contact_rates = ss.solvers.ContactRates(sim) # After the unit, which rates given with their own (e.g. of migration) are converted to
    check_par_values(sim) # Not on a restart, so a fit can probe values at its bounds; after the unit, which a bare value is in
    return


def resolve_path_triggers(sim):
    """
    Each path in a transition's `when=` and `who=` (`'mod.name'`, or `ss.ref('mod.name')`) made whatever is at it (see `ss.internals.conditions.resolve_paths()`):
    a transition is its event, as `when=preg.delivery` is, not the condition of having gone through it, so it happens once, in the step, and to
    whoever the event also happens to (e.g. the fetuses at a delivery); a state is a condition, which moves people as soon as it holds. An event
    in `who=`, which says who a transition applies to, is an error, as it is in an event's `who=`
    """
    for mod in sim.declared:
        for name,tr in mod.graph.transitions.items():
            if tr._trigger is not None:
                x = ss.internals.conditions.resolve_paths(tr._trigger.x, sim)
                if x is not tr._trigger.x:
                    delay = tr._trigger.delay
                    if ss.internals.conditions.has_event(x):
                        x, cond = ss.internals.conditions.split_where(x)
                        if cond is not None:
                            tr._who_now = cond if tr._who_now is None else ss.internals.conditions.as_cond(tr._who_now) & ss.internals.conditions.as_cond(cond)
                    elif delay is not None:
                        raise ValueError(f'when= of "{mod.name}.{name}" is {x!r}, a condition, which moves people as soon as it holds, so it takes no delay (a delay is the time after an event, as when=ss.on(event, delay=...))')
                    tr._trigger = ss.on(x)
                    tr._trigger.delay = delay
            if isinstance(tr._who_now, ss.internals.conditions.Cond):
                where = ss.internals.conditions.resolve_paths(tr._who_now, sim)
                if where is not tr._who_now and ss.internals.conditions.has_event(where):
                    raise TypeError(f'who= of "{mod.name}.{name}" says who it applies to, a condition; {where!r} is an event (a path to a transition), which triggers it, so give it as when=')
                tr._who_now = where
    return


def init_flows(sim):
    """
    Births, deaths, and migration declared for the whole population (`ss.Sim(demographics=[ss.birth(...), ss.death(...)])`): see `ss.demographics.Flows`

    People are born and die once, so these become the transitions of one disease, the first declared that is not a demographic module such as `ss.Pregnancy` (or, for births into a
    state that is given, the one it is a state of), whose people are everyone's: as agents, the diseases share the people, and
    in a compartmental run with several declared diseases, their states are tracked jointly (see `ss.solvers.init_joint_states()`). For the
    same reason, births or deaths of everyone declared in more than one disease are an error, and a disease's own (e.g. `ssl.TB`'s, see
    `background_of()`) births yield to the sim's births, and its deaths to the sim's deaths, with a note: the sim says how many are born and
    die, and newborns start where the disease's own births put them, in the same proportions (e.g. `ssl.Measles`'s, into maternal immunity),
    whether the sim's births are `ss.birth()`, `ss.Births`, or `ss.Pregnancy` (see `ss.solvers.Agents.born_where()`).
    """
    dems = sim.pars.demographics.values()
    flows = [tr for mod in dems if isinstance(mod, ss.demographics.Flows) for tr in mod.transitions]
    coded = any(isinstance(mod, (ss.Births, ss.Pregnancy)) for mod in dems) # Newborn agents made by a module, not by a transition of the disease
    born = coded or any(tr._inflow and not tr.migration for tr in flows)
    dies = any(isinstance(mod, ss.Deaths) for mod in dems) or any(getattr(tr, 'every_state', False) for tr in flows)
    removed = {}
    for mod in [mod for mod in sim.declared if not isinstance(mod, ss.Demographics)]:
        own = [tr for tr in background_of(mod) if (born if tr._inflow else dies)]
        for tr in own:
            del mod.graph.transitions[tr.name]
        if own:
            graph = mod.graph
            graph.resolve_exits()
            removed[mod.name] = own
            if coded:
                graph.born_into = [tr for tr in own if tr._inflow] or None
            pruned = [tr for tr in own if not (coded and tr._inflow)]
            exprs = [x for tr in graph.transitions.values() for x in tr.exprs()] + list(graph.exprs.values()) + [x for tf in graph.transfers.values() for x in [tf.rate, tf.dur]]
            used = {id(leaf) for x in exprs if x is not None for leaf in x.leaves}
            for key in [key for key,p in graph.pars.items() if id(p) not in used and any(p is leaf for tr in pruned for x in [tr.rate, tr.dur] if x is not None for leaf in x.leaves)]: # Those only they used, which would do nothing (any the sim's births keep are added again)
                del graph.pars[key]
                mod.pars.pop(key, None)
            kinds = ' and '.join(kind for kind,inflow in [('births', True), ('deaths', False)] if any(tr._inflow == inflow for tr in own))
            ss.note(f'"{mod.name}" leaves its own {sc.strjoin(tr.name for tr in own)} to the sim\'s {kinds}, which say how many are born and die', sim=sim)
    for flows in [mod for mod in sim.pars.demographics.values() if isinstance(mod, ss.demographics.Flows)]:
        for tr in flows.transitions:
            named = tr.dest if tr._inflow and tr.state_given else [] # States of one of the diseases (or several, split between them)
            hosts = [mod for mod in sim.declared if not isinstance(mod, ss.Demographics)] or sim.declared # Not a declared demographic module (ss.Pregnancy), whose own states (P) the deaths of everyone would end without its knowing
            holder = next((mod for mod in sim.declared if named and any(st is named[0] for st in mod.graph.states.values())), hosts[0])
            tr = sc.dcp(tr, memo={id(st):st for st in named}) # The sim's own, so the module is unchanged if it is built again
            tr.of_population = True
            births = [b for b in removed.get(holder.name, []) if b.per_capita] if tr.per_capita and not named else []
            for b in births: # Into the states of the disease's own births, in their proportions
                into = sc.dcp(tr)
                into.name, into.dest, into.state_given = (tr.name if len(births) == 1 else b.name), list(b.dest), True
                if len(births) > 1:
                    into.rate = tr.rate*(b.per_person/sum((o.per_person for o in births[1:]), births[0].per_person))
                holder.graph.add_flow(into)
            if not births:
                holder.graph.add_flow(tr)
    holders = [mod.name for mod in sim.declared if flows_of(mod) and not isinstance(mod, ss.Demographics)] # A demographic module's own births (ss.Pregnancy's) beside the population's are warned of by the module (see ss.Pregnancy.init_pre())
    if len(holders) > 1:
        raise ValueError(f'births or deaths of everyone are declared in {sc.strjoin(holders)}; people are born and die once, whatever their diseases, so this would count them twice.\n'
                                      f'     Declare them once, for the population: ss.Sim(..., demographics=[ss.birth(rate=...), ss.death(rate=...)]).')
    return


def background_of(mod):
    """
    A declared disease's own flows of everyone, which the sim's demographics replace (see `init_flows()`): its deaths from every state
    (`ss.death(rate=...)`), and its births, at a crude rate (`ss.birth(rate=...)`, wherever its newborns start) or into its default state
    (e.g. `ssl.TB`'s births that replace its deaths); not its deaths of the disease (`I >> ss.dead`), nor births into another state driven by
    the people in its states (vertical transmission, e.g. `ss.unborn >> I @ p*b*I.n`)
    """
    graph = mod.graph
    def background(tr):
        if getattr(tr, 'every_state', False):
            return True
        if not tr._inflow or tr.migration or getattr(tr, 'of_population', False) or tr.rate is None: # No rate: born at an event (ss.birth(J, when=farrowing)), as many as it says, which no sim's births replace
            return False
        Count, is_total = ss.internals.expressions.Count, ss.internals.expressions.is_total
        counts = any(isinstance(leaf, Count) and not is_total(leaf, graph.people_states) and any(st.module is mod and st.people for st in leaf.states) for leaf in tr.rate.leaves)
        return all(st is graph.default_state for st in tr.dest) or not counts
    return [tr for tr in flows_of(mod) if background(tr)]


def flows_of(mod):
    """ The transitions of a declared disease that are births, arrivals, or deaths of everyone, so are the population's """
    placed = lambda tr: getattr(tr, 'birth_on', None) is not None and ss.internals.conditions.modname(tr.birth_on.module) not in [None, mod.name] # Another module's births (ss.birth(when=)), which only say where its children start
    return [tr for tr in mod.graph.transitions.values() if (tr._inflow and tr.people and not placed(tr)) or getattr(tr, 'every_state', False)]


def set_par_values(sim):
    """ Apply parameter values given by name (pars=dict(beta=0.1), or 'sir.beta' if the name is used by more than one module; for a parameter with a value per level, 'beta[a]' for one level) """
    for mod in sim.declared: # A parameter shared with a module outside this sim (e.g. one model built twice from the same ss.par) belongs to the first module here that uses it
        for p in mod.graph.pars.values():
            if p.module is None or not any(p.module is m for m in sim.declared):
                p.module = mod
    coded = coded_modules(sim)
    collect_attr_pars(coded)
    owned = [(val, *par_owners(sim, coded, key)) for key,val in values_by_name(sim, coded).items() if key not in getattr(sim, 'built_pars', {})] # Every name found before any is set, so a name that is not a parameter changes nothing
    for val,mods,name in owned:
        if len(mods) > 1: # One ss.par shared by several modules written as code (e.g. a beta for every genotype): set in each
            for mod in mods:
                mod.pars.update({name:val})
            continue
        p = mods[0].graph.pars.get(name) if getattr(mods[0], 'graph', None) is not None else None
        if p is not None and ss.internals.expressions.has_values(sim): # A restart
            val = p.in_own_unit(val)
        attrs = getattr(mods[0], '_par_attrs', {}).get(name) if name not in mods[0].pars else None
        if attrs is None:
            mods[0].pars.update({name:val})
        else: # A setting kept as an attribute, or several holding the same ss.par (see collect_attr_pars())
            for attr in attrs:
                mods[0].setattribute(attr, val)
    bare_units(sim)
    return


def bare_units(sim, mods=None):
    """
    The unit of each bare number given in place of a typed value: a module's default or a value given with pars= (ss.SIR(beta=0.1),
    ssl.AgentSIR(beta=0.1), ss.Births(birth_rate=0.02); see `ss.par.unit_of` and `ss.Pars.note_bare()`) keeps that value's unit, whatever
    unit= says, since a module's units are its own; unit= is the unit of the model's own bare numbers, which have no typed value to take
    one from (and with it, a note names those that keep another, at `verbose=2`). A crude rate of births, deaths, or migration given as a
    bare number (ss.birth(rate=0.02); see `ss.demographics.bare_rate()`) is per year, as ss.Births(birth_rate=0.02) is, whatever unit= says;
    one of births or deaths far below any real crude rate in a model in another unit (the textbook ss.birth(rate=1/(70*365)) in days) is warned about. Given
    `mods` (a module added to a sim already initialized), only theirs
    """
    declared = sim.declared if mods is None else []
    acts = any(isinstance(net, ss.Network) and net.has_acts for net in sim.pars.networks.values())
    per_act = {id(leaf) for mod in declared for tr in mod.graph.transmissions for leaf in tr.rate.leaves} if acts else set() # On a network with acts, a bare beta is a probability per act, which has no unit
    kept = {} # The typed values that bare numbers became, by name, for the note below
    for mod in declared:
        for p in mod.graph.all_pars():
            if p.unit_of is not None and sc.isnumber(p.raw) and id(p) not in per_act:
                p.value = p.unit_of(p.raw)
                kept[f'{mod.name}.{p.name}'] = p.raw
    mods = sc.ifelse(mods, [mod for key in ss.internals.modules.module_types() + ['custom'] for mod in sim.pars[key].values() if isinstance(mod, ss.Module)])
    for mod in [mod for mod in mods if isinstance(mod.pars, ss.Pars)]: # Written as code: the parameters set to a bare number, which keep their default's unit already (see ss.Pars.update())
        for key in mod.pars._bare or []:
            val = mod.pars[key]
            kept[f'{mod.name}.{key}'] = val if isinstance(val, ss.TimePar) else next(iter(val.pars.values())) # A distribution, whose first parameter was set (see _update_dist())
        mod.pars.setattribute('_bare', None)
    if sim.pars.unit is None:
        return
    unit = ss.internals.time.normalize_unit(sim.pars.unit) # e.g. 'days'
    other = {k:v for k,v in kept.items() if isinstance(v, ss.TimePar) and v.base not in [None, unit]}
    if other: # The unit given is not theirs, which may surprise
        said = sc.strjoin(f'{k} ({"per " + v.base[:-1] if isinstance(v, ss.Rate) else v.base})' for k,v in other.items())
        ss.note(f"bare numbers given for typed parameters keep their own units, not unit='{unit[:-1]}' (which is for the model's own bare numbers): {said}; to say otherwise, type them, e.g. ss.per{unit[:-1]}(...)", sim=sim, verbose=None if sim.pars.verbose >= 2 else 0)
    if unit == 'years':
        return
    for mod in declared: # A crude rate of births or deaths given as a bare number is per year: one below 1 per 10,000 people per year was likely meant per unit given
        for tr in [tr for tr in mod.graph.transitions.values() if tr.rate_note is not None and not tr.migration]:
            for p in [leaf for leaf in tr.rate.leaves if isinstance(leaf, ss.par)]:
                size = ss.demographics.rate_size(p.raw)
                if size is not None and 0 < size < 1e-4:
                    ss.warn(f'the rate of "{mod.name}.{tr.name}" is a bare number, so per year (whatever unit= says): {size:.3g} per person per year, far below any real crude rate. If it is per {unit[:-1]}, give ss.per{unit[:-1]}(...)')
    return


def collect_attr_pars(coded):
    """
    A setting of a module written as code kept as an attribute rather than a parameter, given as ss.par (e.g. test_prob(symp_prob=ss.par(0.1, bounds=[0.01, 0.5]))):
    its code uses the value, and it is fitted and set by name as a parameter is. Starsim's own modules (e.g. ss.modify(multiply=ss.par(...))) use the parameter itself
    """
    for mod in coded:
        if type(mod).__module__.partition('.')[0] == 'starsim':
            continue
        held = sc.ddict(list) # The attributes holding each ss.par, so that one held by two (e.g. symp_quar_prob copied from symp_prob) is one parameter
        for key,val in list(vars(mod).items()):
            if isinstance(val, ss.par) and key not in mod.pars:
                val.name = val.name or key
                held[id(val)].append(key)
        for keys in held.values():
            val = getattr(mod, keys[0])
            mod.pars.setattribute('_bounded', (mod.pars._bounded or {}) | {keys[0]:val})
            object.__setattr__(mod, '_par_attrs', getattr(mod, '_par_attrs', {}) | {keys[0]:keys})
            for key in keys:
                mod.setattribute(key, val.value)
    return


def coded_modules(sim):
    """ The modules of the sim written as code, whose parameters can also be set by name """
    mods = [m for m in sim.modules if not isinstance(m, ss.Product)] if sim.initialized else [m for key in ss.internals.modules.module_types() + ['custom'] for m in sim.pars[key].values()] # Once built, sim.pars has their parameters instead
    return [mod for mod in mods if isinstance(mod, ss.Module) and getattr(mod, 'graph', None) is None]


def check_par_names(sim, pars):
    """ Raise if a value given by name (to `sim.restart()`) is for no parameter of the sim, before anything is set, so the sim keeps the values it had """
    coded = coded_modules(sim)
    collect_attr_pars(coded) # E.g. the parameters of a function given as a module
    for key in [key for key in pars if key not in getattr(sim, 'built_pars', {})]: # Those set when the sim is built (see adopt_built_pars()) build it again
        key = ss.utils.own_name(list(sim.declared) + coded, key).partition('[')[0]
        par_owners(sim, coded, key)
    return


def values_by_name(sim, coded):
    """ The values given by name, by the name of each parameter, with those given for one level at a time ('beta[a]') joined into one value by level """
    values = {}
    levels = sc.ddict(dict)
    for key,val in (sim._par_values or {}).items():
        key = ss.utils.own_name(list(sim.declared) + coded, key) # A module by its default name, e.g. 'sir.beta' for an ss.SIR called measles
        base, bracket, label = key.partition('[')
        if bracket and key.endswith(']'):
            levels[base][label[:-1]] = val
        else:
            values[key] = val
    for base,given in levels.items():
        values[base] = by_levels(sim, base, given, values.get(base))
    return values


def par_owners(sim, coded, key):
    """ The module that a parameter given by name belongs to, as ([module], name), or several modules written as code that share one ss.par; raises if there is none, or more than one """
    modname, _, name = key.rpartition('.')
    mods = [mod for mod in sim.declared if name in mod.pars and modname in ['', mod.name]]
    if len(mods) > 1 and all(mod.graph.pars.get(name) is mods[0].graph.pars.get(name) is not None for mod in mods): # One parameter shared by several modules
        mods = mods[:1]
    if not mods: # A parameter of a module written as code: one given with bounds (e.g. when fitting it; "cin_fn.k" for a value in a dict parameter, or "hpv16.cin_fn.k"), else any
        found = [(mod, b) for mod in coded for b in mod.pars.bounded() if key in [b, f'{mod.name}.{b}']]
        mods, name = ([mod for mod,b in found], found[0][1]) if found else ([], name)
        mods = mods or [mod for mod in coded if name in mod.pars and modname in ['', mod.name]]
        if len(mods) > 1 and all(mod.pars.bounded().get(name) is mods[0].pars.bounded().get(name) is not None for mod in mods): # One ss.par shared by several of them
            return mods, name
    if len(mods) != 1:
        raise unknown_par(sim, coded, key, mods)
    return mods, name


def unknown_par(sim, coded, key, mods):
    """ The error for a parameter given by name that belongs to no module (`mods` empty), or to more than one """
    if not mods and key in ss.SimPars.names(): # A sim parameter, given where only the modules' parameters are (e.g. sim.new(pars=...) or ss.parallel(sim, pars=...))
        return sc.KeyNotFoundError(f'"{key}" is a parameter of the sim: give it by keyword, ss.Sim({key}=...) or sim.new({key}=...). To fit a sim parameter, or sweep it with ss.parallel(sim, pars=...), give it to the sim as ss.par, e.g. ss.Sim(..., {key}=ss.par(...)), and pars= then sets it')
    options = [f'{mod.name}.{k}' for mod in sim.declared for k in mod.graph.pars] + [f'{mod.name}.{k}' for mod in coded for k in mod.pars.bounded()]
    listed = f'Parameters are {sc.strjoin(options)}{ss.internals.expressions.did_you_mean(key, options)}' if options else 'This sim has none that pars= can set (those of a declared model, and those of a module written as code that have bounds).'
    if not mods and key in ss.solvers.abm.options: # An option of the agents
        listed += f' "{key}" is an option of the agents: solver=ss.solvers.abm({key}=...).'
    elif not mods and key in ss.options: # An option of Starsim, for every sim
        listed += f' "{key}" is an option of Starsim: ss.options.{key} = ..., or for one sim, with ss.options.context({key}=...): sim.run().'
    elif not mods and (near := ss.internals.expressions.did_you_mean(key, sorted(ss.SimPars.names()))) != '.': # Perhaps a sim parameter, misspelled
        listed += f' Of the sim parameters, {near[2:]}'
    elif not mods and key in ['N', 'n', 'pop_size', 'popsize', 'n_people', 'population']: # Other frameworks' names
        listed += f' The number of people is total_pop= (e.g. ss.Sim(..., total_pop=10_000)), and the number of agents, if run as agents, n_agents=.'
    elif not mods and key in ['gamma', 'R0']:
        durs = [opt for opt in options if opt.rpartition('.')[2].startswith('dur')]
        listed += (f' A recovery rate gamma is given as its duration, 1/gamma, e.g. {durs[0].rpartition(".")[2] if durs else "dur_I"}=ss.days(1/gamma).' if key == 'gamma' else
                   f' R0 is not a parameter: it follows from the model (sim.diseases[0].R0()); set the rate of transmission, beta, for the R0 wanted.')
    what = 'is no sim parameter or module parameter' if not mods else 'is a parameter of more than one module'
    if not mods and isinstance((sim._par_values or {}).get(key), ss.internals.transitions.outcome): # An outcome given to the sim, e.g. ss.Sim(..., ili=ss.outcome(...))
        names = [mod.name for mod in sim.declared][:2]
        listed = (f'"{key}" is an outcome, which belongs to one disease; ' + (f'for one across diseases, add their results after the run, e.g. 0.3*({" + ".join(f"sim.results.{n}.infection" for n in names)})' if len(names) > 1 else
                  f'give it there, ss.Disease(..., ss.outcome(..., name="{key}"))'))
    return sc.KeyNotFoundError(f'"{key}" (given by keyword, or in pars=) {what}. {listed}')


def by_levels(sim, key, given, whole=None):
    """ A parameter with a value per level (`ss.par(ss.by(patch=[...]))`), with the values of some levels replaced, e.g. from `pars={'beta[a]': 0.3}` """
    modname, _, name = key.rpartition('.')
    mods = [mod for mod in sim.declared if name in mod.graph.pars and modname in ['', mod.name]]
    raw = whole if whole is not None else (mods[0].pars.get(name) if mods else None)
    raw = raw.raw if isinstance(raw, ss.par) else raw # E.g. given as pars=dict(beta=ss.par(ss.by(patch=[...]), bounds=...))
    if not isinstance(raw, ss.by) or (raw.dim is None and raw.array is None and raw.table is None):
        raise sc.KeyNotFoundError(f'pars= has values for levels of "{key}" ({sc.strjoin(given.keys())}), which is not a parameter with a value for each level of one stratification, e.g. ss.par(ss.by(patch=[0.2, 0.3])), or for each combination of several, e.g. ss.par(ss.by(np.full((2, 2), 0.3), dims=["age", "risk"]))')
    strats = [strat for mod in sim.declared for strat in mod.graph.strats] + list(sim.groups.sim_strats)
    if not sim.groups.sim_strats and sim.pars.stratify: # The sim's own, before the groups are made from them (see ss.internals.dimensions.Groups.collect_strats())
        strats += ss.internals.dimensions.parse_stratify(ss.diseases.check_stratify(sim.pars.stratify, 'ss.Sim'), graphs=[mod.graph for mod in sim.declared], sim=True)[0]
    if raw.dim is None: # A value for each combination of levels, as a fit labels them, e.g. 'beta[0-14,lo]'
        labels = ss.fitting.vector_labels(sim, raw, key, strats=strats)
        out = raw
        for label,val in given.items():
            if label not in labels:
                raise sc.KeyNotFoundError(f'pars= has a value for "{key}[{label}]", which is no combination of its levels; they are {sc.strjoin(labels)}')
            out = ss.fitting.with_level(raw, labels.index(label), val, prev=out)
        return out
    strat = next((strat for strat in strats if strat.name == raw.dim), None)
    labels = [str(label) for label in strat.labels] if strat is not None else [str(i) for i in range(len(raw.values))]
    vals = list(sc.tolist(raw.values))
    for label,val in given.items():
        if label not in labels:
            raise sc.KeyNotFoundError(f'pars= has a value for "{key}[{label}]", but "{raw.dim}" has no level "{label}"; its levels are {sc.strjoin(labels)}')
        vals[labels.index(label)] = val
    return ss.by(**{raw.dim:vals})


def check_par_values(sim):
    """ Check that every module parameter has a value, inside its bounds """
    for mod in sim.declared:
        for name,p in mod.graph.pars.items():
            raw = p.raw
            if raw is None:
                raise ValueError(f'the parameter "{name}" of "{mod.name}" has no value. Give it one (ss.par(0.1)), or bounds to start from (ss.par(bounds=[0.01, 0.5])), or a value by name (ss.Sim(pars=dict({name}=...))).')
            if p.bounds is None:
                continue
            val = raw.value if isinstance(raw, ss.TimePar) else raw.array if isinstance(raw, ss.by) else raw
            if not (sc.isnumber(val) or isinstance(val, np.ndarray)): # E.g. a distribution or a function
                continue
            low, high = [(type(raw)(b) if isinstance(raw, ss.TimePar) else b.to(sim.unit) if sim.unit else b).value if isinstance(b, ss.TimePar) else b for b in p.bounds] # A typed bound in the unit of the value: of a bare value, the sim's, which it runs in
            tol = 1e-9*abs(high - low) # For rounding, e.g. on a log scale
            val = np.asarray(val, dtype=float)
            if np.any(val < low - tol) or np.any(val > high + tol):
                raise ValueError(f'the parameter "{name}" of "{mod.name}" is {ss.internals.expressions.value_str(raw)}, outside its bounds [{low:n}, {high:n}].')
    return


def start_year(sim):
    """ The year the sim starts, for a population of a place given no year: None if the sim has no dates (or a start before 1800, read as a number of steps or units) """
    start = sim.pars.start
    if start is None or (sc.isnumber(start) and start < 1800):
        return None
    try:
        return ss.date(start).year
    except Exception:
        return None


def init_named_people(sim):
    """
    A named population (`ss.population('Kenya')`): looked up for the year the sim starts, at the sim's number of agents, and the population size taken from it

    With no people given, a country's contact matrix (`ss.contacts('Kenya')`) brings that country's people, for their ages and sexes
    (but not their number, since the contacts are only how people mix).
    """
    pars = sim.pars
    named = getattr(pars.people, 'metadata', None)
    sim.given_pyramid = None # People given to a compartmental solver: the ages their age groups are split by
    sim.pop_from = None # Where the population size came from, if it was not given: the people given, named people, or the populations of places
    if isinstance(pars.people, ss.People) and named is None and sim.declared and (pars.solver != 'auto' and not isinstance(pars.solver, ss.solvers.abm)): # Their ages and number, not their agents
        sim.given_pyramid = ss.data.pyramid_of(pars.people)
        if 'total_pop' not in sim.given and not pars.people.unsized:
            pars.total_pop = len(pars.people)
            sim.pop_from = 'people'
    sim.named_unsized = False # A named population with no number of agents of its own does not make the model agent-based
    sim.people_from = None # For people that come with a contact matrix, the matrix
    if named is None and pars.people is None and sim.declared:
        places = {net.ref['place']:name for name,net in pars.networks.items() if (getattr(net, 'ref', None) or {}).get('place')} # Each country's contact matrices (not those from a file, e.g. socialmixr's)
        if len(places) == 1:
            place, net = list(places.items())[0]
            named = sc.obj(place=place, revision=None, single_years=True, given=sc.obj(year=None, n_agents=None))
            sim.people_from = net
            ss.note(f'the ages of the people are those of {place}, since the contacts "{net}" are; give people= for others', sim=sim)
    if named is None:
        return
    year = sc.ifelse(named.given.year, start_year(sim))
    n_agents = sc.ifelse(named.given.n_agents, int(pars.n_agents))
    ppl = ss.population(named.place, year=year, n_agents=n_agents, revision=named.revision, single_years=named.single_years)
    if isinstance(pars.people, ss.People): # The properties given to them or added to them (e.g. extra_states=, or people.add_state()), kept
        for name, state in pars.people.states.items():
            if name not in ppl.states:
                ppl.add_state(state)
    ppl.metadata.given = named.given # As given, so the sim can be rebuilt
    pars.people = ppl
    sim.named_unsized = named.given.n_agents is None
    if 'total_pop' not in sim.given and sim.people_from is None:
        pars.total_pop = ppl.metadata.total
        sim.pop_from = 'people'
    return


def init_unit(sim):
    """
    Work out the sim's unit. A bare number is in the unit of the typed value it stands in for, whatever unit= says (its default, or a
    value given with pars=; see `bare_units()`), and a crude rate of births, deaths, or migration is per year. Given unit=, every
    other bare number is in it. Otherwise a bare number is in the unit of the model's own typed values (its diseases', declared or written as code): if they have more than one unit,
    or the run is written in another (a typed start or stop, dates, or calendar years), which unit is meant is not clear, and
    this raises, asking for unit=. With no typed values in the model, the unit is that of dates (days), a typed dt, start,
    or stop, calendar years, or the typed values of the other modules (networks, interventions, ...); else time is in timesteps.
    A model in years with no start starts in the year 2000.

    Whether the sim has a calendar is decided from its start (a date, or a bare year from 1800 on), whatever the unit; with no
    start, a bare stop from 1800 on is a year only if unit= is years or not given (see `ss.internals.timeline.calendar_of()`).
    """
    pars = sim.pars
    if pars.dt is None: # The finest of the default steps of the modules' classes (dt = ss.weeks(1) in a class body), for those given no dt= of their own
        mods = [mod for key in ss.internals.modules.module_types() + ['custom'] for mod in pars[key].values() if isinstance(mod, ss.Module)]
        defaults = [mod.default_dt for mod in mods if mod.default_dt is not None and mod.t.dt is None]
        if defaults:
            pars.dt = min(defaults, key=lambda dt: float(dt.days))
            sim.dt_default = True # Chosen by the modules, so as deliberate as one given (see ss.Sim._init_time())
    time = ss.internals.time
    unit = source = None
    def base(obj):
        return type(obj).base.removesuffix('s')
    def is_dur(obj):
        return isinstance(obj, ss.Duration) and not isinstance(obj, ss.internals.dates.datedur)
    calendar = ss.internals.timeline.calendar_of(pars.start, pars.stop, pars.unit)
    dates = [v for v in [pars.start, pars.stop] if isinstance(v, (str, ss.date))]
    years = calendar == 'years' # A bare year as the start (or, with no start, as the stop)
    durs = [v for v in [pars.start, pars.stop, pars.dur] if is_dur(v)]
    mods = [mod for key in ss.internals.modules.module_types() + ['custom'] for mod in pars[key].values() if isinstance(mod, ss.Module)]
    setters = [mod for mod in mods if getattr(mod, 'sets_unit', True) and (mod in sim.declared or isinstance(mod, ss.Disease))] # The model's own numbers; the typed values of networks, demographics, interventions and ss.Pregnancy say nothing of them
    def mod_units(mod):
        if mod in sim.declared: # Births and deaths of the population held by a disease (see init_flows()) are typed, and like demographics say nothing of the unit of its bare numbers
            flows = {id(leaf) for tr in flows_of(mod) for expr in [tr.rate, tr.dur] + sc.tolist(tr.p) if isinstance(expr, ss.internals.expressions.Expr) for leaf in expr.leaves}
            vals = ss.internals.graph.unit_values([p.raw for p in mod.graph.all_pars() if id(p) not in flows] + [val for oc in mod.graph.outcomes.values() for val in [oc.delay, oc.dur]])
            vals = vals or mod.graph.unit_values() # ... unless they are its only typed values
        else:
            vals = ss.internals.graph.unit_values(mod.pars.values())
        return [u.removesuffix('s') for u in vals] + ([base(mod.t.dt)] if is_dur(mod.t.dt) else [])
    units = [u for mod in setters for u in mod_units(mod)]
    defaults = [u for mod in mods if mod not in setters for u in mod_units(mod)] # Used only if nothing else gives a unit
    if pars.unit is not None:
        unit = pars.unit.removesuffix('s')
    elif units:
        order = ['day', 'week', 'month', 'year']
        unit = sorted(set(units), key=order.index)[0]
        source = 'the typed values in the model'
        bare = [name for mod in setters for name in bare_numbers(sim, mod)] # The model's own bare numbers, which take its unit (those in place of a typed value already took that value's: see bare_units())
        if len(set(units)) > 1:
            disagree = sorted(set(units), key=order.index) # The units of the typed values, which differ, with nothing else to give the unit
            if bare: # Which unit they are in cannot be guessed
                raise TypeError(f'the typed values in the model have different units ({sc.strjoin(disagree)}), so the unit of the bare numbers {sc.strjoin(bare)} is not known. Set it with unit=, e.g. ss.Sim(..., unit=\'{unit}\').')
            run = {base(v) for v in durs} | ({'day'} if dates else set()) # The units the run is written in (dur=ss.days(100), or dates, which step by a day)
            if pars.dt is None and unit not in run: # The finest, as the most likely, but the step is then that small, which is worth saying unless the run is written in it
                ss.warn(f'the typed values in the model have different units ({sc.strjoin(disagree)}), so its unit is the finest, {unit}s, and it steps by one {unit}; give dt= (e.g. dt=ss.{disagree[-1]}s(1)) or unit= to say otherwise')
        run = {base(v):f'{base(v)}s' for v in durs} | ({'day':'dates'} if dates else {}) | ({'year':'calendar years'} if years else {}) # How the run is written; not dt=, a step, which may be longer than the model's unit (an ODE in days stepping by a month)
        other = [u for u in order if u in run and u != unit]
        if bare and other: # The bare numbers could as well be per unit of the run (a flu "infectious for a week" run in days, or a model in days run in calendar years)
            raise TypeError(f'the bare numbers {sc.strjoin(bare)} would be per {unit}, the unit of the typed values in the model, but the run is written in {run[other[0]]}, so which unit they are in is not clear. '
                            f'Say with unit=: ss.Sim(..., unit=\'{unit}\') makes them per {unit}, and unit=\'{other[0]}\' per {other[0]}; or give them a unit (e.g. ss.per{unit}(...) or ss.per{other[0]}(...)).')
    elif dates:
        unit, source = 'day', 'start and stop dates'
    elif is_dur(pars.dt) or isinstance(pars.dt, str):
        unit, source = (base(pars.dt) if is_dur(pars.dt) else pars.dt.removesuffix('s')), 'dt'
    elif durs:
        unit, source = base(durs[0]), 'start and stop'
    elif years:
        unit, source = 'year', 'start and stop years'
    elif defaults:
        unit = sorted(set(defaults), key=['day', 'week', 'month', 'year'].index)[0]
        source = 'the typed values of the networks, demographics, and interventions'
    if years and pars.unit is None and unit not in [None, 'year'] and sc.isnumber(pars.dt) and not isinstance(pars.dt, bool): # A bare step beside calendar years is in years, as start and stop are
        ss.warn(f'dt={pars.dt:n} is read in years, since start and stop are years, though the model\'s unit is {unit}s (from {source}); give dt=ss.{unit}s(...) or unit= to say otherwise')
        pars.dt = ss.years(pars.dt)
    sim.unit = unit
    sim.unit_source = source
    if source: # Said only if it may surprise (kept in sim.notes whatever the verbosity): not when it is the unit of the model's own typed values, or of dates, unless bare numbers take it and the run is not written in it (stop=ss.days(50))
        bare = [name for mod in sim.declared for name in bare_numbers(sim, mod)]
        run = {base(v) for v in durs + [pars.dt] if is_dur(v)} | ({'day'} if dates else set())
        obvious = source in ['the typed values in the model', 'start and stop dates'] and (not bare or run == {unit})
        said = f': the bare numbers {sc.strjoin(bare[:3])}{" and others" if len(bare) > 3 else ""} are read in {unit}s (give unit= to say otherwise)' if bare and unit else ''
        ss.note(f"unit='{unit}' (from {source}){said}", sim=sim, verbose=0 if obvious else None)
    sim.unit_base = unit or 'day' # With no unit, the arithmetic is done in days, but the times have no dates (see ss.Timeline.datevec) and are said to be steps
    sim.unitless = unit is None
    if sim.unitless: # A yearly cycle has no meaning when time is counted in steps
        mods = list(pars.connectors.values()) + list(pars.interventions.values())
        yearly = [f'{mod.name}.{p.name}' for mod in sim.declared for p in mod.graph.all_pars() if isinstance(p.raw, ss.seasonal)]
        yearly += [mod.name for mod in mods if isinstance(getattr(mod, 'amount', None), ss.seasonal)]
        if yearly:
            errormsg = f'{sc.strjoin(yearly)} is an ss.seasonal(), a yearly cycle, but nothing in the model has a unit of time, so its times are steps; give the sim a unit (e.g. unit="day") or dates'
            raise ValueError(errormsg)

    # Give the timeline the unit, in which its bare step is (the start and stop are read by ss.Timeline, with sim.unit_base)
    dur_class = time.get_dur_class(sim.unit_base)
    if pars.dt is None or sc.isnumber(pars.dt):
        pars.dt = dur_class(sc.ifelse(pars.dt, 1.0))
    return


def init_lifetables(sim):
    """ A life table (`ss.death(lifetable=)`, as `ss.Deaths(lifetable=)`) is a death rate for each age band: as agents, those of the table, by each person's age; in a compartmental run, one for each age group of the model, from the table """
    for mod in sim.declared:
        for name,tr in mod.graph.transitions.items():
            table = getattr(tr, 'lifetable', None)
            if table is None:
                continue
            p = tr.rate.leaves[0]
            if sim.solver.agents:
                ages = table.edges[:-1]
                p.value = ss.by(dict(age=ages, value=[ss.peryear(h) for h in table.hazards(ages)]))
                continue
            age = next((strat for strat in sim.groups.strats if strat.kind == 'age' and strat.edges is not None), None)
            if age is None:
                raise ss.CapabilityError(f'"{name}" of "{mod.name}" is a death rate by age, from a life table, which needs each person\'s age; it cannot run with solver="{sim.solver}" unless the model is stratified by age.\n'
                                         f'     Stratify by age (e.g. sir.stratify(age=[0, 5, 15, 50, 65])), or run with solver="abm".')
            named = ss.data.metadata_of(sim) # The people's ages, if known, weight each group's rate (see ss.lifetable.hazards())
            ages, counts = (named.ages, named.counts) if named is not None else sim.given_pyramid if sim.given_pyramid is not None else (None, None)
            p.value = ss.by(**{age.name:[ss.peryear(h) for h in table.hazards(age.edges, ages, counts)]})
    return


def init_group_values(sim):
    """ The values of the dimensions in the people: as agents, each person's level of each; in a compartmental run, with one row per group, the age of each group (the middle of its age group) and its sex """
    if not sim.groups.strats:
        return
    if sim.solver.agents:
        sim.groups.init_vals()
        return
    for d,strat in enumerate(sim.groups.strats):
        if strat.kind == 'age':
            sim.people.age[sim.people.auids] = sim.groups.group_vals(d, strat.mids, outside=strat.mids @ strat.fractions)
            sim.people.age.__class__ = ss.internals.arrays.GroupAges # So that a function comparing ages with an age inside a group raises
            sim.people.age.edges = strat.edges
        elif strat.female is not None: # A sex dimension is people.female
            sim.people.female[sim.people.auids] = sim.groups.group_vals(d, np.arange(strat.n) == strat.female, outside=False)
    return


def settle_start(sim):
    """ Once every module has its people: as agents, those placed in a state nobody waits in move on at once; and the diseases tracked jointly take their initial conditions """
    if sim.solver.agents:
        for mod in sim.declared:
            mod.engine.settle_start()
    for joint in sim.joint_states: # Once every disease in it has its initial conditions
        joint.init()
    for mod in sim.declared: # Moves at the start are part of the state there, not a flow of the first step
        mod.engine.clear_flows()
    return


def group_people(sim):
    """ In a compartmental run, one row per group: the properties that are not dimensions have no values to give, so are removed, as are the active agents (`auids`), and counting who is alive counts the people, not the groups """
    if sim.solver.agents:
        return
    dims = [strat.name for strat in sim.groups.strats]
    missing = [key for key in ['age', 'female'] if key not in dims and not (key == 'female' and 'sex' in dims)]
    for key in missing:
        sim.people.__dict__.pop(key, None)
    sim.people.__dict__.pop('auids', None) # Arrays go by their own length: see ss.Arr.auids
    sim.people._no_groups = missing
    sim.people.alive.__class__ = ss.internals.arrays.GroupAlive
    return


def init_where(sim):
    """ The modifiers that are members of a disease, those that `who=` on a transition stands for, and the parameters of modifiers, given to the modules they modify """
    add_member_modifiers(sim)
    add_who_modifiers(sim)
    adopt_modifier_pars(sim)
    add_inflow_pars(sim)
    adopt_built_pars(sim)
    return


def add_member_modifiers(sim):
    """ The modifiers that are members of a disease, given to the sim as connectors, under the disease's name, so two of them can have the same member """
    for mod in sim.declared:
        for name,modifier in mod.graph.modifiers.items():
            key = f'{mod.name}_{name}'
            if key not in sim.pars.connectors:
                modifier.name = modifier.label = key
                sim.pars.connectors[key] = modifier
    return


def add_who_modifiers(sim):
    """ A transition for some people only (`who=`): a modifier that sets its rate to 0 for everyone else (a trigger takes who= into its condition instead) """
    connectors = sim.pars.connectors
    for mod in sim.declared:
        for name,tr in mod.graph.transitions.items():
            where = tr._who_now
            key = f'where_{mod.name}_{name}'
            if where is None or key in connectors or tr._trigger is not None:
                continue
            if isinstance(where, ss.internals.expressions.Func) and where.name in ['less', 'less_equal', 'greater', 'greater_equal']: # A comparison of counts or parameters (Q.n < 20), which is 1 or 0: the rate times it
                connectors[key] = ss.modify(f'{mod.name}.{name}', multiply=where, name=key)
            elif isinstance(where, (ss.internals.conditions.Cond, ss.internals.expressions.Expr)) and ss.internals.conditions.on_population(where): # Counts joined together, e.g. (Q.n < 20) & (I.n > 5): the rate is 0 while it does not hold
                connectors[key] = ss.modify(f'{mod.name}.{name}', multiply=0, when=~ss.internals.conditions.as_cond(where), name=key)
            else:
                if callable(where) and not isinstance(where, ss.internals.conditions.Cond): # A function of the sim
                    others = (lambda func: lambda self, sim: ~np.asarray(ss.utils.call_fn(func, self=self, sim=sim), dtype=bool))(where)
                else: # A condition, a state, or an array
                    others = ~ss.internals.conditions.as_cond(where)
                connectors[key] = ss.modify(f'{mod.name}.{name}', multiply=0, who=others, name=key)
                level_key = f'level_{mod.name}_{name}'
                if tr.move_from and tr.p is not None and level_key not in connectors: # A branch for the people at some levels only (a move= arrow): never drawn by people at the others, who would never leave by it
                    Cond = ss.internals.conditions.Cond
                    at = ss.internals.conditions.join('&', [functools.reduce(operator.or_, [Cond('dim', dim) == level for level in levels]) for dim,levels in tr.move_from.items()]) # At any of the levels it moves people from, of each dimension
                    connectors[level_key] = ss.modify(f'{mod.name}.{name}', multiply=0, who=~at, name=level_key)
            connectors[key].on_rate = True # Its rate, even for a branch with p= (whose probability a modifier otherwise scales), so people leave by it once they are in who=
    return


def adopt_modifier_pars(sim):
    """
    A parameter used only by a modifier (its amount, e.g. ss.par(0.6, bounds=[0.1, 1])) belongs to the module it modifies, and one used only by a
    delivery (its coverage or rate, or a parameter in an expression for it) or by the product it delivers (its efficacy, the chance of a cure, or the sensitivity and specificity of a test) to the disease it names (or the
    first), so it can be set by name and fitted. One without a name is named after its keyword (`multiply`, `coverage`, `efficacy`), or after
    its keyword and its module where that is taken (`coverage_campaign`)
    """
    found = [] # (parameter, its keyword, the name of its module, the disease it belongs to)
    def pars_of(val):
        """ The parameters of a value: itself, those with names in an expression, or those of each value of a dict """
        if isinstance(val, dict):
            return [p for v in val.values() for p in pars_of(v)]
        return [val] if isinstance(val, ss.par) else [leaf for leaf in val.leaves if isinstance(leaf, ss.par) and leaf.name] if isinstance(val, ss.internals.expressions.Expr) else []
    declared = {mod.name:mod for mod in sim.declared}
    for m in list(sim.pars.interventions.values()) + list(sim.pars.connectors.values()):
        if isinstance(m, ss.modify) and isinstance(m.amount, ss.par):
            found.append((m.amount, m.op, m.name, ss.internals.conditions.modname(m.target_module)))
        elif isinstance(m, ss.Event) and sim.declared:
            name = m._disease if isinstance(m._disease, str) else getattr(m._disease, 'name', None) or sim.declared[0].name
            found += [(p, key, m.name, name) for key in ['coverage', 'rate'] for p in pars_of(getattr(m, key, None))]
            product = getattr(m, 'product', None)
            if isinstance(product, ss.Treatment):
                found += [(p, 'cure', product.name, name) for val in [product.cure, product.moves] for p in pars_of(val)]
            elif isinstance(product, ss.Diagnostic):
                found += [(p, key, product.name, name) for key in ['sensitivity', 'specificity', 'outcomes'] for p in pars_of(getattr(product, key))]
            if isinstance(product, ss.products.Held):
                if isinstance(product.take, ss.par): # All or nothing: the fraction fully protected
                    found.append((product.take, 'efficacy', product.name, name))
                eff = product.efficacy
                effs = {(k.name if isinstance(k, ss.Module) else k):v for k,v in eff.items()} if isinstance(eff, dict) else {name:eff}
                for key,val in effs.items(): # By disease (each a value or a dict by effect), or by effect for the delivery's disease
                    dis, val = (key, val) if key in declared else (name, {key:val})
                    for k,p in (val.items() if isinstance(val, dict) else [(product.default_key, val)]):
                        if isinstance(p, ss.par):
                            found.append((p, 'efficacy' if k == product.default_key else f'efficacy_{k}', product.name, dis))
    found = [f for i,f in enumerate(found) if not any(g[0] is f[0] for g in found[:i])] # A product given by several deliveries is found once
    anon = [(slot,name) for p,slot,_,name in found if p.name is None]
    for p,slot,owner,name in found:
        target = declared.get(name)
        if p.name is None:
            graph = target.graph if target is not None else None
            clash = anon.count((slot,name)) > 1
            taken = graph is not None and (slot in graph.pars or slot in graph.states or slot in graph.transitions)
            p.name = f'{slot}_{owner}' if clash or taken else slot
        if target is not None and p.name not in target.graph.pars:
            target.graph.pars[p.name] = p
            target.define_pars(**{p.name:p})
    return


def adopt_built_pars(sim):
    """
    A parameter (`ss.par`) in a place that is read only when the sim is built, such as a screen's sensitivity or a vaccine's waning: one in a declared
    module, or in one of Starsim's deliveries, products, or modifiers, that is not a parameter of a module. It is named by its place (`sensitivity`,
    or `sensitivity_screen` if that is taken), takes the value given by name if there is one, and is kept in `sim.built_pars`. So it can be set by
    name and fitted, as a sim parameter (e.g. `n_agents`) can: each new value builds the sim again, which is slower than a restart
    """
    mods = [m for key in ss.internals.modules.module_types() for m in sim.pars[key].values() if isinstance(m, ss.Module)]
    pars = [m.pars for m in mods + [getattr(m, 'product', None) for m in mods] if isinstance(getattr(m, 'pars', None), ss.Pars)]
    known = {id(v) for p in pars for v in [*p.values(), *p.bounded().values()] if isinstance(v, ss.par)} # A module written as code keeps those given as ss.par in bounded()
    known |= {id(q) for mod in sim.declared for p in mod.graph.pars.values() for q in [p, *ss.internals.graph.inner_pars(p.value)]}
    own = {id(tr) for mod in sim.declared for tr in mod.graph.transitions.values()} # A transition elsewhere, e.g. read by a trigger, is found with its own module
    found, seen = {}, set()
    def walk(obj, owner, slot, holder, key, depth):
        if isinstance(obj, ss.par) and id(obj) in found: # Held in another place too, e.g. an event's when= and its rounds: each holds its value
            found[id(obj)][3].append((holder, key))
            return
        if depth > 8 or id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, np.ndarray, np.generic, type)):
            return
        seen.add(id(obj))
        if isinstance(obj, ss.par):
            if id(obj) not in known and not obj.literal:
                found[id(obj)] = (obj, owner, slot, [(holder, key)])
            return walk(obj.value, owner, slot, None, None, depth + 1)
        if depth and (isinstance(obj, ss.Module) and not isinstance(obj, ss.Product) or isinstance(obj, ss.Transition) and id(obj) not in own):
            return
        if isinstance(obj, (ss.internals.expressions.Expr, ss.by)): # Read in place, so not replaced by its value
            items, holder = enumerate(obj.leaves if isinstance(obj, ss.internals.expressions.Expr) else obj.items), None
        elif isinstance(obj, (dict, list)):
            items, holder = list(obj.items() if isinstance(obj, dict) else enumerate(obj)), obj
        elif isinstance(obj, (tuple, set)):
            items, holder = enumerate(obj), None
        elif hasattr(obj, '__dict__') and type(obj).__module__.startswith('starsim') and not callable(obj) or isinstance(obj, (ss.Module, ss.Dist)):
            items, holder = [(k,v) for k,v in vars(obj).items() if k not in ['sim', 'people', 'module', 'results', 'dists', 'loop', 'groups', 'graph']], obj
        else:
            return
        for k,v in list(items):
            walk(v, owner, k if isinstance(k, str) else f'{slot}_{k}', holder, k, depth + 1)
    for mod in sim.declared:
        walk(mod.graph, mod.name, mod.name, None, None, 0)
    for mod in mods:
        if type(mod).__module__.startswith('starsim') and isinstance(mod, (ss.Event, ss.modify)):
            walk(mod, mod.name, mod.name, None, None, 0)
    sim.built_pars = sc.objdict()
    taken = {k for mod in sim.declared for k in mod.pars} | set(sim.pars.keys())
    slots = [p.name or slot for p,_,slot,_ in found.values()]
    given = sim._par_values or {}
    for p,owner,slot,places in found.values():
        name = p.name or (slot if slots.count(slot) == 1 and slot not in taken else f'{slot}_{owner}')
        p.name = name
        sim.built_pars[name] = p
        if name in given:
            p.value = p.in_own_unit(given[name])
        for holder,key in places:
            if isinstance(holder, (dict, list)): # Its value, as the code that reads it expects
                holder[key] = p.value
            elif holder is not None:
                object.__setattr__(holder, key, p.value)
    return


def add_inflow_pars(sim):
    """ An amount added to an inflow from outside the model (from ss.outside or ss.unborn), e.g. CFUs added to a reservoir: a parameter of 0 added to its rate, which the modifier adds to """
    for m in list(sim.pars.interventions.values()) + list(sim.pars.connectors.values()):
        if isinstance(m, ss.modify) and m.op == 'add' and m.target_kind in ['transition', None]:
            target = next((mod for mod in sim.declared if mod.name == ss.internals.conditions.modname(m.target_module)), None)
            tr = target.graph.transitions.get(m.target_name) if target is not None else None
            if tr is not None and tr._inflow and tr.rate is not None and getattr(tr, 'birth_on', None) is None:
                name = f'{tr.name}_added'
                if name not in target.graph.pars: # Once, if the sim is built again
                    p = ss.par(0.0, doc=f'Added to the inflow {tr.name} from outside the model, by ss.modify(..., add=)')
                    target.graph._add_par(p, name)
                    tr.rate = tr.rate + p
                    target.define_pars(**{name:p})
                m.target_kind, m.target_name = 'par', name
    return


def check_routes(sim):
    """ A beta for each route names every route and nothing else, unless it gives a default for the routes it does not name; a route has no beta of its own; checked when the sim is built """
    nets = list(sim.mixed if not sim.solver.agents else sim.pars.networks.values())
    routes = [net.name for net in nets]
    for mod in sim.declared:
        for tr in mod.graph.transmissions:
            for p in [leaf for leaf in tr.rate.leaves if isinstance(leaf, ss.par) and isinstance(leaf.raw, dict)]:
                given = [ss.networks.standardize_netkey(k) for k in p.raw if k != 'default']
                unknown = [k for k in p.raw if k != 'default' and ss.networks.standardize_netkey(k) not in [ss.networks.standardize_netkey(r) for r in routes]]
                missing = [r for r in routes if ss.networks.standardize_netkey(r) not in given]
                if 'default' in p.raw: # Written for any sim, e.g. by a library: the routes it does not name take the default, and the names that are not routes of this sim are not used
                    if unknown:
                        ss.note(f'the beta of "{mod.name}.{tr.name}" names {sc.strjoin(unknown)}, which {"is not a route" if len(unknown) == 1 else "are not routes"} of the sim, so {"it is" if len(unknown) == 1 else "they are"} not used; the routes are {sc.strjoin(routes) or "none"}, and those not named take the default', sim=sim)
                elif unknown or missing:
                    raise ValueError(f'the beta of "{mod.name}.{tr.name}" is given for each route, as {sc.strjoin(p.raw.keys())}, but the routes are {sc.strjoin(routes) or "none (homogeneous mixing)"}: '
                                           f'{"no route is called " + sc.strjoin(unknown) if unknown else ""}{"; " if unknown and missing else ""}{sc.strjoin(missing) + " " + ("has" if len(missing) == 1 else "have") + " no value" if missing else ""}.')
    check_betas(sim, nets)
    for net in nets: # beta times the number of contacts is a hazard, so only one of them may carry a time unit
        n = net.pars.get('n_contacts')
        rate = n.pars.get('value') if isinstance(n, ss.constant) else n
        if isinstance(rate, ss.Rate):
            for mod in sim.declared:
                for tr in mod.graph.transmissions:
                    typed = [leaf for leaf in tr.rate.leaves if isinstance(leaf, ss.par) and isinstance(leaf.raw, ss.Rate)]
                    if typed:
                        raise TypeError(f'the beta of "{mod.name}.{tr.name}" ({typed[0].raw!r}) and the n_contacts of "{net.name}" ({rate!r}) both carry a time unit, so their product is not a hazard; give one of them as a bare number, e.g. a probability per contact for beta.')

    # A count of people in a rate is literal, so the routes do not apply to it (said of no inflow, such as births, which is in total and never exposure), except the contact matrices to a count in an acquisition (see ss.internals.graph.Graph.met_counts)
    matrices = [net.name for net in nets if isinstance(net, ss.networks.MixingPools)]
    for mod in sim.declared if routes else []:
        met = {id(leaf) for leaf in mod.graph.met_counts} if matrices else set()
        for name,tr in mod.graph.transitions.items():
            if tr._inflow:
                continue
            counts = [leaf for leaf in (tr.rate.leaves if tr.rate is not None else []) if isinstance(leaf, ss.internals.expressions.Count) and any(getattr(s, 'people', True) for s in leaf.states)]
            sources = {id(st) for st in tr.source or []}
            noted = [c for c in counts if not {id(st) for st in c.states} <= sources] # Not a count of the transition's own sources, e.g. doses/S.n, a number a day: exposure is not what it means
            others = [r for r in routes if r not in matrices] if counts and id(counts[0]) in met else routes
            infecting = mod.graph.counted(tr) if all(s.people for s in tr.source or []) else [] # A transmission at a rate on the fraction or number of people in a state of the disease, e.g. beta*I.frac
            if infecting and others: # It would infect whoever the routes say people meet, without them: refused, rather than ignoring them
                written = f' (written as {tr.flow_given})' if tr.flow_given is not None else ''
                dep = mod.graph.dependence(tr)
                raise ValueError(f'"{mod.name}.{name}" infects at a rate on the {"fraction" if dep == "frequency" else "number"} of people in {sc.strjoin(s.name for s in infecting)}, {tr.rate}{written}, '
                                 f'of everyone, whoever they meet; but this sim has {sc.strjoin(others)}, which {"says" if len(others) == 1 else "say"} who meets whom. '
                                 f'For transmission through {"it" if len(others) == 1 else "them"}, write the bare state, e.g. {tr.source[0].name} >> {tr.dest[0].name if tr.dest else "..."} @ beta*{infecting[0].name}; or remove the {"network" if len(others) == 1 else "networks"}')
            if infecting and matrices and tr.flow_given is not None and sim.groups.n_groups > 1 and mod.graph.dependence(tr) == 'frequency':
                ss.note(f'"{mod.name}.{name}" is written as the whole flow ({tr.flow_given}), so {sc.strjoin(matrices)} {"acts" if len(matrices) == 1 else "act"} on the number in {infecting[0].name} in each group over everyone, not over the people in that group; '
                        f'for contacts with the people of each group, as a contact survey counts them, write {tr.source[0].name} >> {tr.dest[0].name if tr.dest else "..."} @ beta*{infecting[0].name}', sim=sim)
            if noted and others:
                ss.note(f'"{mod.name}.{name}" uses {noted[0]} literally, so {sc.strjoin(others)} {"does" if len(others) == 1 else "do"} not apply to it; write the bare state (e.g. {noted[0].states[0].label_name}) for exposure through the routes', sim=sim)
    return


def bare_numbers(sim, mod):
    """ The rates and durations of a declared module given as bare numbers, whose unit is the sim's (0 is 0 in any unit; a series of bare numbers is as bare) """
    if mod not in sim.declared:
        return []
    is_bare = lambda raw: (sc.isnumber(raw) and raw != 0) or (isinstance(raw, ss.timeseries) and not raw.typed) or (isinstance(raw, ss.seasonal) and sc.isnumber(raw.mean))
    return [f'{mod.name}.{p.name}' if not p.literal else f'{p.raw} in {mod.name}' for p in mod.graph.all_pars() if p.slot in ['rate', 'dur'] and is_bare(p.raw)]


def check_betas(sim, nets):
    """
    How each route reads a transmission's beta, checked when the sim is built: on a network with acts, a probability
    per act (`ss.peract`, or a bare number), in each of the network's directions; on any other route, a rate or a
    probability per contact. A pair has no direction names, a typed rate on a network with acts is not a hazard,
    and `ss.peract` needs acts.
    """
    for mod in sim.declared:
        for tr in mod.graph.transitions.values():
            if not tr.contact and tr.rate is not None and any(isinstance(leaf, ss.par) and isinstance(leaf.raw, ss.peract) for leaf in tr.rate.leaves):
                raise ValueError(f'the rate of "{mod.name}.{tr.name}" has a probability per act (ss.peract), which is the beta of a transmission: multiply it by the state that infects, e.g. {tr.source[0].name} >> {tr.dest[0].name} @ ss.peract(0.05)*I')
        for tr in mod.graph.transmissions:
            for p in [leaf for leaf in tr.rate.leaves if isinstance(leaf, ss.par)]:
                raw = p.raw
                if isinstance(raw, ss.peract) and not nets:
                    raise ValueError(f'the beta of "{mod.name}.{tr.name}" is {raw}, a probability per act, which needs a network with acts, e.g. ss.SexualNet(), but the sim has no network: give one with networks=')
                if isinstance(raw, dict):
                    vals = [(net, ss.networks.route_beta(raw, net.name)) for net in nets] # The names that are not routes are checked above
                elif isinstance(raw, (ss.peract, list, tuple)) or p.slot == 'rate': # The same beta on every route
                    vals = [(net, raw) for net in nets]
                else:
                    continue
                for net,val in vals:
                    if val is None:
                        continue
                    val = val.raw if isinstance(val, ss.par) else val
                    where = f'the beta of "{mod.name}.{tr.name}" on "{net.name}"'
                    acts = isinstance(net, ss.Network) and net.has_acts
                    dirs = net.directions if isinstance(net, ss.Network) else []
                    if isinstance(val, (list, tuple, np.ndarray)) and np.ndim(val) == 1 and len(val) == 2:
                        if acts and len(dirs) == 2:
                            hint = f'give ss.peract({dirs[0]}={val[0]}, {dirs[1]}={val[1]}) if the first is from p1 to p2, as on ss.SexualNet, whose p1 are men'
                        elif acts:
                            hint = f'give ss.peract() with a value for each of its directions ({sc.strjoin(dirs) or "it has none, so one value"})'
                        else:
                            hint = f'"{net.name}" has no acts, so give one rate or probability per contact' + (', which goes from p1 to p2 only' if getattr(net, 'one_way', False) else '')
                        raise ValueError(f'{where} is a pair, {list(val)}, which has no direction names: {hint}.')
                    if isinstance(val, ss.peract):
                        if not acts:
                            raise ValueError(f'{where} is {val}, a probability per act, but "{net.name}" has no acts, so there is no act to be per; give a probability (or rate) per contact as a bare number, or give the network acts=')
                        val.resolve(net)
                    elif acts and ss.internals.expressions.value_dimension(val) == -1:
                        others = sc.strjoin(f'{n.name}=ss.{val!r}' for n in nets if n is not net)
                        zero = f'If it does not spread on "{net.name}", give a beta for each route, with 0 for it, e.g. beta=dict({others}, {net.name}=0); otherwise give' if others else 'Give'
                        raise TypeError(f'{where} is {val!r}, a rate per unit time, but "{net.name}" has acts per unit time, so the two would multiply to a rate squared. {zero} a probability per act there (e.g. ss.peract(0.01), at most 1), or leave out acts=')
    return
