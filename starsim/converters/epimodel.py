"""
Import an EpiModel model, and export to EpiModel

EpiModel (https://www.epimodel.org) is an R package, and its models are R scripts, so
they are read from the JSON written by `dump_epimodel.R`, which runs the script in
EpiModel's own environment with the fitting and simulating functions replaced by ones
that record their arguments. A model of a built-in type (`"SI"`, `"SIS"`, `"SIR"`)
becomes a disease with its transitions; a network fitted by `netest()` becomes an
`ss.DegreeNet` with the same targets (an approximation, since it is not an ERGM); and
modules written in R (`infection.FUN = infect`, ...) are listed, with their source in
`sim.imported.modules`, to be written by hand. A model function of `dcm()` (`new.mod`),
written as in EpiModel's tutorials, is read as its flows.

`to_epimodel()` writes a sim the other way, as an R script that runs its compartmental
form with `dcm()` and a model function, which this reads back.

Used with: agents and compartments; declared modules
"""
import os
import re
import ast
import shutil
import subprocess
import tempfile
import numpy as np
import sciris as sc
import starsim as ss
from .core import Source, Code, build
from . import odin

__all__ = ['load_epimodel', 'to_epimodel']

here = os.path.dirname(os.path.abspath(__file__))
probs = {unit:(lambda v, unit=unit: ss.prob(v, unit)) for unit in ['day', 'week', 'month', 'year']} # A probability per step, by the unit of a step
rates = dict(day=ss.perday, week=ss.perweek, month=ss.permonth, year=ss.peryear)
known = { # The parameters each built-in model reads; any others are listed
    'netsim': {'inf.prob', 'act.rate', 'rec.rate', 'a.rate', 'ds.rate', 'di.rate', 'dr.rate', 'vital'},
    'icm':    {'inf.prob', 'act.rate', 'rec.rate', 'a.rate', 'ds.rate', 'di.rate', 'dr.rate', 'vital'},
    'dcm':    {'inf.prob', 'act.rate', 'rec.rate', 'a.rate', 'ds.rate', 'di.rate', 'dr.rate', 'vital'},
}
modules = dict(netsim='infection.FUN recovery.FUN departures.FUN arrivals.FUN'.split()) # The modules a built-in network model replaces


def dump(filename):
    """
    Run `dump_epimodel.R` on an R script or an RDS file, and return the JSON it writes

    Args:
        filename (str): the R script or RDS file
    """
    rscript = shutil.which('Rscript')
    if rscript is None:
        errormsg = f'To read "{filename}", put Rscript (with EpiModel installed) on the path, or run dump_epimodel.R on it and load the JSON'
        raise FileNotFoundError(errormsg)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'model.json')
        proc = subprocess.run([rscript, os.path.join(here, 'dump_epimodel.R'), os.path.abspath(filename), out], capture_output=True, text=True)
        if proc.returncode or not os.path.exists(out):
            errormsg = f'dump_epimodel.R failed on "{filename}":\n{proc.stderr}'
            raise RuntimeError(errormsg)
        return sc.loadjson(out)


def read(source):
    """ The model as a dict: from a dict, the JSON written by dump_epimodel.R, or an R script or RDS file (which needs R) """
    if isinstance(source, dict):
        return source
    if str(source).lower().endswith('.json'):
        return sc.loadjson(source)
    return dump(source)


def mapping(x):
    """ A named list from R, which is [] in JSON when it is empty """
    return x if isinstance(x, dict) else {}


def pyname(name):
    """ An R name as a Python one: inf.prob is inf_prob """
    return name.replace('.', '_')


def value(par):
    """ A parameter as one number, or None if it is a vector (e.g. by time since infection) """
    if sc.isnumber(par) or isinstance(par, bool):
        return par
    if isinstance(par, list) and len(par) == 1:
        return par[0]
    return None


def rname(name):
    """ An R name in a model function as a Python one: a compartment S.num is S, and inf.prob is inf_prob """
    return pyname(name.removesuffix('.num'))


def rpy(text):
    """ An R expression in a model function in Python syntax, with its names as Python's """
    text = re.sub(rf'\b({"|".join(odin.reserved)})\b', r'\1_', odin.r2py(text))
    return re.sub(r'(?<![\w.])[A-Za-z_][\w.]*', lambda m: rname(m.group()), text)


def split_args(text):
    """ The arguments of a call, split at its commas """
    out, depth, buf = [], 0, ''
    for c in text:
        depth += c in '(['
        depth -= c in ')]'
        if c == ',' and depth == 0:
            out.append(buf.strip())
            buf = ''
        else:
            buf += c
    return out + [buf.strip()] if buf.strip() else out


def summands(node, sign=1):
    """ An expression as a list of (sign, term), split at its additions and subtractions (a product of sums is one term, as a flow is written) """
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return summands(node.left, sign) + summands(node.right, sign if isinstance(node.op, ast.Add) else -sign)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return summands(node.operand, -sign if isinstance(node.op, ast.USub) else sign)
    return [(sign, node)]


def model_function(src, func, init):
    """
    The flows of a model function of dcm() (`new.mod`), written as in EpiModel's tutorials:
    `with(as.list(c(t0, parms)), {...})` with assignments, ending in `list(c(dS, dI, ...))`
    with the derivatives in the order of `init`

    Each derivative is split into its signed terms, and a term that leaves one compartment
    and enters another is a flow between them (as in an odin model, though a product of
    sums is not multiplied out); a term with no partner is an inflow or an outflow. The
    other assignments are named expressions.

    Returns whether the function could be read (if not, it is listed as not translated).

    Args:
        src (Source): the model being read
        func (str): the R source of the function
        init (dict): the initial values, of the compartments (X.num) and of the flows (X.flow), which dcm() reports
    """
    m = re.search(r'with\s*\(', func)
    end = func.rfind('list(')
    if m is None or end < 0 or '{' not in func[m.end():end]:
        return False
    body = func[func.index('{', m.end()) + 1:end]
    assigns = {rname(left):rpy(right) for left,sign,right in odin.statements(body)}
    out = func[end + len('list('):odin.closing(func, end + len('list'))]
    first = split_args(out)[0]
    derivs = split_args(first[first.index('(') + 1:odin.closing(first, first.index('('))]) if first.startswith('c(') else [first]
    comps = [k for k in init if '.flow' not in k]
    for k in comps:
        src.add_state(rname(k), init=value(init[k]))

    # Each derivative as signed terms; a term is a flow, by its name if it is a variable
    terms = {}
    used = set()
    for comp,text in zip(comps, derivs):
        text = rpy(text.split('=', 1)[-1])
        if text in assigns:
            used.add(text)
            text = assigns[text]
        for sign,term in summands(ast.parse(text, mode='eval').body):
            sign, term = odin.unsign(sign, term)
            key = term.id if isinstance(term, ast.Name) and term.id in assigns else odin.canonical(term)
            t = terms.setdefault(key, sc.obj(term=term, src=[], dst=[]))
            (t.dst if sign > 0 else t.src).append(rname(comp))
    for key,t in terms.items():
        if len(t.src) > 1 or len(t.dst) > 1:
            src.skip(f'new.mod: {key}', f'a term that leaves {t.src or "nothing"} and enters {t.dst or "nothing"}, which is not one person moving between two compartments')
            continue
        named = key in assigns
        if named:
            used.add(key)
        src.add_flow(t.src[0] if t.src else None, t.dst[0] if t.dst else None, assigns[key] if named else ast.unparse(t.term), per='total', name=key.removesuffix('_flow') if named else None)
    for name,text in assigns.items():
        if name not in used:
            src.exprs[name] = text
    return True


def network(net, src, name, acts=None):
    """ An ss.DegreeNet with the targets of a network fitted by netest(), and its code; acts= is act.rate, the acts in each partnership per step """
    n = net['n']
    targets = sc.tolist(net['target_stats'])
    stats = sc.tolist(net.get('stats') or [])
    terms = [t for t in net['terms'] if t['term'] != 'offset']
    for t in net['terms']:
        if t['term'] == 'offset':
            src.skip(f'{name}: {t["text"]}', 'a term with a fixed coefficient (e.g. no partnerships within a group) has no declared form; restrict partners with a custom network')
    kw = sc.obj()
    arglist = lambda t: {j:a for j,a in enumerate(t['args'])} if isinstance(t['args'], list) else t['args'] or {} # Positional arguments only, or by name
    attr_of = lambda args: str(args.get(0, args.get('attr'))).strip('"')
    sizes = [1]*len(terms) # The number of statistics of each term: one, except nodefactor's, one for each level but the first
    for i,t in enumerate(terms):
        if t['term'] == 'nodefactor' and len(stats) == len(targets):
            sizes[i] = sum(stat.startswith(f'nodefactor.{attr_of(arglist(t))}.') for stat in stats)
    one = sum(sizes) == len(targets) # The statistics of each term, in order
    starts = np.cumsum([0] + sizes[:-1])
    edges = targets[starts[[t['term'] for t in terms].index('edges')]] if one and 'edges' in [t['term'] for t in terms] else None
    stratified = set()
    def stratify(attr):
        """ The levels of an attribute, and their counts, stratifying the disease by it (once) as on the network """
        levels, counts = np.unique(mapping(net['attributes'])[attr], return_counts=True)
        if attr not in stratified:
            src.stratify(**{attr: [str(l) for l in levels]}, fractions=(counts/counts.sum()).round(10).tolist())
            stratified.add(attr)
        return levels, counts
    for i,t in enumerate(terms):
        term, args = t['term'], arglist(t)
        val = targets[starts[i]] if one else None
        if term == 'nodefactor' and val is not None and edges and len(args) == 1 and sizes[i]:
            attr = attr_of(args)
            if mapping(net['attributes']).get(attr) is None:
                src.skip(f'{name}: {t["text"]}', f'the attribute "{attr}" is not set on the network')
                continue
            levels, counts = stratify(attr)
            given = {stat.split('.', 2)[2]:targets[starts[i] + j] for j,stat in enumerate(stats[starts[i]:starts[i] + sizes[i]])} # The total degree of each level with a statistic
            rest = [str(l) not in given for l in levels] # The levels without one (the first) share the rest of the degree
            other = (2*edges - sum(given.values()))/counts[rest].sum() if any(rest) else None
            kw.degrees = (attr, [round(given[str(l)]/c if str(l) in given else other, 10) for l,c in zip(levels, counts)])
            src.notes.append(f'{name}: nodefactor("{attr}") is the mean number of partners at each level of a stratification "{attr}", split as on the network [guessed: matches the degrees, not an ERGM fit]')
        elif term == 'edges' and val is not None:
            kw.n_contacts = round(2*val/n, 10)
        elif term == 'concurrent' and val is not None and not args:
            kw.concurrency = round(val/n, 10)
        elif term == 'degrange' and val == 0 and 'to' not in args:
            kw.max_contacts = int(args.get('from', args.get(0))) - 1
        elif term == 'nodematch' and val is not None and edges and not args.get('diff') and len(args) == 1:
            attr = attr_of(args)
            if mapping(net['attributes']).get(attr) is None:
                src.skip(f'{name}: {t["text"]}', f'the attribute "{attr}" is not set on the network')
                continue
            stratify(attr)
            kw.match = {attr: round(val/edges, 10)}
            src.notes.append(f'{name}: nodematch("{attr}") is the fraction of partnerships within a level of a stratification "{attr}", split as on the network [guessed: matches the fraction, not an ERGM fit]')
        else:
            src.skip(f'{name}: {t["text"]}', 'an ERGM term with no counterpart in ss.DegreeNet (it matches the number of partners, concurrency, a maximum, and mixing within a group)')
    if net['dissolution'].replace(' ', '') != '~offset(edges)':
        src.skip(f'{name}: dissolution {net["dissolution"]}', 'partnerships that last longer within a group; ss.DegreeNet has one duration (the first is used)')
    kw.dur = float(sc.tolist(net['duration'])[0])
    if kw.dur.is_integer():
        kw.dur = int(kw.dur)
    codes = {k:repr(v) for k,v in kw.items()}
    if 'degrees' in kw: # A mean number of partners for each level, in place of the one from edges
        attr, degrees = kw.pop('degrees')
        kw.n_contacts = ss.by(**{attr:degrees})
        codes.pop('degrees')
        codes['n_contacts'] = f'ss.by({attr}={degrees!r})'
    if acts is not None:
        kw.acts = acts
        codes['acts'] = f'ss.{acts!r}'
    code = 'ss.DegreeNet(' + ', '.join(f'{k}={v}' for k,v in codes.items()) + ')'
    src.notes.append(f'{name}: {net["formation"]} with targets {targets} and partnerships lasting {kw.dur} steps => {code} [guessed: the same targets, not an ERGM fit]')
    return code[:-1] + f', name={name!r})'


def load_epimodel(source, unit='day', verbose=None, **kwargs):
    """
    Read an EpiModel model into a sim

    The first call of `netsim()`, `dcm()`, or `icm()` is read; the others are kept as scenarios (`sim.imported.scenarios`).

    Args:
        source (str/dict): the JSON written by `dump_epimodel.R` (or its contents), or an R script or RDS file, which is dumped with the Rscript on the path
        unit (str): what one step of the model is ('day', 'week', 'month', or 'year'); EpiModel's rates are per step, so this only names them
        verbose (bool): whether to print how each flow was read
        kwargs (dict): passed to `ss.Sim()`

    Returns:
        An `ss.Sim`, with `sim.imported` saying how it was read and what was not translated

    Example:
        ```python
        # In EpiModel's environment: Rscript dump_epimodel.R intro_sis.R model.json
        sim = ss.import_from('model.json', format='epimodel')
        ```
    """
    d = read(source)
    file = source if isinstance(source, str) else d.get('file')
    runs = d['runs']
    ids = [mapping(r['param']).get('.scenario.id', f'run{i}') for i,r in enumerate(runs)]
    r = runs[0]
    kind, typ = r['kind'], r['type']
    param, init, control = mapping(r['param']), mapping(r['init']), mapping(r['control'])
    prob, rate = probs[unit], rates[unit]
    custom = sc.obj({k:sc.obj(m) for k,m in mapping(r['modules']).items() if not m['builtin']})
    new_mod = custom.get('new.mod') if kind == 'dcm' else None # A model function, which dcm() runs in place of a built-in model
    src = Source(name=pyname((new_mod or {}).get('name') or typ or 'epimodel').lower(), format='epimodel', file=file)
    src.totals = ['N']

    # States, as EpiModel's status: s, i, and r (a model of custom modules has whatever its modules give it)
    builtin = typ in ('SI', 'SIS', 'SIR') and not new_mod
    states = [] if not builtin else ['S', 'I'] + (['R'] if typ == 'SIR' else [])
    i_num = value(init.get('i.num', 0)) or 0
    r_num = value(init.get('r.num', 0)) or 0
    if kind == 'netsim':
        n = r['networks'][0]['n'] if r['networks'] else None
        s_num = None if n is None else n - i_num - r_num
    else:
        s_num = value(init.get('s.num', 0)) or 0
    for state,num in zip(states, [s_num, i_num, r_num]):
        src.add_state(state, init=num)
    for k in (init if builtin else []):
        if k not in ['i.num', 'r.num', 's.num'] and not k.endswith('.g2'):
            src.skip(f'init {k}', 'initial conditions other than numbers in each status (e.g. a status for each node) are by hand')

    # Parameters and flows of the built-in models
    if builtin:
        if any(k.endswith('.g2') for k in param) or any(k.endswith('.g2') for k in init):
            src.skip('two groups', 'the parameters ending in .g2 are a second group: stratify(group=[1, 2]) with the rates by group, by hand; group 1 is imported')
        for k in param:
            if k not in known[kind] and not k.endswith('.g2') and not k.startswith('.'):
                src.skip(f'param {k}', 'a parameter the built-in model does not read (e.g. inter.eff for an intervention, or one for a custom module)')
        vals = {k:value(v) for k,v in param.items()}
        for k,v in vals.items():
            if k in known[kind] and v is None:
                src.skip(f'param {k}', 'a parameter that varies (by time since infection, or several values for a sensitivity analysis): its first value is used')
                vals[k] = sc.tolist(param[k])[0]
        inf_prob, act_rate = vals.get('inf.prob'), vals.get('act.rate', 1)
        if kind == 'netsim': # The chance per act, with act.rate acts in each partnership per step (acts= of the network)
            src.add_par('beta', ss.peract(inf_prob), doc='chance of infection per act')
            src.add_flow('S', 'I', 'beta * S * I / N', per='total', name='infection')
        else: # A rate of acts with random people, each with a chance of infection
            src.add_par('inf_prob', inf_prob, doc='chance of infection per act')
            src.add_par('act_rate', rate(act_rate), doc='acts per person per step')
            src.add_flow('S', 'I', 'inf_prob * act_rate * S * I / N', per='total', name='infection')
            if kind == 'icm':
                src.notes.append('icm(): acts between random pairs, written as a rate of infection inf_prob * act_rate * I / N [guessed: the same mean, not the same draws]')
        step = rate if kind == 'dcm' else prob # dcm()'s rates are rates; the stochastic models' are chances per step
        if typ != 'SI' and vals.get('rec.rate'):
            src.add_par('rec_rate', step(vals['rec.rate']), doc='recovery per step')
            src.add_flow('I', 'S' if typ == 'SIS' else 'R', 'rec_rate', name='recovery')
        if vals.get('vital') or any(vals.get(k) for k in ['a.rate', 'ds.rate', 'di.rate', 'dr.rate']):
            if vals.get('a.rate'):
                src.add_par('a_rate', rate(vals['a.rate']), doc='arrivals per person per step')
                src.add_flow(None, 'S', 'a_rate * N', per='total', name='arrival')
            for state in states:
                k = f'd{state.lower()}.rate'
                if vals.get(k):
                    src.add_par(pyname(k), step(vals[k]), doc=f'departures from {state} per step')
                    src.add_flow(state, None, pyname(k), name=f'departure_{state}')
        for k in modules.get(kind, []):
            if k in custom:
                src.skip(k, f'replaced by {custom[k].name}(), which is written in R; its rates are imported as the built-in ones')
    elif new_mod and model_function(src, new_mod.source, init):
        for k,v in param.items():
            if value(v) is not None and not k.startswith('.') and not isinstance(v, str):
                src.add_par(pyname(k), value(v))
            elif not k.startswith('.'):
                src.skip(f'param {k}', 'a parameter that is not one number (e.g. several values for a sensitivity analysis)')
    else:
        src.skip(f'type {typ}', 'not a built-in model: every module is written in R, so only the networks are imported (the parameters are in sim.imported.pars, and the scenarios in sim.imported.scenarios)')
        src.notes.append(f'init {init} (for the custom modules)')
        for k,v in param.items():
            if value(v) is not None and not k.startswith('.') and not isinstance(v, str):
                src.notes.append(f'param {k} = {value(v)} (for the custom modules)')

    # Custom modules, written in R
    for k,m in custom.items():
        if not (k in modules.get(kind, []) and builtin) and not (k == 'new.mod' and src.states):
            src.skip(k, f'{m.name}(), a module written in R: write it as transitions, products, and deliveries (its source is in sim.imported.modules)')

    # Networks
    cfg = src.config
    if kind == 'netsim':
        codes = []
        for i,net in enumerate(r['networks']):
            name = 'net' if len(r['networks']) == 1 else f'net{i+1}'
            codes.append(network(net, src, name, acts=getattr(ss, f'freqper{unit}')(act_rate) if builtin else None))
            if net['d_rate']:
                src.notes.append(f'{name}: d.rate = {net["d_rate"]} needs nothing: ss.DegreeNet allows for partnerships ended by departures')
        if len(codes) == 1:
            cfg.networks = Code(codes[0])
        else:
            cfg.networks = Code('[' + ', '.join(codes) + ']')
            src.notes.append(f'{len(codes)} networks: transmission over each, with the same beta [guessed]')
        cfg.n_agents = r['networks'][0]['n']
        cfg.solver = 'abm'
    elif kind == 'icm':
        cfg.solver = ss.solvers.binomial(discrete=True) # EpiModel's stochastic models take whole steps
    else:
        cfg.solver = 'ode'
        if control.get('dt') not in (None, 1):
            cfg.dt = getattr(ss, f'{unit}s')(control['dt']) # e.g. ss.days(0.5)

    # Time: EpiModel's time 1 is the start and nsteps the end, so it runs for nsteps - 1 units
    nsteps = control.get('nsteps', 100)
    cfg.unit = unit
    cfg.start = 0
    cfg.stop = int(nsteps) - 1
    nsims = control.get('nsims', 1)
    if nsims and nsims > 1:
        src.notes.append(f'EpiModel ran {nsims} simulations: ss.parallel(sim, n_runs={nsims})')

    sim = build(src, verbose=verbose, **kwargs)
    for dis in sim.pars.diseases: # EpiModel's infection is exposure to I by definition, not a reading of a rate
        tr = dis.transitions.get('infection')
        if tr is not None:
            tr.guessed.pop('import', None)
    sim.imported.modules = sc.obj({m.name:m.source for m in custom.values()})
    sim.imported.functions = sc.obj(d.get('functions') or {})
    sim.imported.pars = sc.obj({k:v for k,v in param.items() if not k.startswith('.')})
    sim.imported.scenarios = sc.obj()
    for id,other in zip(ids, runs):
        changed = {k:v for k,v in mapping(other['param']).items() if not k.startswith('.') and param.get(k) != v}
        sim.imported.scenarios[id] = changed
    return sim


#%% Exporting

def r_code(text, comps):
    """ An expression (Python syntax) in R, as the model function of `to_epimodel()` reads it: each compartment X is X.num, and the time is counted from EpiModel's first, 1 """
    class Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in comps:
                return ast.Name(f'{n.id}.num')
            elif n.id == 't':
                return ast.Name('(t - 1)')
            return n
    return ss.converters.export.odin_expr(ast.unparse(Sub().visit(ast.parse(text, mode='eval'))))


def to_epimodel(sim):
    """
    The compartmental form of a sim as an R script that runs it with EpiModel's `dcm()`

    The model is a function of the derivatives (`new.mod`), as in EpiModel's tutorial
    on new models: each compartment X is `X.num`, each flow a variable `name.flow`
    (kept in `init` too, so that `dcm()` reports it), each named expression a variable,
    and each parameter a value in `param.dcm()`. EpiModel's time starts at 1, and its
    rates are per step of time, the sim's unit. The script is read back by `load_epimodel()`.

    Args:
        sim (`ss.Sim`): the sim
    """
    flat = ss.converters.export.flatten(sim)
    t = ss.converters.export.initialized(sim).t
    unit = flat.unit
    lost = list(flat.lost)
    start = t.start if isinstance(t.start, ss.date) else t.start.to(unit).value
    dt = float(t.dt.to(unit).value)
    if start != 0:
        lost.append(f'changed: the start ({start}) is written as EpiModel\'s time 1, in {unit}s')
    nsteps = 1 + (t.npts - 1)*dt # EpiModel's time 1 is the start
    r = lambda text: r_code(text, flat.comps)
    flows = [f'{flow.name}.flow' for flow in flat.flows]
    num = lambda v: 'NA' if np.isnan(v) else f'{v:.15g}'
    name = flat.name if flat.name.isidentifier() else 'model'

    lines = [
        f'## {flat.name}, exported from Starsim {ss.__version__} (tested with {ss.converters.core.tested_with("epimodel")}); time is in {unit}s, starting at 1',
        'library(EpiModel)',
        '',
        f'{name} <- function(t, t0, parms) {{',
        '  with(as.list(c(t0, parms)), {',
    ]
    for key in ss.converters.siminf.in_order(flat.exprs): # Each named expression, after the ones it uses
        lines.append(f'    {key} <- {r(flat.exprs[key])}')
    for flow,var in zip(flat.flows, flows):
        lines.append(f'    {var} <- {r(flow.rate)}')
    for comp in flat.comps:
        terms = [f'+ {v}' for f,v in zip(flat.flows, flows) if f.dst == comp] + [f'- {v}' for f,v in zip(flat.flows, flows) if f.src == comp]
        rhs = ' '.join(terms).removeprefix('+ ') if terms else '0'
        lines.append(f'    d{comp} <- {"-" + rhs[2:] if rhs.startswith("- ") else rhs}')
    lines += [
        f'    list(c({", ".join([f"d{comp}" for comp in flat.comps] + flows)}))',
        '  })',
        '}',
        '',
        f'param <- param.dcm({", ".join(f"{k} = {num(v)}" for k,v in flat.pars.items())})',
        f'init <- init.dcm({", ".join([f"{k}.num = {v:.15g}" for k,v in flat.comps.items()] + [f"{v} = 0" for v in flows])})',
        f'control <- control.dcm(nsteps = {nsteps:.15g}, dt = {dt:.15g}, new.mod = {name})',
        'mod <- dcm(param, init, control)',
        f'plot(mod, y = c({", ".join(f'"{k}.num"' for k in flat.comps)}))',
    ]
    summary = f'exported to EpiModel: {flat.n_states} states, {flat.n_transitions} transitions, as {len(flat.comps)} compartments and {len(flat.flows)} flows of a dcm() (rates per {unit})'
    return '\n'.join(lines) + '\n', summary, lost
