"""
Not for the user: deliveries in a compartmental run

`ss.Event` (and its subclass `ss.Delivery`) is the one class for events and deliveries, and its methods are how it runs as agents. In a compartmental
run, a delivery also makes a `CompartmentalDelivery` (`delivery.in_compartments`), which holds what only that
needs: a selection is the fraction of the people in each state and group, so who is reached, served, moved,
cured, or tested is a fraction of each, and moving them moves fractions of the engine's compartments between
groups, carrying the events of the step along. The schedule, coverage, capacity, conditions, products,
and results stay the delivery's.

Used with: compartments; declared modules
"""
import numpy as np
import sciris as sc
import starsim as ss

__all__ = ['CompartmentalDelivery', 'note_unread', 'memory_strats', 'memory_layout', 'remember_levels', 'current_groups', 'trigger_groups', 'carry_moved', 'water_fill']


def for_other_module(now, selector, what, sim):
    """
    In a compartmental run: a selection of people (a fraction of each state and group of one module) carried over to another module's selector, which has other states: it
    can depend only on the group, not the state, else `what` (what selects them, and how) cannot be carried over
    """
    if not np.allclose(now, now[0]):
        raise ss.CapabilityError(f'{what}, which cannot be carried over to "{selector.mod.name}" with solver="{sim.solver}". Run with solver="abm".')
    return np.broadcast_to(now[0], selector.shape).astype(float)


def frac_of(x, n):
    """ x as a fraction of n (e.g. the people chosen in each state and group, of those there), clipped to 0 to 1, and 0 where n is 0 """
    x, n = np.asarray(x), np.asarray(n)
    out = np.zeros(np.broadcast_shapes(x.shape, n.shape), dtype=np.result_type(x, n, np.float16)) # Floats, of the inputs' precision
    return np.clip(np.divide(x, n, out=out, where=n>0), 0, 1)


#%% Events, for every solver: the people something happened to on a step, what each person remembers of them, and the order of the deliveries

def modules_of(sim, key):
    """ The modules of a kind ('interventions', 'connectors', 'diseases'): the sim's, once it has them, and before then those in its parameters """
    mods = sim.__dict__.get(key)
    if isinstance(mods, ss.ndict) and len(mods):
        return list(mods.values())
    return [m for m in sim.pars[key].values() if isinstance(m, ss.Module)]


def _conds_in(sim):
    """
    Every condition that something in the sim reads, e.g. `who=`, each once

    Found by walking every expression of the interventions, connectors, diseases, and demographics: conditions, rates, `p=`, `dur=`, attributes, results, and modifier amounts.
    """
    def walk(val):
        for part in ss.internals.expressions.nodes(val):
            if isinstance(part, (ss.internals.expressions.Prop, ss.internals.expressions.mother)): # A condition in a rate, or one read on the mother
                yield from walk(part.cond if isinstance(part, ss.internals.expressions.Prop) else part.x)
            elif isinstance(part, ss.internals.conditions.Cond):
                yield part
        return
    vals = []
    for mod in modules_of(sim, 'interventions') + modules_of(sim, 'connectors'):
        for holder in [mod, getattr(mod, 'product', None)]:
            vals.append(list(vars(holder).values()) if holder is not None else [])
    for mod in modules_of(sim, 'diseases') + modules_of(sim, 'demographics'):
        graph = getattr(mod, 'graph', None)
        if graph is not None:
            vals.append([vars(tr) for tr in graph.transitions.values()] + [graph.attrs, graph.exprs, graph.outcomes])
    return list({id(cond):cond for val in vals for cond in walk(val)}.values())


def note_unread(sim):
    """ Say which tests (`ss.screen()`) change nothing, since nothing in the sim reads their outcomes (e.g. a tracing whose positives nobody isolates): they give only their own results """
    tests = [m for m in modules_of(sim, 'interventions') if isinstance(m, ss.screen)]
    if not tests:
        return
    read = set()
    for cond in _conds_in(sim):
        event = cond.args[0] if cond.op == 'memory' else cond
        if isinstance(event, ss.internals.conditions.Cond) and event.op == 'event':
            read.add(ss.internals.conditions.modname(event.args[0]))
    for m in tests:
        if not {m.name, m.product.name} & read:
            ss.note(f'nothing in the sim reads the outcomes of "{m.name}" (e.g. when={m.name}.positive, or who={m.name}.positive.since <= ...), so it changes nothing but its own results', sim=sim)
    return


def memory_needs(sim):
    """ The events whose memory something in the sim reads, by (module name, outcome): the kinds read (`ever`, `count`, `since`); see `_conds_in()` """
    out = sim.__dict__.get('_memory_needs')
    if out is not None:
        return out
    out = {}
    events = sim.__dict__['_memory_events'] = {} # The events other than transitions whose memory is read, by key, for the engine to record (see ss.Disease.init_pre())
    for part in _conds_in(sim):
        if part.op == 'memory':
            event, kind = part.args
            key = (ss.internals.conditions.modname(event.module), event.memory_key) if isinstance(event, ss.internals.conditions.Event) else (ss.internals.conditions.modname(event.args[0]), event.args[1]) # A declared transition (tb.diagnosis.since), a branch of one or entering a state (sir.I.enter.ever), or an event of a delivery or product
            out.setdefault(key, set()).add(kind)
            if isinstance(event, ss.internals.conditions.Event) and event.args[0] != 'tr':
                events[key] = event
    sim.__dict__['_memory_needs'] = out
    return out


def events_read(sim):
    """ The events that something in the sim reads, as an event (e.g. `when=screening.positive`) or from its memory (e.g. `screening.positive.ever`), by (module name, outcome): the only ones a move later in the step must carry along (see `CompartmentalDelivery.carry_events()`) """
    out = sim.__dict__.get('_events_read')
    if out is None:
        out = {(ss.internals.conditions.modname(c.args[0]), c.args[1]) for c in _conds_in(sim) if c.op == 'event'} | set(memory_needs(sim))
        sim.__dict__['_events_read'] = out
    return out


def flush_memory(sim):
    """ At the start of a step: put any events not yet there into the memory """
    ti = sim.ti
    done = sim.__dict__.get('_memory_ti')
    if done is not None and done >= ti:
        return
    sim.__dict__['_memory_ti'] = ti
    for owner in [m for m in list(sim.interventions()) + list(sim.products()) if isinstance(m, ss.products.EventSource) and m.__dict__.get('_needs')]:
        owner._flush(ti)
    return


def fired(selector, cond):
    """ The people an event happened to on this step (see `ss.internals.conditions.Selector.leaf()`) """
    owner = selector.module(ss.internals.conditions.modname(cond.args[0]))
    outcome = cond.args[1]
    if not isinstance(owner, ss.products.EventSource):
        errormsg = f'The condition {cond} is an event, but "{owner.name}" is not a delivery or a product'
        raise TypeError(errormsg)
    return owner._current(outcome, selector)


def remembered(selector, cond):
    """ The memory of an event for each agent or group: whether (`ever`), how often (`n_times`), or how long ago (`since`, in the sim's unit) it happened """
    sim = selector.sim
    event, kind = cond.args
    flush_memory(sim)
    if isinstance(event, ss.internals.conditions.Event): # A declared transition, e.g. tb.diagnosis.since, or another event of a declared module, e.g. sir.I.enter.ever (see ss.Disease.init_pre())
        mod, name = selector.module(ss.internals.conditions.modname(event.module)), event.memory_key
        if not selector.abm:
            raise ss.CapabilityError(f'{cond} is the memory of an event for each person, which exists only with solver="abm"; with solver="{sim.solver}", use a state that people enter by it.')
        if name in mod.graph.transitions or name in getattr(mod, 'remembered_events', {}):
            last, count = mod[f'last_{name}'].raw, mod[f'count_{name}'].raw
        elif kind != 'n_times' and isinstance(getattr(mod, f'ti_{name}', None), ss.Arr): # An event the module records with its time (the index of its step), e.g. preg.live_birth.since
            last = mod[f'ti_{name}'].raw
            count = ~np.isnan(last)
        else:
            fix = f'read an array it keeps for each person instead, e.g. who={mod.name}.parity >= 2' if isinstance(getattr(mod, 'parity', None), ss.Arr) else 'count the event yourself, in a state of a module of your own'
            raise ss.CapabilityError(f'{cond} cannot be read: "{mod.name}" does not keep the {"number" if kind == "n_times" else "time"} of {event.args[1]} for each person; {fix}')
    else: # An event of a delivery or product
        owner = selector.module(ss.internals.conditions.modname(event.args[0]))
        outcome = event.args[1]
        if not selector.abm: # Only .ever, as a level (see ss.solvers.memory_layout())
            return selector.dim(ss.solvers.memory_layout(sim, (owner.name, outcome)).name) > 0
        mem = owner.__dict__.get('_mem', {}).get(outcome)
        if mem is None:
            errormsg = f'{cond} cannot be read: "{owner.name}" has no memory of {"its" if outcome is None else "the outcome " + repr(outcome) + " of its"} events{"" if owner.__dict__.get("_mem") is not None else " yet (it is kept once the sim is initialized)"}; read the memory of the step in the sim, e.g. sim.interventions.{owner.name}.ever'
            raise ValueError(errormsg)
        last, count = [a.raw for a in mem]
    if kind == 'ever':
        return count > 0
    elif kind == 'n_times':
        return count
    dt = sim.pars.dt.to(sim.unit_base).value
    return np.where(np.isnan(last), np.inf, (sim.ti - last)*dt)


def coded_disease(sim, name):
    """ The disease of this name if it is written as code (not declared), else None """
    dis = sim.diseases.get(name) if name is not None and sim.diseases is not None else None
    return dis if isinstance(dis, ss.Disease) and dis.graph is None else None


def trigger_moves(owner, outcome, sel, eng=None, before=None):
    """
    The transitions triggered by an event of a delivery or product (e.g. `ss.Transition(I, R_res, when=drug.failed, p=0.05)`):
    the people it happened to who are in the transition's source, and meet the rest of its condition, move now, with its
    probability (`p=`), or split between its destinations; under every solver

    Args:
        owner (Event/Product): what fired the event
        outcome (str): the outcome (None for the delivery itself)
        sel (uids/array): the people it happened to: UIDs, or a fraction of each state and group of `eng`
        eng (Engine): in a compartmental run, the engine whose states and groups `sel` is a fraction of
        before (array): in a compartmental run, the people in each state and group that `sel` is a fraction of, if not those now
    """
    sim = owner.sim
    for mod in sim.declared:
        for tr in [tr for tr in mod.graph.transitions.values() if tr._trigger is not None and tr._trigger.outcome]:
            event, cond = ss.internals.conditions.split_where(tr._trigger.x)
            if getattr(tr, '_who_now', None) is not None: # The transition's own who= restricts who moves too (when=event, who=cond)
                cond = ss.internals.conditions.join('&', [c for c in [cond, tr._who_now] if c is not None])
            if not any(leaf.op == 'event' and ss.internals.conditions.modname(leaf.args[0]) == owner.name and leaf.args[1] == outcome for leaf in ss.internals.conditions.event_leaves(event)):
                continue
            if sim.solver.agents:
                mod.engine.trigger(tr, cond, sel)
            else: # As fractions of each state and group
                trigger_groups(owner, outcome, mod, tr, event, cond, sel, eng, before)
    return


def order_steps(mods):
    """
    The interventions in the order they run: each delivery after the deliveries whose events trigger it, so a step acts on
    the step its trigger happens; otherwise in the order given. A delivery with a delay (`when=ss.on(event, delay=...)`) is at least a step after its trigger,
    so it need not run after it, and may be in a cycle of triggers (e.g. a test repeated a year after a negative result);
    any other cycle raises.
    """
    mods = list(mods)
    index = {id(m):i for i,m in enumerate(mods)}
    names = lambda ms: sc.strjoin(f'"{m.name}"' for m in ms)
    def find(obj):
        """ The deliveries in the list that an event leaf refers to: the delivery itself, or every delivery of a product """
        if isinstance(obj, str):
            return [m for m in mods if isinstance(m, ss.Event) and (m.name == obj or getattr(m.product, 'name', None) == obj)]
        elif isinstance(obj, ss.Product):
            found = [m for m in mods if isinstance(m, ss.Event) and m.product is obj]
            return found or find(obj.name) # A copy of the product (conditions keep the object they were written with, and the engines read them by name)
        if id(obj) in index:
            return [obj]
        if getattr(obj, 'name', None): # A copy of the delivery, e.g. after a deep copy of the interventions
            return find(obj.name)
        return []
    def outcome_path(c):
        """ A path in a trigger to an outcome of a delivery (`when='screening.positive'`), as the event it is, which a delivery made after this one can be named by """
        path = getattr(c, 'path', None)
        if not (isinstance(c, ss.internals.conditions.Event) and c.kind == 'tr' and path is not None):
            return c
        name, outcome = path.args
        found = find(name)
        if not found:
            return c # A disease's transition, found when the sim is initialized (see ss.internals.conditions.check_path_events())
        names = found[0].outcome_names()
        if outcome not in names:
            errormsg = f'when="{name}.{outcome}" is a path to an outcome of "{name}", which has the outcomes {sc.strjoin(names) if names else "none"}{ss.internals.expressions.did_you_mean(outcome, names)}'
            raise ValueError(errormsg)
        return ss.internals.conditions.Cond('event', name, outcome)
    deps = {}
    for i,m in enumerate(mods):
        deps[i] = set()
        if not isinstance(m, ss.Event) or not isinstance(m._trigger, ss.internals.conditions.Cond):
            continue
        m._trigger = ss.internals.expressions.transform(m._trigger, outcome_path)
        for leaf in ss.internals.conditions.event_leaves(m._trigger):
            if leaf.op != 'event':
                continue
            src = leaf.args[0]
            own = src is m or (isinstance(src, ss.Event) and id(src) not in index and src.name == m.name) # By name only for a copy: two steps made in a function share the default name, which the sim then makes unique
            if own and m._delay is None:
                errormsg = f'"{m.name}" is triggered by its own event ({m._trigger}), so would never happen; a delivery can read its own memory (e.g. who={m.name}.since >= ss.years(5)), or be triggered by itself with a delay (when=ss.on(event, delay=...)), but not otherwise'
                raise ValueError(errormsg)
            if isinstance(src, (ss.products.EventSource, str)):
                found = find(src)
                if not found:
                    errormsg = f'"{m.name}" is triggered by {leaf}, but "{ss.internals.conditions.modname(src)}" is not delivered in the sim: add it to interventions='
                    raise ValueError(errormsg)
                if m._delay is None: # A delayed delivery reads the events since its last step (see ss.Event._delayed_arrivals())
                    deps[i] |= {index[id(d)] for d in found if d is not m}
    out, done = [], set()
    while len(out) < len(mods):
        ready = [i for i in range(len(mods)) if i not in done and deps[i] <= done]
        if not ready:
            left = [i for i in range(len(mods)) if i not in done]
            cycle = [left[0]] # Follow the dependencies until one repeats
            while True:
                nxt = next(j for j in deps[cycle[-1]] if j not in done)
                if nxt in cycle:
                    cycle = cycle[cycle.index(nxt):] + [nxt]
                    break
                cycle.append(nxt)
            errormsg = f'The deliveries {names(mods[j] for j in cycle[:-1])} trigger each other in a cycle ({" <- ".join(mods[j].name for j in cycle)}), so none can go first; break the cycle with a delay on one of them (when=ss.on(event, delay=...), at least a step), or with a condition on memory (screening.positive.ever) instead of an event'
            raise ValueError(errormsg)
        i = ready[0]
        out.append(mods[i])
        done.add(i)
    return out


def movers(sim, modname, name):
    """ The names of the products and deliveries that name a transition: those that move people along it, and those triggered by it """
    out = []
    for intv in [iv for iv in sim.interventions.values() if isinstance(iv, ss.Event)]:
        if isinstance(intv, ss.Delivery) and (modname, name) in intv._moved_edges(): # Only a delivery moves people along a transition by its product
            out.append(intv.product.name if intv.product is not None else intv.name)
        elif (modname, name) in ss.internals.conditions.state_refs(intv):
            out.append(intv.name)
    return list(dict.fromkeys(out))


#%% Deliveries in a compartmental run

def memory_strats(delivery, sim=None, solver=None):
    """ In a compartmental run (under the sim's solver, or `solver`): the properties of people that keep whether the events of a delivery, and of its product (by its first delivery), happened, if something reads it """
    solver = solver or getattr(sim, 'solver', None)
    if sim is None or solver is None or solver.agents:
        return []
    product = delivery.product
    owners = [delivery.name] + ([product.name] if product is not None and next((d for d in modules_of(sim, 'interventions') if isinstance(d, ss.Event) and d.product is product), None) is delivery else [])
    return [strat for key in memory_needs(sim) if key[0] in owners and (strat := memory_layout(sim, key)) is not None]


def memory_layout(sim, key):
    """ In a compartmental run: the stratification that keeps whether an event happened (`.ever`, the only memory with a compartmental form: see `ss.solvers.init_capabilities()`), or None if nothing reads it """
    cache = sim.__dict__.setdefault('_memory_layout', {})
    if key not in cache:
        name, outcome = key
        cache[key] = None if not memory_needs(sim).get(key) else ss.internals.dimensions.Strat(f'ever_{name if outcome is None else f"{name}_{outcome}"}', [False, True], fractions=[1.0, 0.0])
    return cache[key]


def remember_levels(owner, outcome, sel, before, eng):
    """ In a compartmental run: move the people an event happened to (a fraction of the people in each state and group of `eng` as they were in `before`) to the level of its memory that says it happened """
    sim = owner.sim
    strat = memory_layout(sim, (owner.name, outcome))
    if strat is None:
        return
    shifter = owner if isinstance(owner, ss.Event) else next(d for d in sim.interventions() if isinstance(d, ss.Event) and d.product is owner)
    after = eng.state_counts()
    now = frac_of(sel*before, after)
    cd = shifter.in_compartments
    given = cd.eng.whole_moves(now, cd.selector.states) # Exactly the whole people it happened to
    cd.follow(now, now, {sim.groups.dim_index(strat.name):1}, ss.internals.conditions.Cond('event', owner, outcome), given=given)
    return


def current_groups(owner, outcome, entries, selector):
    """ In a compartmental run: the people an event happened to on this step (`entries`, see `ss.products.EventSource._fire()`), as a fraction of each state and group of a module's selector """
    sim = owner.sim
    out = None
    for _,sel,before,eng in entries: # Parts of the people one delivery reached (e.g. those cured, and the rest), which are disjoint; a product delivered by several steps is agents only (see ss.solvers.init_capabilities())
        after = eng.state_counts()
        now = frac_of(sel*before, after) # The same people, now that others may have moved
        if eng.mod is not selector.mod:
            now = for_other_module(now, selector, f'the event "{owner.name}{"." + outcome if outcome else ""}" selects people by their state in "{eng.mod.name}"', sim)
        out = now if out is None else out + now
    return selector.nobody() if out is None else np.clip(out, 0, 1)


def trigger_groups(owner, outcome, mod, tr, event, cond, sel, eng, before):
    """ In a compartmental run: the transition `tr` of `mod`, triggered by an event of a delivery or product, moves the fraction of the people it happened to who are in its sources (see `trigger_moves()`) """
    sim = owner.sim
    tgt = mod.engine
    srcs = [s for s in tr.source if s.people]
    after = eng.state_counts()
    now = frac_of(sel*before, after) # The same people, as a fraction of those now in each state and group (`before` is always given: see ss.products.EventSource._fire())
    if tgt is not eng:
        now = for_other_module(now, tgt.selector, f'"{tr.name}" of "{mod.name}" is triggered by {event}, whose people are chosen by their state in "{eng.mod.name}"', sim)
    frac = now*tgt.selector.in_states([s.name for s in srcs])
    if cond is not None:
        frac = frac*tgt.selector.select(cond)
    counts = tgt.state_counts()
    tgt.move_frac(tr, frac, srcs)
    if tgt is eng: # The event's people who moved are found where they are now, by steps that read it later in the step
        carry_moved(owner, outcome, eng, counts)
    return


def carry_moved(owner, outcome, eng, before):
    """
    In a compartmental run: carry the events of this step along a move of the people of one of them (by a transition that
    event triggered: see `trigger_groups()`), from the people it took out of each state and group to those it put in, so a step
    that reads them later in the step finds them where they are now. An event with the same people (e.g. a delivery's
    outcome, and its product's) moves as they did; any other, the same fraction as of everyone in their state and group
    """
    sim = owner.sim
    after = eng.state_counts()
    left, came = np.maximum(before - after, 0), np.maximum(after - before, 0)
    frac = np.divide(left, before, out=np.zeros_like(before), where=before>0)
    entries = [e for e in owner.__dict__.get('_live', {}).get(outcome, []) if e[0] == sim.ti and e[3] is eng]
    if not entries:
        return
    mine = entries[-1][1]*entries[-1][2] # The people of the event that triggered the move
    for m in [m for m in list(sim.interventions()) + list(sim.products()) if m.__dict__.get('_live')]:
        for out,es in m._live.items():
            for entry in es:
                t, sel, b, e = entry
                if t != sim.ti or e is not eng:
                    continue
                people = sel*b
                if np.allclose(people, mine):
                    new = np.maximum(people - left, 0) + came
                else:
                    moved = people*frac
                    new = people - moved
                    total = moved.sum()
                    if total > 0 and came.sum() > 0:
                        new = new + came*(total/came.sum())
                entry[1:3] = [frac_of(new, after), after]
    return


def just_moved(delivery):
    """ Whether a delivery reaches only the people a transition or a move between states just moved: triggered by such events, or by the events of deliveries that are """
    leaves = ss.internals.conditions.event_leaves(delivery._trigger)
    for leaf in leaves:
        if leaf.op == 'event': # Of a delivery or a product
            owner = delivery._selector.module(ss.internals.conditions.modname(leaf.args[0]))
            if not isinstance(owner, ss.Event) or owner is delivery or not just_moved(owner):
                return False
    return bool(leaves)


def water_fill(amount, n, keys):
    """
    Take `n` people from cells holding `amount` each: whole cells in the order of their keys (lowest first, the first key before the second), and pro rata within a tie

    Args:
        amount (array): the people that can be taken from each cell
        n (float): the number to take
        keys (list): arrays of the same shape as `amount` (or that broadcast to it)
    """
    flat = np.asarray(amount, dtype=float).ravel()
    out = np.zeros_like(flat)
    some = np.flatnonzero(flat > 0)
    if not len(some) or n <= 0:
        return out.reshape(np.shape(amount))
    K = np.stack([np.broadcast_to(k, np.shape(amount)).ravel()[some] for k in keys], axis=1)
    _, inv = np.unique(K, axis=0, return_inverse=True) # Sorted, by the first key and then the next
    inv = inv.ravel()
    tot = np.bincount(inv, weights=flat[some])
    before = np.cumsum(tot) - tot
    frac = np.clip(n - before, 0, tot)/tot
    out[some] = flat[some]*frac[inv]
    return out.reshape(np.shape(amount))


class CompartmentalDelivery(sc.prettyobj):
    """
    A delivery in a compartmental run (`delivery.in_compartments`): what differs from agents, where a selection is the fraction of the people in each state and group

    Made by `ss.Event.init_pre()` when the sim is compartmental; the delivery's own methods call it where they differ.

    Args:
        delivery (`ss.Delivery`): the delivery
    """
    def __init__(self, delivery):
        self.delivery = delivery
        self.whole_ok = None # Whether the kernels take it, once worked out (see step_whole())
        self._in_flow = False # The flow that cures it, once worked out (see in_flow())
        for e in getattr(delivery, 'edges', []): # As agents, it is held to the capacity (see ss.solvers.Agents.force())
            if getattr(e.tr, 'capacity', None) is not None:
                raise ss.CapabilityError(f'"{delivery.name}" cures along "{e.dis}.{e.tr.name}", which has a capacity, which a cure does not take in compartments; run it with solver="abm"')
        return

    @property
    def sim(self):
        return self.delivery.sim

    @property
    def eng(self):
        return self.delivery._eng

    @property
    def selector(self):
        return self.delivery._selector

    #%% Counting

    def n_selected(self, sel):
        """ The number of people selected """
        return float((sel*self.eng.state_counts()).sum())

    def tally(self, key, sel, weight=1.0):
        """ Add the people selected to a result, in total and by group; returns the total """
        d = self.delivery
        res = d.results[key]
        ti = d.ti
        n = self.n_selected(sel)*weight
        res[ti] += n
        if getattr(res, 'strata', None) is not None and n:
            res.strata[d._row(ti)] += (sel*self.eng.state_counts()).sum(axis=0)*weight
        return n

    #%% Moving people between groups

    def shift(self, sel, changes, mover=None, given=None):
        """ Move the selected people to other levels of some dimensions, in every declared disease (`mover` is the event they are, if known: see `carry_events()`; `given`, see `follow()`) """
        d = self.delivery
        sim = self.sim
        if not changes:
            return
        for mod in sim.declared:
            eng = mod.engine
            if mod is d._dis:
                before = eng.state_counts()
                eng.shift(sel, changes, given=given)
                target = eng.targets(changes)
                self.carry_events(sel*(target != np.arange(len(target)))[None, :], before, mover, target=target)
            elif eng.joint is None or eng.joint is not self.eng.joint: # Another disease has other states, so the selection cannot depend on the state; one tracked jointly has the same people (see ss.solvers.JointStates)
                eng.shift(for_other_module(sel, eng.selector, f'"{d.name}" selects people by their state in "{d._dis.name}"', sim), changes)
        return

    def carry_events(self, frac, before, mover=None, target=None, dst=None):
        """
        Carry the events of this step (see `ss.Event._fire()`) along a move the delivery has just made, between groups (to
        `target`) or into a state (`dst`), so that the steps that read them later in the step find their people where they now
        are. Of the people of an event, those moved are: all the movers, if the movers are within the event (e.g. a step it
        triggered, `mover`); none, if they are disjoint from it; and otherwise the same fraction as of everyone in their state and group.
        """
        sim = self.sim
        eng = self.eng
        selector = self.selector
        after = eng.state_counts()
        frac = np.clip(frac, 0, 1)
        moved = frac*before
        read = events_read(sim)
        for owner in [m for m in list(sim.interventions()) + list(sim.products()) if m.__dict__.get('_live')]:
            for outcome,entries in owner._live.items():
                if (owner.name, outcome) not in read: # Nothing reads it later (its results are counted as it fires)
                    continue
                for i,(t,sel,b,e) in enumerate(entries):
                    if t != sim.ti or e is not eng:
                        continue
                    people = frac_of(sel*b, before)*before # As they were just before the move
                    rel = None
                    if isinstance(mover, ss.internals.conditions.Cond):
                        same = (owner.name, outcome) == (ss.internals.conditions.modname(mover.args[0]), mover.args[1])
                        rel = 'same' if same else selector.relation(ss.internals.conditions.Cond('event', owner, outcome), mover)
                    m = 0*people if rel == 'disjoint' else np.minimum(moved, people) if rel in ['same', 'b_in_a', 'a_in_b'] else people*frac # One within the other: as many as are in both
                    new = people - m
                    if target is not None:
                        np.add.at(new, (slice(None), target), m)
                    else:
                        new[selector.states.index(dst.name)] += m.sum(axis=0)
                    entries[i][1:3] = [frac_of(new, after), after] # In place, so a pending memory has it too
        return

    def same_people(self, sel, before):
        """ A selection made from the people in each state and group as they were (`before`), as a fraction of them as they are now that some have moved """
        after = self.eng.state_counts()
        return frac_of(sel*before, after)

    def follow(self, sel, chosen, changes, mover=None, given=None):
        """ Move the selected people to other levels of some dimensions (with `given`, that number from each compartment: see `whole_moves()`); returns those chosen among them, as they now are """
        eng = self.eng
        before = eng.state_counts()
        target = eng.targets(changes)
        self.shift(sel, changes, mover, given=given)
        after = eng.state_counts()
        moved = np.zeros_like(chosen)
        np.add.at(moved, (slice(None), target), chosen*before) # The people chosen are now in another group, along with whoever was offered it before
        return frac_of(moved, after)

    def relocate(self, amount, changes):
        """ Move some people (by state and group) to other levels; returns where they are now """
        eng = self.eng
        N = eng.state_counts()
        target = eng.targets(changes)
        sel = frac_of(amount, N)
        self.shift(sel, changes, given=eng.whole_moves(sel, self.selector.states)) # Exactly the whole people reached
        out = np.zeros_like(N)
        np.add.at(out, (slice(None), target), amount)
        return out

    def relocated(self, chosen, bumps):
        """ Move the chosen up one level of some dimensions (the last kept); returns them, as a fraction of where they now are """
        eng = self.eng
        selector = self.selector
        A = chosen*eng.state_counts()
        for d in bumps:
            strat = self.sim.groups.strats[d]
            lev = np.broadcast_to(selector.dim(strat.name), A.shape)
            top = strat.n - 1
            B = A*(lev == top)
            for j in range(top - 1, -1, -1):
                part = A*(lev == j)
                if part.sum():
                    B = B + self.relocate(part, {d:j + 1})
            A = B
        N = eng.state_counts()
        return frac_of(A, N)

    def arrived(self, dst, total):
        """ The people who have just moved into a state (a number per group), as a fraction of those in it """
        eng = self.eng
        out = self.selector.nobody()
        n = eng.count([dst], total=False)
        out[self.selector.states.index(dst.name)] = frac_of(total, n)
        return out

    #%% Choosing

    def receive(self, sel, all_now):
        """
        Offer it to the people who arrived (see `ss.Event._receive()`). The people a transition (or a move between states) just moved,
        and those of a delivery triggered by such an event, have been in their state least, so they are taken from where people
        enter it first, as agents are the very people (see `ss.solvers.Compartmental.tiers()`), unless everyone eligible arrives now
        """
        eng = self.eng
        eng.newest = not all_now and just_moved(self.delivery)
        try:
            self.delivery._receive(sel)
        finally:
            eng.newest = False
        return

    def reach(self, sel, p):
        """ Those reached of the people selected, each with chance `p`: that fraction of them, or, where the solver keeps whole numbers, whole people drawn from them (a selection that is whole already is not drawn again) """
        p = np.clip(p, 0, 1)
        if not self.eng.integer:
            return sel*p
        N = self.eng.state_counts()
        drawn = self.eng.rng.binomial(self.eng.whole_people(sel, N).astype(np.int64), np.broadcast_to(p, sel.shape))
        return frac_of(drawn, N)

    def take(self, cands, n, key=None, wait=None):
        """
        Choose `n` people from the candidates: whole cells in the order of the priority (`key`) and how long they have waited, and pro rata within a tie (see `ss.Event._take()`);
        where the solver keeps whole people (see reach()), `n` is rounded at random and those taken in a tie are drawn at random, as agents are (and moved exactly by give())
        """
        N = self.eng.state_counts()
        amount = cands*N
        if amount.sum() <= n:
            return cands
        keys = ([] if key is None else [key]) + ([] if wait is None else [-np.broadcast_to(wait, N.shape)])
        if not self.eng.integer:
            return frac_of(water_fill(amount, n, keys), N) if keys else cands*(n/amount.sum())
        rng = self.eng.rng
        n = int(n) + int(rng.random() < n - int(n))
        served = water_fill(amount, n, keys) if keys else amount*(n/amount.sum())
        tie = (served > 0) & (served < amount)
        drawn = rng.multivariate_hypergeometric(np.round(amount*tie).astype(np.int64).ravel(), int(round(served[tie].sum())))
        return frac_of(np.where(tie, drawn.reshape(N.shape), served), N)

    #%% What is given

    def give(self, chosen):
        """ Give what is delivered to the people chosen, and record them (and the outcomes) as its events; see `ss.Event._give()` """
        d = self.delivery
        product = d.product
        eng = self.eng
        if d.move_states is not None: # A one-off move between states
            states = d._dis.graph.states
            dst = states[d.move_states[1]]
            before = eng.state_counts()
            given = self.eng.whole_moves(chosen, d.move_states[0], before) # The whole people reached
            moved = eng.move_states(chosen, [states[name] for name in d.move_states[0]], dst, move=None if d.strain_move is None else (d.strain_move,), given=given) # Arriving with a strain, if strain= is given
            self.carry_events(chosen*self.selector.in_states(d.move_states[0]), before, d.event, dst=dst)
            d._fire(None, self.arrived(dst, moved))
            return
        if product is None: # A transfer, or a step with neither (a visit)
            given = self.eng.whole_moves(chosen, self.selector.states) if d.changes else None # The whole people reached
            d._fire(None, self.follow(chosen, chosen, d.changes, d.event, given=given) if d.changes else chosen)
            return
        parts = [] # Those reached, as they now are, with the people in each state and group they are a fraction of
        if getattr(product, 'take', None) is not None: # All or nothing: a fraction of those reached are protected, and the rest are not (they have still received it)
            chosen, unprotected = self.eng.split(chosen, [product.p_take, 1 - product.p_take])
            parts.append((unprotected, eng.state_counts()))
        if product.holds:
            chosen = self.hold(chosen) # Those chosen as they are now, holding it (to cure them too)
        if d.edges: # A treatment that cures with a probability
            parts += self.cure(chosen)
        else:
            parts.append((chosen, None))
        for sel,before in parts:
            d._fire(None, sel, before=before)
        if isinstance(product, ss.Diagnostic):
            d._test(chosen)
        return

    def hold(self, chosen):
        """ Those chosen now hold the product: at level 1, or with doses (`doses=`), the next dose; returns them, as they now are """
        d = self.delivery
        dim = self.sim.groups.dim_index(d.product.dim)
        if not d.product.doses:
            given = self.eng.whole_moves(chosen, self.selector.states) # The whole people reached
            return self.follow(chosen, chosen, {dim:1}, d.event, given=given)
        return self.relocated(chosen, [dim])

    def cure(self, chosen):
        """ Move the people treated along the transitions of the treatment; returns those treated as they now are, in parts (see `ss.Delivery._cure()`) """
        d = self.delivery
        diseases = list(dict.fromkeys(e.dis for e in d.edges))
        if diseases == [d._dis.name]:
            return self.cure_groups(chosen)
        return self.cure_joint(chosen, diseases)

    def cure_groups(self, chosen):
        """ The treatment of one disease: each move in turn, from those in its sources """
        d = self.delivery
        selector = self.selector
        eng = self.eng
        before = eng.state_counts()
        has_any = 0.0
        failed = 0.0
        totals = {} # Cured, by the state they went to
        N = before
        for e in d.edges:
            has = selector.in_states([s.name for s in e.srcs])*selector.everyone() # In a source, so the treatment can move them
            p = np.clip(d._edge_prob(e, eng), 0, 1)
            cured, fail = self.eng.split(chosen*has, [p, 1 - p])
            part = (e.dis, None if e.tr is None else e.tr.name)
            d._add('cured', groups=(cured*N).sum(axis=0), part=part)
            d._add('failed', groups=(fail*N).sum(axis=0), part=part)
            now = self.same_people(cured, before) # After the moves before it
            b = eng.state_counts()
            given = self.eng.whole_moves(now, [s.name for s in e.srcs], b) # Exactly the whole people cured
            total = eng.force(now, e.tr, e.dst, srcs=e.srcs, given=given)
            self.carry_events(now, b, ss.internals.conditions.Cond('event', d, 'cured'), dst=e.dst)
            totals[e.dst.name] = totals.get(e.dst.name, 0.0) + total
            failed = failed + fail
            has_any = has_any + has
        unneeded = chosen*(1 - np.clip(has_any, 0, 1))
        d._add('unneeded', groups=(unneeded*N).sum(axis=0), part=(d._dis.name, None))
        cured = sum(self.arrived(d._dis.graph.states[name], total) for name,total in totals.items())
        d._fire('cured', cured)
        d._fire('failed', failed, before=before)
        d._fire('unneeded', unneeded, before=before)
        return [(cured, None), (failed + unneeded, before)]

    def cure_joint(self, chosen, diseases):
        """
        The treatment of several diseases: the people chosen in each compartment and group are moved as a population of their
        own (with `force()`), so the fraction forced is chosen × probability in each, and the rest of them have failed. Diseases
        tracked jointly (see `ss.solvers.JointStates`) pass the same people on, by way of the joint array, so each sees those the
        others treated. Its outcomes are events as fractions of this disease's states and groups; someone cured of one disease and
        failed for another counts in both, and anyone in both outcomes for two diseases counts twice (clipped at all)
        """
        d = self.delivery
        sim = self.sim
        home = self.eng
        joint = home.joint
        rows = home.people_comps
        state_of = [home.selector.states.index(home.comps[i].state.name) for i in rows]
        if home.integer: # Exactly the whole people reached
            given = home.whole_moves(chosen, home.selector.states)
            C = np.array([given[c] for c in rows])
        else: # The people chosen, by compartment and group
            fracs = {c:f for s,name in enumerate(home.selector.states) for c,f in home.comp_fracs(name, np.clip(chosen[s], 0, 1), home.y).items()}
            C = np.array([home.y[c]*fracs[c] for c in rows])
        U = C.copy() # Of them, those in no source of any disease's moves so far
        cur = home
        parts = []
        for dis in diseases:
            eng = sim._declared_module(dis).engine
            if eng is not cur:
                if joint is None or eng.joint is not joint:
                    raise ss.CapabilityError(f'"{d.name}" treats "{dis}" and "{cur.mod.name}", whose states are not tracked jointly, with solver="{sim.solver}". Run with solver="abm".')
                C, U = [joint.local(joint.joint(cur, X), eng) for X in [C, U]]
            edges = [e for e in d.edges if e.dis == dis]
            U = U.copy()
            U[[eng.people_comps.index(c) for e in edges for s in e.srcs for c in eng.state_comps[s.name]]] = 0
            C, cured, failed = self.force_part(eng, C, edges)
            parts.append((eng, cured, failed))
            cur = eng
        def home_frac(*pairs): # People by compartment of their engines, as a fraction of each state and group of this disease now
            X = sum(X if eng is home else joint.local(joint.joint(eng, X), home) for eng,X in pairs)
            counts = np.array([X[[j for j,s in enumerate(state_of) if s == k]].sum(axis=0) for k in range(len(home.selector.states))])
            n = home.state_counts()
            return frac_of(counts, n)
        d._fire('cured', home_frac(*[(eng, c) for eng,c,_ in parts]))
        d._fire('failed', home_frac(*[(eng, f) for eng,_,f in parts]))
        d._fire('unneeded', home_frac((cur, U)))
        return [(home_frac((cur, C)), None)] # Where the people treated are now

    def force_part(self, eng, C, edges):
        """ Move some of the people of an engine (`C`, by compartment and group) along transitions, with their probability; returns them after, and of them, the cured (where they are now) and those who failed """
        d = self.delivery
        rows = eng.people_comps
        y = np.zeros_like(eng.y) # Moved as a population of their own, then added back to the rest
        y[rows] = C
        states = eng.selector.states
        treated = 0.0
        sources = sorted({rows.index(c) for e in edges for s in e.srcs for c in eng.state_comps[s.name]})
        failed = np.zeros_like(C)
        for e in edges:
            comps = [c for s in e.srcs for c in eng.state_comps[s.name]]
            frac = eng.selector.nobody()
            for s in e.srcs:
                frac[states.index(s.name)] = np.broadcast_to(d._edge_prob(e, eng, state=s), frac.shape)[states.index(s.name)]
            before = y[comps].sum(axis=0)
            eng.force(frac, e.tr, e.dst, srcs=e.srcs, y=y)
            after = y[comps].sum(axis=0)
            part = (eng.mod.name, None if e.tr is None else e.tr.name)
            d._add('cured', groups=before - after, part=part)
            d._add('failed', groups=after, part=part)
            treated = treated + before
        d._add('unneeded', groups=C.sum(axis=0) - treated, part=(eng.mod.name, None))
        after = y[rows].copy()
        failed[sources] = after[sources] # Still in a source: not moved
        untouched = C.copy()
        untouched[sources] = 0
        cured = np.clip(after - failed - untouched, 0, None)
        eng.y[rows] += after - C
        return after, cured, failed

    def test(self, chosen, tails):
        """ The results of a test, every one now (a delay is agents only): the fraction of those tested with each, from the probability of each result or a more severe one (`tails`) """
        probs = [1 - tails[0]] + [tails[k] - tails[k+1] for k in range(len(tails) - 1)] + [tails[-1]]
        self.delivery._report(self.eng.split(chosen, [np.clip(p, 0, 1) for p in probs])) # Whole people with each result, where the solver keeps whole numbers
        return

    #%% In a whole run in the kernels

    def tabulated(self):
        """ Whether the kernels can take the delivery in a whole run: see `ss.Event.tabulated` """
        return self.stepped_by() is None

    def stepped_by(self):
        """ Why the kernels cannot take the delivery in a whole run, as words after "a delivery that" (for `sim.describe()`), or None if they can """
        d = self.delivery
        sim = self.sim
        if len(sim.declared) != 1 or self.eng.joint is not None:
            return 'acts in a sim of more than one declared module'
        if d.t.npts != sim.t.npts:
            return 'has a timestep of its own'
        product = d.product
        cures = product is not None and not product.holds and bool(d.edges) # A treatment that cures, and is not held
        moves = (product is None and (d.move_states is None or self.plain_move())) or (product is not None and product.holds and not d.edges) or cures # A move between states only within each group, a product that is held (all or nothing too), or a cure; not a treatment that is held and cures
        coverage = d.coverage.raw if isinstance(d.coverage, ss.par) else d.coverage # A parameter (e.g. to fit or sweep) is fixed for the run if its value is
        fixed = coverage is None or sc.isnumber(coverage) or isinstance(coverage, ss.by) or ss.internals.expressions.of_pars(coverage) or ss.internals.gradients.is_jax(coverage) # (A JAX value while the model is traced)
        rate = d.rate.raw if isinstance(d.rate, ss.par) else d.rate
        typed = d.rate is None or ((isinstance(d.rate, ss.TimePar) or ss.internals.expressions.of_pars(rate)) and not d._in_rounds) # A rate among those eligible, the same fraction at each step
        if not moves:
            return 'moves people to other groups or with a strain, or gives a product that is neither held nor cures, or is held and cures'
        if not (d._routine or (d._in_rounds and d._trigger is None)) or d._when_date is not None or d._or_when is not None:
            return 'is triggered by an event, a condition, or a function'
        if not (ss.internals.conditions.is_static(d._who_now, sim) and fixed and typed):
            return 'reaches people by a condition or a coverage that changes during the run'
        capped = d.capacity is not None and (getattr(d, 'priority', None) is not None or ss.interventions.is_fn(d.capacity) or isinstance(d.capacity, ss.by) or d._remembers) # A capacity the kernels do not take: with a priority, a function, by stratum, or for a delivery that records who was offered it
        if capped or d.queue is not None or getattr(product, 'doses', None) or getattr(product, 'during', None) is not None: # Served in an order, given in doses, or held only in some states, which the kernels do not take
            return 'has a capacity with a priority or that is a function, a queue, doses, or a product held only in some states'
        why = self.cure_reason() if cures else None
        if why:
            return why
        if self.watched():
            return 'has events that other modules read'
        return None

    def watched(self):
        """ Whether its events are read, which the kernels do not keep (whether it happened, .ever, is a level they move people to: see shifts()) """
        d = self.delivery
        sim = self.sim
        return d.name in [ss.utils.own_name(sim.modules, ss.internals.conditions.modname(leaf.args[0])) for mod in sim.interventions() if isinstance(mod, ss.Event) for leaf in ss.internals.conditions.event_leaves(mod._trigger)] or any(o is not None for o in d._needs)

    def in_flow(self):
        """
        For a treatment that cures the people a transition moves, as they arrive (`ss.treat(cure=1.0, when=sir.infection, coverage=0.5)`): the transition (`tr`),
        the state it moves people to (`x`), the coverage (`cov`), the chance of a cure (`p`, by group), and the cure; None for any other delivery. In compartments
        people count in the rates from the moment they arrive (an ODE, or Gillespie's events), so cured at the next step they would have transmitted for part of a
        step; instead the flow takes them to the cure's state at once (see `ss.solvers.Compartmental.init_cures()`), as in continuous time, and as agents cure
        them before they meet anyone
        """
        if self._in_flow is not False:
            return self._in_flow
        self._in_flow = None
        d = self.delivery
        eng = self.eng
        leaf = d._trigger
        cure = d.edges[0] if getattr(d, 'edges', None) and len(d.edges) == 1 else None
        if cure is None or d.product.holds or not isinstance(leaf, ss.internals.conditions.Event) or leaf.kind not in ['tr', 'to'] or ss.internals.conditions.modname(leaf.module) != d._dis.name:
            return None
        tr = d._dis.graph.transitions.get(leaf.obj.name)
        if tr is None or len(tr.dest) != 1 or tr.stays or tr.may_die or not tr.dest[0].people or cure.tr is None or cure.tr._ends or tr.dest[0].name not in [s.name for s in cure.srcs]: # Into one state, and cured along a transition into one
            return None
        windowed = d.ti_start > 0 or d.ti_stop < self.sim.t.npts or d._in_rounds or d._when_date is not None or d._or_when is not None or d._delay is not None
        if windowed or not sc.isnumber(d.coverage) or d.rate is not None or d._who_now is not None or d.capacity is not None or d.queue is not None or d._remembers or self.cure_reason(arrivals=True) or self.watched():
            return None
        x = tr.dest[0].name
        p = np.broadcast_to(d._edge_prob(cure, eng), self.selector.shape)[self.selector.states.index(x)]
        self._in_flow = dict(tr=tr, x=x, cov=float(d.coverage), p=np.clip(p, 0, 1), cure=cure)
        return self._in_flow

    def step_flow(self, cu):
        """ For a treatment the flow takes (see `in_flow()`): its results this step, from the people the transition moved in the last step and the rows its flow recorded them in, as a delivery triggered by it records them """
        eng = self.eng
        cured, failed = cu.last
        tally = np.zeros((1, ss.solvers.numba.compartmental.N_TALLY, eng.n_groups))
        tally[0, 0], tally[0, 1], tally[0, 2] = cured + failed, eng.last_flows.get(cu.tr.name, 0.0), cured # Reached, eligible, cured
        self.store_shifts(tally, start=self.sim.ti)
        return

    def cure_reason(self, arrivals=False):
        """
        Why the kernels cannot take a treatment that cures, as words after "a delivery that", or None if they can: as a move between states (see `shifts()`), of one
        disease along one transition within each group, with a fixed chance that is the same in each of its sources, to people who are all in them (as are those
        a transition moves into one, with `arrivals`: see `in_flow()`)
        """
        d = self.delivery
        eng, selector = self.eng, self.selector
        if len(d.edges) != 1 or d.edges[0].dis != d._dis.name:
            return 'cures along several transitions'
        e = d.edges[0]
        srcs = [src.name for src in e.srcs]
        mods = [key for key in self.sim.modifiers if key[:3] == (d._dis.name, 'transition', getattr(e.tr, 'name', None))]
        if not e.dst.people or not all(src.people for src in e.srcs) or any(eng.dim_map(src, e.dst.name, move=eng.moves(e.tr) if e.tr else None) is not None for src in srcs) or (e.tr is not None and eng.syncs_of(e.tr, e.dst.name)):
            return 'cures into another group, or along a synchronized flow'
        if any(ss.interventions.is_fn(v) for v in (e.eff.values() if isinstance(e.eff, dict) else [e.eff])) or (e.tr is not None and e.tr.undriven and mods):
            return 'cures with a chance that changes during the run'
        p = np.broadcast_to(d._edge_prob(e, eng), selector.shape)
        rows = [selector.states.index(name) for name in srcs]
        if not np.all(p[rows] == p[rows[0]]):
            return 'cures with a chance that differs between the states it cures'
        sel = d._default_eligible() if d._who_now is None else selector.select(d._who_now)
        if not arrivals and np.any(sel*(1 - selector.in_states(srcs)) > 0):
            return 'treats people outside the states it cures'
        return None

    def step_whole(self):
        """ In a run taken a step at a time, take a delivery the kernels can take in a whole run as they do (see `Compartmental.step_shifts()`); returns whether it did """
        cu = next((cu for cu in self.eng.cures if cu.delivery is self.delivery), None)
        if cu is not None:
            self.step_flow(cu)
            return True
        if self.whole_ok is None:
            self.whole_ok = self.tabulated()
        if self.whole_ok:
            self.eng.step_shifts(self.delivery)
        return self.whole_ok

    def plain_move(self):
        """ Whether a move between states (`move=S >> I`) keeps everyone in their group, so the kernels can take it: no strain to arrive with, no record of who was offered it, and states of the same dimensions """
        d = self.delivery
        states = d._dis.graph.states
        dst = states[d.move_states[1]]
        srcs = [states[name] for name in d.move_states[0]]
        return d.strain_move is None and not d._remembers and dst.people and all(self.eng.dim_map(src.name, dst.name) is None for src in srcs if src.people)

    def shifts(self):
        """
        The delivery as the kernels take it (see `ss.solvers.numba.compartmental.Shifts`): the steps it happens on; the fraction of the people in each state and group
        who are eligible, and of those, who are reached; the group that each group's people move to if reached, and if not; of those reached, the
        fraction who go there (an all-or-nothing product's take), and the group the rest go to; and for a move between states, the fraction of
        those reached who land in each compartment (by compartment and group; otherwise all zero)
        """
        d = self.delivery
        sim = self.sim
        eng = self.eng
        selector = self.selector
        npts = sim.t.npts
        due = np.zeros(npts, dtype=np.bool_) # By the step, which is the time point it starts from (see ss.internals.loop.Loop)
        for ti in range(npts):
            due[ti] = d.ti_start <= ti < d.ti_stop and (d.round_tis is None or ti in d.round_tis)
        sel = d._offer(d._default_eligible() if d._who_now is None else selector.select(d._who_now))
        xp = eng.xp if getattr(eng, 'compartmental', False) else np # JAX's while the model is traced (see ss.solvers.Engine.xp)
        cov = xp.broadcast_to(xp.clip(d._chance(selector), 0, 1), selector.shape)
        cure = d.edges[0] if getattr(d, 'edges', None) else None # A treatment that cures (see cure_reason())
        changes = dict(d.changes) if d.product is None else {} if cure is not None else {sim.groups.dim_index(d.product.dim):1}
        offered = {sim.groups.dim_index(d._offered):1} if d._remembers else {}
        rest = eng.targets(offered) if offered else np.arange(eng.n_groups)
        ever = {sim.groups.dim_index(strat.name):1 for key in [(d.name, None)] + ([(d.product.name, None)] if d.product is not None else []) if (strat := memory_layout(sim, key)) is not None} # Whether it happened, if read (see remember_levels())
        to = eng.targets(changes | offered | ever)
        miss = eng.targets(offered | ever) # Received, but not protected by an all-or-nothing product
        take = getattr(d.product, 'p_take', None)
        take = (1.0 if take is None else take)*np.ones(eng.n_groups) # (A JAX value while the model is traced)
        if cure is not None: # Of those reached, those cured; the rest stay, having failed
            take = np.clip(np.broadcast_to(d._edge_prob(cure, eng), selector.shape)[selector.states.index(cure.srcs[0].name)], 0, 1)
        land = np.zeros((len(eng.comps), eng.n_groups))
        dst = d.move_states[1] if d.move_states is not None else cure.dst.name if cure is not None else None
        if dst is not None: # Into the compartments the state is entered by (see ss.solvers.Compartmental.arrive())
            for ind,w in eng.entry[dst][0]:
                land[ind] += w
        cap = np.full(npts, np.inf)
        if d.capacity is not None: # The most it can reach at each step, as ss.Event._limit() works it out
            rate = isinstance(d.capacity, ss.TimePar)
            for ti in range(npts):
                cap[ti] = d._convert(d.capacity)*(d.round_span.get(ti, d._dt_sim) if d._in_rounds else d._dt_sim) if rate else d.capacity
        credit = eng.tr_index[cure.tr.name] if cure is not None and cure.tr is not None else -1
        return due, np.broadcast_to(sel, selector.shape), cov, to, rest, take, miss, land, cap, credit

    def respell(self):
        """
        For routine delivery that records who has been offered it: the fraction of the people in each state and group who start a new
        spell of being eligible (offered it, and no longer eligible), and the group they go back to (see `ss.Event._new_spells()`);
        None for any other. The kernels take it as a delivery of its own that reaches nobody, with everyone eligible going to `rest`.
        """
        d = self.delivery
        if not d._remembers:
            return None
        selector = self.selector
        sim = self.sim
        gone = (selector.dim(d._offered) == 1)*selector.everyone()*(1 - d._eligible_now(held=False))
        back = self.eng.targets({sim.groups.dim_index(d._offered):0})
        return np.broadcast_to(np.clip(gone, 0, 1), selector.shape), back

    def tallied(self, tally):
        """ The results the kernels count, from their tally (see `ss.solvers.numba.compartmental.N_TALLY`, whose axis is the one before the groups): those reached, eligible, cured (landed in the state, for a treatment that cures) and not, and not reached for lack of capacity """
        d = self.delivery
        delivered, eligible, landed, lost = [tally[..., j, :] for j in range(4)]
        out = dict(delivered=delivered, eligible=eligible)
        if 'cost' in d.results:
            out['cost'] = delivered*d.product.cost
        if 'lost_capacity' in d.results:
            out['lost_capacity'] = lost
        if getattr(d, 'edges', None): # Every one treated is in a state it cures (see cure_reason())
            out.update(cured=landed, failed=delivered - landed, unneeded=0*landed)
        return out

    def store_shifts(self, tally, start=0, done=True):
        """
        The results of a whole run, from what the kernels counted in each group at each time point

        Args:
            tally (array): time points by N_TALLY by groups
            start (int): the time point of its first row, for a run stored a part at a time (see `ss.solvers.Compartmental.run_parts()`)
            done (bool): whether this is the last part
        """
        d = self.delivery
        res = d.results
        tis = start + np.arange(len(tally))
        for key,vals in self.tallied(tally).items():
            res[key][tis] = vals.sum(axis=1)
            strata = getattr(res[key], 'strata', None)
            if strata is not None and d.rows is None:
                strata[tis] = vals
            elif strata is not None: # Added up over the steps of each row
                if start == 0:
                    strata[:] = 0
                ss.solvers.add_rows(strata, d.rows, tis, vals)
        if done: # Only the time points stored (and their rows), since a run taken a step at a time stores one at a time
            delivered, eligible = res.delivered.values[tis], res.eligible.values[tis]
            res.coverage[tis] = np.divide(delivered, eligible, out=np.zeros(len(tis)), where=eligible>0)
            if getattr(res.coverage, 'strata', None) is not None:
                rows = tis if d.rows is None else np.unique(d.rows[tis])
                res.coverage.strata[rows] = res.delivered.strata[rows]
                res.coverage._den_strata[rows] = res.eligible.strata[rows]
        return

    def many_shifts(self, tally, tally_g=None, group_ti=None):
        """
        The results of many runs, as `store_shifts()` but with runs first: each series as runs by time points, and (as `out.groups`) by group too, if kept

        Args:
            tally (array): runs by time points by N_TALLY by groups (or by one group, the total)
            tally_g (array): the same by group, as runs by rows by N_TALLY by groups, if they are kept apart from the totals
            group_ti (array): the time point of each row of `tally_g`, if they are not every time point (see `ss.solvers.group_rows()`)
        """
        d = self.delivery
        out = sc.obj({key:vals.sum(axis=-1) for key,vals in self.tallied(tally).items()})
        out.coverage = np.divide(out.delivered, out.eligible, out=np.zeros_like(out.delivered), where=out.eligible>0)
        out.groups = sc.obj()
        out.group_ti = group_ti
        groups = self.tallied(tally if tally_g is None else tally_g)
        if groups['delivered'].shape[-1] == self.sim.groups.n_groups and self.sim.groups.n_groups > 1:
            out.groups.update(groups)
            out.groups.coverage = np.divide(groups['delivered'], groups['eligible'], out=np.zeros_like(groups['delivered']), where=groups['eligible']>0)
            for key in list(out.groups.keys()): # Only those kept by group (see the sim parameter results)
                if getattr(d.results[key], 'strata', None) is None:
                    del out.groups[key]
        return out
