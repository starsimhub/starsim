//! The events of a movement register, and the deliveries (the section "Register" of `starsim/solvers/numba/compartmental.py`,
//! the functions of the same names)

use super::*;

/// The events of a movement register dated in step ti, in order (`apply_events()`); returns the number of people they asked for and could not find
pub fn apply_events(rng: Rng, y: A2<f64>, r: &Register, ti: usize, whole: bool) -> f64 {
    let mut short = 0.0;
    if ti + 1 >= r.starts.len() {
        return short;
    }
    for e in r.starts.u(ti)..r.starts.u(ti + 1) {
        let (src, dst, s) = (r.src.at(e), r.dst.at(e), r.sel.u(e));
        let mut n = r.n.at(e);
        if src >= 0 { // Move people, or remove them
            let srcu = src as usize;
            let mut total = 0.0;
            for k in r.sel_starts.u(s)..r.sel_starts.u(s + 1) {
                for j in r.pg_starts.u(srcu)..r.pg_starts.u(srcu + 1) {
                    total += y.at(r.sel_comps.u(k), r.pg_groups.u(j));
                }
            }
            if n > total {
                short += n - total;
                n = total;
            }
            let mut left = n;
            let mut rest = total;
            for k in r.sel_starts.u(s)..r.sel_starts.u(s + 1) {
                let c = r.sel_comps.u(k);
                for j in r.pg_starts.u(srcu)..r.pg_starts.u(srcu + 1) {
                    let g = r.pg_groups.u(j);
                    let have = y.at(c, g);
                    if left <= 0.0 || rest <= 0.0 {
                        break;
                    }
                    if have <= 0.0 {
                        continue;
                    }
                    let take = if whole { hypergeometric(rng, have, rest - have, left) } else { left*have/rest };
                    rest -= have;
                    left -= take;
                    y.set(c, g, y.at(c, g) - take);
                    if dst >= 0 {
                        y.add(r.sel_to.u(k), (g as i64 + (dst - src)*r.step) as usize, take);
                    }
                }
            }
        } else { // Add people
            let dstu = dst as usize;
            let mut left = n;
            for k in r.ent_starts.u(s)..r.ent_starts.u(s + 1) {
                let remaining = (r.ent_starts.u(s + 1) - k) as f64; // The states not yet given their share
                let mut part = if whole { binomial(rng, left, 1.0/remaining) } else { left/remaining };
                left -= part;
                let mut wrest = 0.0;
                for j in r.pg_starts.u(dstu)..r.pg_starts.u(dstu + 1) {
                    wrest += r.ent_w.at(k, r.pg_groups.u(j));
                }
                for j in r.pg_starts.u(dstu)..r.pg_starts.u(dstu + 1) {
                    let g = r.pg_groups.u(j);
                    let w = r.ent_w.at(k, g);
                    if part <= 0.0 || wrest <= 0.0 {
                        break;
                    }
                    let take = if whole { binomial(rng, part, w/wrest) } else { part*w/wrest };
                    y.add(r.ent_comps.u(k), g, take);
                    part -= take;
                    wrest -= w;
                }
            }
        }
    }
    short
}

/// The number of sets of people that deliveries keep for those that follow them (`held_people()`)
pub fn n_held(sh: &Shifts) -> usize {
    (0..sh.to.n0()).map(|k| (sh.keep.at(k) + 1).max(sh.left.at(k) + 1)).max().unwrap_or(0).max(0) as usize
}

/// The deliveries that happen at time point ti, at the start of the step from it, in order (`apply_shifts()`); tally is deliveries by N_TALLY by groups; held, the people they reached, or left out, that others follow, where they now are; marks, the people events happened to, by event, compartment, and group, move with the rest
pub fn apply_shifts(rng: Rng, y: A2<f64>, sh: &Shifts, ti: usize, whole: bool, tally: A3<f64>, held: A3<f64>, marks: Option<A3<f64>>) {
    let (nc, ng) = (y.n0(), y.n1());
    let nm = marks.map_or(0, |m| m.n0());
    let (_o4, marked) = own2(nm, ng, 0.0);
    let (_o1, arrived) = own1(ng, 0.0);
    let (_o2, before) = own1(ng, 0.0);
    let (_o3, drawn) = own3(2, nc, ng, 0.0); // With a capacity: those reached, and those eligible but not, drawn before anyone moves (see serve())
    for k in 0..sh.to.n0() {
        let (src, keep, left) = (sh.src.at(k), sh.keep.at(k), sh.left.at(k));
        for i in [keep, left] {
            if i >= 0 { // Nobody, if it is not due
                for c in 0..nc {
                    held.plane(i as usize).row(c).fill(0.0);
                }
            }
        }
        if !sh.due.b(k, ti) {
            continue;
        }
        let mult = sh.mult.row(sh.row.u(k, ti));
        let land = sh.land.plane(k);
        let mut sum = 0.0;
        for c in 0..land.n0() {
            for g in 0..land.n1() {
                sum += land.at(c, g);
            }
        }
        let moves = sum > 0.0;
        let capped = sh.cap.at(k, ti) < f64::INFINITY;
        if capped {
            serve(rng, if src >= 0 { held.plane(src as usize) } else { y }, sh, k, mult, sh.cap.at(k, ti), whole, tally.plane(k), drawn);
        }
        arrived.fill(0.0);
        for c in 0..nc {
            before.copy_from(y.row(c)); // Each group's people as they were, so nobody moved into a group is moved on again
            if let Some(mk) = marks {
                for i in 0..nm {
                    marked.row(i).copy_from(mk.plane(i).row(c));
                }
            }
            for g in 0..ng {
                let (a, b);
                if capped {
                    a = drawn.at(0, c, g);
                    b = drawn.at(1, c, g);
                } else {
                    let e = sh.sel.at(k, c, g);
                    let n = if src < 0 { before.at(g) } else { held.at(src as usize, c, g) };
                    if e <= 0.0 || n <= 0.0 {
                        continue;
                    }
                    let p = sh.cov.at(k, c, g)*mult.at(g);
                    tally.add(k, 1, g, n*e);
                    if whole {
                        a = binomial(rng, n, e*p);
                        b = if e*p < 1.0 { binomial(rng, n - a, e*(1.0 - p)/(1.0 - e*p)) } else { 0.0 };
                    } else {
                        a = n*e*p;
                        b = n*e*(1.0 - p);
                    }
                }
                let (to, rest, miss) = (sh.to.u(k, g), sh.rest.u(k, g), sh.miss.u(k, g));
                tally.add(k, 0, rest, a); // The number reached (drawn, where people are whole), in the group of those offered it
                let q = sh.take.at(k, g);
                let mut a = a;
                let mut m = 0.0; // Of those reached, those not protected by an all-or-nothing product, or not cured
                if q < 1.0 && a > 0.0 {
                    m = if whole { a - binomial(rng, a, q) } else { a*(1.0 - q) };
                    a -= m;
                }
                if moves && a > 0.0 {
                    y.set(c, g, y.at(c, g) - a);
                    arrived.add(to, a);
                    tally.add(k, 2, to, a);
                } else if a > 0.0 && to != g {
                    y.set(c, g, y.at(c, g) - a);
                    y.add(c, to, a);
                }
                if m > 0.0 && miss != g {
                    y.set(c, g, y.at(c, g) - m);
                    y.add(c, miss, m);
                }
                if b > 0.0 && rest != g {
                    y.set(c, g, y.at(c, g) - b);
                    y.add(c, rest, b);
                }
                if keep >= 0 { // Where they now are (a move between states keeps nobody)
                    held.add(keep as usize, c, to, a);
                    held.add(keep as usize, c, miss, m);
                }
                if left >= 0 {
                    held.add(left as usize, c, rest, b);
                }
                if let Some(mk) = marks {
                    move_marks(mk, marked, c, g, before.at(g), a, m, b, to, miss, rest, moves);
                }
            }
        }
        if moves {
            enter_state(rng, y, land, arrived, whole);
        }
    }
}

/// For `apply_shifts()`: the people events happened to move with the n people of their group, the same share of them (`move_marks()`)
#[allow(clippy::too_many_arguments)]
fn move_marks(marks: A3<f64>, marked: A2<f64>, c: usize, g: usize, n: f64, a: f64, m: f64, b: f64, to: usize, miss: usize, rest: usize, moves: bool) {
    if n <= 0.0 {
        return;
    }
    for i in 0..marks.n0() {
        let share = marked.at(i, g)/n;
        if share <= 0.0 {
            continue;
        }
        if a > 0.0 && (moves || to != g) {
            marks.add(i, c, g, -share*a);
            if !moves {
                marks.add(i, c, to, share*a);
            }
        }
        if m > 0.0 && miss != g {
            marks.add(i, c, g, -share*m);
            marks.add(i, c, miss, share*m);
        }
        if b > 0.0 && rest != g {
            marks.add(i, c, g, -share*b);
            marks.add(i, c, rest, share*b);
        }
    }
}

/// A delivery with a capacity: those it reaches and those eligible but not reached, the first held to the capacity (`serve()`); y is the people it is offered to
#[allow(clippy::too_many_arguments)]
pub fn serve(rng: Rng, y: A2<f64>, sh: &Shifts, k: usize, mult: A1<f64>, cap: f64, whole: bool, tally: A2<f64>, drawn: A3<f64>) {
    let (nc, ng) = (y.n0(), y.n1());
    let mut total = 0.0;
    for c in 0..nc {
        for g in 0..ng {
            let e = sh.sel.at(k, c, g);
            let n = y.at(c, g);
            drawn.set(0, c, g, 0.0);
            drawn.set(1, c, g, 0.0);
            if e <= 0.0 || n <= 0.0 {
                continue;
            }
            let p = sh.cov.at(k, c, g)*mult.at(g);
            tally.add(1, g, n*e);
            if whole {
                let a = binomial(rng, n, e*p);
                drawn.set(0, c, g, a);
                drawn.set(1, c, g, if e*p < 1.0 { binomial(rng, n - a, e*(1.0 - p)/(1.0 - e*p)) } else { 0.0 });
            } else {
                drawn.set(0, c, g, n*e*p);
                drawn.set(1, c, g, n*e*(1.0 - p));
            }
            total += drawn.at(0, c, g);
        }
    }
    if total <= cap {
        return;
    }
    let mut left = cap;
    if whole {
        left = cap.floor();
        if rng.random() < cap - left {
            left += 1.0;
        }
    }
    let mut rest = total;
    for c in 0..nc {
        for g in 0..ng {
            let have = drawn.at(0, c, g);
            if have <= 0.0 {
                continue;
            }
            let took = if whole { hypergeometric(rng, have, rest - have, left) } else { have*cap/total };
            rest -= have;
            left -= took;
            drawn.set(0, c, g, took);
            tally.add(3, g, have - took);
        }
    }
}

/// After a step: those a treatment cured at its start, counted in the flow of its transition (`credit_shifts()`)
#[inline(always)]
pub fn credit_shifts(sh: &Shifts, ti: usize, tally: A3<f64>, flows: A2<f64>) {
    for k in 0..sh.credit.len() {
        if sh.credit.at(k) >= 0 && sh.due.b(k, ti) {
            for g in 0..flows.n1() {
                flows.add(sh.credit.u(k), g, tally.at(k, 2, g));
            }
        }
    }
}

/// Put the people who have moved into a state (by group) into its compartments, by the share in each (`enter_state()`)
pub fn enter_state(rng: Rng, y: A2<f64>, w: A2<f64>, arrived: A1<f64>, whole: bool) {
    let (nc, ng) = (y.n0(), y.n1());
    for g in 0..ng {
        let (mut left, mut rest) = (arrived.at(g), 1.0);
        if left <= 0.0 {
            continue;
        }
        let mut last = usize::MAX;
        for c in 0..nc {
            if w.at(c, g) > 0.0 {
                last = c;
            }
        }
        for c in 0..nc {
            if w.at(c, g) <= 0.0 {
                continue;
            }
            if !whole {
                y.add(c, g, arrived.at(g)*w.at(c, g));
            } else if c == last {
                y.add(c, g, left);
            } else {
                let n = binomial(rng, left, mn(mx(w.at(c, g)/rest, 0.0), 1.0));
                y.add(c, g, n);
                left -= n;
                rest -= w.at(c, g);
            }
        }
    }
}
