//! The kernels of the compartmental solvers (`starsim/solvers/numba/compartmental.py`, `ss.solvers.numba.compartmental`), with the same arguments and results: the
//! ODE (RK4, Euler and the map), the chain binomial, tau-leaping, and the exact solver (by place, and by the compartments that hold anyone),
//! the events of a movement register, and the deliveries. A program, register, deliveries, and tape are the namedtuples of
//! compartmental.py, as views of their arrays; the random numbers are the caller's NumPy Generators, drawn as Numba draws them.
//!
//! Each section of compartmental.py is a file: the program, a step, and the entry points are here, and the rest in `compartmental/`:
//! `rates.rs`, `chain.rs`, `exact.rs`, `at_once.rs`, and `register.rs`. What they are built on: `views.rs` (arrays), `rng.rs` (the
//! Generators, and the exact draws on views), `ziggurat.rs` (its tables), and `bind.rs` (the bindings).

mod rates;
mod chain;
mod exact;
mod at_once;
mod register;
mod rng;
mod views;
mod ziggurat;

use rates::*;
use chain::*;
use exact::*;
use at_once::*;
use register::*;
use rng::dr;
pub use rng::Rng;
pub use views::*;

// The solvers' codes (see `solvers` in compartmental.py): the ODE's three integrators, then the stochastic solvers (solver >= BINOMIAL)
pub const RK4: i64 = 0;
pub const EULER: i64 = 1;
pub const MAP: i64 = 2;
pub const BINOMIAL: i64 = 3;
pub const TAU: i64 = 4;
pub const GILLESPIE: i64 = 5;
pub const WHOLE: i64 = 6;

// The operations a rate can be made of (see compartmental.py)
pub const CONST: i64 = 0;
pub const COUNT: i64 = 1;
pub const FRAC: i64 = 2;
pub const EXPOSURE: i64 = 3;
pub const ADD: i64 = 4;
pub const SUB: i64 = 5;
pub const MUL: i64 = 6;
pub const DIV: i64 = 7;
pub const POW: i64 = 8;
pub const MIN: i64 = 9;
pub const MAX: i64 = 10;
pub const LT: i64 = 11;
pub const LE: i64 = 12;
pub const GT: i64 = 13;
pub const GE: i64 = 14;
pub const EXP: i64 = 15;
pub const LOG: i64 = 16;
pub const SQRT: i64 = 17;
pub const ABS: i64 = 18;
pub const SIN: i64 = 19;
pub const COS: i64 = 20;
pub const TOTAL: i64 = 21;
pub const CONVEY: i64 = 22;
pub const BIRTH: i64 = 33; // Births driven by a flow, under the stochastic solvers (compartmental.py's BIRTH)
pub const LOAD: i64 = 23;
pub const STORE: i64 = 24;
pub const GROUP: i64 = 25; // A count in the group each rate is for (compartmental.py's GROUP)
pub const NOISE: i64 = 26; // Gamma white noise on a rate, under the chain binomial (compartmental.py's NOISE)
pub const LATCH: i64 = 27; // A modifier's until=: on once its when= holds, until its until= does, worked out at the start of the step (compartmental.py's LATCH)
pub const FLOOR: i64 = 28; // Functions of one value (compartmental.py's FLOOR, RINT, ATAN, and ERF)
pub const RINT: i64 = 29;
pub const ATAN: i64 = 30;
pub const ERF: i64 = 31;

pub const GOLDEN: u64 = 0x9e3779b97f4a7c15;
pub const SPARSE_FLOWS: usize = 256; // The flows above which the exact solver by place follows only the compartments that hold anyone
pub const ROW_GROUPS: usize = 50; // The groups from which a draw for every group is made as a vectorized row

/// A struct of views of one of compartmental.py's namedtuples, and its binding (`bind()`), which reads each field by its name (see
/// `bind::fields()`): this list is the only copy of the namedtuple's, in any order, and a field on either side but not the other is an error.
/// `#[w]` marks an array that a kernel writes to.
macro_rules! namedtuple {
    ($(#[$doc:meta])* $name:ident { $($(#[$w:ident])? $f:ident: $t:ty,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub struct $name { $(pub $f: $t,)* }

        impl $name {
            pub fn bind<'py>(o: &pyo3::Bound<'py, pyo3::PyAny>, k: &mut bind::Keep<'py>) -> pyo3::PyResult<Self> {
                let mut f = bind::fields(o, stringify!($name), &[$(stringify!($f)),*])?.into_iter();
                Ok(Self { $($f: bind::Field::read(&f.next().unwrap(), k, namedtuple!(@write $($w)?))?,)* })
            }
        }
    };
    (@write) => { false };
    (@write w) => { true };
}

namedtuple! {
    /// The flows of a compartmental model (`kernels.Program`; see `fields` there)
    Program {
        // The flows
        n_trans: usize, src: A1<i64>, named: A1<u8>, index: A1<i64>, record: A1<i64>, #[w] inflow: A2<f64>, #[w] fixed: A2<f64>, #[w] mult: A2<f64>,
        // The rates that change within a step
        depth: usize, starts: A1<i64>, ops: A1<i64>, args: A1<i64>, #[w] consts: A2<f64>,
        set_starts: A1<i64>, set_comps: A1<i64>, set_w: A1<i64>, people: A1<i64>, has_det: bool, det: A1<u8>, places: A1<i64>, n_places: usize,
        // Exposure to each infectious state
        exp_set: A1<i64>, exp_n: A1<u8>, #[w] rel_trans: A2<f64>, levels: A2<i64>, sizes: A1<i64>, block: A1<i64>, contacts: A3<f64>,
        r#use: A2<u8>, mat: A3<f64>, sh_pair: A2<i64>, #[w] sh_val: A1<f64>,
        // Where the flows go
        tgt_starts: A1<i64>, tgt_comp: A1<i64>, #[w] tgt_w: A2<f64>, tgt_map: A1<i64>, tgt_rec: A1<i64>,
        crd_starts: A1<i64>, crd_index: A1<i64>, #[w] crd_w: A2<f64>, crd_parent: A1<i64>, maps: A3<f64>,
        // Movement between groups
        n_movers: usize, mov_starts: A2<i64>, mov_comps: A1<i64>, mov_pair: A2<i64>, #[w] mov_rate: A1<f64>, mov_base: A1<f64>, mov_par: A1<i64>,
        // For the stochastic solvers: the flows in the order they are drawn, grouped by the compartment they leave
        src_starts: A1<i64>, src_flows: A1<i64>, src_chain: A1<i64>, src_stage: A1<i64>, src_last: A1<i64>,
        // For the exact solver when places do not affect each other within a step: see gillespie_places()
        local: bool, pl_starts: A1<i64>, pl_groups: A1<i64>,
        // Branch fractions that vary in time
        tgt_par: A1<i64>, crd_par: A1<i64>,
        // The time fraction between places, if its amount changes during the run (see ss.solvers.ContactRates.varying_amount())
        sh_par: A1<i64>, sh_base: A1<f64>,
        // The most a transition's destination can hold (ss.Transition(capacity=)): see cap_flows()
        cap_par: A1<i64>, cap_set: A1<i64>,
    }
}

namedtuple! {
    /// A movement register (`kernels.Register`)
    Register {
        starts: A1<i64>, src: A1<i64>, dst: A1<i64>, n: A1<f64>, sel: A1<i64>, sel_starts: A1<i64>, sel_comps: A1<i64>, sel_to: A1<i64>, ent_starts: A1<i64>,
        ent_comps: A1<i64>, ent_w: A2<f64>, pg_starts: A1<i64>, pg_groups: A1<i64>, step: i64,
    }
}

namedtuple! {
    /// The deliveries of a whole run (`kernels.Shifts`)
    Shifts {
        due: A2<u8>, sel: A3<f64>, cov: A3<f64>, mult: A2<f64>, row: A2<i64>, to: A2<i64>, rest: A2<i64>, take: A2<f64>, miss: A2<i64>, land: A3<f64>, cap: A2<f64>, credit: A1<i64>,
        src: A1<i64>, keep: A1<i64>, left: A1<i64>,
    }
}

pub const N_TALLY: usize = 4; // What the kernels count of each delivery, by group (compartmental.py's N_TALLY)

namedtuple! {
    /// The values worked out once a step (`kernels.Tape`)
    Tape {
        ops: A1<i64>, a: A1<i64>, b: A1<i64>, const_grouped: A1<u8>, set_starts: A1<i64>, state_starts: A1<i64>, state_comps: A1<i64>, places: A1<i64>,
        n_places: usize, local: bool, people: A1<i64>, has_frac: bool,
    }
}

/// The fixed, mult, consts, and rel_trans tables of a run (see `run()`)
pub type Tables = [A3<f64>; 4];

/// The arrays that the kernels work in, made once so that nothing is allocated inside a step (`workspace()`)
pub struct Work {
    _own: (Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>, Own<f64>),
    pub rates: A2<f64>,     // The rate of each flow, by group
    pub exposures: A2<f64>, // Exposure to each infectious state
    pub stack: A2<f64>,     // For working out a rate
    pub groups: A2<f64>,    // Scratch, by group (7 rows)
    pub cells: A2<f64>,     // Scratch, by cell or place (6 rows; the last is, for the exact solver by place, whether each place is idle)
    pub dy: A3<f64>,        // The stages of the integrator (RK4's 4, or Dormand-Prince's 7)
    pub df: A3<f64>,
    pub yt: A2<f64>,
    pub chain: A1<f64>,     // Where people at a stage of a dwell time end up: see chain_probs()
    pub credits: A3<f64>,   // For credit()
    pub rows: A2<f64>,      // For binomials() and poissons() (11 rows)
}

fn max_i(a: A1<i64>) -> i64 { a.sl().iter().copied().max().unwrap_or(0) }

/// The arrays to work in (`workspace()`)
pub fn workspace(nc: usize, ng: usize, p: &Program) -> Work {
    let nflows = p.n_trans + p.n_movers;
    let size = (max_i(p.sizes) as usize).max(p.n_places).max(p.pl_starts.len().saturating_sub(1));
    let (o0, rates) = own2(p.fixed.n0(), p.fixed.n1(), 0.0);
    let (o1, exposures) = own2(p.exp_set.len(), ng, 0.0);
    let (o2, stack) = own2(p.depth, ng, 0.0);
    let (o3, groups) = own2(7, ng, 0.0);
    let (o4, cells) = own2(6, size, 0.0);
    let (o5, dy) = own3(7, nc, ng, 0.0);
    let (o6, df) = own3(7, nflows, ng, 0.0);
    let (o7, yt) = own2(nc, ng, 0.0);
    let (o8, chain) = own1(if p.src_chain.len() > 0 { max_i(p.src_chain) as usize } else { 0 } + 2, 0.0);
    let widest = (1..p.crd_starts.len()).map(|i| p.crd_starts.at(i) - p.crd_starts.at(i - 1)).max().unwrap_or(0) as usize;
    let (o9, credits) = own3(2, widest + 1, ng, 0.0);
    let (o10, rows) = own2(11, ng, 0.0);
    Work { _own: (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10), rates, exposures, stack, groups, cells, dy, df, yt, chain, credits, rows }
}

/// The parts of the program that vary in time at a row of their tables (`set_step()`); a negative row counts from the end, as Numba indexes
pub fn set_step(parts: [A2<f64>; 4], ti: i64, tables: &Tables) {
    for k in 0..4 {
        let n = tables[k].n0() as i64;
        if ti < n {
            parts[k].copy_from(tables[k].plane(if ti < 0 { ti + n } else { ti } as usize));
        }
    }
}

/// Whether any of the tables has, at a row, a parabola within the step for each value (`staged()`)
#[inline(always)]
pub fn staged(parts: [A2<f64>; 4], tables: &Tables, row: i64) -> bool {
    (0..4).any(|k| {
        let n = parts[k].n0();
        n > 0 && row < tables[k].n0() as i64 && tables[k].n1() == 3*n
    })
}

/// The parts of the program whose tables are staged at their values at s, from -1 at the start of the step to 1 at its end (`at_stage()`), and
/// what is set from them (`set_movers()` and `set_targets()`, which Numba's step() calls after it); out of line, so that the steps of a model
/// whose values do not vary within them stay as fast
#[inline(never)]
pub fn at_stage(p: &Program, tables: &Tables, row: i64, s: f64) {
    let parts = parts(p);
    for k in 0..4 {
        let (part, n) = (parts[k], parts[k].n0());
        if n > 0 && row < tables[k].n0() as i64 && tables[k].n1() == 3*n {
            let vals = tables[k].plane(row as usize);
            for i in 0..n {
                for g in 0..part.n1() {
                    part.set(i, g, vals.at(i, g) + s*(vals.at(n + i, g) + s*vals.at(2*n + i, g)));
                }
            }
        }
    }
    set_movers(p);
    set_targets(p);
}

/// The fractions of the targets and credits that vary in time, from their rows of consts at a step or stage (`set_targets()`)
#[inline(always)]
pub fn set_targets(p: &Program) {
    for t in 0..p.tgt_par.len() {
        if p.tgt_par.at(t) >= 0 {
            p.tgt_w.row(t).copy_from(p.consts.row(p.tgt_par.u(t)));
        }
    }
    for t in 0..p.crd_par.len() {
        if p.crd_par.at(t) >= 0 {
            p.crd_w.row(t).copy_from(p.consts.row(p.crd_par.u(t)));
        }
    }
}

/// The rates of the movers whose rate is a parameter, and the time fraction between places if its amount is one, from its value at a step or stage (`set_movers()`)
#[inline(always)]
pub fn set_movers(p: &Program) {
    for e in 0..p.mov_par.len() {
        if p.mov_par.at(e) >= 0 {
            p.mov_rate.set(e, p.mov_base.at(e)*p.consts.at(p.mov_par.u(e), p.mov_pair.u(0, e)));
        }
    }
    for e in 0..p.sh_par.len() {
        if p.sh_par.at(e) >= 0 {
            let v = p.sh_base.at(e)*p.consts.at(p.sh_par.u(e), 0);
            p.sh_val.set(e, if p.sh_pair.at(0, e) == p.sh_pair.at(1, e) { crate::draws::max(1.0 + v, 0.0) } else { v });
        }
    }
}

pub fn parts(p: &Program) -> [A2<f64>; 4] { [p.fixed, p.mult, p.consts, p.rel_trans] }

/// Hold each transition with a capacity to it after each substep, giving back to its source as many as it took over it (`cap_flows()`)
pub fn cap_flows(y: A2<f64>, p: &Program, flows: A2<f64>, whole: bool) {
    use crate::draws::min;
    let ng = y.n1();
    for f in 0..p.cap_par.len() {
        if p.cap_par.at(f) < 0 {
            continue;
        }
        let (s, i) = (p.cap_set.u(f), p.index.u(f));
        let mut held = 0.0;
        for k in p.set_starts.u(s)..p.set_starts.u(s + 1) {
            for g in 0..ng {
                held += y.at(p.set_comps.u(k), g);
            }
        }
        let mut took = 0.0;
        for g in 0..ng {
            took += flows.at(i, g);
        }
        let mut back = min(held - p.consts.at(p.cap_par.u(f), 0), took);
        if whole {
            back = (back - 1e-9).ceil();
        }
        if back <= 0.0 {
            continue;
        }
        for g in 0..ng { // Each group's share, of what is left to give back and of what is left of those taken
            let mut share = if took > 0.0 { back*flows.at(i, g)/took } else { 0.0 };
            if whole {
                share = min(min((share - 1e-9).ceil(), flows.at(i, g)), back);
            }
            took -= flows.at(i, g);
            back -= share;
            for k in p.set_starts.u(s)..p.set_starts.u(s + 1) {
                let c = p.set_comps.u(k);
                let moved = min(share, y.at(c, g));
                y.set(c, g, y.at(c, g) - moved);
                y.add(p.src.u(f), g, moved);
                flows.set(i, g, flows.at(i, g) - moved);
                share -= moved;
            }
        }
    }
}

/// Take one timestep (`step()`): the ODE by Euler or RK4, or the rates for the stochastic solvers, which hand them to `draw()` or `event()`
#[allow(clippy::too_many_arguments)]
pub fn step(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, w: &Work, dt: f64, n_sub: i64, solver: i64, flows: A2<f64>, varying: bool, tables: &Tables, row: i64) {
    if y.n1() == 1 {
        step_one(rng, y, latch, p, w, dt, n_sub, solver, flows, varying, tables, row)
    } else {
        step_many(rng, y, latch, p, w, dt, n_sub, solver, flows, varying, tables, row)
    }
}

/// `step()` for one group, compiled apart: the loops over groups are gone, where their set-up costs more than the arithmetic in them
#[allow(clippy::too_many_arguments)]
fn step_one(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, w: &Work, dt: f64, n_sub: i64, solver: i64, flows: A2<f64>, varying: bool, tables: &Tables, row: i64) {
    step_groups::<true>(rng, y, latch, p, w, dt, n_sub, solver, flows, varying, tables, row)
}

avx2! {
    /// `step()` for many groups, whose loops over groups are vectorized
    #[allow(clippy::too_many_arguments)]
    pub fn step_many(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, w: &Work, dt: f64, n_sub: i64, solver: i64, flows: A2<f64>, varying: bool, tables: &Tables, row: i64) {
        step_groups::<false>(rng, y, latch, p, w, dt, n_sub, solver, flows, varying, tables, row)
    }
}

// Dormand-Prince, for a step of the ODE too fast for RK4 (see FAST in compartmental.py)
const FAST: f64 = 0.15;
const TOL: f64 = 1e-6;
const DP_MOST: f64 = 8.0; // The longest substep, as a multiple of the first (see DP_MOST in compartmental.py)
const DP_A: [[f64; 7]; 7] = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                             [1.0/5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                             [3.0/40.0, 9.0/40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                             [44.0/45.0, -56.0/15.0, 32.0/9.0, 0.0, 0.0, 0.0, 0.0],
                             [19372.0/6561.0, -25360.0/2187.0, 64448.0/6561.0, -212.0/729.0, 0.0, 0.0, 0.0],
                             [9017.0/3168.0, -355.0/33.0, 46732.0/5247.0, 49.0/176.0, -5103.0/18656.0, 0.0, 0.0],
                             [35.0/384.0, 0.0, 500.0/1113.0, 125.0/192.0, -2187.0/6784.0, 11.0/84.0, 0.0]];
const DP_B: [f64; 7] = DP_A[6];
const DP_4: [f64; 7] = [5179.0/57600.0, 0.0, 7571.0/16695.0, 393.0/640.0, -92097.0/339200.0, 187.0/2100.0, 1.0/40.0];
const DP_C: [f64; 7] = [0.0, 1.0/5.0, 3.0/10.0, 4.0/5.0, 8.0/9.0, 1.0, 1.0]; // The time of each stage in its substep (and RK4_C, RK4's), for values that vary smoothly within a step (see at_stage())
const RK4_C: [f64; 4] = [0.0, 0.5, 0.5, 1.0];

/// Where stage s of Dormand-Prince is worked out (`dp_stage()`); out of line, so that the RK4 steps around it stay as fast
#[inline(never)]
#[cold]
fn dp_stage(y: A2<f64>, yt: A2<f64>, dy: A3<f64>, h: f64, s: usize, nc: usize, ng: usize) {
    for c in 0..nc {
        for g in 0..ng {
            let mut v = 0.0;
            for j in 0..s {
                v += DP_A[s][j]*dy.at(j, c, g);
            }
            yt.set(c, g, y.at(c, g) + h*v);
        }
    }
}

/// The fastest that a compartment, or a count that a rate reads, grows through its inflows, at `y` with the derivative `dy` of stage `s` (see `growth()` in compartmental.py)
#[allow(clippy::too_many_arguments)]
fn growth(y: A2<f64>, dy: A3<f64>, s: usize, p: &Program, moved_in: A2<f64>, has_moved: bool, least: f64, nc: usize, ng: usize) -> f64 {
    let mut growing = 0.0;
    for g in 0..ng {
        for c in 0..nc {
            let gain = dy.at(s, c, g) - if has_moved { moved_in.at(c, g) } else { 0.0 };
            if gain > 0.0 && y.at(c, g) > least {
                growing = mx(growing, gain/y.at(c, g));
            }
        }
        for e in 0..p.set_starts.len() - 1 {
            let mut tot = 0.0;
            let mut grow = 0.0;
            for k in p.set_starts.u(e)..p.set_starts.u(e + 1) {
                let c = p.set_comps.u(k);
                tot += y.at(c, g);
                grow += dy.at(s, c, g) - if has_moved { moved_in.at(c, g) } else { 0.0 };
            }
            if grow > 0.0 && tot > least {
                growing = mx(growing, grow/tot);
            }
        }
    }
    growing
}

/// The end of a substep of Dormand-Prince: kept if its error is within the tolerance (y, flows and the first stage of the next changed, and `elapsed` moved on), and the length of the next, whose first stage is worked out (see `step()`)
#[inline(never)]
#[cold]
#[allow(clippy::too_many_arguments)]
fn dp_substep(y: A2<f64>, yt: A2<f64>, dy: A3<f64>, df: A3<f64>, flows: A2<f64>, mut h: f64, dt: f64, least: f64, elapsed: &mut f64, h_most: f64, nc: usize, ng: usize, nflows: usize) -> f64 {
    let mut worst = 0.0;
    for c in 0..nc {
        for g in 0..ng {
            let mut err = 0.0;
            for j in 0..7 {
                err += (DP_B[j] - DP_4[j])*dy.at(j, c, g);
            }
            let err = (h*err).abs()/(least + TOL*mx(y.at(c, g).abs(), yt.at(c, g).abs()));
            if err > worst {
                worst = err;
            }
        }
    }
    if worst <= 1.0 || h < 1e-6*dt {
        for c in 0..nc {
            for g in 0..ng {
                y.set(c, g, yt.at(c, g));
                dy.set(0, c, g, dy.at(6, c, g));
            }
        }
        for f in 0..nflows {
            for g in 0..ng {
                let mut v = 0.0;
                for j in 0..7 {
                    v += DP_B[j]*df.at(j, f, g);
                }
                flows.add(f, g, h*v);
                df.set(0, f, g, df.at(6, f, g));
            }
        }
        *elapsed += h;
    }
    h *= if worst == 0.0 { 5.0 } else { mn(5.0, mx(0.2, 0.9*worst.powf(-0.2))) };
    if h > h_most { // (See DP_MOST)
        h = h_most;
    }
    let left = dt - *elapsed;
    if h > left || left - h < 1e-9*dt {
        h = left;
    }
    dp_stage(y, yt, dy, h, 1, nc, ng);
    h
}

/// `step()`, for any number of groups, or (`ONE`) for one
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_groups<const ONE: bool>(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, w: &Work, dt: f64, mut n_sub: i64, solver: i64, flows: A2<f64>, varying: bool, tables: &Tables, row: i64) {
    let (rates, exposures, stack, groups, cells, dy, df, yt) = (w.rates, w.exposures, w.stack, w.groups, w.cells, w.dy, w.df, w.yt);
    let (n, local_n, vals, infectious) = (groups.row(0), groups.row(1), groups.row(2), groups.row(3));
    let (num, den, num2, den2, prev) = (cells.row(0), cells.row(1), cells.row(2), cells.row(3), cells.row(4));
    let (nc, ng) = (y.n0(), if ONE { 1 } else { y.n1() });
    let nf = p.src.len();
    let nflows = p.n_trans + p.n_movers;
    let mut stages = if solver == RK4 { 4 } else { 1 };
    let mut h = dt;
    let timed = solver == TAU || solver == GILLESPIE; // Tau-leaping and the exact solver take steps of their own length
    let by_place = solver == GILLESPIE && p.local;
    let auto = solver < BINOMIAL && n_sub <= 0;
    let mut dp = false; // Whether the step is taken by Dormand-Prince
    let mut h_most = dt; // Its longest substep (see DP_MOST)
    let mut first = 0; // The stage a substep starts at
    let mut chosen = false; // Whether Dormand-Prince has just been chosen, after the step's first stage
    let mut least = 0.0;
    let mut elapsed = 0.0;
    let mut fastest = 0.0;
    let mut sub: i64 = 0;
    let extra = p.starts.len() - nf - 1; // Conveyors, whose operations follow the flows'
    let mut pending = if extra > 0 { step_start(y, p, dt, solver) } else { false };
    let mut sure = false;
    let mut noisy = false; // Whether a rate has noise, drawn for each leap once its length is known (tau-leaping: see NOISE)
    flows.fill(0.0);
    let (_om, moved_in) = if auto && p.n_movers > 0 { own2(nc, ng, 0.0) } else { own2(0, 0, 0.0) };
    let has_moved = moved_in.n0() > 0;
    let stack_top = p.depth.wrapping_sub(1); // The registers are the last rows of the stack
    let stagewise = solver == RK4 && row >= 0 && staged(parts(p), tables, row); // Whether values vary smoothly within the step, so are taken at the time of each stage
    loop {
        for stage in first..stages {
            let ys = if stage == 0 { y } else { yt };
            if stagewise { // The values at the time of the stage, from -1 at the start of the step to 1 at its end
                let at = if dp { elapsed + DP_C[stage]*h } else { (sub as f64 + RK4_C[stage])*h };
                at_stage(p, tables, row, 2.0*at/dt - 1.0);
            }

            // The rate of every flow, by group
            for f in 0..nf {
                for g in 0..ng {
                    rates.set(f, g, p.fixed.at(f, g));
                }
            }
            if p.ops.len() > 0 && !by_place {
                n.fill(0.0);
                for i in 0..p.people.len() {
                    let c = ys.row(p.people.u(i));
                    for g in 0..ng {
                        n.add(g, c.at(g));
                    }
                }
                for i in 0..p.n_places {
                    num.set(i, 0.0);
                }
                for g in 0..ng {
                    num.add(p.places.u(g), n.at(g));
                }
                for g in 0..ng {
                    local_n.set(g, num.at(p.places.u(g)));
                }

                for e in 0..p.exp_set.len() { // Exposure to each infectious state through each mixing term
                    let s = p.exp_set.at(e);
                    if s < 0 { // The sum of the -s exposures before it, in order
                        let first = (e as i64 + s) as usize;
                        for g in 0..ng {
                            exposures.set(e, g, exposures.at(first, g));
                            for x in first + 1..e {
                                exposures.add(e, g, exposures.at(x, g));
                            }
                        }
                        continue;
                    }
                    let s = s as usize;
                    exposures.row(e).fill(0.0);
                    infectious.fill(0.0);
                    let rel = p.rel_trans.row(e);
                    for k in p.set_starts.u(s)..p.set_starts.u(s + 1) { // Each member counted by its weight, if it has one (a weighted count that the contact matrices act on)
                        for g in 0..ng {
                            infectious.add(g, member(ys, p, k, g)*rel.at(g));
                        }
                    }
                    let counted = p.exp_n.b(e);
                    for t in 0..p.sizes.len() {
                        if counted && !p.r#use.b(1, t) { // A count, which only the contact matrices act on
                            continue;
                        }
                        let size = p.sizes.u(t);
                        num.head(size).fill(0.0);
                        den.head(size).fill(0.0);
                        for g in 0..ng {
                            num.add(p.levels.u(t, g), infectious.at(g));
                            den.add(p.levels.u(t, g), n.at(g));
                        }
                        let block = p.block.u(t);
                        if p.r#use.b(0, t) { // Move people to where they spend their time
                            frac(p.sh_pair, p.sh_val, num, size, block, num2, true);
                            frac(p.sh_pair, p.sh_val, den, size, block, den2, true);
                            for i in 0..size {
                                num.set(i, num2.at(i));
                                den.set(i, den2.at(i));
                            }
                        }
                        for i in 0..size {
                            prev.set(i, if counted { num.at(i) } else if den.at(i) > 0.0 { num.at(i)/den.at(i) } else { 0.0 });
                        }
                        if p.r#use.b(1, t) { // Mix between the levels in each place
                            if block == size {
                                mix(p.mat.plane(t), prev, size, num);
                            } else {
                                by_block(p.mat.plane(t), prev, size, block, num);
                            }
                            for i in 0..size {
                                prev.set(i, num.at(i));
                            }
                        }
                        if p.r#use.b(2, t) { // Mix between places
                            frac(p.sh_pair, p.sh_val, prev, size, block, num, false);
                            for i in 0..size {
                                prev.set(i, num.at(i));
                            }
                        }
                        if p.contacts.n0() > 1 || p.contacts.n2() > 1 { // Contacts by exposure and group
                            for g in 0..ng {
                                exposures.add(e, g, p.contacts.at(e, t, g)*prev.at(p.levels.u(t, g)));
                            }
                        } else {
                            let c = p.contacts.at(0, t, 0);
                            for g in 0..ng {
                                exposures.add(e, g, c*prev.at(p.levels.u(t, g)));
                            }
                        }
                    }
                }

                for f in -1..nf as i64 { // The rates worked out from these, as operations on a stack, after the parts several share (f = -1)
                    let mut top: i64 = -1;
                    let a = if f < 0 { 0 } else { p.starts.u(f as usize) };
                    for k in a..p.starts.u((f + 1) as usize) {
                        let op = p.ops.at(k);
                        let arg = p.args.u(k);
                        if op == CONST {
                            top += 1;
                            let r = stack.row(top as usize);
                            for g in 0..ng {
                                r.set(g, p.consts.at(arg, g));
                            }
                        } else if op == EXPOSURE {
                            top += 1;
                            let r = stack.row(top as usize);
                            for g in 0..ng {
                                r.set(g, exposures.at(arg, g));
                            }
                        } else if op == TOTAL {
                            top += 1;
                            let mut v = 0.0;
                            for g in 0..ng {
                                for i in p.set_starts.u(arg)..p.set_starts.u(arg + 1) {
                                    v += member(ys, p, i, g);
                                }
                            }
                            stack.row(top as usize).fill(v);
                        } else if op == COUNT || op == FRAC {
                            top += 1;
                            for i in 0..p.n_places {
                                num.set(i, 0.0);
                            }
                            for g in 0..ng {
                                let mut v = 0.0;
                                for i in p.set_starts.u(arg)..p.set_starts.u(arg + 1) {
                                    v += member(ys, p, i, g);
                                }
                                vals.set(g, v);
                                num.add(p.places.u(g), v);
                            }
                            for g in 0..ng {
                                stack.set(top as usize, g, leaf_frac(op, num.at(p.places.u(g)), local_n.at(g)));
                            }
                        } else if op == GROUP { // The number in some compartments, in the same group
                            top += 1;
                            for g in 0..ng {
                                let mut v = 0.0;
                                for i in p.set_starts.u(arg)..p.set_starts.u(arg + 1) {
                                    v += member(ys, p, i, g);
                                }
                                stack.set(top as usize, g, v);
                            }
                        } else if op == LOAD {
                            top += 1;
                            for g in 0..ng {
                                stack.set(top as usize, g, stack.at(stack_top - arg, g));
                            }
                        } else if op == STORE {
                            for g in 0..ng {
                                stack.set(stack_top - arg, g, stack.at(top as usize, g));
                            }
                            top -= 1;
                        } else if op == NOISE { // Noise on the rate, drawn for each substep under the chain binomial, and for each leap under tau-leaping, once its length is known (below)
                            if solver == BINOMIAL || solver == WHOLE {
                                for g in 0..ng {
                                    let v = stack.at(top as usize, g)*noise(rng, p.consts.at(arg, g), dt/(n_sub.max(1) as f64));
                                    stack.set(top as usize, g, v);
                                }
                            } else if solver == TAU {
                                noisy = true;
                            }
                        } else if op == LATCH { // On once its when= holds, until its until= does, as they are at the start of the step
                            top -= 1;
                            let (r, q, l) = (stack.row(top as usize), stack.row(top as usize + 1), latch.row(arg));
                            for g in 0..ng {
                                if sub == 0 && stage == 0 {
                                    if r.at(g) > 0.0 {
                                        l.set(g, 1.0);
                                    } else if q.at(g) > 0.0 {
                                        l.set(g, 0.0);
                                    }
                                }
                                r.set(g, l.at(g));
                            }
                        } else if op >= EXP {
                            let r = stack.row(top as usize);
                            for g in 0..ng {
                                r.set(g, unary(op, r.at(g)));
                            }
                        } else {
                            top -= 1;
                            let (r, q) = (stack.row(top as usize), stack.row(top as usize + 1));
                            for g in 0..ng {
                                r.set(g, binary(op, r.at(g), q.at(g)));
                            }
                        }
                    }
                    if top >= 0 && f >= 0 {
                        let f = f as usize;
                        for g in 0..ng {
                            rates.set(f, g, stack.at(0, g)*p.mult.at(f, g));
                        }
                    }
                }
            }

            if sub == 0 && stage == 0 { // A probability of 1 over the step is an infinite rate (see certain())
                for f in 0..nf {
                    for g in 0..ng {
                        sure = sure || rates.at(f, g) == f64::INFINITY;
                    }
                }
            }
            if sure {
                certain(rng, y, p, w, rates, flows, stage == 0, solver);
            }

            if solver == TAU { // Tau-leaping: the fastest rate at which any compartment is being left
                fastest = 0.0;
                for s in 0..p.src_starts.len() - 1 {
                    if p.src.at(p.src_flows.u(p.src_starts.u(s))) >= 0 {
                        for g in 0..ng {
                            let mut leaving = 0.0;
                            for k in p.src_starts.u(s)..p.src_starts.u(s + 1) {
                                leaving += mx(rates.at(p.src_flows.u(k), g), 0.0);
                            }
                            fastest = mx(fastest, leaving);
                        }
                    }
                }
            } else if sub == 0 && stage == 0 && n_sub <= 0 { // The fastest rate of any flow out of a compartment
                fastest = 0.0;
                for f in 0..nf {
                    if p.src.at(f) >= 0 {
                        for g in 0..ng {
                            fastest = mx(fastest, rates.at(f, g));
                        }
                    }
                }
            }
            if sub == 0 && stage == 0 {
                if solver < BINOMIAL && n_sub <= 0 {
                    for e in 0..p.mov_rate.len() {
                        fastest = mx(fastest, p.mov_rate.at(e));
                    }
                    n_sub = to_int((fastest*dt/0.25).ceil());
                }
                n_sub = n_sub.max(1);
                h = dt/n_sub as f64;
                if extra > 0 && solver < BINOMIAL {
                    release_rates(y, p, rates, dt);
                }
            }
            if solver >= BINOMIAL { // The stochastic solvers take it from here
                let mut end = dt;
                if pending && solver == GILLESPIE {
                    end = mn(end, dt/2.0);
                }
                if by_place {
                    gillespie_places(rng, y, p, w, end - elapsed, flows, varying || p.has_det);
                    h = end - elapsed;
                } else if solver == GILLESPIE {
                    h = event(rng, y, p, w, end - elapsed, flows);
                } else {
                    if solver == TAU {
                        h = mn(end - elapsed, 0.03/mx(fastest, 1e-12));
                        if noisy { // The noise on a rate over the leap (NOISE is the last operation of its flow), the leap chosen by the mean rates
                            for f in 0..nf {
                                for k in p.starts.u(f)..p.starts.u(f + 1) {
                                    if p.ops.at(k) == NOISE {
                                        let arg = p.args.u(k);
                                        for g in 0..ng {
                                            let v = rates.at(f, g)*noise(rng, p.consts.at(arg, g), h);
                                            rates.set(f, g, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    draw(rng, y, p, w, h, flows, solver == TAU, solver == WHOLE);
                }
                if p.has_det && !by_place {
                    settle(y, p, w, h, flows);
                }
                elapsed += h;
                if pending && elapsed >= dt/2.0 + (if solver == GILLESPIE { -1e-12 } else { 1e-12 }) {
                    convey(rng, y, p, w, flows, true);
                    pending = false;
                }
                continue;
            }

            // The rate of change of each compartment, and the rate of each transition and mover
            let (dys, dfs) = (dy.plane(stage), df.plane(stage));
            dys.fill(0.0);
            dfs.fill(0.0);
            for m in 0..p.n_movers {
                for k in p.mov_starts.u(0, m)..p.mov_starts.u(0, m + 1) {
                    let c = p.mov_comps.u(k);
                    for e in p.mov_starts.u(1, m)..p.mov_starts.u(1, m + 1) {
                        let r = p.mov_rate.at(e);
                        if r != 0.0 {
                            let (g, j) = (p.mov_pair.u(0, e), p.mov_pair.u(1, e));
                            dys.set(c, g, dys.at(c, g) - ys.at(c, g)*r);
                            dys.add(c, j, ys.at(c, g)*r);
                            dfs.add(p.n_trans + m, g, ys.at(c, g)*r);
                            if stage == 0 && sub == 0 && has_moved {
                                moved_in.add(c, j, ys.at(c, g)*r);
                            }
                        }
                    }
                }
            }
            if solver == EULER || solver == MAP { // Euler: outflows that would take more than everyone in a compartment are scaled down together; the map: they take 1 - exp(-x) of it, x their total rate times the step (yt holds the scale)
                yt.fill(0.0);
                for f in 0..nf {
                    if p.src.at(f) >= 0 {
                        let s = p.src.u(f);
                        for g in 0..ng {
                            yt.add(s, g, rates.at(f, g)*h);
                        }
                    }
                }
                for c in 0..nc {
                    for g in 0..ng {
                        let x = yt.at(c, g);
                        yt.set(c, g, if solver == MAP { if x != 0.0 { -(-x).exp_m1()/x } else { 1.0 } } else if x > 1.0 { 1.0/x } else { 1.0 });
                    }
                }
            }
            for f in 0..nf { // The groups inside what each flow does, not the other way round, so a loop over them is simple enough to be vectorized
                let s = p.src.at(f);
                let r = rates.row(f);
                if s >= 0 {
                    let (from, out) = (ys.row(s as usize), dys.row(s as usize));
                    for g in 0..ng {
                        vals.set(g, r.at(g)*from.at(g));
                    }
                    if solver == EULER || solver == MAP {
                        let scale = yt.row(s as usize);
                        for g in 0..ng {
                            vals.set(g, vals.at(g)*scale.at(g));
                        }
                    }
                    for g in 0..ng {
                        out.set(g, out.at(g) - vals.at(g));
                    }
                } else {
                    let inflow = p.inflow.row(f);
                    for g in 0..ng {
                        vals.set(g, r.at(g)*inflow.at(g));
                    }
                }
                if p.named.b(f) {
                    let (to, m) = (dfs.row(p.index.u(f)), p.record.at(f));
                    if m < 0 {
                        for g in 0..ng {
                            to.add(g, vals.at(g));
                        }
                    } else {
                        for g in 0..ng {
                            for j in 0..ng {
                                to.add(j, vals.at(g)*p.maps.at(m as usize, g, j));
                            }
                        }
                    }
                }
                for k in p.tgt_starts.u(f)..p.tgt_starts.u(f + 1) {
                    let (w, m) = (p.tgt_w.row(k), p.tgt_map.at(k));
                    if p.tgt_rec.at(k) >= 0 {
                        let to = dfs.row(p.tgt_rec.u(k));
                        for g in 0..ng {
                            to.add(g, vals.at(g)*w.at(g));
                        }
                    }
                    let to = dys.row(p.tgt_comp.u(k));
                    if m < 0 {
                        for g in 0..ng {
                            to.add(g, vals.at(g)*w.at(g));
                        }
                    } else {
                        for g in 0..ng {
                            for j in 0..ng {
                                to.add(j, vals.at(g)*w.at(g)*p.maps.at(m as usize, g, j));
                            }
                        }
                    }
                }
                for k in p.crd_starts.u(f)..p.crd_starts.u(f + 1) {
                    let (w, to) = (p.crd_w.row(k), dfs.row(p.crd_index.u(k)));
                    for g in 0..ng {
                        to.add(g, vals.at(g)*w.at(g));
                    }
                }
            }

            if auto && sub == 0 && stage == 0 { // ... nor grows by more than a quarter in one, through its inflows
                let mut everyone = 0.0;
                for c in 0..nc {
                    for g in 0..ng {
                        everyone += y.at(c, g);
                    }
                }
                least = 1e-9*everyone;
                let growing = growth(y, dy, 0, p, moved_in, has_moved, least, nc, ng);
                let more = to_int((growing*dt/0.25).ceil());
                if more > n_sub {
                    n_sub = more;
                    h = dt/n_sub as f64;
                }
                if solver == RK4 && !sure && mx(fastest, growing)*dt/(n_sub as f64) > FAST { // Too fast for RK4: by Dormand-Prince, from this first stage
                    dp = true;
                    stages = 7;
                    first = 1;
                    chosen = true;
                    h_most = DP_MOST*h;
                    dp_stage(y, yt, dy, h, 1, nc, ng);
                    break;
                }
            } else if auto && sub == 0 && stage == 1 && solver == RK4 && !dp && !sure { // ... and at the middle of the first substep, where a compartment empty at the start already shows how fast a loop through it grows
                let growing = growth(yt, dy, 1, p, moved_in, has_moved, least, nc, ng);
                if growing*h > FAST { // By Dormand-Prince, as above, from the first stage, which is still that at the start
                    n_sub = n_sub.max(to_int((growing*dt/0.25).ceil()));
                    h = dt/n_sub as f64;
                    dp = true;
                    stages = 7;
                    first = 1;
                    chosen = true;
                    h_most = DP_MOST*h;
                    dp_stage(y, yt, dy, h, 1, nc, ng);
                    break;
                }
            }

            if stage < stages - 1 { // Where the next stage is worked out
                if dp {
                    dp_stage(y, yt, dy, h, stage + 1, nc, ng);
                } else {
                    let ahead = if stage == 2 { h } else { h/2.0 };
                    for c in 0..nc {
                        for g in 0..ng {
                            yt.set(c, g, y.at(c, g) + ahead*dys.at(c, g));
                        }
                    }
                }
            }
        }

        if chosen { // Only the first stage was taken: the substeps of Dormand-Prince start now
            chosen = false;
            continue;
        }
        if solver >= BINOMIAL {
        } else if stages == 1 {
            for c in 0..nc {
                for g in 0..ng {
                    y.add(c, g, h*dy.at(0, c, g));
                }
            }
            for f in 0..nflows {
                for g in 0..ng {
                    flows.add(f, g, h*df.at(0, f, g));
                }
            }
        } else if dp { // The substep is kept if its error is within the tolerance, and the next is as long as that allows
            h = dp_substep(y, yt, dy, df, flows, h, dt, least, &mut elapsed, h_most, nc, ng, nflows);
            first = 1;
        } else {
            for c in 0..nc {
                for g in 0..ng {
                    y.add(c, g, h/6.0*(dy.at(0, c, g) + 2.0*dy.at(1, c, g) + 2.0*dy.at(2, c, g) + dy.at(3, c, g)));
                }
            }
            for f in 0..nflows {
                for g in 0..ng {
                    flows.add(f, g, h/6.0*(df.at(0, f, g) + 2.0*df.at(1, f, g) + 2.0*df.at(2, f, g) + df.at(3, f, g)));
                }
            }
        }
        if p.cap_par.len() > 0 { // After each substep, leap, or event, so that a full destination's exits run at its capacity
            cap_flows(y, p, flows, solver >= BINOMIAL);
        }
        sub += 1;
        if (timed && elapsed >= dt - 1e-12) || (dp && elapsed >= dt*(1.0 - 1e-12)) || (!timed && !dp && sub >= n_sub) {
            break;
        }
    }
    if solver == GILLESPIE { // The exact solver moves people between groups once, over the whole step
        move_people(rng, y, p, dt, flows);
        for e in 0..p.mov_rate.len() {
            if p.mov_rate.at(e) != 0.0 {
                cells.set(5, p.places.u(p.mov_pair.u(0, e)), 0.0);
                cells.set(5, p.places.u(p.mov_pair.u(1, e)), 0.0);
            }
        }
    }
    if extra > 0 {
        convey(rng, y, p, w, flows, false);
        add_births(rng, y, p, w, flows);
    }
    for c in 0..nc {
        for g in 0..ng {
            let v = y.at(c, g);
            y.set(c, g, if v < 1e-300 { 0.0 } else { v }); // Always written, so the loop is vectorized; a count that has died out to below 1e-300 is 0, since arithmetic on subnormal numbers is many times slower
        }
    }
}

/// Whether any of the tables has a row for each step (`varies()`)
pub fn varies(tables: &Tables) -> bool {
    (0..4).any(|k| tables[k].n0() > 1)
}

/// Step ti of a run, from time point ti to ti+1 (`time_point()`): the deliveries at its start, the values of the step, the step, the events of the register at its end (time point ti+1), and the places' fixed delays; returns the people the register could not find
#[allow(clippy::too_many_arguments)]
pub fn time_point(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, w: &Work, ti: usize, row: i64, dt: f64, n_sub: i64, solver: i64, flows: A2<f64>, tables: &Tables,
                  reg: &Register, sh: &Shifts, tally: A3<f64>, held: A3<f64>) -> f64 {
    let whole = solver >= BINOMIAL;
    if sh.to.n0() > 0 {
        apply_shifts(rng, y, sh, ti, whole, tally, held, None);
        if (0..sh.due.n0()).any(|k| sh.due.b(k, ti)) {
            wake(w);
        }
    }
    set_step(parts(p), row, tables);
    set_movers(p);
    set_targets(p);
    step(rng, y, latch, p, w, dt, n_sub, solver, flows, varies(tables), tables, row);
    if sh.to.n0() > 0 {
        credit_shifts(sh, ti, tally, flows);
    }
    let mut short = 0.0;
    if reg.src.len() > 0 {
        short = apply_events(rng, y, reg, ti + 1, whole);
        if solver == GILLESPIE && p.local {
            touch(reg, ti + 1, p.places, w);
        }
    }
    if solver == GILLESPIE && p.local && p.has_det {
        settle_places(y, p, w, dt, flows);
    }
    short
}

/// Every step of a run from time point `start` to npts-1 (`run()`), one from each time point, into stocks (at the start of each step) and flows (over it); returns the people the register could not find
#[allow(clippy::too_many_arguments)]
pub fn run(rng: Rng, y: A2<f64>, latch: A2<f64>, p: &Program, dt: f64, npts: usize, solver: i64, n_sub: i64, tables: &Tables, reg: &Register, sh: &Shifts, tally: Nd<f64, 4>,
           start: usize, stocks: A3<f64>, flows: A3<f64>) -> f64 {
    let w = workspace(y.n0(), y.n1(), p);
    let (_o1, held) = own3(n_held(sh), y.n0(), y.n1(), 0.0);
    let mut short = 0.0;
    for ti in start..npts {
        let k = ti - start;
        stocks.plane(k).copy_from(y);
        short += time_point(rng, y, latch, p, &w, ti, k as i64, dt, n_sub, solver, flows.plane(k), tables, reg, sh, tally.sub(k), held);
    }
    short
}

/// The outputs of `run_many()`
pub struct ManyOut {
    pub stocks: Nd<f64, 4>,
    pub flows: Nd<f64, 4>,
    pub stocks_g: Nd<f64, 4>,
    pub flows_g: Nd<f64, 4>,
    pub tally: Nd<f64, 5>,
    pub tally_g: Nd<f64, 5>,
}

/// The steps from time point `start` to npts-1 of many runs that differ only in their random numbers, filling in their results (`run_many()`)
#[allow(clippy::too_many_arguments)]
pub fn run_many(rngs: &[Rng], ys: A3<f64>, latches: A3<f64>, p: &Program, dt: f64, start: usize, npts: usize, solver: i64, n_sub: i64, tables: &Tables, reg: &Register, sh: &Shifts,
                o: &ManyOut, state_of: A1<i64>, rows: A1<i64>, grp_state: A1<i64>, grp_flow: A1<i64>) {
    let (nc, ng) = (ys.n1(), ys.n2());
    let nflows = p.n_trans + p.n_movers;
    let n_rows = if rows.len() > 0 { o.stocks_g.shape(1) } else { 0 };
    let w = workspace(nc, ng, p);
    let (_o1, now) = own2(nflows, ng, 0.0);
    let n_sh = sh.to.n0();
    let (_o2, now_sh) = own3(n_sh, N_TALLY, ng, 0.0);
    let (_o3, held) = own3(n_held(sh), nc, ng, 0.0);
    for (r, &rng) in rngs.iter().enumerate() {
        let (y, latch) = (ys.plane(r), latches.plane(r));
        wake(&w);
        for ti in start..npts {
            let first = n_rows > 0 && (ti == 0 || rows.at(ti - 1) != rows.at(ti)); // The first time point of its row
            for c in 0..nc { // The state at the start of the step
                let s = state_of.u(c);
                for g in 0..ng {
                    o.stocks.add([r, ti, s, 0], y.at(c, g));
                    if first && grp_state.at(s) >= 0 {
                        o.stocks_g.add([r, rows.u(ti), grp_state.u(s), g], y.at(c, g));
                    }
                }
            }
            let k = ti - start;
            for d in 0..n_sh { now_sh.plane(d).fill(0.0); }
            time_point(rng, y, latch, p, &w, ti, k as i64, dt, n_sub, solver, now, tables, reg, sh, now_sh, held);
            for d in 0..n_sh {
                for j in 0..N_TALLY {
                    for g in 0..ng {
                        o.tally.add([r, ti, d, j, 0], now_sh.at(d, j, g));
                        if n_rows > 0 {
                            o.tally_g.add([r, rows.u(ti), d, j, g], now_sh.at(d, j, g));
                        }
                    }
                }
            }
            for f in 0..nflows {
                for g in 0..ng {
                    o.flows.add([r, ti, f, 0], now.at(f, g));
                    if n_rows > 0 && grp_flow.at(f) >= 0 {
                        o.flows_g.add([r, rows.u(ti), grp_flow.u(f), g], now.at(f, g));
                    }
                }
            }
        }
    }
}

/// What `advance()` takes besides the runs, the program, and the compartments
pub struct Advance<'a> {
    pub dt: f64,
    pub start: usize,
    pub end: usize,
    pub solver: i64,
    pub n_sub: i64,
    pub tables: [Nd<f64, 4>; 4], // fixed, mult, consts, rel_trans, each with a first axis for the runs (one entry if every run has the same)
    pub sh_vals: A2<f64>,
    pub reg: &'a Register,
    pub sh: &'a Shifts,
    pub state_of: A1<i64>,
    pub stocks: Nd<f64, 4>,
    pub flows: Nd<f64, 4>,
    pub row0: i64,
}

/// Steps start to end-1 of runs first to last-1 (particles of a particle filter), each from its own compartments, with its own random numbers (`advance()`)
pub fn advance(rngs: &[Rng], p: &Program, ys: A3<f64>, latches: A3<f64>, first: usize, last: usize, a: &Advance) {
    let (nc, ng) = (ys.n1(), ys.n2());
    let nflows = p.n_trans + p.n_movers;
    let by_group = a.stocks.shape(3) == ng;
    let w = workspace(nc, ng, p);
    let (_o1, now) = own2(nflows, ng, 0.0);
    let n_sh = a.sh.to.n0();
    let (_o2, tally) = own3(n_sh, N_TALLY, ng, 0.0); // Not kept
    let (_o4, held) = own3(n_held(a.sh), nc, ng, 0.0);
    let pt = parts(p);
    let (_o3, own) = own3(last - first, nc, ng, 0.0); // A copy of these runs, so threads do not write to the same lines of memory
    for r in first..last {
        own.plane(r - first).copy_from(ys.plane(r));
    }
    for r in first..last {
        let rng = rngs[r];
        let y = own.plane(r - first);
        let tables: Tables = std::array::from_fn(|k| a.tables[k].sub(if a.tables[k].shape(0) > 1 { r } else { 0 }));
        set_step(pt, 0, &tables); // The values of this run, for those that are held for the whole run
        if a.sh_vals.n0() > 1 {
            p.sh_val.copy_from(a.sh_vals.row(r));
        }
        let latch = latches.plane(r);
        wake(&w);
        for ti in a.start..a.end {
            for s in 0..a.stocks.shape(2) {
                for g in 0..a.stocks.shape(3) {
                    a.stocks.set([r, ti, s, g], 0.0);
                }
            }
            for c in 0..nc { // The state at the start of the step
                for g in 0..ng {
                    a.stocks.add([r, ti, a.state_of.u(c), if by_group { g } else { 0 }], y.at(c, g));
                }
            }
            if n_sh > 0 {
                for d in 0..n_sh { tally.plane(d).fill(0.0); }
                apply_shifts(rng, y, a.sh, ti, a.solver >= BINOMIAL, tally, held, None);
                if (0..a.sh.due.n0()).any(|k| a.sh.due.b(k, ti)) {
                    wake(&w);
                }
            }
            let row = ti as i64 - a.row0;
            set_step(pt, row, &tables);
            set_movers(p);
            set_targets(p);
            step(rng, y, latch, p, &w, a.dt, a.n_sub, a.solver, now, varies(&tables), &tables, row);
            if n_sh > 0 {
                credit_shifts(a.sh, ti, tally, now);
            }
            if a.reg.src.len() > 0 {
                apply_events(rng, y, a.reg, ti + 1, a.solver >= BINOMIAL);
                if a.solver == GILLESPIE && p.local {
                    touch(a.reg, ti + 1, p.places, &w);
                }
            }
            if a.solver == GILLESPIE && p.local && p.has_det {
                settle_places(y, p, &w, a.dt, now);
            }
            for f in 0..nflows {
                for g in 0..a.flows.shape(3) {
                    a.flows.set([r, ti, f, g], 0.0);
                }
            }
            for f in 0..nflows {
                for g in 0..ng {
                    a.flows.add([r, ti, f, if by_group { g } else { 0 }], now.at(f, g));
                }
            }
        }
    }
    for r in first..last {
        ys.plane(r).copy_from(own.plane(r - first));
    }
}

/// `advance()` for every run, with the runs shared between threads, one program for each share (`advance_threads()`); each run draws from its own generator, so the results do not depend on the threads
pub fn advance_threads(rngs: &[Rng], progs: &[Program], ys: A3<f64>, latches: A3<f64>, a: &Advance) {
    let k = progs.len();
    let n = ys.n0();
    crate::passes::set_threads(k);
    crate::passes::par(k, |c| advance(rngs, &progs[c], ys, latches, c*n/k, (c + 1)*n/k, a)); // On the threads of the passes, which wait between calls rather than start on each
}

pub mod bind;
