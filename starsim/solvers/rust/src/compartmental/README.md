# The compartmental kernels in Rust

The sections of `starsim/solvers/numba/compartmental.py`, a file each, with the functions of the same names; the program, the step, and the entry points are in `../compartmental.rs`.

| File | Section of `compartmental.py` |
|---|---|
| `rates.rs` | "Rates": the rates of the flows, and exposure through the mixing terms |
| `chain.rs` | "Chain": the chain binomial and tau-leaping, and moving people between groups |
| `exact.rs` | "Exact": the Gillespie solver, in the whole model or a place at a time |
| `at_once.rs` | "At once": infinite rates, and the conveyors of fixed delays and minimum stays |
| `register.rs` | "Register": the events of a movement register, and the deliveries |
| `bind.rs` | The bindings, with the arguments and results of the Numba functions |
| `views.rs` | Arrays as the kernels see them, read and written in place as Numba's are |
| `rng.rs` | NumPy's Generator, drawn from as Numba draws from it, so its state advances the same way |
| `ziggurat.rs` | The ziggurat tables for exponential draws, as NumPy's |
