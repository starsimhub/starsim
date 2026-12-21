# The Rust kernels' source

This folder has the same structure as the Numba kernels in `../../numba/`: each Rust file copies the Numba file it is named after and gives the same numbers, bit for bit. The compartmental kernels, one Numba file in sections, are `compartmental.rs` plus a file per section in `compartmental/`. The table of each kernel, its Rust copy, and what calls it is in `../../numba/README.md`; how to build the kernels and keep them in sync is in `../README.md`.

| Rust | Numba | What it holds |
|---|---|---|
| `lib.rs` | | The Python module (`starsim.solvers.backends._rs`), which adds each file's kernels with its `register()` |
| `py.rs` | | What every binding shares: Python's arrays as Rust slices, for each element type |
| `draws.rs` | `draws.py` | Exact random draws, which the other kernels use |
| `passes.rs` | `passes.py` | The passes over the agents and over a network's edges |
| `agent_events.rs` | `agent_events.py` | The agents taken event by event in continuous time |
| `compartmental.rs` and `compartmental/` | `compartmental.py` | The compartmental solvers |
| `small.rs` | Small kernels in `internals/arrays.py`, `networks.py`, `internals/dists.py`, `distributions.py`, and `people.py` | Those modules' kernels |
