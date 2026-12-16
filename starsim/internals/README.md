# Internals

How Starsim works under the hood, for developers rather than modelers. Each module is also at the top level, e.g. `ss.errors` and `ss.internals.graph`.

- `graph.py`: the graph of a declared module (its states, transitions, and parameters), completed with defaults and checked (`ss.internals.graph.Graph`)
- `display.py`: how a model is shown: `describe()`, `diagram()`, and `equations()`
- `progress.py`: what a run prints as it goes (`ss.internals.progress`): its first lines, its progress, and its last line, for one sim or many
- `expressions.py`: the expressions that rates, results, and conditions are made of (`ss.par`, counts, arithmetic), and how they are evaluated and printed
- `fitting.py`: fitting to data (`ss.fitting`, and what `sim.fit()` runs): likelihoods, particle filters, and samplers; imported when first used
- `gradients.py`: the ODE run in JAX, for gradients (`sim.gradient()`), log-densities (`sim.log_density()`), and many runs at once
- `errors.py`: the errors and warnings that are classes (e.g. `ss.CapabilityError`, `ss.errors.AtBound`), and `ss.note()`
- `v3_deprecations.py`: what replaces each name of Starsim v3 that Starsim v4 does not have (`ss.internals.v3_deprecations`), keyed by class, method, and name
- `debugtools.py`: profiling, debugging, and mock objects for testing
- `simpars.py`: the sim's settings (`ss.SimPars`, as `sim.pars`), and how the modules given to a sim are checked and sorted by kind
- The `starsim` command is not here but in `starsim_cli/`, beside the package, so that it starts without importing Starsim
- `assets/`: the fonts for plots (see its README)
