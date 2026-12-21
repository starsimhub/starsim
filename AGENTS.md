# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## Overview

Starsim is a fast, flexible disease modeling framework, from compartments to agents: the same model can run as an ODE, as a stochastic compartmental or metapopulation model, or as agents on dynamic transmission networks. It supports co-transmission of multiple diseases and detailed modeling of intervention strategies.

For a compact index of the docs and the whole public API (every tutorial and user guide page with a summary and a link to its source; every name with its signature, summary, and default parameters), see https://docs.starsim.org/llms.txt (or `llms-full.txt`, which adds an example for each entry). These are generated when the docs are built and are not committed; to generate them locally for the current branch (as `docs/llms.txt` etc.), run `cd docs && python make_api.py`. The equivalent for Sciris is at https://docs.sciris.org/llms.txt.

The principles of v4, which every change is checked against, are in the constitution (`docs/contributing/constitution.qmd`). The design record (the spec, the current plan, and what was deferred or decided against) is in the [lingua_franca](https://github.com/starsimhub/lingua_franca) repo (`../lingua_franca` beside this checkout); start at its `README.md`.

## Core architecture

The framework follows a modular design with these key components:

- **Sim**: Main simulation class that orchestrates all modules and runs simulations (`starsim/sim.py`)
- **People**: Manages the population, as agents or as counts (`starsim/people.py`)
- **Networks**: Defines who meets whom, as networks of agents or as mixing between groups (`starsim/networks.py`)
- **Diseases**: Models disease transmission and progression (`starsim/diseases.py`)
- **Interventions**: Implements prevention/treatment strategies (`starsim/interventions.py`)
- **Demographics**: Handles population dynamics like births/deaths (`starsim/demographics.py`)
- **Pregnancy**: Pregnancy as declared states and transitions (Demographics+Disease hybrid) that provides events/states for other modules (`starsim/demographics.py`)
- **Connectors**: Modules that link other modules, e.g. disease interactions (`starsim/connectors.py`)
- **Analyzers**: Custom result collection and analysis (`starsim/analyzers.py`)
- **Results**: Stores simulation outputs (`starsim/results.py`)

The main simulation loop is orchestrated by `starsim/internals/loop.py`, while parameter management is handled by `starsim/internals/parameters.py`. Random number generation and statistical distributions are centralized in `starsim/distributions.py`.

## Development commands

### Running tests
```bash
# Run the core tests (tests/test_*.py) with parallel execution
cd tests && ./run_tests

# Run the developer tests (slower and more exhaustive; not run by default)
cd tests && pytest devtests -n auto

# Run specific test file
cd tests && pytest test_sim.py

# Run tests with coverage
cd tests && ./check_coverage
```

### Documentation
```bash
# Build documentation (requires quarto)
cd docs && ./render

# Build and publish to GitHub Pages
cd docs && ./publish

# Generate the API index locally (api.json, llms.txt, llms-full.txt); these are gitignored, and are built automatically with the docs
cd docs && python make_api.py
```

### Installation
```bash
# Development installation, then the full setup: dev dependencies, Rust if it is missing, both sets of kernels
pip install -e .
starsim init dev

# Or just the dev dependencies
pip install -e .[dev]

# Using uv for faster installs
uv add starsim
uv add starsim[dev]  # With dev dependencies
```

## Project structure

### Core modules (`starsim/`)
- `interventions.py`: Interventions, and the deliveries of products (`ss.vaccinate`, `ss.screen`, `ss.treat`, ...)
- `results.py`: Results (`ss.Result`, `ss.Results`)
- `analyzers.py`: Analyzers for custom results (`ss.Analyzer`, the base class, and `ss.infection_log`)
- `connectors.py`: Connectors between modules (e.g. `ss.modify`)
- `demographics.py`: Births, deaths, and migration (`ss.Births`, `ss.Deaths`), and pregnancy as declared states and transitions (`ss.Pregnancy`, which provides events such as `conception` and `delivery`, and states such as `P`, for other modules)
- `diseases.py`: Diseases, declared (states and transitions, in the class form or with `define_states()` and `define_transitions()` in `__init__()`), written as code, or both (`ss.Disease`, `ss.AgentDisease`, `ss.SIR`, ...)
- `distributions.py`: The statistical distributions to choose from (`ss.uniform`, `ss.poisson`, ...); how they work is in `internals/dists.py`
- `geo.py`: Places and the movement between them (`ss.geo.geography`, `ss.geo.Mobility`, `ss.geo.gravity`)
- `data.py`: Data by place (`ss.data`), read by `ss.population('Kenya')`, `ss.contacts('Kenya')`, and `ss.geo.geography('Kenya')`, and also used directly (e.g. `ss.data.rates('Kenya', 'births')`)
- `fitting/`: Fitting to data, as `ss.fitting` (imported when first used; `sim.fit()` is the entry point): `scoring.py` (the loss, likelihoods, priors, and the particle filter), `samplers.py` (ABC-SMC, SMC, particle MCMC, NUTS, and convergence), `problem.py` (what `sim.fit()` runs: the problem, each method, and `Fit`), `ridges.py` (`'gauss-newton'` and `'emulator'`, which use the model's value at every data point), `gradients.py` (gradients and log-densities in JAX: `sim.gradient()`, `sim.log_density()`, `ss.jit(sim)`), and `analysis.py` (sensitivity, likelihood profiles, comparing models, `sim.optimize()`); every name but those of `gradients` and `ridges` is `ss.fitting.X`
- `networks.py`: Networks, including partnerships with a target number of partners (`ss.DegreeNet`, and its subclass `ss.SexualNet`, which adds debut and participation)
- `mixing.py`: Mixing pools and contact matrices, mixing between groups without edges (`ss.MixingPool`, `ss.contacts()`; also in `ss.networks`)
- `people.py`: The people (`ss.People`, `ss.population()`, `ss.person`)
- `products.py`: Vaccine and treatment deployment
- `run.py`: Running multiple simulations (`ss.MultiSim`, `ss.parallel`)
- `settings.py`: Global options (`ss.options`) and plotting style
- `sim.py`: The sim (`ss.Sim`)
- `solvers/`: The engines that run declared models, and their kernels (below): `engine.py` (what they share), `contact_rates.py` (the contact rates between groups that the networks become: who meets whom in a compartmental run, and the places and mixing pools of an agent run), `compartmental.py`, `agents.py` (with its parts `agents_expressions.py`, `agents_moving.py`, `agents_stepping.py`, `agents_transmission.py`, and `agents_branching.py`, and its variant `agents_events.py`, event by event), `joint_states.py` (diseases tracked jointly), `deliveries.py` (how interventions reach people or compartments), `particles.py` (the particle filter), `choose.py` (the solvers to choose from, `ss.solvers.ode()`, `binomial()`, `gillespie()`, `tau()`, and `abm()`, each with its options; and which solver, and why: `ss.solvers.choose_solver()`), and `build.py` (the steps that build a declared model); every name is also `ss.solvers.X`
- `strains.py`: Strains (`ss.Strains`) and immunity between them (`ss.immunity`)
- `utils.py`: Helper functions
- `internals/`: How Starsim works under the hood, reached as `ss.internals.X` (`ss.internals.graph`, `ss.internals.loop`, ...; only `ss.errors` is also at the top level): `arrays.py` (state arrays for people and networks), `conditions.py` (conditions on states and people, for `where=`), `dates.py` and `time.py` (dates, durations, and rates), `dimensions.py` (stratifications, `ss.transfer`, and `sim.groups`), `dists.py` (`ss.Dist`, and how distributions are found and seeded), `loop.py` (the integration loop), `modules.py` (base module classes and update logic), `parameters.py` (`ss.Pars`, `ss.timeseries`, `ss.seasonal`), `by.py` (`ss.by`, values by level), `timeline.py` (`ss.Timeline`), `transitions.py` (states and transitions: `ss.State`, `ss.states()`, `ss.Transition` and its `S >> I @ rate` spelling, ...), `graph.py` (the graph of a declared module: its states, transitions, and parameters, completed with defaults and checked; `ss.internals.graph.Graph`), `display.py` (how it is shown: `describe()`, `diagram()`, `equations()`), `progress.py` (what a run prints as it goes), `simpars.py` (the sim's settings, `ss.SimPars` as `sim.pars`, and how the modules given to a sim are checked and sorted by kind), `declaring.py` (how a declared disease is built from what it is given), `expressions.py` (expressions in rates and results, `ss.par`, and how they are evaluated and printed), `errors.py` (the few errors and warnings that are classes, e.g. `ss.CapabilityError` and `ss.errors.AtBound`, and `ss.note()`), `v3_deprecations.py` (what replaces each name of Starsim v3 that Starsim v4 does not have, keyed by class, method, and name; every such error is raised from here), and `debugtools.py` (profiling, debugging, and mock objects for testing)
- `starsim_cli/` (beside `starsim/`): The `starsim` command (`init`, `ai`, `convert`, `import`, `export`), apart from the package so that it starts without importing Starsim: `ai.py` (the skills), `build.py` (compiling, and `init dev`), and `convert.py`
- `solvers/numba/`: The Numba kernels, the reference copy: `compartmental.py` (the kernels that run compartmental models, in sections named like their Rust files), `passes.py` (compiled passes over the agents), `agent_events.py` (the agent engine's events), and `draws.py` (exact draws, also `ss.draws`); its README has the table of each file and its Rust copy
- `solvers/backends/`: The machinery around the kernels: `rust.py` (swaps in the Rust copies, built from `solvers/rust/`: see `ss.options.backend`), `compiling.py` (compiled or plain Python for a compartmental run, `ss.compile()`, and Numba's cache), `workers.py` (the workers of `ss.parallel()` and of a calibration), `jit.py` (`ss.jit`; `ss.solvers.backends.jit` is the function), `jax.py` (compartmental runs in JAX, to differentiate them or take many in one call: `ss.options.backend='jax'`), and `memory.py`
- `solvers/rust/`: A second copy of every Numba kernel above, in Rust, each file named after its Numba file (or section of `compartmental.py`), giving the same numbers bit for bit; `ss.options.backend='auto'` uses it once built (`cd starsim/solvers/rust && ./build`). The source is not installed; the wheels contain the compiled library. Numba's code is the reference: change it first, then the Rust copy to match, in the same change (never a kernel in Numba alone), and run `tests/test_kernel_sets.py`, whose `test_no_numba()` fails if any Numba kernel runs with Rust's on (see `starsim/solvers/rust/README.md`)
- `internals/assets/`: The fonts for plots
- `converters/`: Importing and exporting: `ss.import_from()` (each importer reads its format into `ss.converters.Source`, which `ss.converters.write()` writes as Starsim code, run to make the sim), `ss.export_to()`, and `migrate.py` (rewrites Starsim v3 code: `python -m starsim.converters.migrate`). The importers for epipack, epydemix, epymorph, MEmilio, and summer2, run as scripts in those frameworks' own environments, write their models as JSON (EpiModel's is `dump_epimodel.R`, and epidemics' `dump_epidemics.R`); `r_epi.py` (`ss.converters.r_epi`) connects to R packages for outbreak analytics, mostly Epiverse-TRACE's (epiparameter and socialmixr in; line lists, incidence, and chains of transmission out)

### AI skills (`starsim/.agents/`)
Skills for AI coding agents, installed with Starsim so that they match its version, and managed by `starsim ai` (`starsim_cli/ai.py`, beside the package, so that the command starts without importing Starsim). Skills are in `skills/<skill>/SKILL.md`, the standard layout for skills in Python packages, with `meta-skill/starsim/` being the short skill for `starsim ai install --global`. Facts about Starsim belong in the docs, not in skills: a skill says how to work and which page to read. How users set them up and use them (`starsim init ai`, `starsim ai`, `starsim help`) is in the user guide's [AI coding agents](docs/user_guide/intro_ai.qmd) page: update it when the skills or these commands change.

### Library (`starsim/library/`)
Example and reference modules that build on core Starsim but are not part of it, available via `import starsim.library as ssl` (e.g. `ssl.Cholera` or `ssl.diseases.Cholera`):
- `diseases/`: Simple models of diseases, mostly declared: HIV, cholera, Ebola, measles, malaria, TB, COVID, influenza, RSV, pertussis, dengue, typhoid, polio, syphilis, and gonorrhea
- `mnch/`: Maternal, newborn, and child health (fetal health, maternal infections, neonatal sepsis)
- `networks/`: Household, cluster, spatial, and theoretical (e.g. Erdős–Rényi) networks

Core disease classes (Disease, AgentDisease, SIR, SIS, SEIR) live in `starsim/diseases.py`.

### Testing (`tests/`)
- `test_*.py`: Core test files (about 300 tests, about a minute in parallel); keep new tests here few and quick
- `devtests/`: Developer tests (contracts, inference, errors, importers and exporters, and slower feature tests), in files named like the core ones
- `run_tests`: Main test runner script
- `pytest.ini`: Pytest configuration

### Documentation (`docs/`)
- `tutorials/`: Quarto tutorial notebooks (`.qmd`)
- `user_guide/`: Quarto user guide notebooks (`.qmd`)
- `examples/`: Worked examples
- `migration/`: Migration guides between versions
- `api/`: API documentation source files (`.qmd`)
- `make_api.py`: Generates the machine-readable index of the docs and API (`api.json`, `llms.txt`, `llms-full.txt`)
- Quarto-based documentation system

## Key conventions

- Uses `sciris` library extensively for utilities and plotting
- Follows Google Python style guide with project-specific exceptions
- Tests use pytest with parallel execution via `pytest-xdist`
- Documentation built with Quarto and executed via Jupyter
- Words for how a model runs: a *solver* is the method (`ode`, `binomial`, `gillespie`, `tau`, `abm`; `ss.Sim(solver=)`), and a *backend* is how it is computed (`rust`, `numba`, `python`, `jax`; `ss.options.backend`). A module's *engine* (`module.engine`) and the *kernels* (the compiled functions of a backend) are internal names, not used in user-facing docs
- Random number generation is centralized in `distributions.py` and `internals/dists.py`, with Common Random Numbers (CRN) for reproducibility

## Module architecture

The framework uses a modular architecture where all components inherit from base classes:

- **Base class hierarchy**: All modules inherit from `ss.modules.Base` → `ss.Module` (defined in `internals/modules.py`)
- **Module types**: Networks, Demographics, Diseases, Interventions, Analyzers, Connectors
- **Module registration**: Modules are automatically discovered and registered via the `find_modules()` function
- **Integration loop**: The `Loop` class (in `internals/loop.py`) orchestrates module execution during simulation
- **State management**: People and network states are managed through specialized array classes (`internals/arrays.py`)

## Key dependencies

- **Sciris**: Core utility library for data structures, plotting, and utilities
- **Numba**: Used for performance-critical code sections, with a Rust copy of its kernels (`solvers/rust/`), and optional JAX for gradients
- **NetworkX**: Network analysis and manipulation
- **Pandas/NumPy**: Data manipulation and numerical operations
- **Matplotlib**: Plotting and visualization

## Important notes

- Follow the AI policy in `CONTRIBUTING.md` ("Using AI"): when drafting a pull request, include the line on AI use, and leave it to the user to say what they reviewed
- Keep `CHANGELOG.md` entries concise, focusing on what changed for users; combine related changes, and leave out small ones. Aim for under 10 entries in a patch release
- Follow the style guide here: https://github.com/starsimhub/styleguide/blob/main/README.md
- Use built-in Starsim plotting commands if possible, only falling back to Matplotlib if necessary
- Use Sciris where possible to shorten commands
- When creating a multiline dictionary, put a space around the equals for arguments (as if it were a class)
- The framework requires Python 3.12+
- All modules inherit from base classes in `internals/modules.py`
- Parameter handling is centralized through `internals/parameters.py` and the `SimPars` class in `internals/simpars.py`
- By default, use "Sentence case", not "Title Case", for headings (e.g. Markdown headings, table column headings, etc)
