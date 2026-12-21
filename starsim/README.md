# Starsim

The Starsim package. To learn to use it, see the docs (https://docs.starsim.org).

**For AI coding agents:** each version of Starsim differs from the others, so work from the guide for the version installed: run `starsim ai show` (which also lists the skills for converting and upgrading models), and look up names with `starsim help <name>`. `starsim init ai` installs the guide as skills. https://docs.starsim.org/llms.txt is a map of the docs and the API, for the latest release.

The files at this level are what a modeler might read; the machinery is in the folders, though the list below includes the few files in `internals/` that a modeler may also want. Everything public is at the top level (`import starsim as ss`), so none of these needs to be imported on its own.

## Files

- The sim and its run: `sim.py` (`ss.Sim`), `internals/simpars.py` (its settings, `ss.SimPars`), `internals/loop.py` (the order of the steps), `run.py` (`ss.MultiSim`, `ss.parallel()`), `results.py`, and `analyzers.py`
- The model: `diseases.py`, `internals/transitions.py` (states and transitions, `S >> I @ rate`), `networks.py`, `demographics.py` (births, deaths, and pregnancy), `interventions.py`, `products.py`, `connectors.py`, `strains.py`, and `internals/modules.py` (what they all build on)
- The people and their attributes: `people.py`, `internals/arrays.py`, `internals/conditions.py` (for `where=`), and `internals/dimensions.py` (stratifications)
- Values: `internals/parameters.py` (`ss.Pars`, `ss.by`, `ss.timeseries`), `distributions.py`, `internals/time.py` (durations and rates), `internals/dates.py`, and `internals/timeline.py`
- Places and data: `geo.py` and `data.py`
- Everything else: `settings.py` (`ss.options` and plotting style), `utils.py`, and `version.py`

## Folders

- `fitting/`: fitting to data (`sim.fit()`, `ss.fitting`): likelihoods, the fitting methods, and what a fit returns
- `solvers/`: the engines that run declared models, as compartments or as agents, and their kernels (`solvers/backends/`, and a copy in Rust in `solvers/rust/`)
- `converters/`: importing models from other frameworks (`ss.import_from()`), exporting to them (`ss.export_to()`), and rewriting Starsim v3 code
- `internals/`: how Starsim works under the hood (the graph of a declared model, expressions, errors, debugging tools, and the fonts)
- `library/`: example and reference modules that build on Starsim but are not part of it (`import starsim.library as ssl`)
