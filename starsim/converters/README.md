# Importing and exporting

Reading models from other frameworks into Starsim, writing Starsim models out to them, and rewriting Starsim v3 code. See the user guide's [Import/export](https://docs.starsim.org/user_guide/library_import.html).

```python
sim = ss.import_from('model.yaml')                       # The format is told from the file where it can be
ss.export_to(sim, 'sbml', filename='model.xml')
sim = ss.converters.convert('model.yaml', filename='model.py')   # Import, and save the Starsim code it wrote
```

## Importing

Each importer reads its framework's model into an `ss.converters.Source`, and `core.py` writes that as Starsim code by the same rules for every format, then runs the code to make the sim (the code is kept in `sim.imported.code`). `ss.converters.importers` lists the formats:

| Framework | File |
|---|---|
| Atomica | `atomica.py` |
| camdl | `camdl.py` |
| EMULSION | `emulsion.py` |
| epidemics (Epiverse-TRACE) | `epidemics.py`, with `dump_epidemics.R` |
| EpiModel | `epimodel.py`, with `dump_epimodel.R` |
| epipack | `epipack.py` |
| epydemix | `epydemix.py` |
| epymorph | `epymorph.py` |
| flepiMoP | `flepimop.py` |
| MEmilio | `memilio.py` |
| odin | `odin.py` |
| SBML | `sbml.py` |
| SimInf | `siminf.py` |
| summer2 | `summer2.py` |

Some frameworks can't be installed alongside Starsim, so their models are first written as JSON in the framework's own environment. For epipack, epydemix, epymorph, MEmilio, and summer2, the importer does this when it is run as a script there (it needs neither Starsim nor Sciris, so it can be copied anywhere), e.g. `python memilio.py my_model.py model.json`; see the docstring of each. For EpiModel and epidemics, `dump_epimodel.R` and `dump_epidemics.R` do the same in R, and `ss.import_from()` runs them if R is installed.

`r_epi.py` (`ss.converters.r_epi`) connects to R packages for outbreak analytics, mostly from Epiverse-TRACE: parameters from epiparameter and contact matrices from socialmixr (epiforecasts) in, and a sim's outbreak out as a line list, incidence, and chains of transmission. See the user guide's [R integrations](https://docs.starsim.org/user_guide/library_r.html).

## Exporting

`export.py` writes a sim's declared diseases as SBML, odin, or a plain Python script that gives the sim's numbers (`ss.export_to()`, with the formats in `ss.converters.exporters`), listing what the format can't carry (for the Python script, an error), and a MultiSim's runs as a submission to a forecast hub (`ss.converters.to_hub()`).

## Migrating

`migrate.py` rewrites Starsim v3 code for Starsim v4: `python -m starsim.converters.migrate mypackage/`.
