# Tests

- `test_*.py`: the core tests (about 300, about a minute in parallel), which `./run_tests` runs; keep new tests here few and quick
- `devtests/`: the developer tests, slower and more thorough (`pytest devtests -n auto`); see its README
- `test_data/`: small data files that the tests read (Nigeria's demography)

The tests that need other frameworks' examples or the frameworks themselves, and the switching demos for each framework's users, are in the lingua_franca repo's `tests/`, and run downstream (see `.github/workflows/test_downstream.yml`).

Run a single file with `pytest test_sim.py`, and the tests with coverage with `./check_coverage`.

## Helpers

- `conftest.py`: lets the tests in subfolders import the helpers here, and runs JAX on the CPU
- `paths.py`: where the tests find files from other repos (the R package); tests that need it are skipped if it isn't there
- `corpus.py`: the conformance models, and a small model of each common pattern
- `timing.py`: times normalized to a reference machine, so that a speed test fails on a real slowdown, not on a busy machine

## Baselines and benchmarks

- `baseline.yaml`, `benchmark*.yaml`, `perf_guard.yaml`: the recorded results and timings that `test_baselines.py` checks against
- `update_all`: update the baseline and every benchmark (e.g. before a release), by `update_benchmarks.py` and then the baseline; `update_baseline.py` updates the baseline and the quick benchmarks only; `quick_baseline` and `quick_benchmark` check them
- `benchmark_*.py`, `profile_sim.py`: scripts for timing and profiling by hand
- `check_weight.py`: installs Starsim with its required dependencies into a new environment, and fails if the packages, their size, or the time to import Starsim pass their budgets, or if `import starsim` imports a slow module that only some runs use (CI runs it)
- `devtests/perfcount.py`: counts what code does on the CPU (instructions, flops, loads and stores, where the cycles went), which hardly depends on what else the machine is doing, and which functions and source lines the cycles were spent in; Linux only (perf)

## Downstream repositories

The tests also run the tests of the following downstream repositories to prevent accidental regressions:

- [covasim](https://github.com/starsimhub/covasim)
- [fpsim](https://github.com/starsimhub/fpsim)
- [hpvsim](https://github.com/starsimhub/hpvsim)
- [lingua_franca](https://github.com/starsimhub/lingua_franca)
- [mighti](https://github.com/starsimhub/mighti)
- [rotasim](https://github.com/starsimhub/rotasim)
- [rstarsim](https://github.com/starsimhub/rstarsim)
- [starsim-malaria](https://github.com/starsimhub/starsim-malaria)
- [stisim](https://github.com/starsimhub/stisim)
- [tbsim](https://github.com/starsimhub/tbsim)
- [typhoidsim](https://github.com/starsimhub/typhoidsim)