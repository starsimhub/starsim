# Workflows

| Workflow | Runs on | What it does |
|---|---|---|
| `tests.yml` | Pushes to `main`, pull requests | The core tests, with Rust's kernels (and those marked `numba` with Numba's), and the install size and import time |
| `test_coverage.yml` | Pushes to `main`, pull requests to `main` | The core tests' coverage |
| `benchmarks.yml` | Pushes to `main`, pull requests to `main` | A quick benchmark, and the performance guard |
| `test_r.yml` | Pushes to `main`, pull requests to `main` and `v4` | R-Starsim's tests (its `main`) against this Starsim |
| `test_downstream.yml` | Pushes to `main`, pull requests to `main` and `v4` | The downstream packages' tests, and the lingua_franca repo's tests of other frameworks |
| `linting.yml` | Pushes to `main`, pull requests to `main` | Pylint |
| `schedule_tests.yml` | Every night | The developer tests, Rust's kernels against Numba's, and `tests.yml` and `test_downstream.yml` |
| `test_docs.yml` | By hand | Renders the docs |
| `release.yml` | By hand | Makes a release with `docs/release`: the tag, then the two below |
| `pypi_release.yml` | Version tags | Builds the wheels (`build_wheels.yml`) and publishes them to PyPI |
| `build_wheels.yml` | Called by the above | One abi3 wheel per platform, each tested by comparing its Rust kernels with Numba's |
| `publish_docs.yml` | Release tags (not pre-releases) | Renders and publishes the docs |

The actions they share are in `../actions/`: `install` (Starsim with its extras, and optionally the Rust kernels) and `quarto`.
