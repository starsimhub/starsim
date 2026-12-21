# Fitting

Fitting sims to data, as `ss.fitting` (imported when it is first used, not by `import starsim`); `sim.fit()` is the entry point. The user guide's calibration pages say which method suits which problem.

| File | What it holds |
|---|---|
| `scoring.py` | The loss, likelihoods, priors, and the particle filter |
| `samplers.py` | ABC-SMC, SMC, particle MCMC, NUTS, and whether chains have converged |
| `problem.py` | What `sim.fit()` runs: the problem, each method, and the result (`Fit`) |
| `ridges.py` | Gauss-Newton and the emulator, which use the model's value at every data point |
| `gradients.py` | Gradients and log-densities in JAX: `sim.gradient()`, `sim.log_density()`, `ss.jit(sim)` |
| `analysis.py` | Sensitivity, likelihood profiles, comparing models, and `sim.optimize()` |

Every name is `ss.fitting.X`, apart from those of `gradients` and `ridges` (`ss.fitting.gradients.X`). Compartmental runs in JAX, which `gradients.py` differentiates, are a backend, in `../solvers/backends/jax.py`.
