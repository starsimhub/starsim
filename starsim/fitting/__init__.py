"""
Fitting sims to data: likelihoods, particle filters, samplers, and what `sim.fit()` runs

These exist so that a model can be fitted, with its uncertainty, in the same way whichever solver runs it. Parameters are chosen by giving them bounds (`ss.par`), in declared modules or in the parameters of modules written as code. Some methods are for some solvers only: gradients come from JAX, and particle filters need a stochastic compartmental solver.

Imported when it is first used (by `ss.fitting.X`, `sim.fit()`, or `sim.sensitivity_analysis()`), not by `import starsim`. Every name of its modules is reached as `ss.fitting.X`, apart from those of `gradients` and `ridges`:

    scoring.py    # The loss, likelihoods, priors, and the particle filter
    samplers.py   # ABC-SMC, SMC, particle MCMC, NUTS, and whether chains have converged
    problem.py    # What sim.fit() runs: the problem, each method, and the result (Fit)
    ridges.py     # Gauss-Newton and the emulator, which use the model's value at every data point
    gradients.py  # Gradients and log-densities in JAX (ss.fitting.gradients.X)
    analysis.py   # Sensitivity, likelihood profiles, comparing models, and sim.optimize()

Used with: agents and compartments; declared and coded modules
"""
from .scoring import *
from .samplers import *
from .problem import *
from .analysis import *
from . import gradients
from . import ridges

__all__ = ['method', 'mismatch', 'loglik', 'prior_draws', 'sensitivity', 'likelihood_profile', 'compare_models', 'split_data', 'diagnose', 'fit_stages',
           'abc_smc', 'smc', 'pmmh', 'nuts', 'Fit', 'maximize', 'minimize', 'Optimization', 'ModelComparison', 'ParticleFilter', 'Swarm']
