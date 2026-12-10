"""
How Starsim works under the hood: the machinery that the modules and solvers are built on

Its modules are reached as `ss.internals.X`, e.g. `ss.internals.loop.Loop` or `ss.internals.debugtools.diff_sims()`; the names users
work with are at the top level (`ss.Arr`, `ss.years`, `ss.par`, ...), and so are `ss.errors` (the errors and warnings to catch)
and `ss.fitting`.

This file imports nothing: `starsim/__init__.py` imports the modules here, in the order they need.

Used with: agents and compartments; declared and coded modules
"""
