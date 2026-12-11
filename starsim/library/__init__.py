"""
The Starsim library: a collection of example and reference modules that build on the
core Starsim package but are not part of it.

Import as `import starsim.library as ssl`. Classes can be accessed either via their
submodule (e.g. `ssl.networks.HouseholdNet`, `ssl.diseases.Cholera`) or, like core
Starsim, at the top level (e.g. `ssl.HouseholdNet`, `ssl.Cholera`).

Each class appears in exactly two places: where it is defined, and in its subpackage's
`__init__.py`. The top-level exports below, and the API docs, follow automatically.
Unlike core Starsim, whose `__init__.py` imports each public name by name, this one
re-exports everything its subpackages import, so that adding a class needs no change here.
"""
import inspect
from . import diseases
from . import econ
from . import mnch
from . import networks
from . import surveillance

# Also export the contents of each subpackage at the top level, e.g. ssl.Cholera
__all__ = ['diseases', 'econ', 'mnch', 'networks', 'surveillance']
for _sub in [diseases, econ, mnch, networks, surveillance]:
    for _key,_val in vars(_sub).items():
        if not _key.startswith('_') and not inspect.ismodule(_val):
            globals()[_key] = _val
            __all__.append(_key)
del inspect, _sub, _key, _val
