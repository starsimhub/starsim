"""
Example disease models: cholera, COVID, dengue, Ebola, gonorrhea, HIV, influenza, malaria, measles, pertussis,
polio, RSV, syphilis, TB, typhoid, and non-communicable diseases (diabetes, depression, stroke, and a general example,
NCD), and Starsim v3's SIR, SEIR, and SIS written as agent-based code.

These are illustrative, lightly-parameterized models intended as starting points
for building your own disease modules, not as validated models for any specific
setting. Each one says in its docstring where its structure and its default
parameters came from. Core disease base classes (`ss.Disease`, `ss.AgentDisease`,
`ss.SIR`, etc.) live in `starsim.diseases`.
"""
# Authorship: AI drafted, human reviewed and edited

from .agents      import AgentSIR, AgentSEIR, AgentSIS
from .cholera     import Cholera
from .covid       import COVID
from .dengue      import Dengue, DengueSerotype
from .ebola       import Ebola
from .hiv         import HIV, ART, CD4_analyzer
from .influenza   import Influenza
from .malaria     import Malaria, MalariaImmunity
from .measles     import Measles
from .ncd         import NCD, Diabetes, Depression, Stroke
from .pertussis   import Pertussis
from .polio       import Polio
from .rsv         import RSV
from .sti         import Syphilis, Gonorrhea
from .tb          import TB
from .typhoid     import Typhoid
