"""
BDDpy -- vibronic coupling Hamiltonians from block diagonalisation
diabatisation.

A pure-Python port of the BDD Fortran package. See ``docs/port_plan.md`` for
the porting roadmap and the current phase.

The public API is being built up phase by phase. Presently available:

``bddpy.constants``
    Physical constants and atomic data, reproduced from the Fortran so that
    results can be validated against it.

``bddpy.tolerances``
    Every numerical threshold and validation tolerance, in one place and
    overridable at runtime.

``bddpy.symmetry``
    Bit-string irreps of the eight abelian point groups, point group
    detection, standard orientation, and normal mode symmetry assignment.
"""

__version__ = '0.1.0.dev0'

from bddpy import constants
from bddpy import tolerances
from bddpy import symmetry

__all__ = ['constants', 'tolerances', 'symmetry', '__version__']
