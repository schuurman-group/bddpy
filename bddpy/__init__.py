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

``bddpy.System``
    A molecule with its normal modes, and the transformations between
    Cartesian and dimensionless normal coordinates.

``bddpy.KdcConfig``
    The whole configuration surface. Built either by reading a ``$keyword``
    input file or directly, as GRaCI does.

``bddpy.DiabaticData``
    Ab initio diabatic potentials at the displaced geometries.
"""

__version__ = '0.1.0.dev0'

from bddpy import constants
from bddpy import tolerances
from bddpy import symmetry
from bddpy import hessian
from bddpy import io
from bddpy import operators
from bddpy import analysis
from bddpy import transform
from bddpy import reexpand
from bddpy import displace
from bddpy import merge
from bddpy.fitting import fit
from bddpy.config import KdcConfig
from bddpy.data import DiabaticData
from bddpy.system import System

__all__ = [
    'constants',
    'tolerances',
    'symmetry',
    'hessian',
    'io',
    'operators',
    'analysis',
    'transform',
    'reexpand',
    'displace',
    'merge',
    'fitting',
    'fit',
    'KdcConfig',
    'DiabaticData',
    'System',
    '__version__',
]
