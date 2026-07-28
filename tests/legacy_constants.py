"""
The constants hard-coded in the Fortran BDD package.

**Test-support only.** BDDpy ships a single, modern constant set; anyone who
needs BDD's exact arithmetic should use BDD. This module exists so that the
regression suite can substitute BDD's values when comparing against Fortran
reference output, which is the only way those comparisons mean anything: the
constants enter the definition of the normal coordinates themselves, so a
BDDpy fit and a BDD fit of the same data differ by order 1e-4 relative
otherwise.

Two of these values are wrong, which is why BDDpy does not ship them.

``nm_scale_override = 15.4644``
    The scaling from mass-weighted Cartesian displacements to dimensionless
    normal coordinates. By definition it is ``ANG2BOHR * sqrt(MU2ME / EH2EV)``,
    which for BDD's own constants is 15.4670. The literal is wrong by 1.7e-4
    relative, so BDD's "dimensionless" normal coordinates are systematically
    stretched by 0.017%.

Deuterium
    BDD gives it two different masses depending on the lookup used --
    ``num2mass(1, iso=1)`` returns 2.01410 and ``lbl2mass('D')`` returns
    2.01410177811 -- with the frequency file format deciding which applied.
    The precise value is used here, since the truncated one is simply the same
    number written to fewer digits.
"""

import contextlib

from bddpy import constants


#: The seven elements BDD supported. It aborted on anything else.
_MASSES = {
    'H': 1.00794,
    'D': 2.01410177811,
    'C': 12.0107,
    'N': 14.0067,
    'O': 15.9994,
    'Mg': 24.305,
    'S': 32.065,
}


#: BDD's constants, exactly as they appear in ``include/constants.f90`` and
#: ``ioqc/ioqc.f90``.
LEGACY = constants.Constants(
    name='legacy',
    ANG2BOHR=1.88972612,
    EH2EV=27.2113845,
    INVCM2EV=1.23985e-4,
    MU2ME=1822.888486,
    AU2WN=219474.63068,
    C_AU=137.0359991,
    masses=dict(_MASSES),
    numbers={key: value for key, value in constants._NUMBERS.items()
             if key in _MASSES},
    nm_scale_override=15.4644,
)


@contextlib.contextmanager
def legacy():
    """
    Temporarily switch BDDpy to BDD's constants.

    Used by the regression suite so that comparisons against Fortran reference
    output are meaningful.
    """
    with constants.using(LEGACY):
        yield LEGACY
