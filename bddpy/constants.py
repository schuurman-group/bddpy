"""
Physical constants and atomic data.

The values here are reproduced *verbatim* from the Fortran BDD package
(``include/constants.f90`` and ``ioqc/ioqc.f90``) rather than taken from a
current CODATA set. This is deliberate: BDDpy results are validated against
the Fortran, and substituting more precise constants shifts fitted parameters
at the ~1e-8 level, which would make that comparison ambiguous.

Upgrading these to CODATA values is a legitimate future change, but it must be
made deliberately and re-validated, not inherited by accident from
``scipy.constants``.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Unit conversions (BDD include/constants.f90)
# ---------------------------------------------------------------------------

#: Angstrom -> Bohr
ANG2BOHR = 1.88972612

#: Bohr -> Angstrom
BOHR2ANG = 1.0 / ANG2BOHR

#: Wavenumbers -> eV
INVCM2EV = 1.23985e-4

#: Hartree -> eV
EH2EV = 27.2113845

#: eV -> Hartree
EV2EH = 1.0 / EH2EV

#: Unified atomic mass unit -> electron mass
MU2ME = 1822.888486

#: Hartree -> wavenumbers
AU2WN = 219474.63068

#: Speed of light in atomic units
C_AU = 137.0359991

#: Scaling factor relating mass-weighted Cartesian displacements to
#: dimensionless normal coordinates, for frequencies in eV and masses in u.
#:
#: BDD writes this as a bare literal in ``ioqc/ioqc.f90`` (``nm2xmat``), where
#: the normal mode transformation matrices are scaled by
#: ``NM_SCALE * sqrt(freq * mass)``.
#:
#: Its value is ``ANG2BOHR * sqrt(MU2ME / EH2EV)`` = 15.4670, the Angstrom
#: factor entering because the Cartesian side of the transformation is in
#: Angstrom while the atomic-unit relation between a dimensionless normal
#: coordinate and a mass-weighted displacement is in Bohr. The literal BDD
#: uses agrees only to four significant figures, presumably from an older
#: Bohr/Angstrom conversion, and is reproduced verbatim rather than recomputed
#: so that BDDpy results match BDD's exactly. Recomputing it shifts normal
#: coordinates by ~2e-4 relative and must be a separate, re-validated change.
NM_SCALE = 15.4644


# ---------------------------------------------------------------------------
# Atomic data
# ---------------------------------------------------------------------------
#
# BDD supports only these elements; ``num2mass``/``lbl2mass`` abort on anything
# else. The restriction is kept for validation because changing a mass changes
# the normal modes and therefore every downstream result. Extending the table
# is tracked as a post-validation follow-up.

#: Atomic number -> element label (BDD ``num2lbl``)
NUM2LBL = {
    1:  'H',
    6:  'C',
    7:  'N',
    8:  'O',
    12: 'Mg',
    16: 'S',
}

#: Element label -> atomic number (BDD ``lbl2num``)
LBL2NUM = {lbl: num for num, lbl in NUM2LBL.items()}

#: Atomic number -> mass in u, for the most abundant isotope (BDD ``num2mass``)
NUM2MASS = {
    1:  1.00794,
    6:  12.0107,
    7:  14.0067,
    8:  15.9994,
    12: 24.305,
    16: 32.065,
}

#: Atomic number -> mass in u for the ``iso=1`` isotope (BDD ``num2mass``).
#: Only hydrogen has an entry.
NUM2MASS_ISO1 = {
    1: 2.01410,
}

#: Element label -> mass in u (BDD ``lbl2mass``).
#:
#: Note the deliberate reproduction of an inconsistency in the Fortran: the
#: deuterium mass is 2.01410 when reached via ``num2mass(1, iso=1)`` but
#: 2.01410177811 when reached via ``lbl2mass('D')``. Which one applies depends
#: on the Hessian file format, since the parsers differ in whether they carry
#: atomic numbers or labels. See :func:`mass_from_label` and
#: :func:`mass_from_number`.
LBL2MASS = {
    'H':  1.00794,
    'D':  2.01410177811,
    'C':  12.0107,
    'N':  14.0067,
    'O':  15.9994,
    'Mg': 24.305,
    'S':  32.065,
}


class UnsupportedElementError(ValueError):
    """Raised for an element outside BDD's supported set."""


def mass_from_number(num, iso=0):
    """
    Atomic mass in u from an atomic number.

    Reproduces BDD ``num2mass``.

    Parameters
    ----------
    num : int
        Atomic number.
    iso : int, optional
        Isotope flag. ``0`` selects the most abundant isotope. ``1`` selects
        the first heavy isotope, which is only defined for hydrogen.
    """
    if iso == 0:
        try:
            return NUM2MASS[num]
        except KeyError:
            raise UnsupportedElementError(
                f'The atomic number {num} is not supported.') from None

    try:
        return NUM2MASS_ISO1[num]
    except KeyError:
        raise UnsupportedElementError(
            f'No iso={iso} mass defined for atomic number {num}.') from None


def mass_from_label(lbl):
    """
    Atomic mass in u from an element label.

    Reproduces BDD ``lbl2mass``. Note that this uses a more precise deuterium
    mass than :func:`mass_from_number` does; see :data:`LBL2MASS`.
    """
    try:
        return LBL2MASS[lbl]
    except KeyError:
        raise UnsupportedElementError(
            f'The atom type {lbl} is not supported.') from None


def label_from_number(num):
    """Element label from an atomic number. Reproduces BDD ``num2lbl``."""
    try:
        return NUM2LBL[num]
    except KeyError:
        raise UnsupportedElementError(
            f'The atomic number {num} is not supported.') from None


def number_from_label(lbl):
    """Atomic number from an element label. Reproduces BDD ``lbl2num``."""
    try:
        return LBL2NUM[lbl]
    except KeyError:
        raise UnsupportedElementError(
            f'The atom label {lbl} is not supported.') from None


def masses_from_labels(labels):
    """
    Per-atom masses in u for a sequence of element labels.

    Returns
    -------
    numpy.ndarray, shape (natm,)
    """
    return np.array([mass_from_label(lbl) for lbl in labels], dtype=float)


def masses_from_numbers(numbers, iso=None):
    """
    Per-atom masses in u for a sequence of atomic numbers.

    Parameters
    ----------
    numbers : sequence of int
    iso : sequence of int, optional
        Per-atom isotope flags. Defaults to 0 for every atom.

    Returns
    -------
    numpy.ndarray, shape (natm,)
    """
    if iso is None:
        iso = [0] * len(numbers)
    return np.array([mass_from_number(n, i) for n, i in zip(numbers, iso)],
                    dtype=float)
