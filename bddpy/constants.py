"""
Physical constants and atomic data.

Two sets are available.

``MODERN`` (the default)
    Current CODATA conversion factors and IUPAC standard atomic weights, with
    every derived quantity computed from its definition rather than written out
    as a literal.

``LEGACY``
    The values hard-coded in the Fortran BDD package, reproduced exactly.
    Selecting this makes BDDpy reproduce BDD's arithmetic, which is what the
    regression suite needs; it is not recommended for production work.

BDD's own values contain two defects that motivated the split:

* ``nm2xmat`` scales normal coordinates by a literal ``15.4644``, but that
  quantity is by definition ``ANG2BOHR * sqrt(MU2ME / EH2EV)``, which for BDD's
  own constants is ``15.4670``. The literal is wrong by 1.7e-4 relative, so
  BDD's "dimensionless" normal coordinates are systematically off by 0.017%.
  Here the factor is derived, so it cannot drift from its definition again.
* Deuterium has two different masses depending on which lookup is used:
  ``num2mass(1, iso=1)`` gives 2.01410 while ``lbl2mass('D')`` gives
  2.01410177811. Which one applied depended on the frequency file format.

Switching sets changes results. ``ANG2BOHR`` and the normal-coordinate scaling
enter the definition of the normal coordinates themselves, so fitted
coefficients shift by order 1e-4 relative between the two.

Usage
-----

    from bddpy import constants
    constants.active.EH2EV

    with constants.legacy():
        ...                      # BDD-compatible arithmetic
"""

import contextlib
import dataclasses
import math

import numpy as np


class UnsupportedElementError(ValueError):
    """Raised for an element with no mass in the active table."""


@dataclasses.dataclass(frozen=True)
class Constants:
    """
    A self-consistent set of physical constants and atomic masses.

    Attributes
    ----------
    name : str
    ANG2BOHR : float
        Angstrom to Bohr.
    EH2EV : float
        Hartree to eV.
    INVCM2EV : float
        Wavenumbers to eV.
    MU2ME : float
        Unified atomic mass unit to electron mass.
    AU2WN : float
        Hartree to wavenumbers.
    C_AU : float
        Speed of light in atomic units.
    masses : dict
        Element label to mass in u.
    numbers : dict
        Element label to atomic number.
    """

    name: str
    ANG2BOHR: float
    EH2EV: float
    INVCM2EV: float
    MU2ME: float
    AU2WN: float
    C_AU: float
    masses: dict
    numbers: dict
    nm_scale_override: object = None

    @property
    def BOHR2ANG(self):
        """Bohr to Angstrom."""
        return 1.0 / self.ANG2BOHR

    @property
    def EV2EH(self):
        """eV to Hartree."""
        return 1.0 / self.EH2EV

    @property
    def NM_SCALE(self):
        """
        Scaling relating mass-weighted Cartesian displacements in Angstrom to
        dimensionless normal coordinates, for frequencies in eV and masses in u.

        Normally derived from its definition,
        ``ANG2BOHR * sqrt(MU2ME / EH2EV)``, so that it cannot become
        inconsistent with the constants it is built from. The Angstrom factor
        enters because the Cartesian side of the transformation is in Angstrom,
        while the atomic-unit relation between a dimensionless normal
        coordinate and a mass-weighted displacement is in Bohr.

        ``nm_scale_override`` exists solely for the LEGACY set, which must
        reproduce BDD's incorrect literal rather than the correct value.
        """
        if self.nm_scale_override is not None:
            return self.nm_scale_override
        return self.ANG2BOHR * math.sqrt(self.MU2ME / self.EH2EV)

    def mass(self, label):
        """
        Atomic mass in u for an element label.

        Case-insensitive, so ``'MG'``, ``'mg'`` and ``'Mg'`` are equivalent.
        Deuterium is ``'D'``.
        """
        key = str(label).strip().capitalize()
        try:
            return self.masses[key]
        except KeyError:
            raise UnsupportedElementError(
                f'no mass is available for element {label!r} in the '
                f'{self.name} constant set') from None

    def number(self, label):
        """Atomic number for an element label."""
        key = str(label).strip().capitalize()
        try:
            return self.numbers[key]
        except KeyError:
            raise UnsupportedElementError(
                f'unknown element label {label!r}') from None

    def label(self, number):
        """Element label for an atomic number."""
        for name, value in self.numbers.items():
            if value == number and name != 'D':
                return name
        raise UnsupportedElementError(f'unknown atomic number {number}')

    def mass_from_number(self, number, iso=0):
        """
        Atomic mass in u from an atomic number.

        ``iso=1`` selects the first heavy isotope, which is defined only for
        hydrogen, where it means deuterium.
        """
        if iso and int(number) == 1:
            return self.mass('D')
        if iso:
            raise UnsupportedElementError(
                f'no iso={iso} mass is defined for atomic number {number}')
        return self.mass(self.label(int(number)))


# ---------------------------------------------------------------------------
# Element data
# ---------------------------------------------------------------------------

#: Atomic numbers. Deuterium shares hydrogen's number and is handled by label.
_NUMBERS = {
    'H': 1, 'D': 1, 'He': 2,
    'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
    'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17,
    'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24,
    'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31,
    'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36, 'Rb': 37, 'Sr': 38,
    'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45,
    'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52,
    'I': 53, 'Xe': 54,
}

#: IUPAC standard atomic weights, in u. Standard atomic weights rather than
#: single-isotope masses, matching what BDD used, so that the two sets differ
#: only in precision and coverage rather than in kind.
_MODERN_MASSES = {
    'H': 1.008, 'D': 2.0141017781, 'He': 4.002602,
    'Li': 6.94, 'Be': 9.0121831, 'B': 10.81, 'C': 12.011, 'N': 14.007,
    'O': 15.999, 'F': 18.998403163, 'Ne': 20.1797,
    'Na': 22.98976928, 'Mg': 24.305, 'Al': 26.9815384, 'Si': 28.085,
    'P': 30.973761998, 'S': 32.06, 'Cl': 35.45, 'Ar': 39.948,
    'K': 39.0983, 'Ca': 40.078, 'Sc': 44.955908, 'Ti': 47.867,
    'V': 50.9415, 'Cr': 51.9961, 'Mn': 54.938043, 'Fe': 55.845,
    'Co': 58.933194, 'Ni': 58.6934, 'Cu': 63.546, 'Zn': 65.38,
    'Ga': 69.723, 'Ge': 72.630, 'As': 74.921595, 'Se': 78.971,
    'Br': 79.904, 'Kr': 83.798, 'Rb': 85.4678, 'Sr': 87.62,
    'Y': 88.90584, 'Zr': 91.224, 'Nb': 92.90637, 'Mo': 95.95,
    'Tc': 97.0, 'Ru': 101.07, 'Rh': 102.90549, 'Pd': 106.42,
    'Ag': 107.8682, 'Cd': 112.414, 'In': 114.818, 'Sn': 118.710,
    'Sb': 121.760, 'Te': 127.60, 'I': 126.90447, 'Xe': 131.293,
}

#: The seven elements BDD supported, with its exact mass values. BDD aborted
#: on anything else. Deuterium is given the precise value that ``lbl2mass``
#: used; ``num2mass``'s 2.01410 was simply a truncation of the same number.
_LEGACY_MASSES = {
    'H': 1.00794,
    'D': 2.01410177811,
    'C': 12.0107,
    'N': 14.0067,
    'O': 15.9994,
    'Mg': 24.305,
    'S': 32.065,
}


# ---------------------------------------------------------------------------
# The two constant sets
# ---------------------------------------------------------------------------

#: Current CODATA conversions and IUPAC masses. The default.
MODERN = Constants(
    name='modern',
    ANG2BOHR=1.0 / 0.529177210903,      # CODATA 2018 Bohr radius
    EH2EV=27.211386245988,              # CODATA 2018
    INVCM2EV=1.239841984332e-4,         # CODATA 2018
    MU2ME=1822.888486209,               # CODATA 2018
    AU2WN=219474.6313632,               # CODATA 2018
    C_AU=137.035999084,                 # CODATA 2018
    masses=dict(_MODERN_MASSES),
    numbers=dict(_NUMBERS),
)

#: The values hard-coded in the Fortran BDD package. Selecting this reproduces
#: BDD's arithmetic, which the regression suite requires.
LEGACY = Constants(
    name='legacy',
    ANG2BOHR=1.88972612,
    EH2EV=27.2113845,
    INVCM2EV=1.23985e-4,
    MU2ME=1822.888486,
    AU2WN=219474.63068,
    C_AU=137.0359991,
    masses=dict(_LEGACY_MASSES),
    numbers={key: value for key, value in _NUMBERS.items()
             if key in _LEGACY_MASSES},
    # BDD's nm2xmat scales by a literal 15.4644, but its own constants imply
    # ANG2BOHR * sqrt(MU2ME / EH2EV) = 15.4670. The literal is wrong by 1.7e-4
    # relative, so BDD's dimensionless normal coordinates are systematically
    # off by 0.017%. Reproduced here because the LEGACY set exists precisely to
    # match BDD's arithmetic; MODERN derives the correct value.
    nm_scale_override=15.4644,
)


#: The set currently in use.
active = MODERN


def use(constants):
    """
    Select a constant set globally.

    Parameters
    ----------
    constants : Constants or str
        A constant set, or one of ``'modern'`` and ``'legacy'``.
    """
    global active
    if isinstance(constants, str):
        lookup = {'modern': MODERN, 'legacy': LEGACY}
        try:
            constants = lookup[constants.lower()]
        except KeyError:
            raise ValueError(
                f'unknown constant set {constants!r}; expected '
                f'"modern" or "legacy"') from None
    active = constants
    return active


@contextlib.contextmanager
def using(constants):
    """Temporarily select a constant set."""
    global active
    previous = active
    try:
        yield use(constants)
    finally:
        active = previous


def legacy():
    """
    Temporarily select BDD's constants.

    Shorthand for ``using(LEGACY)``, used by the regression suite so that
    BDDpy reproduces the Fortran's arithmetic exactly.
    """
    return using(LEGACY)


# ---------------------------------------------------------------------------
# Convenience wrappers over the active set
# ---------------------------------------------------------------------------


def masses_from_labels(labels):
    """
    Per-atom masses in u for a sequence of element labels.

    Returns
    -------
    numpy.ndarray, shape (natm,)
    """
    return np.array([active.mass(label) for label in labels], dtype=float)


def masses_from_numbers(numbers, iso=None):
    """
    Per-atom masses in u for a sequence of atomic numbers.

    Parameters
    ----------
    numbers : sequence of int
    iso : sequence of int, optional
        Per-atom isotope flags; ``1`` means deuterium for hydrogen. Defaults to
        zero for every atom.

    Returns
    -------
    numpy.ndarray, shape (natm,)
    """
    if iso is None:
        iso = [0] * len(numbers)
    return np.array(
        [active.mass_from_number(number, flag)
         for number, flag in zip(numbers, iso)], dtype=float)
