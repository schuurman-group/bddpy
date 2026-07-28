"""
Readers for quantum chemistry frequency and Hessian output.

Every supported format is reduced to a single :class:`HessianData` record, so
that nothing downstream needs to know which program produced the file. The
format is detected from the file's contents, reproducing BDD's ``freqtype``
dispatch in ``ioqc/ioqc.f90``.

Supported formats
-----------------

=============  ==========================================================
``gaussian``   Gaussian 98 and later output
``cfour``      CFOUR; the path given is a directory containing ``FCM``
``turbomole``  Turbomole ``aoforce`` output
``orca``       ORCA ``.hess`` file
``hessian``    Generic Hessian file, ``Hessian`` on the first line
=============  ==========================================================
"""

import dataclasses
import os

import numpy as np

from bddpy import constants


class HessianFormatError(ValueError):
    """Raised when a frequency file cannot be identified or parsed."""


@dataclasses.dataclass
class HessianData:
    """
    Normal mode data read from a quantum chemistry frequency calculation.

    Attributes
    ----------
    labels : list of str
        Element label of each atom, capitalised.
    numbers : numpy.ndarray of int, shape (natm,)
        Atomic numbers.
    coords : numpy.ndarray, shape (natm, 3)
        Reference geometry, in **Bohr**. BDD holds Cartesian coordinates in
        Bohr internally and converts to Angstrom only on output.
    masses : numpy.ndarray, shape (natm,)
        Atomic masses in u, taken from BDD's table rather than from the file,
        so that isotope handling matches.
    frequencies : numpy.ndarray, shape (nmodes,)
        Harmonic frequencies in **eV**.
    modes : numpy.ndarray, shape (ncoo, nmodes)
        Mass-weighted Cartesian normal mode vectors, one per column. Not yet
        orthogonalised or scaled to dimensionless normal coordinates; see
        :class:`bddpy.system.System`.
    mode_labels : list of str
        Symmetry labels as printed by the program, where it prints any.
        Informational only: BDDpy assigns mode symmetries itself.
    source_format : str
        Which reader produced this record.
    path : str
        The file or directory the data came from.
    """

    labels: list
    numbers: np.ndarray
    coords: np.ndarray
    masses: np.ndarray
    frequencies: np.ndarray
    modes: np.ndarray
    mode_labels: list
    source_format: str
    path: str

    @property
    def natm(self):
        """Number of atoms."""
        return len(self.numbers)

    @property
    def ncoo(self):
        """Number of Cartesian coordinates, ``3 * natm``."""
        return 3 * self.natm

    @property
    def nmodes(self):
        """Number of vibrational modes retained."""
        return len(self.frequencies)

    def coordinate_masses(self):
        """
        Masses repeated per Cartesian coordinate, shape ``(ncoo,)``.

        BDD stores masses this way throughout; several expressions are clearer
        against that layout.
        """
        return np.repeat(self.masses, 3)


def detect_format(path):
    """
    Identify the format of a frequency file.

    Reproduces BDD's ``freqtype`` (``ioqc/ioqc.f90:23``), which sniffs the file
    contents rather than trusting its name.

    Parameters
    ----------
    path : str
        Path to a frequency output file, or, for CFOUR, to a directory
        containing an ``FCM`` file.

    Returns
    -------
    str
        One of ``'gaussian'``, ``'cfour'``, ``'turbomole'``, ``'orca'``,
        ``'hessian'``.

    Raises
    ------
    HessianFormatError
        If the format cannot be identified.
    """
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, 'FCM')):
            return 'cfour'
        raise HessianFormatError(
            f'{path} is a directory but contains no FCM file, so it is not a '
            f'CFOUR frequency calculation')

    if not os.path.exists(path):
        raise HessianFormatError(f'no such frequency file: {path}')

    with open(path, 'r', errors='replace') as handle:
        first = handle.readline()
        body = handle.read()

    # Each marker is the one BDD's corresponding is* function keys on
    # (ioqc/ioqc.f90:76-320). They are deliberately specific: Turbomole output
    # is full of $-prefixed control keywords, so a looser ORCA test matching
    # '$hessian' misidentifies an aoforce file.
    if 'Entering Gaussian System' in first:
        return 'gaussian'
    if 'Hessian' in first:
        return 'hessian'
    if 'a o f o r c e - program' in body:
        return 'turbomole'
    if '$orca_hessian_file' in body:
        return 'orca'

    raise HessianFormatError(
        f'could not identify the format of {path}; expected Gaussian, CFOUR, '
        f'Turbomole aoforce, ORCA .hess, or a generic Hessian file')


def read(path, fmt=None):
    """
    Read a frequency file in any supported format.

    Parameters
    ----------
    path : str
        Path to the frequency output file, or to a CFOUR directory.
    fmt : str, optional
        Force a particular reader instead of detecting the format.

    Returns
    -------
    HessianData
    """
    fmt = detect_format(path) if fmt is None else fmt

    if fmt == 'turbomole':
        from bddpy.hessian import turbomole
        return turbomole.read(path)

    from bddpy.hessian import _unimplemented
    return _unimplemented.read(path, fmt)
