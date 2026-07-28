"""
Reader for GRaCI text output.

Reproduces BDD's ``parse_gracifiles`` and ``get_ngeom_graci``
(``kdc/kdc.f90:1155``): each ``DFT/MRCI(2) computation`` section carries a
Cartesian geometry and, for the displaced geometries, a diabatic potential
matrix.

This path exists for compatibility with existing output files, and is what the
regression suite uses so that BDDpy and the Fortran see byte-identical inputs.
It is **not** the path GRaCI should use once integrated: the printed matrices
carry only six decimal places, roughly 1.4e-5 eV of quantisation noise, whereas
the arrays available in memory are full double precision.
"""

import re

import numpy as np

from bddpy import constants, tolerances
from bddpy.data import DiabaticData


#: Start of a computation section. The label follows an ``=``.
_SECTION = 'DFT/MRCI(2) computation'

#: Start of the geometry block within a section.
_GEOMETRY = 'Cartesian Coordinates'

#: Start of the diabatic potential block within a section.
_DIABPOT = 'Diabatic potential matrix elements'

#: Identifies a file as GRaCI output.
_BANNER = 'GRaCI'

#: Identifies a file as blockdiag output.
_BLOCKDIAG_BANNER = 'B L O C K D I A G'


class GraciOutputError(ValueError):
    """Raised for malformed or unrecognised GRaCI output."""


def detect_program(path):
    """
    Identify which program produced an output file.

    Reproduces BDD's ``get_iprog``.

    Returns
    -------
    str
        ``'graci'`` or ``'blockdiag'``.
    """
    with open(path, 'r', errors='replace') as handle:
        for line in handle:
            if _BLOCKDIAG_BANNER in line:
                return 'blockdiag'
            if _BANNER in line:
                return 'graci'

    raise GraciOutputError(f'BDD program type not recognised for {path}')


def _section_label(line):
    """The label of a computation section header, or None."""
    position = line.find('=')
    if position < 0:
        return None
    return line[position + 1:].strip().rstrip('*').strip()


def _read_geometry(lines, index, natm):
    """
    Read the Cartesian geometry following a section header.

    Returns
    -------
    coords : numpy.ndarray, shape (natm, 3)
        In Angstrom, as GRaCI prints them.
    index : int
        Index of the line after the geometry.
    """
    while index < len(lines) and _GEOMETRY not in lines[index]:
        if _SECTION in lines[index]:
            return None, index
        index += 1
    if index >= len(lines):
        return None, index

    index += 2                                  # header and underline
    coords = []
    for _ in range(natm):
        fields = lines[index].split()
        coords.append([float(value) for value in fields[1:4]])
        index += 1

    return np.array(coords), index


def _read_diabpot(lines, index, nsta):
    """
    Read a diabatic potential matrix.

    Only the upper triangle is printed, as ``i j value``; the matrix is
    symmetrised on read.

    Returns
    -------
    matrix : numpy.ndarray, shape (nsta, nsta)
    index : int
    """
    while index < len(lines) and _DIABPOT not in lines[index]:
        if _SECTION in lines[index]:
            return None, index
        index += 1
    if index >= len(lines):
        return None, index

    # The block is laid out as
    #     Diabatic potential matrix elements
    #     ----------------------------------
    #     A block
    #     ----------------------------------
    #        1    1     -39.670003
    # so the data starts four lines after the header. C1 symmetry is assumed,
    # as in BDD: a single block covering every state.
    index += 4
    matrix = np.zeros((nsta, nsta))
    for row in range(nsta):
        for column in range(row, nsta):
            fields = lines[index].split()
            value = float(fields[2])
            matrix[row, column] = value
            matrix[column, row] = value
            index += 1

    return matrix, index


def read(path, system, nsta, label_stem='', removed=(), reference_coords=None):
    """
    Read one GRaCI output file.

    Parameters
    ----------
    path : str
    system : bddpy.system.System
        Supplies the reference geometry and the Cartesian-to-normal-mode
        transformation.
    nsta : int
        Number of electronic states.
    label_stem : str, optional
        Only sections whose label starts with this stem are used. Empty means
        every section.
    removed : sequence of int, optional
        One-based indices of displaced geometries to exclude from the fit.
        Numbering counts only displaced geometries, so the reference geometry
        is not numbered -- matching BDD, where the counter is incremented after
        the Q0 test.
    reference_coords : array_like, optional
        Reference geometry in Angstrom. Defaults to the system's.

    Returns
    -------
    bddpy.data.DiabaticData
    """
    with open(path, 'r', errors='replace') as handle:
        lines = handle.read().splitlines()

    natm = system.natm
    if reference_coords is None:
        reference_coords = system.coords_angstrom
    reference_coords = np.asarray(reference_coords, dtype=float)

    removed = set(removed)
    q0_threshold = tolerances.thresholds.q0_identification

    qvecs = []
    matrices = []
    origins = []

    displaced = 0        # counts displaced geometries only, as BDD does
    index = 0

    while index < len(lines):
        if _SECTION not in lines[index]:
            index += 1
            continue

        label = _section_label(lines[index])
        if label_stem and not (label or '').startswith(label_stem):
            index += 1
            continue

        coords, index = _read_geometry(lines, index + 1, natm)
        if coords is None:
            continue

        q = system.coonm @ (coords - reference_coords).reshape(-1)

        # The reference geometry carries no diabatic potential and is not
        # numbered. Skipping it before incrementing the counter is what makes
        # the 'rm' indices in a set file line up.
        if np.sqrt(q @ q) < q0_threshold:
            continue

        displaced += 1
        if displaced in removed:
            continue

        matrix, index = _read_diabpot(lines, index, nsta)
        if matrix is None:
            raise GraciOutputError(
                f'no diabatic potential matrix found for displaced geometry '
                f'{displaced} in {path}')

        qvecs.append(q)
        matrices.append(matrix)
        origins.append(f'{path}:{displaced}')

    if not qvecs:
        raise GraciOutputError(
            f'no displaced geometries with diabatic potentials found in {path}')

    # An index naming no point is a mistake in the deck, and must not pass
    # quietly. BDD does not check this: get_ngeom_graci subtracts the number of
    # rm entries from the geometry count unconditionally, while skip_geom only
    # skips indices that actually match, so an unmatched index under-allocates
    # diabpot and qvec and the parser then writes past the end of both. That
    # run completes with status 0 and produces silently corrupted data.
    unmatched = sorted(index for index in removed if index > displaced)
    if unmatched:
        raise GraciOutputError(
            f'{path} has {displaced} displaced geometries, but point '
            f'deletion was requested for index/indices '
            f'{", ".join(str(value) for value in unmatched)}. Point indices '
            f'are one-based and count only displaced geometries; see '
            f'docs/set_files.md.')

    return DiabaticData(
        qvec=np.array(qvecs).T,
        diabpot=np.stack(matrices, axis=-1),
        origin=origins,
    )


def read_many(paths, system, nsta, label_stem='', removed=None):
    """
    Read several GRaCI output files and concatenate the result.

    Parameters
    ----------
    paths : sequence of str
    removed : dict, optional
        Mapping from a file's position in ``paths`` to the one-based indices of
        the displaced geometries to exclude.

    Returns
    -------
    bddpy.data.DiabaticData
    """
    removed = removed or {}
    parts = [read(path, system, nsta, label_stem=label_stem,
                  removed=removed.get(index, ()))
             for index, path in enumerate(paths)]
    return DiabaticData.concatenate(parts)
