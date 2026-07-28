"""
Reader for Turbomole ``aoforce`` output.

Reproduces BDD's ``getnatm_aoforce``, ``getxcoo_aoforce`` and
``getmodes_aoforce`` (``ioqc/ioqc.f90``).

Two details of the format matter and are easy to get wrong:

* ``aoforce`` prints **all** 3N modes, including the six (or five) zero
  frequency translations and rotations, and imaginary frequencies come first,
  printed as ``i`` followed by the magnitude. BDD reads all 3N and then drops
  the modes whose frequency is exactly zero, which is why the imaginary ones
  survive and appear before the real vibrations.
* The printed mode vectors are **not** mass-weighted -- the header says so
  explicitly -- so each Cartesian component is multiplied by the square root of
  its atomic mass to give true normal mode vectors.
"""

import re

import numpy as np

from bddpy import constants
from bddpy.hessian import HessianData, HessianFormatError


#: Marks the start of the geometry block.
_COORD_HEADER = 'atomic coordinates'

#: Marks the end of the geometry block.
_COORD_FOOTER = 'center of nuclear mass'

#: Marks the start of a block of (up to) six normal modes.
_MODE_HEADER = re.compile(r'^\s+mode\s+\d')


def _read_geometry(lines, path):
    """
    Parse the ``atomic coordinates`` block.

    Each row carries the Cartesian position in Bohr, the element label, the
    nuclear charge, and an isotope flag. Masses are taken from BDD's table
    using the atomic number and isotope flag, not from the file.

    Returns
    -------
    labels, numbers, coords, masses
    """
    start = None
    for index, line in enumerate(lines):
        if _COORD_HEADER in line:
            start = index + 1
            break
    if start is None:
        raise HessianFormatError(
            f'The Cartesian coordinates could not be found in: {path}')

    labels = []
    numbers = []
    isotopes = []
    coords = []

    for line in lines[start:]:
        if _COORD_FOOTER in line:
            break
        # Columns are, per the block header:
        #   x  y  z  atom  shells  charge  pseudo  isotop
        # Note that 'shells' sits between the label and the charge; reading
        # the charge as the field straight after the label picks up the shell
        # count instead (11 for carbon, which is not an element BDD knows).
        fields = line.split()
        if len(fields) < 8:
            continue
        try:
            x, y, z = (float(value) for value in fields[0:3])
        except ValueError:
            continue

        label = fields[3].capitalize()
        charge = float(fields[5])
        isotope = int(fields[7])

        labels.append(label)
        numbers.append(int(charge))
        isotopes.append(isotope)
        coords.append((x, y, z))

    if not labels:
        raise HessianFormatError(
            f'End of file reached reading the Cartesian coordinate section '
            f'in: {path}')

    numbers = np.array(numbers, dtype=int)
    masses = constants.masses_from_numbers(numbers, isotopes)

    return labels, numbers, np.array(coords, dtype=float), masses


def _parse_frequencies(line, count):
    """
    Parse a frequency row.

    Imaginary frequencies are printed as ``i`` immediately followed by the
    magnitude, e.g. ``i123.45``. BDD strips the ``i`` and keeps the magnitude,
    so an imaginary mode is indistinguishable from a real one downstream; that
    behaviour is reproduced here.
    """
    fields = line.split()[1:]          # drop the 'frequency' label
    values = []
    for field in fields[:count]:
        values.append(float(field[1:] if field.startswith('i') else field))
    return values


def _parse_symmetries(line, count):
    """Parse a symmetry-label row, which may be blank."""
    fields = line.split()[1:]          # drop the 'symmetry' label
    fields = fields[:count]
    return fields + [''] * (count - len(fields))


def _read_modes(lines, ncoo, path):
    """
    Parse every block of normal modes.

    Returns
    -------
    frequencies : numpy.ndarray, shape (ncoo,)
        In wavenumbers, before the zero-frequency modes are dropped.
    vectors : numpy.ndarray, shape (ncoo, ncoo)
        Non-mass-weighted Cartesian displacements, one mode per column.
    labels : list of str
    """
    frequencies = np.zeros(ncoo)
    vectors = np.zeros((ncoo, ncoo))
    labels = [''] * ncoo

    found = 0
    index = 0
    while index < len(lines):
        if not _MODE_HEADER.match(lines[index]):
            index += 1
            continue

        columns = [int(value) for value in lines[index].split()[1:]]
        first, last = columns[0] - 1, columns[-1]
        count = last - first

        # Walk forward to each labelled row in turn. Reading by content rather
        # than by fixed line offsets keeps this robust against the optional
        # rows (RAMAN, intensities) that aoforce prints only sometimes.
        cursor = index + 1
        row_values = []
        while cursor < len(lines):
            line = lines[cursor]

            if 'frequency' in line:
                frequencies[first:last] = _parse_frequencies(line, count)
            elif 'symmetry' in line:
                labels[first:last] = _parse_symmetries(line, count)
            elif 'reduced mass' in line or _MODE_HEADER.match(line):
                break
            else:
                # A displacement row looks like either
                #   "  1   c           x  -0.01250   0.00199 ..."   (new atom)
                # or
                #   "                  y  -0.01200  -0.06646 ..."   (continued)
                match = re.match(r'^(?:\s+\d+\s+\S+)?\s+([xyz])\s+(.*)$', line)
                if match:
                    row_values.append([float(value)
                                       for value in match.group(2).split()])

            cursor += 1

        if len(row_values) != ncoo:
            raise HessianFormatError(
                f'expected {ncoo} displacement rows in the normal mode block '
                f'starting at line {index + 1} of {path}, found '
                f'{len(row_values)}')

        vectors[:, first:last] = np.array(row_values)[:, :count]
        found += count
        index = cursor

    if found != ncoo:
        raise HessianFormatError(
            f'The normal modes could not be found in the file: {path} '
            f'(read {found} of {ncoo})')

    return frequencies, vectors, labels


def read(path):
    """
    Read a Turbomole ``aoforce`` output file.

    Returns
    -------
    bddpy.hessian.HessianData
    """
    with open(path, 'r', errors='replace') as handle:
        lines = handle.read().splitlines()

    labels, numbers, coords, masses = _read_geometry(lines, path)
    ncoo = 3 * len(numbers)

    frequencies, vectors, mode_labels = _read_modes(lines, ncoo, path)

    # Drop the zero-frequency translations and rotations. Comparing against
    # exactly zero matches BDD, and is safe because aoforce prints these as
    # literal 0.00 rather than as small numbers.
    keep = frequencies != 0.0
    frequencies = frequencies[keep]
    vectors = vectors[:, keep]
    mode_labels = [label for label, flag in zip(mode_labels, keep) if flag]

    # aoforce prints unweighted Cartesian displacements; weight them.
    vectors = vectors * np.sqrt(np.repeat(masses, 3))[:, None]

    return HessianData(
        labels=labels,
        numbers=numbers,
        coords=coords,
        masses=masses,
        frequencies=frequencies * constants.active.INVCM2EV,
        modes=vectors,
        mode_labels=mode_labels,
        source_format='turbomole',
        path=path,
    )
