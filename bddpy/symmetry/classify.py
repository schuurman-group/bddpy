"""
Assignment of normal modes and electronic states to irreducible
representations.

Mode symmetries are determined from the geometry rather than being supplied by
the user. The procedure falls directly out of the bit-string encoding: apply
each operation of the group to a normal mode, read off the +-1 character under
each operation, and match the resulting character row against the character
table. The index of the matching row *is* the irrep's bit string, so no
separate representation needs reconciling.

Electronic state symmetries cannot be derived from the geometry. They come
either from the quantum chemistry program -- from PySCF via GRaCI, already in
this encoding -- or from user-supplied labels, which are interpreted relative
to the symmetry frame and cross-checked against it.
"""

import dataclasses

import numpy as np

from bddpy import tolerances
from bddpy.symmetry import irreps as _ir
from bddpy.symmetry import detect as _detect


class SymmetryAssignmentError(ValueError):
    """Raised when a normal mode cannot be assigned to an irrep."""


@dataclasses.dataclass
class ModeAssignment:
    """
    Result of assigning normal modes to irreps.

    Attributes
    ----------
    irreps : numpy.ndarray of int, shape (nmodes,)
        Bit-string irrep id of each mode.
    characters : numpy.ndarray, shape (nmodes, nops)
        The computed characters, before rounding. Deviations from +-1 indicate
        modes that are not symmetry-adapted.
    deviations : numpy.ndarray, shape (nmodes,)
        Largest deviation of any character from the nearest of +-1, per mode.
    symmetrised : numpy.ndarray of bool, shape (nmodes,)
        Whether the mode had to be symmetry-adapted within a degenerate
        frequency block before it could be assigned.
    modes : numpy.ndarray, shape (nmodes, natm, 3)
        The normal modes actually assigned. Identical to the input unless
        symmetry adaptation was applied.
    """

    irreps: np.ndarray
    characters: np.ndarray
    deviations: np.ndarray
    symmetrised: np.ndarray
    modes: np.ndarray

    def labels(self, group):
        """Mulliken labels of the assigned irreps."""
        return _ir.irrep_labels(group, self.irreps)

    def counts(self, group):
        """Number of modes in each irrep, keyed by label."""
        result = {}
        for label in _ir.IRREP_LABELS[_ir.canonical_group(group)]:
            result[label] = 0
        for label in self.labels(group):
            result[label] += 1
        return result

    def describe(self, group, frequencies=None):
        """Multi-line human-readable summary, for the log file."""
        labels = self.labels(group)
        lines = ['Normal mode symmetries:']
        header = '    mode    symmetry'
        if frequencies is not None:
            header += '   frequency'
        header += '    max |character| deviation'
        lines.append(header)
        for index, label in enumerate(labels):
            row = f'    {index + 1:4d}    {label:>8s}'
            if frequencies is not None:
                row += f'   {frequencies[index]:9.4f}'
            row += f'    {self.deviations[index]:10.2e}'
            if self.symmetrised[index]:
                row += '  (symmetry adapted)'
            lines.append(row)

        counts = self.counts(group)
        summary = ', '.join(f'{n} {lbl}' for lbl, n in counts.items() if n)
        lines.append(f'    total: {summary}')
        return '\n'.join(lines)


def _atom_permutation(coords, numbers, matrix, tol):
    """
    How a symmetry operation permutes the atoms.

    Returns
    -------
    numpy.ndarray of int, shape (natm,)
        ``perm[a]`` is the atom that atom ``a`` is carried onto.

    Raises
    ------
    SymmetryAssignmentError
        If the operation does not map the molecule onto itself.
    """
    transformed = coords @ matrix.T
    distances = np.linalg.norm(
        transformed[:, None, :] - coords[None, :, :], axis=-1)

    # Forbid matching atoms of different elements.
    different = numbers[:, None] != numbers[None, :]
    distances = np.where(different, np.inf, distances)

    permutation = np.argmin(distances, axis=1)
    if not np.all(distances[np.arange(len(coords)), permutation] < tol):
        raise SymmetryAssignmentError(
            'symmetry operation does not map the molecule onto itself; '
            'the geometry and the symmetry frame are inconsistent')
    if len(np.unique(permutation)) != len(permutation):
        raise SymmetryAssignmentError(
            'symmetry operation does not permute the atoms one-to-one')

    return permutation


def _transform_modes(modes, matrix, permutation):
    """
    Apply a symmetry operation to a set of normal modes.

    The operation rotates each atomic displacement vector and moves it to the
    atom that the operation carries its atom onto.

    Parameters
    ----------
    modes : numpy.ndarray, shape (nmodes, natm, 3)
    matrix : numpy.ndarray, shape (3, 3)
    permutation : numpy.ndarray of int, shape (natm,)

    Returns
    -------
    numpy.ndarray, shape (nmodes, natm, 3)
    """
    rotated = modes @ matrix.T
    transformed = np.empty_like(rotated)
    transformed[:, permutation, :] = rotated
    return transformed


def _degenerate_blocks(frequencies, tol=1e-4):
    """
    Group mode indices by (near-)degenerate frequency.

    Yields
    ------
    list of int
        Indices of the modes in each block, in ascending order.
    """
    order = np.argsort(frequencies)
    block = [int(order[0])]
    for previous, current in zip(order[:-1], order[1:]):
        if abs(frequencies[current] - frequencies[previous]) <= tol:
            block.append(int(current))
        else:
            yield block
            block = [int(current)]
    yield block


def _symmetrise_block(modes, block, operation_data):
    """
    Symmetry-adapt a degenerate block of normal modes.

    Modes obtained by diagonalising a Hessian are only determined up to an
    arbitrary rotation within a degenerate frequency block, so for a molecule
    whose full point group is non-abelian the modes handed to us need not
    transform as irreps of the abelian subgroup. Because the operations of an
    abelian group commute and each squares to the identity, their
    representation matrices within the block can be simultaneously
    diagonalised, which produces a symmetry-adapted basis.

    Returns
    -------
    numpy.ndarray, shape (len(block), natm, 3)
        The symmetry-adapted modes, or the originals if the block is
        one-dimensional.
    """
    subset = modes[block]
    if len(block) == 1:
        return subset

    flat = subset.reshape(len(block), -1)
    # Orthonormalise so that representation matrices are orthogonal.
    basis, _ = np.linalg.qr(flat.T)
    basis = basis.T

    # Simultaneously diagonalise the representation matrices by diagonalising
    # a generic real combination of them; distinct eigenvalues then separate
    # the irreps. Weights are fixed, not random, so results are reproducible.
    combined = np.zeros((len(block), len(block)))
    for index, (matrix, permutation) in enumerate(operation_data):
        transformed = _transform_modes(
            basis.reshape(len(block), -1, 3), matrix, permutation)
        rep = basis @ transformed.reshape(len(block), -1).T
        combined = combined + (index + 1.7) * 0.5 * (rep + rep.T)

    _, vectors = np.linalg.eigh(combined)
    adapted = vectors.T @ basis
    return adapted.reshape(len(block), *modes.shape[1:])


def classify_modes(frame, coords, numbers, modes, frequencies=None,
                   tol=None, symmetrise=True):
    """
    Assign normal modes to irreps of a point group.

    Parameters
    ----------
    frame : bddpy.symmetry.detect.SymmetryFrame
        The point group and the orientation it is expressed in.
    coords : array_like, shape (natm, 3)
        Reference geometry, in the *input* frame. It is transformed into the
        symmetry frame internally.
    numbers : array_like of int, shape (natm,)
        Atomic numbers.
    modes : array_like, shape (nmodes, natm, 3)
        Cartesian normal mode displacement vectors, in the input frame.
    frequencies : array_like, shape (nmodes,), optional
        Required only when ``symmetrise`` is True, to identify degenerate
        blocks.
    tol : float, optional
        Geometry tolerance for the atom permutations. Defaults to the value in
        :mod:`bddpy.tolerances`.
    symmetrise : bool, optional
        Whether to symmetry-adapt degenerate frequency blocks whose modes do
        not already transform as irreps. Only has an effect for molecules whose
        full point group is non-abelian.

    Returns
    -------
    ModeAssignment

    Raises
    ------
    SymmetryAssignmentError
        If a mode's characters are too far from +-1 to be assigned. This is
        deliberately an error rather than a silent rounding: a wrong irrep
        changes which coupling coefficients are allowed, and would otherwise
        produce a plausible-looking but incorrect Hamiltonian.
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    numbers = np.asarray(numbers, dtype=int).reshape(-1)
    modes = np.asarray(modes, dtype=float)
    if modes.ndim != 3 or modes.shape[1:] != coords.shape:
        raise ValueError(
            f'modes must have shape (nmodes, {coords.shape[0]}, 3), '
            f'got {modes.shape}')

    geom_tol = _detect._geometry_tolerance(len(coords), tol)
    char_tol = tolerances.thresholds.symmetry_character

    # Work in the symmetry frame throughout.
    local_coords = frame.to_frame(coords)
    local_modes = frame.rotate_vectors(modes)

    group_operations = _ir.OPERATOR_TABLE[frame.group]
    operation_data = []
    for name in group_operations:
        matrix = _ir.OPERATION_MATRICES[name]
        permutation = _atom_permutation(local_coords, numbers, matrix, geom_tol)
        operation_data.append((matrix, permutation))

    nmodes = len(local_modes)
    symmetrised = np.zeros(nmodes, dtype=bool)

    def characters_of(subset):
        """Character of each mode in ``subset`` under every group operation."""
        norms = np.einsum('mai,mai->m', subset, subset)
        rows = np.empty((len(subset), len(operation_data)))
        for column, (matrix, permutation) in enumerate(operation_data):
            transformed = _transform_modes(subset, matrix, permutation)
            rows[:, column] = np.einsum('mai,mai->m', transformed, subset) / norms
        return rows

    rows = characters_of(local_modes)

    # Modes of a molecule whose full point group is non-abelian may arrive as
    # arbitrary mixtures within a degenerate block. Adapt those blocks.
    if symmetrise and frequencies is not None:
        deviation = np.abs(np.abs(rows) - 1.0).max(axis=1)
        if np.any(deviation > char_tol):
            frequencies = np.asarray(frequencies, dtype=float)
            for block in _degenerate_blocks(frequencies):
                if len(block) > 1 and np.any(deviation[block] > char_tol):
                    local_modes[block] = _symmetrise_block(
                        local_modes, block, operation_data)
                    symmetrised[block] = True
            rows = characters_of(local_modes)

    deviations = np.abs(np.abs(rows) - 1.0).max(axis=1)
    bad = np.nonzero(deviations > char_tol)[0]
    if bad.size:
        detail = ', '.join(
            f'mode {int(i) + 1} (deviation {deviations[i]:.2e})' for i in bad)
        raise SymmetryAssignmentError(
            f'cannot assign {bad.size} normal mode(s) to an irrep of '
            f'{frame.group}: {detail}. The characters are not close enough to '
            f'+-1, which usually means the modes are an arbitrary mixture '
            f'within a degenerate block, or that the geometry and the normal '
            f'modes are not in the same frame.')

    signs = np.where(rows >= 0.0, 1, -1)
    table = _ir.CHARACTER_TABLE[frame.group]

    irreps = np.empty(nmodes, dtype=int)
    for index, row in enumerate(signs):
        matches = np.nonzero((table == row).all(axis=1))[0]
        if matches.size != 1:
            raise SymmetryAssignmentError(
                f'character row {row.tolist()} of mode {index + 1} does not '
                f'match any irrep of {frame.group}')
        irreps[index] = int(matches[0])

    # Return the modes in the input frame, undoing the rotation applied above,
    # so that callers see modes consistent with their own geometry.
    output_modes = local_modes @ frame.axes

    return ModeAssignment(
        irreps=irreps,
        characters=rows,
        deviations=deviations,
        symmetrised=symmetrised,
        modes=output_modes,
    )


def state_irreps(group, labels):
    """
    Bit-string irreps for electronic states given Mulliken labels.

    Parameters
    ----------
    group : str
    labels : sequence of str
        One label per state, in any accepted spelling.

    Returns
    -------
    numpy.ndarray of int, shape (nstates,)
    """
    return _ir.irrep_ids(group, labels)


def check_state_irreps(frame, irreps, source):
    """
    Sanity-check electronic state irreps against a symmetry frame.

    This catches the failure mode that automatic mode classification
    introduces: mode irreps determined in BDDpy's detected frame combined with
    state irreps written against a differently oriented calculation. The XOR
    test would then run cleanly and produce a wrong set of allowed
    coefficients with no error raised.

    A full check is not possible from irreps alone, but two things are
    verifiable, and both are cheap.

    Parameters
    ----------
    frame : bddpy.symmetry.detect.SymmetryFrame
    irreps : array_like of int
    source : str
        Where the irreps came from, used in messages. ``'user'`` for labels
        read from an input file, ``'graci'`` when supplied by GRaCI.

    Returns
    -------
    list of str
        Warnings. Empty if nothing suspect was found.
    """
    irreps = np.asarray(irreps, dtype=int)
    nirr = _ir.nirrep(frame.group)
    messages = []

    out_of_range = irreps[(irreps < 0) | (irreps >= nirr)]
    if out_of_range.size:
        raise _ir.UnknownIrrepError(
            f'state irrep id(s) {sorted(set(out_of_range.tolist()))} are out '
            f'of range for {frame.group} (valid ids 0..{nirr - 1})')

    if source == 'user' and frame.source == 'detected' and frame.group != 'C1':
        messages.append(
            f'Electronic state symmetries were supplied by the user, but the '
            f'{frame.group} symmetry frame was determined automatically. '
            f'Mulliken labels depend on orientation, so confirm that the '
            f'labels refer to the axes reported above; if not, pin the frame '
            f'explicitly.')

    return messages
