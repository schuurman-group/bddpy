"""
Point group detection and standard orientation.

BDDpy detects the point group of the reference geometry and the orientation in
which to express it, rather than requiring the user to supply them. Because
Mulliken irrep labels are orientation-dependent -- the C2v labels B1 and B2
differ only in their behaviour under the two mirror planes, so they exchange
when a planar molecule is moved from the yz plane to the xz plane -- the
detected orientation is always reported, and may always be pinned explicitly.

Conventions follow PySCF (``pyscf/symm/geom.py``) so that BDDpy standalone and
BDDpy embedded in GRaCI agree:

* The origin is the nuclear charge centre.
* Axes are the principal axes of the charge-weighted second-moment tensor,
  ordered by ascending moment. For a planar molecule this puts x normal to
  the plane.
* Planar C2v molecules are oriented with x normal to the molecular plane and
  z along the symmetry axis, so the molecule lies in the yz plane.
* Planar D2h molecules are oriented with x normal to the plane and z through
  the greatest number of atoms.

Limitations
-----------

Only the eight abelian groups are represented. A molecule with higher symmetry
is reduced to its largest abelian subgroup, which is reported. Detection of a
valid abelian frame for symmetric and spherical tops relies on a search over
candidate axes; if that search fails, detection falls back to the largest
abelian group it can verify, which is always a correct if incomplete answer.
"""

import dataclasses
import itertools

import numpy as np

from bddpy import tolerances
from bddpy.symmetry import irreps as _ir


#: Operations tested during detection, excluding the identity.
_TESTED_OPERATIONS = ('C2x', 'C2y', 'C2z', 'i', 'sx', 'sy', 'sz')

#: Map from the set of operations that hold to the point group. Keys are
#: frozensets so that ordering is irrelevant.
_GROUP_FROM_OPERATIONS = {
    frozenset(('E', 'C2x', 'C2y', 'C2z', 'i', 'sx', 'sy', 'sz')): 'D2h',
    frozenset(('E', 'C2x', 'C2y', 'C2z')):                        'D2',
    frozenset(('E', 'C2z', 'i', 'sz')):                           'C2h',
    frozenset(('E', 'C2z', 'sx', 'sy')):                          'C2v',
    frozenset(('E', 'C2z')):                                      'C2',
    frozenset(('E', 'i')):                                        'Ci',
    frozenset(('E', 'sz')):                                       'Cs',
    frozenset(('E',)):                                            'C1',
}


@dataclasses.dataclass
class SymmetryFrame:
    """
    A point group together with the orientation it is expressed in.

    Attributes
    ----------
    group : str
        Canonical name of the abelian point group.
    origin : numpy.ndarray, shape (3,)
        Origin of the symmetry frame in the input coordinate frame, i.e. the
        nuclear charge centre.
    axes : numpy.ndarray, shape (3, 3)
        Rows are the x, y and z basis vectors of the symmetry frame, expressed
        in the input frame. A geometry is transformed into the symmetry frame
        by ``(coords - origin) @ axes.T``.
    operations : tuple of str
        Names of the symmetry operations that were verified to hold, in
        character-table order.
    detected_group : str
        The group actually found before reduction to an abelian subgroup. Equal
        to :attr:`group` unless the molecule is non-abelian.
    source : str
        ``'detected'`` if the frame was determined from the geometry,
        ``'user'`` if it was supplied explicitly.
    """

    group: str
    origin: np.ndarray
    axes: np.ndarray
    operations: tuple
    detected_group: str = ''
    source: str = 'detected'

    def __post_init__(self):
        self.group = _ir.canonical_group(self.group)
        self.origin = np.asarray(self.origin, dtype=float).reshape(3)
        self.axes = np.asarray(self.axes, dtype=float).reshape(3, 3)
        self.operations = tuple(self.operations)
        if not self.detected_group:
            self.detected_group = self.group

    @property
    def reduced(self):
        """Whether the molecule's full point group was reduced to an abelian one."""
        return self.detected_group != self.group

    def to_frame(self, coords):
        """
        Transform Cartesian coordinates from the input frame into the symmetry
        frame.

        Parameters
        ----------
        coords : array_like, shape (natm, 3)

        Returns
        -------
        numpy.ndarray, shape (natm, 3)
        """
        return (np.asarray(coords, dtype=float) - self.origin) @ self.axes.T

    def rotate_vectors(self, vectors):
        """
        Rotate Cartesian *vectors* (gradients, normal modes) into the symmetry
        frame. Unlike :meth:`to_frame` this applies no translation.

        Parameters
        ----------
        vectors : array_like, shape (..., 3)

        Returns
        -------
        numpy.ndarray, same shape
        """
        return np.asarray(vectors, dtype=float) @ self.axes.T

    def describe(self):
        """
        Multi-line human-readable description, for the log file.

        The orientation is always reported because irrep labels depend on it.
        """
        lines = []
        if self.reduced:
            lines.append(f'Point group          : {self.group} '
                         f'(reduced from {self.detected_group})')
        else:
            lines.append(f'Point group          : {self.group}')
        lines.append(f'Determined by        : {self.source}')
        lines.append(f'Symmetry operations  : {", ".join(self.operations)}')
        lines.append('Origin (charge centre, input frame):')
        lines.append('    {:14.8f} {:14.8f} {:14.8f}'.format(*self.origin))
        lines.append('Symmetry frame axes (rows, in the input frame):')
        for name, axis in zip('xyz', self.axes):
            lines.append('    {} {:14.8f} {:14.8f} {:14.8f}'.format(
                name, *axis))
        lines.append('Irrep labels are defined relative to these axes. '
                     'A reflection named')
        lines.append("'sx' is the plane normal to x, i.e. sigma(yz).")
        return '\n'.join(lines)


def _geometry_tolerance(natm, tol=None):
    """
    Distance tolerance for deciding whether an operation maps the molecule onto
    itself, scaled with system size as PySCF does.
    """
    base = tolerances.thresholds.symmetry_geometry if tol is None else tol
    return base / np.sqrt(1.0 + natm)


def _charge_centre(coords, numbers):
    """Nuclear charge weighted centre of the molecule."""
    weights = np.asarray(numbers, dtype=float)
    return (weights[:, None] * coords).sum(axis=0) / weights.sum()


def _principal_axes(coords, numbers):
    """
    Principal axes of the charge-weighted second-moment tensor.

    Reproduces PySCF's ``SymmSys.cartesian_tensor(1)``: the eigenvectors of
    ``sum_a (z_a / sum z) r_a r_a^T``, ordered by ascending eigenvalue. For a
    planar molecule the first axis is normal to the plane.

    Returns
    -------
    moments : numpy.ndarray, shape (3,)
    axes : numpy.ndarray, shape (3, 3)
        Rows are the axes.
    """
    weights = np.asarray(numbers, dtype=float)
    weights = weights / weights.sum()
    tensor = (weights[:, None] * coords).T @ coords
    moments, vectors = np.linalg.eigh(tensor)
    return moments, vectors.T


def _atom_classes(numbers):
    """Group atom indices by element."""
    classes = {}
    for index, number in enumerate(numbers):
        classes.setdefault(int(number), []).append(index)
    return classes


def _operation_holds(coords, classes, matrix, tol):
    """
    Whether applying ``matrix`` maps the molecule onto itself.

    Every atom must land within ``tol`` of an atom of the same element.
    """
    transformed = coords @ matrix.T
    for indices in classes.values():
        original = coords[indices]
        moved = transformed[indices]
        distances = np.linalg.norm(moved[:, None, :] - original[None, :, :],
                                   axis=-1)
        if not np.all(distances.min(axis=1) < tol):
            return False
    return True


def _verify_operations(coords, classes, tol):
    """
    Names of the operations, in the current frame, that map the molecule onto
    itself. The identity is always included.
    """
    found = ['E']
    for name in _TESTED_OPERATIONS:
        if _operation_holds(coords, classes, _ir.OPERATION_MATRICES[name], tol):
            found.append(name)
    return found


def _group_from_operations(found):
    """
    Point group implied by a verified set of operations.

    If the set is not exactly one of the eight abelian groups -- which happens
    when the frame is misaligned, so that for example only some of a group's
    operations are seen -- the largest subgroup fully contained in the set is
    returned instead. That is always a correct if possibly incomplete answer.
    """
    key = frozenset(found)
    if key in _GROUP_FROM_OPERATIONS:
        return _GROUP_FROM_OPERATIONS[key]

    best = 'C1'
    best_order = 1
    for ops, group in _GROUP_FROM_OPERATIONS.items():
        if ops <= key and len(ops) > best_order:
            best, best_order = group, len(ops)
    return best


#: The six permutations of the three axes. Sign flips need not be considered:
#: every operation of these groups is diagonal, so it commutes with an axis
#: reflection and the set of operations that hold is unchanged.
_AXIS_PERMUTATIONS = ([0, 1, 2], [0, 2, 1], [1, 0, 2],
                      [1, 2, 0], [2, 0, 1], [2, 1, 0])


def _right_handed(axes):
    """Flip the sign of the first axis if needed to make the frame right-handed."""
    if np.linalg.det(axes) < 0:
        axes = axes.copy()
        axes[0] = -axes[0]
    return axes


def _classify_frame(coords, classes, tol, axes):
    """
    Find the axis permutation of a candidate frame that exposes the largest
    point group.

    The operation names are frame-dependent: a C2 axis is only called ``C2z``
    when it happens to lie along the third axis. The principal axes are ordered
    by moment, not by symmetry, so the symmetry axis routinely lands elsewhere.
    Trying all six permutations and keeping the one whose verified operations
    form a complete group avoids mistaking, say, a C2v molecule for Cs.

    Returns
    -------
    group : str
    axes : numpy.ndarray, shape (3, 3)
    found : list of str
    """
    best = ('C1', _right_handed(axes), ['E'])
    best_order = 1

    for permutation in _AXIS_PERMUTATIONS:
        trial = _right_handed(axes[permutation])
        found = _verify_operations(coords @ trial.T, classes, tol)
        group = _group_from_operations(found)
        order = len(_ir.OPERATOR_TABLE[group])
        if order > best_order:
            best, best_order = (group, trial, found), order
            if order == 8:
                break

    return best


def _canonical_axes(group, coords, axes, classes, tol):
    """
    Reorient the axes into the canonical setting for a group.

    Follows PySCF: the unique C2 axis becomes z, the unique mirror normal
    becomes z for Cs, and planar molecules are placed with x normal to the
    molecular plane.
    """
    def rotated(candidate):
        return coords @ candidate.T

    if group in ('D2h', 'D2'):
        if group == 'D2h':
            axes = _adjust_planar_d2h(rotated(axes), axes, tol)
        axes = _alias_axes(axes, np.eye(3))

    elif group in ('C2h', 'C2v', 'C2'):
        # Put the C2 axis on z.
        for permutation in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            trial = axes[permutation]
            if _operation_holds(rotated(trial), classes,
                                _ir.OPERATION_MATRICES['C2z'], tol):
                axes = trial
                break
        if group == 'C2v':
            axes = _adjust_planar_c2v(rotated(axes), axes, tol)

    elif group == 'Cs':
        # Put the mirror normal on z.
        for permutation in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            trial = axes[permutation]
            if _operation_holds(rotated(trial), classes,
                                _ir.OPERATION_MATRICES['sz'], tol):
                axes = trial
                break

    elif group == 'C1':
        axes = np.eye(3)

    return axes


def _alias_axes(axes, reference):
    """
    Permute axes to lie as close as possible to a reference frame, preserving
    right-handedness. Reproduces PySCF's ``alias_axes``.
    """
    overlap = np.abs(axes @ reference.T)
    order = []
    used = set()
    for column in range(3):
        candidates = np.argsort(-overlap[:, column])
        for candidate in candidates:
            if candidate not in used:
                order.append(int(candidate))
                used.add(int(candidate))
                break
    new_axes = axes[order]
    if np.linalg.det(new_axes) < 0:
        new_axes = axes[[order[1], order[0], order[2]]]
    return new_axes


def _adjust_planar_c2v(coords, axes, tol):
    """
    Place a planar C2v molecule in the yz plane, with x normal to it and z the
    symmetry axis. Reproduces PySCF's ``_adjust_planar_c2v``.
    """
    if np.all(np.abs(coords[:, 1]) < tol):
        # All atoms lie in the xz plane; rotate so they lie in yz instead.
        return np.array([-axes[1], axes[0], axes[2]])
    return axes


def _adjust_planar_d2h(coords, axes, tol):
    """
    Place a planar D2h molecule with x normal to the plane and z through the
    greatest number of atoms. Reproduces PySCF's ``_adjust_planar_d2h``.
    """
    on_x = np.count_nonzero(np.abs(coords[:, 0]) > tol)
    on_y = np.count_nonzero(np.abs(coords[:, 1]) > tol)
    on_z = np.count_nonzero(np.abs(coords[:, 2]) > tol)

    if on_z == 0:                      # atoms in the xy plane
        if on_x >= on_y:
            return np.array([-axes[2], axes[1], axes[0]])
        return np.array([axes[2], axes[0], axes[1]])
    if on_y == 0:                      # atoms in the xz plane
        if on_x >= on_z:
            return np.array([-axes[1], axes[0], axes[2]])
        return np.array([axes[1], axes[2], axes[0]])
    if on_x == 0:                      # atoms in the yz plane
        if on_y < on_z:
            return np.array([axes[0], -axes[2], axes[1]])
    return axes


def _degenerate(moments, tol):
    """Whether any two principal moments are degenerate."""
    ordered = np.sort(moments)
    return bool(np.any(np.diff(ordered) < tol * max(1.0, np.abs(ordered).max())))


def _candidate_axes(coords, tol):
    """
    Candidate symmetry axes for a molecule whose principal axes are degenerate.

    For symmetric and spherical tops the principal axes are not uniquely
    determined, so a C2 axis need not lie along any of them. Candidates are
    taken from atom positions, midpoints of atom pairs, and normals to pairs of
    those, which between them capture the C2 axes of the common cases.
    """
    vectors = []

    for position in coords:
        norm = np.linalg.norm(position)
        if norm > tol:
            vectors.append(position / norm)

    for a, b in itertools.combinations(range(len(coords)), 2):
        # Midpoints catch axes passing between a pair of atoms.
        midpoint = 0.5 * (coords[a] + coords[b])
        norm = np.linalg.norm(midpoint)
        if norm > tol:
            vectors.append(midpoint / norm)

        # Differences catch mirror-plane normals, which bisect a pair of
        # symmetry-equivalent atoms and generally lie along no atom position.
        difference = coords[a] - coords[b]
        norm = np.linalg.norm(difference)
        if norm > tol:
            vectors.append(difference / norm)

    unique = []
    for vector in vectors:
        if not any(abs(abs(vector @ other) - 1.0) < 1e-6 for other in unique):
            unique.append(vector)

    # Normals to pairs of candidates catch axes through bond midpoints.
    normals = []
    for a, b in itertools.combinations(range(len(unique)), 2):
        cross = np.cross(unique[a], unique[b])
        norm = np.linalg.norm(cross)
        if norm > 1e-6:
            candidate = cross / norm
            if not any(abs(abs(candidate @ other) - 1.0) < 1e-6
                       for other in unique + normals):
                normals.append(candidate)

    return unique + normals


def _frame_from_z(zaxis, coords, tol):
    """Build a right-handed frame with a given z axis, x chosen sensibly."""
    zaxis = zaxis / np.linalg.norm(zaxis)
    for trial in np.eye(3):
        xaxis = trial - (trial @ zaxis) * zaxis
        if np.linalg.norm(xaxis) > 1e-3:
            xaxis = xaxis / np.linalg.norm(xaxis)
            break
    yaxis = np.cross(zaxis, xaxis)
    return np.array([xaxis, yaxis, zaxis])


def _search_degenerate_frame(coords, classes, tol):
    """
    Find an abelian frame for a molecule with degenerate principal moments.

    When two or more principal moments coincide the corresponding axes are not
    determined by the moments at all, so a symmetry axis can point anywhere in
    the degenerate subspace. Candidate axes are therefore drawn from the
    geometry itself and each resulting frame is classified.

    Returns
    -------
    tuple or None
        ``(group, axes, found)`` for the best frame, or ``None`` if nothing
        better than C1 was found.
    """
    candidates = _candidate_axes(coords, tol)

    best = None
    best_order = 1

    for primary in candidates:
        axes = _frame_from_z(primary, coords, tol)
        group, trial_axes, found = _classify_frame(coords, classes, tol, axes)
        order = len(_ir.OPERATOR_TABLE[group])
        if order > best_order:
            best, best_order = (group, trial_axes, found), order
            if order == 8:
                return best

        # A second axis perpendicular to the first fixes the remaining
        # rotational freedom about it.
        for secondary in candidates:
            projected = secondary - (secondary @ axes[2]) * axes[2]
            norm = np.linalg.norm(projected)
            if norm < 1e-3:
                continue
            xaxis = projected / norm
            trial = _right_handed(
                np.array([xaxis, np.cross(axes[2], xaxis), axes[2]]))
            group, trial_axes, found = _classify_frame(
                coords, classes, tol, trial)
            order = len(_ir.OPERATOR_TABLE[group])
            if order > best_order:
                best, best_order = (group, trial_axes, found), order
                if order == 8:
                    return best

    return best


def detect(coords, numbers, tol=None):
    """
    Detect the point group and standard orientation of a molecule.

    Parameters
    ----------
    coords : array_like, shape (natm, 3)
        Cartesian coordinates. Units are immaterial provided ``tol`` is
        consistent with them; the default tolerance assumes Angstrom.
    numbers : array_like of int, shape (natm,)
        Atomic numbers. Used both to weight the charge centre and to decide
        which atoms may be interchanged.
    tol : float, optional
        Distance tolerance for deciding that an operation maps the molecule
        onto itself. Defaults to
        :attr:`bddpy.tolerances.Thresholds.symmetry_geometry`, scaled by
        ``1/sqrt(1 + natm)``.

    Returns
    -------
    SymmetryFrame
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    numbers = np.asarray(numbers, dtype=int).reshape(-1)
    if len(coords) != len(numbers):
        raise ValueError('coords and numbers describe different numbers of atoms')

    natm = len(coords)
    tol = _geometry_tolerance(natm, tol)

    origin = _charge_centre(coords, numbers)
    centred = coords - origin
    classes = _atom_classes(numbers)

    moments, axes = _principal_axes(centred, numbers)

    # For a molecule with distinct principal moments every symmetry axis is a
    # principal axis, so permuting the principal frame is enough.
    group, axes, found = _classify_frame(centred, classes, tol, axes)

    # Degenerate moments leave the axes underdetermined, so a symmetry axis may
    # not lie along any of them. Search the geometry for a better frame.
    if _degenerate(moments, tol) and len(found) < 8:
        better = _search_degenerate_frame(centred, classes, tol)
        if better is not None:
            candidate_group, candidate_axes, candidate_found = better
            if (len(_ir.OPERATOR_TABLE[candidate_group])
                    > len(_ir.OPERATOR_TABLE[group])):
                group, axes, found = candidate_group, candidate_axes, candidate_found

    # Reorient into the canonical setting for the group, then re-verify, since
    # the operation names are frame-dependent.
    axes = _right_handed(_canonical_axes(group, centred, axes, classes, tol))
    found = _verify_operations(centred @ axes.T, classes, tol)
    group = _group_from_operations(found)

    return SymmetryFrame(
        group=group,
        origin=origin,
        axes=axes,
        operations=tuple(op for op in _ir.OPERATOR_TABLE[group] if op in found),
        detected_group=group,
        source='detected',
    )


def frame_from_axes(group, axes, origin=None):
    """
    Build a :class:`SymmetryFrame` from an explicitly specified group and
    orientation, bypassing detection.

    This is the escape hatch for standalone use: when irrep labels come from
    elsewhere -- a ``$state_sym`` block written against another program's
    output, say -- the orientation those labels refer to can be stated rather
    than inferred.

    Parameters
    ----------
    group : str
        One of the eight supported abelian point groups.
    axes : array_like, shape (3, 3)
        Rows are the x, y and z basis vectors in the input frame. Must be
        orthonormal and right-handed.
    origin : array_like, shape (3,), optional
        Defaults to the coordinate origin.

    Returns
    -------
    SymmetryFrame
    """
    group = _ir.canonical_group(group)
    axes = np.asarray(axes, dtype=float).reshape(3, 3)

    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8):
        raise ValueError('axes must be orthonormal')
    if np.linalg.det(axes) < 0:
        raise ValueError('axes must be right-handed')

    return SymmetryFrame(
        group=group,
        origin=np.zeros(3) if origin is None else origin,
        axes=axes,
        operations=_ir.OPERATOR_TABLE[group],
        detected_group=group,
        source='user',
    )


def frame_for_group(group, coords, numbers, tol=None):
    """
    Build a symmetry frame for a specific requested point group.

    Used when the user pins the group rather than accepting the detected one,
    most often to treat a molecule in a lower symmetry than it actually has.

    Requesting a subgroup is not simply a matter of relabelling: the operation
    names are frame-dependent, so the detected orientation is generally not a
    valid setting for the subgroup. A C2v molecule detected with its mirrors as
    ``sx`` and ``sy`` has no ``sz``, which is the operation Cs is defined by,
    so the axes must be permuted until one of the mirrors becomes ``sz``.

    Parameters
    ----------
    group : str
        Requested point group. Non-abelian groups are reduced to their largest
        abelian subgroup.
    coords : array_like, shape (natm, 3)
    numbers : array_like of int, shape (natm,)
    tol : float, optional

    Returns
    -------
    SymmetryFrame

    Raises
    ------
    ValueError
        If the requested group is not a subgroup of the molecule's actual
        symmetry, in which case honouring the request would mean claiming
        operations that do not hold.
    """
    requested = _ir.abelian_subgroup(group)
    detected = detect(coords, numbers, tol)

    if requested == detected.group:
        return detected

    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    numbers = np.asarray(numbers, dtype=int).reshape(-1)
    geom_tol = _geometry_tolerance(len(coords), tol)

    centred = coords - detected.origin
    classes = _atom_classes(numbers)
    required = set(_ir.OPERATOR_TABLE[requested])

    for permutation in _AXIS_PERMUTATIONS:
        axes = _right_handed(detected.axes[permutation])
        found = set(_verify_operations(centred @ axes.T, classes, geom_tol))
        if required <= found:
            return SymmetryFrame(
                group=requested,
                origin=detected.origin,
                axes=axes,
                operations=_ir.OPERATOR_TABLE[requested],
                detected_group=detected.group,
                source='user',
            )

    raise ValueError(
        f'point group {group} was requested, but it is not a subgroup of '
        f'{detected.group}, which is the symmetry of this geometry; no '
        f'orientation exists in which all of its operations hold')


def verify_frame(frame, coords, numbers, tol=None):
    """
    Check that every operation of a frame's group really does hold for a
    geometry.

    Used to validate a user-supplied frame, where an incorrect orientation
    would otherwise silently change which coupling coefficients are allowed.

    Returns
    -------
    list of str
        Names of the group's operations that do *not* hold. Empty if the frame
        is consistent with the geometry.
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    numbers = np.asarray(numbers, dtype=int).reshape(-1)
    tol = _geometry_tolerance(len(coords), tol)

    classes = _atom_classes(numbers)
    rotated = frame.to_frame(coords)

    return [op for op in _ir.OPERATOR_TABLE[frame.group]
            if op != 'E'
            and not _operation_holds(rotated, classes,
                                     _ir.OPERATION_MATRICES[op], tol)]
