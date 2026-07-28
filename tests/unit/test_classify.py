"""
Tests of normal mode symmetry classification.

Assignments are checked against motions whose irreps are known analytically:
the three Cartesian translations, which transform as the coordinates
themselves, and hand-constructed symmetry-adapted vibrations.
"""

import numpy as np
import pytest

from bddpy import tolerances
from bddpy.symmetry import classify, detect, irreps as ir


def _translations(natm):
    """The three rigid translations, as (3, natm, 3) displacement vectors."""
    modes = np.zeros((3, natm, 3))
    for axis in range(3):
        modes[axis, :, axis] = 1.0
    return modes


def test_translations_transform_as_the_coordinates(molecule):
    """
    A rigid translation along an axis must be assigned the irrep that the
    corresponding coordinate spans. This ties the classification directly to
    the character table with no free choices.
    """
    name, coords, numbers, _ = molecule
    frame = detect.detect(coords, numbers)

    natm = len(coords)
    # Build the translations in the symmetry frame, then express them in the
    # input frame, which is what classify_modes expects.
    local = _translations(natm)
    modes = local @ frame.axes

    assignment = classify.classify_modes(
        frame, coords, numbers, modes,
        frequencies=np.array([1.0, 2.0, 3.0]), symmetrise=False)

    table = ir.CHARACTER_TABLE[frame.group]
    matrices = ir.operation_matrices(frame.group)
    for axis in range(3):
        expected_row = np.array(
            [int(round(matrix[axis, axis])) for matrix in matrices])
        expected = int(np.nonzero((table == expected_row).all(axis=1))[0][0])
        assert assignment.irreps[axis] == expected, (
            f'{name}: translation along {"xyz"[axis]}')


def test_water_vibrational_assignments(water):
    """
    Water has 3N-6 = 3 vibrations: two a1 and one b2 in the standard yz-plane
    orientation. Symmetry-adapted displacement patterns are constructed
    directly so the expected labels are unambiguous.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)

    # In the symmetry frame the molecule lies in yz with the C2 along z.
    symmetric_stretch = np.array([[0.0,  0.0, -0.2],
                                  [0.0,  0.5,  0.4],
                                  [0.0, -0.5,  0.4]])
    bend = np.array([[0.0,  0.0,  0.3],
                     [0.0,  0.4, -0.3],
                     [0.0, -0.4, -0.3]])
    antisymmetric_stretch = np.array([[0.0,  0.2,  0.0],
                                      [0.0, -0.5,  0.4],
                                      [0.0, -0.5, -0.4]])

    local = np.array([symmetric_stretch, bend, antisymmetric_stretch])
    modes = local @ frame.axes

    assignment = classify.classify_modes(
        frame, coords, numbers, modes,
        frequencies=np.array([3657.0, 1595.0, 3756.0]), symmetrise=False)

    assert assignment.labels(frame.group) == ['A1', 'A1', 'B2']
    np.testing.assert_allclose(assignment.deviations, 0.0, atol=1e-12)


def test_out_of_plane_antisymmetric_motion_is_a2(water):
    """
    The out-of-plane motion in which the two hydrogens move oppositely along
    the normal to the molecular plane is a2, not b1. b1 is the out-of-plane
    *translation*, which the translation test covers.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)

    local = np.array([[[0.0, 0.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [-1.0, 0.0, 0.0]]])
    modes = local @ frame.axes

    assignment = classify.classify_modes(
        frame, coords, numbers, modes, frequencies=np.array([1.0]),
        symmetrise=False)
    assert assignment.labels(frame.group) == ['A2']


def test_classification_is_orientation_independent(water, rotation):
    """
    Rotating the input geometry and the modes together must give identical
    irrep assignments. This is the invariance that makes automatic
    classification safe to rely on.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    modes = _translations(len(coords)) @ frame.axes

    reference = classify.classify_modes(
        frame, coords, numbers, modes, frequencies=np.arange(3.0),
        symmetrise=False)

    rotated_coords = coords @ rotation.T
    rotated_frame = detect.detect(rotated_coords, numbers)
    rotated_modes = modes @ rotation.T
    rotated = classify.classify_modes(
        rotated_frame, rotated_coords, numbers, rotated_modes,
        frequencies=np.arange(3.0), symmetrise=False)

    np.testing.assert_array_equal(reference.irreps, rotated.irreps)


def test_returned_modes_are_in_the_input_frame(water):
    """
    Classification must not silently reorient the caller's modes; without
    symmetry adaptation they come back unchanged.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    modes = _translations(len(coords)) @ frame.axes

    assignment = classify.classify_modes(
        frame, coords, numbers, modes, frequencies=np.arange(3.0),
        symmetrise=False)
    np.testing.assert_allclose(assignment.modes, modes, atol=1e-12)
    assert not assignment.symmetrised.any()


def _mixed_mode(weight):
    """
    A normalised mixture of an a1 and a b2 water vibration, in the symmetry
    frame.

    The a1 component has character +1 under C2z and the b2 component -1, so the
    mixture has character ``2*weight**2 - 1``: exactly zero for an even mixture
    and approaching +-1 as one component dominates. This gives direct control
    over how far from assignable the mode is.
    """
    a1 = np.array([[0.0,  0.0, -0.2],
                   [0.0,  0.5,  0.4],
                   [0.0, -0.5,  0.4]])
    b2 = np.array([[0.0,  0.2,  0.0],
                   [0.0, -0.5,  0.4],
                   [0.0, -0.5, -0.4]])
    a1 = a1 / np.linalg.norm(a1)
    b2 = b2 / np.linalg.norm(b2)
    return weight * a1 + np.sqrt(1.0 - weight ** 2) * b2


def test_unassignable_mode_raises_rather_than_rounding(water):
    """
    A mode that is not symmetry-adapted must produce an error. Silently
    rounding its characters to the nearest irrep would change which coupling
    coefficients are allowed and produce a plausible but wrong Hamiltonian.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)

    # An even mixture of an a1 and a b2 motion: character zero under C2z.
    modes = np.array([_mixed_mode(np.sqrt(0.5))]) @ frame.axes

    with pytest.raises(classify.SymmetryAssignmentError, match='cannot assign'):
        classify.classify_modes(frame, coords, numbers, modes,
                                frequencies=np.array([1.0]), symmetrise=False)


def test_character_threshold_is_configurable(water):
    """The threshold lives in bddpy.tolerances and must actually be consulted."""
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)

    # 90/10 in weight gives a character of 0.8 under C2z, so a deviation of
    # 0.2: above the 0.10 default, below a loosened threshold.
    modes = np.array([_mixed_mode(np.sqrt(0.9))]) @ frame.axes

    with pytest.raises(classify.SymmetryAssignmentError):
        classify.classify_modes(frame, coords, numbers, modes,
                                frequencies=np.array([1.0]), symmetrise=False)

    with tolerances.override(symmetry_character=1.0):
        assignment = classify.classify_modes(
            frame, coords, numbers, modes, frequencies=np.array([1.0]),
            symmetrise=False)
    assert assignment.irreps.shape == (1,)


def test_symmetry_adaptation_recovers_assignable_modes(water):
    """
    Modes arriving as an arbitrary mixture within a degenerate block -- which
    is what a Hessian diagonalisation gives for a molecule whose full point
    group is non-abelian -- must be re-adapted rather than rejected.

    Water is not degenerate, so a degeneracy is simulated by handing two mixed
    modes the same frequency.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)

    first = _mixed_mode(np.sqrt(0.5))
    second = _mixed_mode(-np.sqrt(0.5))
    modes = np.array([first, second]) @ frame.axes

    with pytest.raises(classify.SymmetryAssignmentError):
        classify.classify_modes(frame, coords, numbers, modes,
                                frequencies=np.array([1500.0, 1500.0]),
                                symmetrise=False)

    assignment = classify.classify_modes(
        frame, coords, numbers, modes,
        frequencies=np.array([1500.0, 1500.0]), symmetrise=True)

    assert assignment.symmetrised.all()
    np.testing.assert_allclose(assignment.deviations, 0.0, atol=1e-10)
    # The block spans one a1 and one b2 motion, in either order.
    assert sorted(assignment.labels(frame.group)) == ['A1', 'B2']


def test_mismatched_mode_shape_raises(water):
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    with pytest.raises(ValueError, match='modes must have shape'):
        classify.classify_modes(frame, coords, numbers, np.zeros((2, 5, 3)))


def test_counts_and_describe(water):
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    modes = _translations(len(coords)) @ frame.axes
    assignment = classify.classify_modes(
        frame, coords, numbers, modes, frequencies=np.arange(3.0),
        symmetrise=False)

    counts = assignment.counts(frame.group)
    assert sum(counts.values()) == 3
    text = assignment.describe(frame.group, frequencies=np.arange(3.0))
    assert 'Normal mode symmetries' in text


def test_state_irreps_from_labels():
    ids = classify.state_irreps('C2v', ['A1', 'B1', 'A1', 'B2'])
    np.testing.assert_array_equal(
        ids, ir.irrep_ids('C2v', ['A1', 'B1', 'A1', 'B2']))


def test_check_state_irreps_rejects_out_of_range():
    frame = detect.frame_from_axes('C2v', np.eye(3))
    with pytest.raises(ir.UnknownIrrepError):
        classify.check_state_irreps(frame, [0, 1, 7], source='user')


def test_check_state_irreps_warns_on_mixed_provenance(water):
    """
    User-supplied state labels combined with an automatically detected frame is
    exactly the situation that can silently produce wrong selection rules, so
    it must be flagged.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    messages = classify.check_state_irreps(frame, [0, 2, 3], source='user')
    assert messages and 'orientation' in messages[0].lower()


def test_check_state_irreps_quiet_when_frame_is_pinned():
    frame = detect.frame_from_axes('C2v', np.eye(3))
    assert classify.check_state_irreps(frame, [0, 2], source='user') == []
