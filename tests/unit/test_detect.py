"""
Tests of point group detection and standard orientation.

Detection must be independent of the frame the geometry arrives in, and must
agree with PySCF both on the group and on the physical orientation, since GRaCI
gets its state symmetries from PySCF and BDDpy gets its mode symmetries from
here. A disagreement would not raise an error; it would quietly change which
coupling coefficients are allowed.
"""

import numpy as np
import pytest

from bddpy.symmetry import detect, irreps as ir


def test_detects_expected_group(molecule):
    name, coords, numbers, expected = molecule
    frame = detect.detect(coords, numbers)
    assert frame.group == expected, name


def test_detection_is_orientation_independent(molecule, rotation):
    """
    A rigid rotation of the input geometry must not change the detected group,
    nor the physical symmetry operations, though the axes themselves rotate
    with the molecule.
    """
    name, coords, numbers, expected = molecule
    frame = detect.detect(coords, numbers)
    rotated = detect.detect(coords @ rotation.T, numbers)

    assert rotated.group == frame.group, name
    assert set(rotated.operations) == set(frame.operations), name


def test_detection_is_translation_independent(molecule):
    name, coords, numbers, expected = molecule
    shift = np.array([1.3, -2.7, 0.4])
    frame = detect.detect(coords + shift, numbers)
    assert frame.group == expected, name
    np.testing.assert_allclose(
        frame.origin, detect.detect(coords, numbers).origin + shift, atol=1e-10)


def test_frame_axes_are_orthonormal_and_right_handed(molecule):
    name, coords, numbers, _ = molecule
    frame = detect.detect(coords, numbers)
    np.testing.assert_allclose(frame.axes @ frame.axes.T, np.eye(3), atol=1e-10)
    assert np.linalg.det(frame.axes) > 0, name


def test_operations_actually_hold(molecule):
    """Every operation the frame claims must genuinely map the molecule onto itself."""
    name, coords, numbers, _ = molecule
    frame = detect.detect(coords, numbers)
    assert detect.verify_frame(frame, coords, numbers) == [], name


def test_reported_operations_are_the_full_group(molecule):
    name, coords, numbers, _ = molecule
    frame = detect.detect(coords, numbers)
    assert frame.operations == ir.OPERATOR_TABLE[frame.group], name


def test_planar_c2v_lies_in_the_yz_plane(water):
    """
    The convention that fixes B1 versus B2. A planar C2v molecule is oriented
    with x normal to the molecular plane and z along the symmetry axis, so all
    atoms have x = 0.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    local = frame.to_frame(coords)
    np.testing.assert_allclose(local[:, 0], 0.0, atol=1e-10)


def test_planar_molecule_has_one_axis_normal_to_the_plane():
    """
    A planar molecule must end up with exactly one frame axis normal to the
    molecular plane, so that in-plane and out-of-plane modes separate cleanly.

    Which axis that is depends on the group: PySCF's D2h path applies its
    planar adjustment and then re-aliases the axes toward the input frame,
    which can move the normal off x. BDDpy reproduces that choice, so this
    test asserts only the property that matters physically. Exact agreement
    with PySCF is covered by test_axis_assignment_matches_pyscf.
    """
    from tests.unit.conftest import GEOMETRIES
    (coords, numbers), _ = GEOMETRIES['ethylene']
    frame = detect.detect(coords, numbers)
    local = frame.to_frame(coords)

    in_plane = [axis for axis in range(3)
                if np.allclose(local[:, axis], 0.0, atol=1e-10)]
    assert len(in_plane) == 1


def test_to_frame_and_rotate_vectors_are_consistent(water):
    """
    to_frame translates and rotates; rotate_vectors only rotates. Their
    difference must be exactly the transformed origin, the same for every atom.
    """
    coords, numbers, _ = water
    frame = detect.detect(coords, numbers)
    difference = frame.to_frame(coords) - frame.rotate_vectors(coords)
    expected = np.broadcast_to(-frame.rotate_vectors(frame.origin),
                               difference.shape)
    np.testing.assert_allclose(difference, expected, atol=1e-12)


def test_higher_symmetry_is_reduced_not_rejected():
    """Benzene is D6h; BDDpy must return its largest abelian subgroup."""
    from tests.unit.conftest import GEOMETRIES
    (coords, numbers), _ = GEOMETRIES['benzene']
    frame = detect.detect(coords, numbers)
    assert frame.group == 'D2h'
    assert detect.verify_frame(frame, coords, numbers) == []


def test_explicit_frame_round_trip():
    frame = detect.frame_from_axes('C2v', np.eye(3))
    assert frame.group == 'C2v'
    assert frame.source == 'user'
    np.testing.assert_allclose(frame.axes, np.eye(3))


def test_explicit_frame_rejects_non_orthonormal_axes():
    with pytest.raises(ValueError, match='orthonormal'):
        detect.frame_from_axes('C2v', np.array([[1.0, 0, 0],
                                                [1.0, 1, 0],
                                                [0.0, 0, 1]]))


def test_explicit_frame_rejects_left_handed_axes():
    with pytest.raises(ValueError, match='right-handed'):
        detect.frame_from_axes('C2v', np.diag([1.0, 1.0, -1.0]))


def test_verify_frame_reports_operations_that_do_not_hold(water):
    """
    A user who pins the wrong orientation must be told, not silently given the
    wrong selection rules. Water in the xz plane is still C2v, but the frame
    claiming the yz convention has its mirror planes swapped.
    """
    coords, numbers, _ = water
    # Swap x and y so the molecule lies in the xz plane, then claim the
    # identity frame, which is not the canonical C2v setting for it.
    swapped = coords[:, [1, 0, 2]]
    frame = detect.frame_from_axes('D2h', np.eye(3))
    failing = detect.verify_frame(frame, swapped, numbers)
    assert failing, 'expected some D2h operations to fail for a C2v molecule'


def test_describe_reports_group_and_axes(water):
    coords, numbers, _ = water
    text = detect.detect(coords, numbers).describe()
    assert 'C2v' in text
    assert 'Symmetry frame axes' in text
    assert 'sigma(yz)' in text


# ---------------------------------------------------------------------------
# Cross-check against PySCF
# ---------------------------------------------------------------------------


def _pyscf_frame(coords, numbers):
    from pyscf.symm import geom as pyscf_geom
    from bddpy.constants import NUM2LBL

    labels = dict(NUM2LBL)
    labels[9] = 'F'

    atoms = [[labels[int(n)], tuple(c)] for n, c in zip(numbers, coords)]
    group, _, axes = pyscf_geom.detect_symm(atoms)
    subgroup, axes = pyscf_geom.get_subgroup(group, axes)
    return subgroup, axes


def test_group_matches_pyscf(molecule):
    pytest.importorskip('pyscf')
    name, coords, numbers, _ = molecule
    subgroup, _ = _pyscf_frame(coords, numbers)
    frame = detect.detect(coords, numbers)
    assert frame.group == ir.abelian_subgroup(subgroup), name


def test_symmetry_operations_match_pyscf(molecule):
    """
    Compare the frames physically rather than componentwise: express each
    group operation as a matrix in the input frame and require the two sets to
    coincide. Axes may legitimately differ by a rotation that the group cannot
    distinguish -- any rotation about the mirror normal, for Cs -- and such a
    difference cannot change an irrep assignment.
    """
    pytest.importorskip('pyscf')
    name, coords, numbers, _ = molecule

    subgroup, pyscf_axes = _pyscf_frame(coords, numbers)
    group = ir.abelian_subgroup(subgroup)
    frame = detect.detect(coords, numbers)
    assert frame.group == group, name

    def operations_in_input_frame(axes):
        return [axes.T @ ir.OPERATION_MATRICES[op] @ axes
                for op in ir.OPERATOR_TABLE[group]]

    reference = operations_in_input_frame(np.asarray(pyscf_axes))
    actual = operations_in_input_frame(frame.axes)

    assert len(reference) == len(actual)
    for matrix in reference:
        assert any(np.allclose(matrix, other, atol=1e-8) for other in actual), (
            f'{name}: PySCF symmetry operation not reproduced by BDDpy')


def test_axis_assignment_matches_pyscf(molecule):
    """
    Stricter than the operation-set comparison, and necessary for D2h.

    In D2h every one of the eight operations is present whatever permutation of
    the axes is chosen, so comparing operation sets cannot detect a swapped x
    and y. But the labels B1u, B2u and B3u differ precisely by that swap, so an
    undetected permutation would silently relabel every mode. Here the axes
    themselves are compared, up to sign -- sign is genuinely free, since every
    operation is diagonal and so commutes with an axis reflection.
    """
    pytest.importorskip('pyscf')
    name, coords, numbers, _ = molecule

    subgroup, pyscf_axes = _pyscf_frame(coords, numbers)
    frame = detect.detect(coords, numbers)
    pyscf_axes = np.asarray(pyscf_axes)

    if frame.group in ('C1', 'Ci'):
        pytest.skip('no symmetry axes to compare')
    if frame.group == 'Cs':
        # Only the mirror normal is determined; rotation about it is free.
        assert np.isclose(abs(frame.axes[2] @ pyscf_axes[2]), 1.0, atol=1e-6), name
        return

    for axis in range(3):
        overlap = abs(frame.axes[axis] @ pyscf_axes[axis])
        assert np.isclose(overlap, 1.0, atol=1e-6), (
            f'{name}: BDDpy {"xyz"[axis]} axis is not parallel to PySCF\'s')
