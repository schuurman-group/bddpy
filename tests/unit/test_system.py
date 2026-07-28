"""
Tests of the System class: normal mode post-processing, the Cartesian/normal
coordinate transformations, and the symmetry assignment.

The headline test is that BDDpy reproduces the Fortran's ``modes.xyz``
byte-for-byte, which pins down the parser, the Gram-Schmidt orthogonalisation
and the output formatting all at once.
"""

import os

import numpy as np
import pytest

from bddpy import constants
from bddpy.system import System, count_vibrational_modes
from tests import legacy_constants


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3_AOFORCE = os.path.join(DATA, 'ch3', 'aoforce.out')
CH3_MODES_REF = os.path.join(DATA, 'ch3', 'modes.xyz.ref')


@pytest.fixture
def ch3():
    return System.from_hessian(CH3_AOFORCE, symmetry=False)


@pytest.fixture
def ch3_legacy():
    """
    The ch3 system built with BDD's constants and masses.

    Required by any test that compares against Fortran output: BDDpy's default
    constant set uses current CODATA conversions and IUPAC masses, which shift
    the frequencies and normal modes relative to BDD's.
    """
    with legacy_constants.legacy():
        yield System.from_hessian(CH3_AOFORCE, symmetry=False)


@pytest.fixture
def ch3_sym():
    return System.from_hessian(CH3_AOFORCE)


# ---------------------------------------------------------------------------
# Mode counting
# ---------------------------------------------------------------------------


def test_nonlinear_molecule_has_3n_minus_6_modes():
    coords = np.array([[0.0, 0.0, 0.117],
                       [0.0, 0.757, -0.469],
                       [0.0, -0.757, -0.469]])
    masses = np.array([15.9994, 1.00794, 1.00794])
    assert count_vibrational_modes(coords, masses) == 3


def test_linear_molecule_has_3n_minus_5_modes():
    coords = np.array([[0.0, 0.0, -1.16],
                       [0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.16]])
    masses = np.array([15.9994, 12.0107, 15.9994])
    assert count_vibrational_modes(coords, masses) == 4


# ---------------------------------------------------------------------------
# Construction and orthogonalisation
# ---------------------------------------------------------------------------


def test_ch3_dimensions(ch3):
    assert (ch3.natm, ch3.ncoo, ch3.nmodes) == (4, 12, 6)


def test_modes_are_orthonormal_after_construction(ch3):
    """
    Gram-Schmidt runs on construction, so the mass-weighted modes are
    orthonormal whatever the reader handed over.
    """
    overlap = ch3.modes.T @ ch3.modes
    np.testing.assert_allclose(overlap, np.eye(ch3.nmodes), atol=1e-12)


def test_orthogonalisation_fixes_non_orthonormal_input(ch3):
    """Modes need not arrive orthonormal; from_arrays must not assume it."""
    perturbed = ch3.modes.copy()
    perturbed[:, 1] += 0.3 * perturbed[:, 0]
    perturbed[:, 2] *= 2.5

    system = System.from_arrays(
        labels=ch3.labels, numbers=ch3.numbers, coords=ch3.coords,
        masses=ch3.masses, frequencies=ch3.frequencies, modes=perturbed)

    np.testing.assert_allclose(system.modes.T @ system.modes,
                               np.eye(system.nmodes), atol=1e-12)


def test_wrong_number_of_modes_is_rejected(ch3):
    with pytest.raises(ValueError, match='expected 6 vibrational modes'):
        System.from_arrays(
            labels=ch3.labels, numbers=ch3.numbers, coords=ch3.coords,
            masses=ch3.masses, frequencies=ch3.frequencies[:5],
            modes=ch3.modes[:, :5])


def test_mismatched_shapes_are_rejected(ch3):
    with pytest.raises(ValueError, match='modes must have 12 rows'):
        System.from_arrays(
            labels=ch3.labels, numbers=ch3.numbers, coords=ch3.coords,
            masses=ch3.masses, frequencies=ch3.frequencies,
            modes=ch3.modes[:6])


# ---------------------------------------------------------------------------
# Coordinate transformations
# ---------------------------------------------------------------------------


def test_normal_and_cartesian_transformations_are_inverse(ch3):
    rng = np.random.RandomState(0)
    q = rng.uniform(-2.0, 2.0, ch3.nmodes)
    np.testing.assert_allclose(ch3.to_normal(ch3.to_cartesian(q)), q,
                               atol=1e-10)


def test_reference_geometry_is_the_origin_of_normal_coordinates(ch3):
    q = ch3.to_normal(ch3.coords_angstrom)
    np.testing.assert_allclose(q, 0.0, atol=1e-12)


def test_transformations_batch_over_geometries(ch3):
    rng = np.random.RandomState(1)
    q = rng.uniform(-1.0, 1.0, (5, ch3.nmodes))
    coords = ch3.to_cartesian(q)
    assert coords.shape == (5, ch3.natm, 3)
    np.testing.assert_allclose(ch3.to_normal(coords), q, atol=1e-10)


def test_transformation_matrices_use_the_bdd_scaling(ch3):
    """
    nmcoo and coonm are reciprocal up to the mass and frequency weighting, so
    their product is the identity on the mode space.
    """
    np.testing.assert_allclose(ch3.coonm @ ch3.nmcoo, np.eye(ch3.nmodes),
                               atol=1e-10)


def test_cartesian_modes_are_unweighted(ch3):
    """
    cartesian_modes undoes the mass weighting, so it must reproduce what
    aoforce originally printed up to the orthogonalisation.
    """
    modes = ch3.cartesian_modes()
    assert modes.shape == (ch3.nmodes, ch3.natm, 3)
    reweighted = (modes.reshape(ch3.nmodes, ch3.ncoo).T *
                  np.sqrt(ch3.coordinate_masses())[:, None])
    np.testing.assert_allclose(reweighted, ch3.modes, atol=1e-12)


# ---------------------------------------------------------------------------
# Regression against the Fortran
# ---------------------------------------------------------------------------


def test_modes_xyz_matches_the_fortran_byte_for_byte(ch3_legacy, tmp_path):
    """
    The Phase 1 checkpoint. modes.xyz is written after the normal modes have
    been parsed and orthogonalised, so reproducing it exactly pins down the
    reader, the Gram-Schmidt pass and the output formatting together.

    Symmetry is deliberately off here: BDD labels the modes with whatever the
    frequency program printed, and this calculation was run without symmetry,
    so every label is 'a'. With BDDpy's own assignment switched on the labels
    are the real irreps and the files no longer match, by design.
    """
    written = tmp_path / 'modes.xyz'
    with legacy_constants.legacy():
        ch3_legacy.write_modes_xyz(str(written))

    assert written.read_text() == open(CH3_MODES_REF).read()


def test_frequencies_match_the_fortran(ch3_legacy):
    reference = []
    for line in open(CH3_MODES_REF):
        if 'cm-1' in line:
            reference.append(float(line.split(',')[-1].split()[0]))
    with legacy_constants.legacy():
        wavenumbers = ch3_legacy.frequencies / constants.active.INVCM2EV
    np.testing.assert_allclose(wavenumbers, reference, atol=1e-8)


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------


def test_ch3_is_reduced_to_c2v(ch3_sym):
    """CH3 is D3h; the largest abelian subgroup BDDpy supports is C2v."""
    assert ch3_sym.point_group == 'C2v'


def test_ch3_mode_symmetries_follow_the_d3h_correlation(ch3_sym):
    """
    Under D3h the modes are a2'' (umbrella), e' (pair), a1' (symmetric
    stretch) and e' (pair). Correlating to C2v gives a2'' -> b1, a1' -> a1 and
    each e' -> a1 + b2, so 3 a1, 1 b1 and 2 b2 in total, with each degenerate
    pair split one-and-one.
    """
    labels = ch3_sym.mode_symmetry_labels()
    counts = ch3_sym.mode_assignment.counts('C2v')

    assert counts == {'A1': 3, 'A2': 0, 'B1': 1, 'B2': 2}
    assert labels[0] == 'B1'                       # a2'' umbrella
    assert labels[3] == 'A1'                       # a1' symmetric stretch
    assert sorted(labels[1:3]) == ['A1', 'B2']     # first e' pair
    assert sorted(labels[4:6]) == ['A1', 'B2']     # second e' pair


def test_assigned_modes_are_cleanly_symmetry_adapted(ch3_sym):
    """Characters must be close to +-1, or the assignment is not trustworthy."""
    assert ch3_sym.mode_assignment.deviations.max() < 1e-3


def test_symmetry_analysis_preserves_orthonormality(ch3_sym):
    overlap = ch3_sym.modes.T @ ch3_sym.modes
    np.testing.assert_allclose(overlap, np.eye(ch3_sym.nmodes), atol=1e-10)


def test_symmetry_analysis_preserves_the_transformations(ch3_sym):
    np.testing.assert_allclose(ch3_sym.coonm @ ch3_sym.nmcoo,
                               np.eye(ch3_sym.nmodes), atol=1e-10)


def test_pinned_point_group_is_honoured(ch3):
    """A user may deliberately treat a symmetric molecule in a lower group."""
    ch3.assign_symmetry(point_group='Cs')
    assert ch3.point_group == 'Cs'


def test_impossible_point_group_is_rejected(ch3):
    with pytest.raises(ValueError, match="not a subgroup"):
        ch3.assign_symmetry(point_group='D2h')


def test_pinned_axes_require_a_point_group(ch3):
    with pytest.raises(ValueError, match='requires point_group'):
        ch3.assign_symmetry(axes=np.eye(3))


def test_inconsistent_pinned_axes_are_rejected(ch3):
    """
    A wrong orientation would silently change which coupling coefficients are
    allowed, so it must be an error rather than a warning.
    """
    swapped = np.array([[0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='inconsistent with the geometry'):
        ch3.assign_symmetry(point_group='C2v', axes=swapped)


def test_program_labels_are_used_only_without_an_assignment(ch3, ch3_sym):
    assert ch3.mode_symmetry_labels() == ['a'] * 6  # aoforce prints lower case
    assert ch3_sym.mode_symmetry_labels() != ['a'] * 6


def test_describe_reports_system_and_symmetry(ch3_sym):
    text = ch3_sym.describe()
    assert '4 atoms' in text
    assert 'C2v' in text
    assert 'Normal mode symmetries' in text
