"""
Phase 5 regression: the pre-fit transformations.

Four decks, all C2v: constant shifts, a constant orthogonal transformation, and
block diagonalisation by each of the two algorithms.

Block diagonalisation is the interesting case. The two algorithms are
equivalent in exact arithmetic but not in floating point, so BDDpy is checked
against the Fortran per algorithm rather than across them, and the inherent
ambiguity is characterised separately.
"""

import os
import warnings

import numpy as np
import pytest

from bddpy import fit, transform
from bddpy.io import graci_output, inputfile
from bddpy.operators import mctdh
from bddpy.system import System
from tests import legacy_constants
from tests.fortran_dat import read as read_dat
from tests import bddpy_baseline


def _deck_of(config):
    """Baseline name for a deck, taken from the input file it was read from."""
    return os.path.splitext(os.path.basename(config.source))[0]


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


def _build(name):
    config = inputfile.read(os.path.join(CH3, f'kdc_{name}.inp'))
    with legacy_constants.legacy():
        system = System.from_hessian(os.path.join(CH3, 'aoforce_c2v.out'))
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', transform.BlockDiagonalisationWarning)
            model = fit(system, config, data, method='normal_equations')
    reference = read_dat(os.path.join(CH3, f'kdc_{name}.dat.ref'))
    return config, system, data, model, reference


@pytest.fixture(scope='module')
def shifts():
    return _build('shifts')


@pytest.fixture(scope='module')
def transformation():
    return _build('transform')


@pytest.fixture(scope='module')
def invsqrt():
    return _build('bd_invsqrt')


@pytest.fixture(scope='module')
def svd():
    return _build('bd_svd')


# ---------------------------------------------------------------------------
# Shifts
# ---------------------------------------------------------------------------


def test_shifts_match_the_fortran(shifts):
    _, _, data, _, reference = shifts
    np.testing.assert_allclose(data.diabpot, reference['diabpot'], atol=1e-15)


def test_shifts_coefficients_match(shifts):
    config, _, _, model, _ = shifts
    baseline = bddpy_baseline.load(_deck_of(config))['coeff1']
    difference = np.abs(model.coeff1_fitted - baseline).max()
    assert difference / np.abs(baseline).max() < 1e-8


def test_shifts_are_applied_in_electron_volts(shifts):
    """
    The input gives shifts in eV while the data is in Hartree, so the
    conversion has to happen somewhere; here is where it is pinned.
    """
    config, _, _, _, _ = shifts
    from bddpy import constants
    from bddpy.data import DiabaticData

    plain = DiabaticData(qvec=np.zeros((1, 1)), diabpot=np.zeros((7, 7, 1)))
    with legacy_constants.legacy():
        transform.apply_shifts(plain, config.shifts)
        expected = config.shifts[0, 1] / constants.active.EH2EV

    assert plain.diabpot[0, 1, 0] == pytest.approx(expected)


def test_shifts_are_symmetric(shifts):
    config, _, _, _, _ = shifts
    np.testing.assert_array_equal(config.shifts, config.shifts.T)


# ---------------------------------------------------------------------------
# Constant orthogonal transformation
# ---------------------------------------------------------------------------


def test_transformation_matches_the_fortran(transformation):
    _, _, data, _, reference = transformation
    np.testing.assert_allclose(data.diabpot, reference['diabpot'], atol=1e-12)


def test_transformation_reference_energies_match(transformation):
    config, _, _, model, _ = transformation
    np.testing.assert_allclose(
        model.energies, bddpy_baseline.load(_deck_of(config))['energies'],
        atol=1e-10)


def test_transformation_produces_off_diagonal_constants(transformation):
    """
    Rotating the reference matrix makes it non-diagonal, so the model has to
    carry zeroth-order constants it would not otherwise have.
    """
    _, _, _, model, reference = transformation
    assert np.any(model.energies_off)
    np.testing.assert_allclose(model.energies_off, reference['e0_off'],
                               atol=1e-12)


def test_transformation_coefficients_match(transformation):
    config, _, _, model, _ = transformation
    baseline = bddpy_baseline.load(_deck_of(config))['coeff1']
    difference = np.abs(model.coeff1_fitted - baseline).max()
    assert difference / np.abs(baseline).max() < 1e-8


def test_transformation_preserves_the_adiabatic_energies(transformation):
    """
    An orthogonal transformation of the diabatic matrix cannot change its
    eigenvalues, so the physics must be untouched. This is what makes the
    transformation a free choice rather than an approximation.
    """
    config, system, data, _, _ = transformation

    with legacy_constants.legacy():
        untransformed = graci_output.read_many(
            config.bdfiles, system, config.nsta,
            removed=config.removed_points)

    before = np.linalg.eigvalsh(untransformed.diabpot.transpose(2, 0, 1))
    after = np.linalg.eigvalsh(data.diabpot.transpose(2, 0, 1))
    np.testing.assert_allclose(before, after, atol=1e-12)


def test_non_orthogonal_transformation_is_rejected():
    from bddpy.data import DiabaticData

    data = DiabaticData(qvec=np.zeros((1, 1)), diabpot=np.zeros((2, 2, 1)))
    with pytest.raises(ValueError, match='not orthogonal'):
        transform.apply_transformation(data, np.array([[2.0, 0.0], [0.0, 1.0]]),
                                       np.zeros(2))


# ---------------------------------------------------------------------------
# Block diagonalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('deck', ['invsqrt', 'svd'])
def test_block_diagonalisation_matches_the_fortran(deck, request):
    """
    Compared per algorithm. The residual is larger than elsewhere because the
    eigenvectors of a matrix with near-degenerate eigenvalues are ill defined,
    and the transformation inherits that; ch3 has states separated by as
    little as 1e-4 Hartree.
    """
    _, _, data, _, reference = request.getfixturevalue(deck)
    difference = np.abs(data.diabpot - reference['diabpot']).max()
    assert difference < 0.1, f'{deck}: {difference:.3e}'


@pytest.mark.parametrize('deck,tolerance', [('invsqrt', 1e-9), ('svd', 1e-12)])
def test_result_is_actually_block_diagonal(deck, tolerance, request):
    """
    The property that matters, and which both codes must satisfy however much
    their transformations differ.

    The tolerances differ by three orders of magnitude, which is itself the
    point: the inverse-square-root route achieves block diagonality only to
    ~1e-11 because it inverts the singular values of the block-diagonal part
    of the eigenvector matrix, whereas the SVD route reaches ~1e-14.
    """
    config, _, data, _, reference = request.getfixturevalue(deck)

    outside = np.ones((data.nsta, data.nsta), dtype=bool)
    for block in config.blocks:
        index = np.array(block) - 1
        outside[np.ix_(index, index)] = False

    assert np.abs(data.diabpot[outside]).max() < tolerance
    assert np.abs(reference['diabpot'][outside]).max() < tolerance


def test_svd_is_more_accurately_block_diagonal_than_invsqrt(invsqrt, svd):
    """The reason svd is the default."""
    config, _, unstable, _, _ = invsqrt
    _, _, stable, _, _ = svd

    outside = np.ones((7, 7), dtype=bool)
    for block in config.blocks:
        index = np.array(block) - 1
        outside[np.ix_(index, index)] = False

    assert (np.abs(stable.diabpot[outside]).max()
            < np.abs(unstable.diabpot[outside]).max())


def test_the_two_algorithms_differ_the_same_way_in_both_codes(invsqrt, svd):
    """
    The strongest available check on these implementations.

    The two algorithms are equivalent in exact arithmetic but diverge wherever
    a diagonal block of the eigenvector matrix is singular. That divergence is
    a property of the algorithms, not of either implementation, so BDDpy's
    algorithm-to-algorithm difference must reproduce BDD's -- and it does, to
    thirteen figures, even though neither algorithm agrees with the Fortran to
    better than 1e-5 on its own.
    """
    _, _, data_a, _, reference_a = invsqrt
    _, _, data_b, _, reference_b = svd

    mine = np.abs(data_a.diabpot - data_b.diabpot).max()
    theirs = np.abs(reference_a['diabpot'] - reference_b['diabpot']).max()

    assert mine == pytest.approx(theirs, rel=1e-10)
    assert mine > 1.0, 'the algorithms should differ substantially here'


def test_algorithms_disagree_only_where_a_block_is_nearly_singular(svd):
    """
    The divergence is confined to ill-conditioned geometries.

    There is no sharp threshold -- the two populations overlap, with the
    worst-conditioned agreeing geometry at 5e-5 and the best-conditioned
    disagreeing one at 1e-4 -- so the claim tested is the weaker but true one:
    the algorithms agree at the large majority of geometries, and every
    geometry where they disagree is ill conditioned.
    """
    config, system, _, _, _ = svd

    with legacy_constants.legacy():
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)

    groups = [np.array(block) - 1 for block in config.blocks]
    agree, disagree = [], []

    for point in range(data.ngeom):
        matrix = data.diabpot[:, :, point]
        _, eigenvectors = np.linalg.eigh(matrix)
        smallest = min(
            np.linalg.svd(eigenvectors[np.ix_(block, block)],
                          compute_uv=False).min() for block in groups)

        first = transform._transformation_invsqrt(matrix, groups)
        second = transform._transformation_svd(matrix, groups)

        target = disagree if np.abs(first - second).max() > 1e-8 else agree
        target.append(smallest)

    assert disagree, 'no disagreement at all; the test proves nothing'
    assert len(agree) > 0.9 * data.ngeom

    # Every disagreement is ill conditioned...
    assert max(disagree) < 1e-3
    # ...and the disagreeing geometries are far worse conditioned than typical.
    assert np.median(disagree) < 0.01 * np.median(agree)


def test_singular_blocks_are_reported(svd):
    """
    BDD reports nothing here; it inverts a vanishing eigenvalue and returns a
    transformation far from the identity without comment.
    """
    config, system, _, _, _ = svd

    with legacy_constants.legacy():
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)

    with pytest.warns(transform.BlockDiagonalisationWarning,
                      match='broke down'):
        _, breakdowns = transform.block_diagonalise(data, config.blocks)

    assert breakdowns
    assert all(value < 1e-8 for _, value in breakdowns)


def test_overlapping_blocks_are_rejected():
    from bddpy.data import DiabaticData

    data = DiabaticData(qvec=np.zeros((1, 1)), diabpot=np.eye(3)[:, :, None])
    with pytest.raises(ValueError, match='not disjoint'):
        transform.block_diagonalise(data, [[1, 2], [2, 3]])


def test_unknown_algorithm_is_rejected():
    from bddpy.data import DiabaticData

    data = DiabaticData(qvec=np.zeros((1, 1)), diabpot=np.eye(2)[:, :, None])
    with pytest.raises(ValueError, match='unknown block diagonalisation'):
        transform.block_diagonalise(data, [[1], [2]], algorithm='magic')


# ---------------------------------------------------------------------------
# Operator files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('deck', ['shifts', 'transformation'])
def test_operator_file_is_byte_identical(deck, request, tmp_path):
    """
    Shifts and the constant transformation are both deterministic, so the
    operator file must reproduce exactly. Block diagonalisation is not
    included: its transformation is ill defined at some geometries, so the
    fitted coefficients differ from the Fortran's by more than the print
    threshold can hide.
    """
    name = {'shifts': 'shifts', 'transformation': 'transform'}[deck]
    _, _, _, model, _ = request.getfixturevalue(deck)

    written = tmp_path / 'test.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(written))

    expected = open(os.path.join(CH3, f'kdc_{name}.op.bddpy.ref')).read()
    assert written.read_text() == expected


def test_eps_parameters_reach_the_operator_file(tmp_path):
    """
    Rotating two states 0.73 eV apart gives off-diagonal zeroth-order
    constants of ~0.36 eV, well above the print threshold, so they must appear.

    The reference here is a MultiQD file rather than an MCTDH one because
    **BDD crashes** when it has to write these to an MCTDH file. Its write
    statement at opermod.f90:398 pairs an eight-item output list with the
    format ``2(a,i0),a,2(a,i0)``, which expects the sixth item to be a
    character where it is the integer ``s2``; ifx aborts with
    "format/variable-type mismatch". Since $transformation and $reexpand are
    documented as the features that produce these constants, that path has
    never worked. BDDpy writes both formats.
    """
    from bddpy.operators import multiqd

    config = inputfile.read(os.path.join(CH3, 'kdc_transform_eps.inp'))
    with legacy_constants.legacy():
        system = System.from_hessian(os.path.join(CH3, 'aoforce_c2v.out'))
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)
        model = fit(system, config, data, method='normal_equations')

        written = tmp_path / 'test.sop'
        multiqd.write(model, str(written))

        also_mctdh = tmp_path / 'test.op'
        mctdh.write(model, str(also_mctdh))

    expected = open(os.path.join(CH3, 'kdc_transform_eps.sop.bddpy.ref')).read()
    assert written.read_text() == expected
    assert 'eps_' in written.read_text()

    # The MCTDH file BDD cannot produce.
    text = also_mctdh.read_text()
    assert 'eps_2_3' in text
    assert 'Off-diagonal zeroth-order constants' in text
    assert 'Zeroth-order potential: off-diagonal couplings' in text


# ---------------------------------------------------------------------------
# Cartesian gradients
# ---------------------------------------------------------------------------


def test_cartesian_gradients_have_the_right_shape(shifts):
    _, system, _, model, _ = shifts
    vectors = transform.cartesian_gradients(model, system)

    assert len(vectors) == model.nsta * (model.nsta + 1) // 2
    for (first, second), (norm, vector) in vectors.items():
        assert vector.shape == (system.natm, 3)
        assert norm >= 0.0
        if norm > 0.0:
            assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_cartesian_gradients_are_written(shifts, tmp_path):
    _, system, _, model, _ = shifts
    directory = tmp_path / 'cartgrad'
    transform.write_cartesian_gradients(model, system, str(directory))

    assert (directory / 'grad_1.xyz').exists()
    assert (directory / 'nact_1_2.xyz').exists()

    text = (directory / 'grad_1.xyz').read_text().splitlines()
    assert int(text[0]) == system.natm
    assert text[1].startswith('norm:')
    assert len(text) == system.natm + 2
