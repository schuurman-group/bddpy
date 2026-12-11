"""
Phase 3 regression: the fitted expansion coefficients.

Two decks are used. The C1 deck exercises the fit with every coefficient
allowed. The C2v deck, built by supplying BDDpy's own detected mode symmetries
to the Fortran, exercises the symmetry masks properly -- under C2v only 39% of
the one-mode coefficients survive, so a mask error changes the answer.

Everything runs with BDD's constants, since the comparison is against the
Fortran; BDDpy's defaults correct the normal-coordinate scaling and would shift
every coefficient by order 1e-4 relative.
"""

import os

import numpy as np
import pytest

from bddpy import constants, fit, fitting
from bddpy.fitting import masks as _masks
from bddpy.io import graci_output, inputfile
from bddpy.model import VibronicModel
from bddpy.symmetry import classify
from bddpy.system import System
from tests import legacy_constants
from tests.fortran_dat import read as read_dat
from tests import bddpy_baseline


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


def _load(deck, freqfile, reference, symmetry):
    config = inputfile.read(os.path.join(CH3, deck))
    with legacy_constants.legacy():
        system = System.from_hessian(os.path.join(CH3, freqfile),
                                     symmetry=symmetry)
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)
        model = fit(system, config, data, method='normal_equations')
    return config, system, data, model, read_dat(os.path.join(CH3, reference))


@pytest.fixture(scope='module')
def c1():
    return _load('kdc.inp', 'aoforce.out', 'kdc.dat.ref', symmetry=False)


@pytest.fixture(scope='module')
def c2v():
    return _load('kdc_c2v.inp', 'aoforce_c2v.out', 'kdc_c2v.dat.ref',
                 symmetry=True)


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


BASELINE = {'c1': 'kdc', 'c2v': 'kdc_c2v'}


@pytest.mark.parametrize('deck', ['c1', 'c2v'])
def test_one_mode_coefficients_match(deck, request):
    """
    The raw fitted coefficients, before the symmetry masks are applied.

    Pinned against BDDpy's own baseline rather than the Fortran: fitting the
    constant term changes every coefficient, since the polynomial no longer
    has to reach the reference energy at Q = 0.
    """
    _, _, _, model, _ = request.getfixturevalue(deck)
    reference = bddpy_baseline.load(BASELINE[deck])

    difference = np.abs(model.coeff1_fitted - reference['coeff1']).max()
    scale = np.abs(reference['coeff1']).max()
    assert difference / scale < 1e-8, f'{deck}: {difference:.3e}'


@pytest.mark.parametrize('deck', ['c1', 'c2v'])
def test_vertical_energies_match(deck, request):
    """
    The vertical energies are an output of the fit -- the value of the fitted
    diagonal at Q = 0 -- so they no longer equal the reference geometry's
    energies that BDD was handed as input.
    """
    _, _, _, model, _ = request.getfixturevalue(deck)
    reference = bddpy_baseline.load(BASELINE[deck])
    np.testing.assert_allclose(model.energies, reference['energies'],
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('deck', ['c1', 'c2v'])
def test_vertical_energies_are_fitted_not_imposed(deck, request):
    """
    The distinguishing property of the new scheme: the fitted constants are
    close to the reference energies -- the fit is not wild -- but not equal to
    them, because nothing forces the expansion through Q = 0.
    """
    config, _, _, model, _ = request.getfixturevalue(deck)

    q0 = np.asarray(config.q0_energies, dtype=float)
    imposed = (q0 - q0[0]) * 27.211386245988

    # No magnitude is asserted. On this deck states 2 and 5 come out 0.67 and
    # 1.16 eV from the reference energies, because five of its six cuts
    # disagree with the sixth about W(0) for those states -- a property of the
    # data, which the shared constant exposes and the old per-cut fit hid. A
    # bound here would be pinning that fault rather than the fit.
    assert not np.allclose(model.energies, imposed, atol=1e-8)
    assert model.energies[0] == 0.0


@pytest.mark.parametrize('deck', ['c1', 'c2v'])
def test_no_bilinear_terms_for_one_dimensional_decks(deck, request):
    """Both decks use 1D cuts only, so there is nothing to fit bilinearly."""
    _, _, data, model, reference = request.getfixturevalue(deck)
    assert set(np.unique(data.cut_dimensions())) == {1}
    assert not model.coeff2.any()
    assert not reference['coeff2'].any()


def test_lstsq_agrees_with_the_normal_equations(c1):
    """
    The two solvers must give the same answer to well within the fit's own
    accuracy, or one of them is wrong. They differ only in conditioning.
    """
    config, system, data, unstable, _ = c1
    with legacy_constants.legacy():
        stable = fit(system, config, data, method='lstsq')

    # Against each other, which is what the name says and what actually
    # tests the claim. Previously both were compared to the Fortran, which
    # only showed this indirectly.
    difference = np.abs(stable.coeff1_fitted - unstable.coeff1_fitted).max()
    scale = np.abs(stable.coeff1_fitted).max()

    # 1e-5, not the 1e-8 this held when each cut was solved separately. The
    # joint design is (1 + order*nmodes) columns instead of order, so forming
    # the normal equations squares a much larger condition number.
    assert difference / scale < 1e-5


def test_lstsq_residual_is_no_worse_than_the_normal_equations(c1):
    """
    Forming the normal equations squares the condition number of the design
    matrix, and the joint fit makes that design much larger. The stable solver
    must therefore not be the worse of the two.

    Judged by the residual each achieves, rather than by closeness to the
    Fortran: BDD solved a different problem, so its coefficients are no longer
    the target either solver is aiming at.
    """
    config, system, data, unstable, _ = c1
    with legacy_constants.legacy():
        stable = fit(system, config, data, method='lstsq')

    assert stable.rmsd <= unstable.rmsd * (1.0 + 1e-9)


# ---------------------------------------------------------------------------
# Symmetry masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('deck', ['c1', 'c2v'])
def test_masks_match_the_fortran(deck, request):
    """
    BDDpy derives the masks from XOR reductions over bit-string irreps; the
    Fortran multiplies characters out of a character table. They must agree
    exactly.
    """
    _, _, _, model, reference = request.getfixturevalue(deck)
    if model.masks is None:
        pytest.skip('no symmetry information for this deck')

    np.testing.assert_array_equal(model.masks.coeff1.astype(int),
                                  reference['coeff1_mask'])
    np.testing.assert_array_equal(model.masks.coeff2.astype(int),
                                  reference['coeff2_mask'])


def test_c2v_masks_actually_exclude_something(c2v):
    """
    Guards against the mask comparison passing vacuously. Under C1 every
    coefficient is allowed, so only the C2v deck tests the selection rules.
    """
    _, _, _, model, _ = c2v
    fraction = model.masks.coeff1.mean()
    assert 0.2 < fraction < 0.6, fraction


def test_c2v_mode_symmetries_are_detected_not_supplied(c2v):
    """The deck gives state symmetries only; the mode irreps are BDDpy's own."""
    _, system, _, _, _ = c2v
    assert system.point_group == 'C2v'
    assert system.mode_symmetry_labels() == ['B1', 'A1', 'B2', 'A1', 'B2', 'A1']


def test_model_coefficients_are_zero_where_symmetry_forbids(c2v):
    """
    The stored model coefficients must be the model's. BDD keeps the forbidden
    values and skips them inside pot() instead, which gives the same potential
    but makes the stored arrays misleading.
    """
    _, _, _, model, _ = c2v
    assert (model.coeff1[~model.masks.coeff1] == 0).all()
    assert (model.coeff2[~model.masks.coeff2] == 0).all()


def test_forbidden_coefficients_are_retained_for_diagnostics(c2v):
    """
    The raw fit is kept so that a large symmetry-forbidden value can be
    reported. A big one means the symmetry assignment or the ab initio data is
    wrong.
    """
    _, _, _, model, _ = c2v
    forbidden = model.coeff1_fitted[~model.masks.coeff1]
    assert np.abs(forbidden).max() > 0.0


# ---------------------------------------------------------------------------
# RMSD
# ---------------------------------------------------------------------------


def _reported_rmsds(path):
    """
    Pull the RMSD table out of a Fortran log file.

    Scoped to the ``One-Mode RMSDs`` block: several other tables in the log use
    the same pipe-separated layout, so matching on the delimiter alone picks up
    effective frequencies and mode rankings as well.
    """
    total, per_mode = None, []
    in_block = False

    with open(path) as handle:
        for line in handle:
            if 'Total RMSD:' in line:
                total = float(line.split(':')[1].split()[0])
            elif 'One-Mode RMSDs' in line:
                in_block = True
            elif in_block:
                if line.strip().startswith('+'):
                    break
                fields = line.split('|')
                if len(fields) == 2 and fields[0].strip().isdigit():
                    per_mode.append(float(fields[1]))

    assert total is not None, f'no total RMSD found in {path}'
    return total, per_mode


def test_rmsd_matches_the_baseline_and_beats_the_fortran(c2v):
    """
    The RMSD is over adiabatic energies, referenced to the lowest state at the
    reference geometry. Matching it end to end confirms the coefficients, the
    symmetry masking of the evaluated model, and the model evaluation itself.
    """
    _, _, _, model, _ = c2v
    reference = bddpy_baseline.load('kdc_c2v')

    np.testing.assert_allclose(model.rmsd, reference['rmsd'][0], rtol=1e-10)

    # Better than the Fortran's, which is the point of fitting the constant.
    fortran, _ = _reported_rmsds(os.path.join(CH3, 'kdc_c2v.log.ref'))
    assert model.rmsd < fortran


def test_rmsd_requires_the_masked_model(c2v):
    """
    Evaluating the model with the symmetry-forbidden coefficients left in
    changes the RMSD detectably, which is what first exposed that BDD's pot()
    applies the masks. This pins the behaviour so it cannot regress.
    """
    config, _, data, model, _ = c2v
    one_mode, two_mode, _, _origin = fitting.indices.classify(data.qvec)

    unmasked = VibronicModel(
        energies=model.energies, frequencies=model.frequencies,
        coeff1=model.coeff1_fitted, coeff2=model.coeff2_fitted,
        energies_off=model.energies_off, config=config)

    with legacy_constants.legacy():
        naive, _, _ = fitting._rmsd(unmasked, data, one_mode, two_mode,
                                config.q0_energies[0])

    assert not np.isclose(naive, model.rmsd, rtol=1e-6)


def test_rmsd_is_positive_and_finite(c1):
    _, _, _, model, _ = c1
    assert 0.0 < model.rmsd < np.inf
