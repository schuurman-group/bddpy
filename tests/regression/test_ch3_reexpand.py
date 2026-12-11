"""
Phase 6 regression: re-expansion about the minimum of an adiabatic surface.

The reference deck writes a MultiQD operator file rather than the default
MCTDH one, because **BDD crashes** producing the latter: re-expansion emits
off-diagonal zeroth-order constants, and the MCTDH write statement for those
(``opermod.f90:398``) has a malformed format. Since MCTDH is the default
format, ``$reexpand`` has never produced an operator file in its documented
configuration.
"""

import copy
import os

import numpy as np
import pytest

from bddpy import fit, reexpand
from bddpy.io import graci_output, inputfile
from bddpy.model import VibronicModel
from bddpy.system import System
from tests import legacy_constants
from tests.fortran_dat import read as read_dat


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


@pytest.fixture(scope='module')
def case():
    config = inputfile.read(os.path.join(CH3, 'kdc_reexpand.inp'))
    with legacy_constants.legacy():
        system = System.from_hessian(os.path.join(CH3, 'aoforce_c2v.out'))
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)
        model = fit(system, config, data, method='normal_equations')
    reference = read_dat(os.path.join(CH3, 'kdc_reexpand.dat.ref'))
    return config, system, data, model, reference


@pytest.fixture(scope='module')
def unexpanded(case):
    """The same fit without re-expansion, for before-and-after comparisons."""
    config, system, data, _, _ = case
    plain = copy.deepcopy(config)
    plain.reexpand = None
    with legacy_constants.legacy():
        return fit(system, plain, data, method='normal_equations')


def _fortran_fit(case, unexpanded, masked):
    """
    BDD's own fit of this data, before re-expansion, as a VibronicModel.

    BDDpy fits the constant term where BDD imposes it, so BDDpy's coefficients
    -- and the minimum they place -- no longer match BDD's. To keep checking
    the re-expansion machinery against the Fortran, it is fed BDD's fit
    instead. kdc_c2v is this deck without ``$reexpand``, so its reference holds
    exactly the coefficients BDD re-expanded.

    ``masked`` zeroes the symmetry-forbidden coefficients, as BDD does when it
    evaluates the model (but not when it applies the Taylor shift).
    """
    config, system, _, _, _ = case
    before = read_dat(os.path.join(CH3, 'kdc_c2v.dat.ref'))

    coeff1 = np.array(before['coeff1'], dtype=float)
    coeff2 = np.array(before['coeff2'], dtype=float)
    if masked:
        coeff1[np.asarray(before['coeff1_mask']) == 0] = 0.0
        coeff2[np.asarray(before['coeff2_mask']) == 0] = 0.0

    return VibronicModel(
        energies=np.array(before['e0'], dtype=float),
        frequencies=unexpanded.frequencies,
        coeff1=coeff1, coeff2=coeff2,
        energies_off=np.array(before['e0_off'], dtype=float),
        masks=unexpanded.masks, system=system, config=config)


# ---------------------------------------------------------------------------
# The expansion centre
# ---------------------------------------------------------------------------


def test_minimiser_matches_the_fortran(case, unexpanded):
    """
    Given BDD's fit, the minimiser finds BDD's minimum.

    Located by SciPy's BFGS rather than BDD's hand-rolled one, so agreement is
    to the convergence tolerance rather than to machine precision.
    """
    reference = case[4]
    with legacy_constants.legacy():
        qmin, _ = reexpand.find_minimum(
            _fortran_fit(case, unexpanded, masked=True), 1)
    np.testing.assert_allclose(qmin, reference['qmin_re'], atol=1e-6)


def test_minimum_is_that_of_the_fitted_surface(case, unexpanded):
    """
    BDDpy's own minimum is the minimum of BDDpy's own fit. It is not BDD's:
    the fitted constant term moves it by a few 1e-3.
    """
    _, _, _, model, _ = case
    with legacy_constants.legacy():
        qmin, _ = reexpand.find_minimum(unexpanded, 1)
    np.testing.assert_allclose(model.qmin, qmin, atol=1e-10)


def test_minimum_lies_along_totally_symmetric_modes_only(case):
    """
    Displacing along a non-symmetric mode cannot lower a non-degenerate state,
    so the minimum must have zero component on the b1 and b2 modes. This also
    means the symmetry masks stay valid after re-expansion.
    """
    _, system, _, model, _ = case

    labels = system.mode_symmetry_labels()
    for mode, label in enumerate(labels):
        if label != 'A1':
            assert abs(model.qmin[mode]) < 1e-10, (mode, label)

    assert np.abs(model.qmin).max() > 1e-3, 'the minimum is at the origin'


def test_gradient_vanishes_at_the_minimum(case):
    _, _, _, model, _ = case
    assert model.reexpand_diagnostics['adiabatic_gradient_norm'] < 1e-6


def test_energy_is_lowered(case):
    _, _, _, model, _ = case
    assert model.reexpand_diagnostics['energy_lowering'] > 0.0


# ---------------------------------------------------------------------------
# The Taylor shift
# ---------------------------------------------------------------------------


def test_reexpansion_is_exact(case, unexpanded):
    """
    The check that needs no reference output at all.

    Re-expansion is a change of origin within the same monomial basis, not a
    refit, so the two models must describe the same surfaces everywhere. This
    is far stronger than agreeing with the Fortran, and it is what makes the
    deliberate divergence below safe.
    """
    _, _, _, model, _ = case

    rng = np.random.RandomState(0)
    grid = rng.uniform(-2.0, 2.0, (64, model.nmodes))

    before = unexpanded.adiabatic(grid)
    after = model.adiabatic(grid - model.qmin)

    assert np.abs(before - after).max() < 1e-10


def test_bilinear_coefficients_are_untouched(case, unexpanded):
    """A shifted bilinear term contributes only to lower orders."""
    _, _, _, model, _ = case
    np.testing.assert_array_equal(model.coeff2, unexpanded.coeff2)


def test_off_diagonal_constants_appear(case):
    """
    W_ij(Qmin) is generally non-zero for i != j, so re-expansion introduces
    zeroth-order constants the original expansion did not have.
    """
    _, _, _, model, _ = case
    assert np.any(model.energies_off)


def test_taylor_shift_machinery_matches_the_fortran(case, unexpanded):
    """
    Validates the shift arithmetic itself, by feeding it the same input BDD
    uses: BDD's own *unmasked* coefficient array.

    BDDpy's own re-expansion deliberately differs -- see
    test_reexpansion_uses_the_model_not_the_raw_fit -- so this is the only way
    to compare the shift formula directly.
    """
    reference = case[4]

    # BDD's fit rather than BDDpy's: the two no longer agree, so only BDD's
    # own coefficients make the shift output comparable to the Fortran's.
    raw = _fortran_fit(case, unexpanded, masked=False)

    reexpand.reexpand(raw, state=1, qmin=reference['qmin_re'])

    difference = np.abs(raw.coeff1 - reference['coeff1']).max()
    assert difference / np.abs(reference['coeff1']).max() < 1e-8
    np.testing.assert_allclose(raw.energies_off, reference['e0_off'],
                               atol=1e-10)


def test_reexpansion_does_not_mix_forbidden_into_allowed(case, unexpanded):
    """
    BDDpy re-expands the masked model; BDD re-expands the raw array, forbidden
    values included, and masks only at evaluation. The two agree on every
    allowed coefficient, and this test pins that.

    They agree because the Taylor shift mixes orders only within a single
    matrix element along a single mode, and the minimum of a non-degenerate
    state lies along totally symmetric modes only. Along such a mode every
    element is either allowed at all orders or forbidden at all orders, so a
    forbidden value can only ever shift into another forbidden slot.

    (An earlier version of this test claimed 1.9e-3 eV of contamination. That
    figure was the largest forbidden coefficient itself, which BDD's array
    keeps and BDDpy's zeroes -- not leakage into allowed terms.)
    """
    config, system, _, model, _ = case

    # BDD's procedure applied to BDDpy's fit: shift the raw array, forbidden
    # values and all, to the same minimum.
    raw = VibronicModel(
        energies=unexpanded.energies.copy(),
        frequencies=unexpanded.frequencies,
        coeff1=unexpanded.coeff1_fitted.copy(),
        coeff2=unexpanded.coeff2_fitted.copy(),
        energies_off=unexpanded.energies_off.copy(),
        masks=unexpanded.masks, system=system, config=config)
    reexpand.reexpand(raw, state=1, qmin=model.qmin)

    allowed = model.masks.coeff1
    assert np.abs(model.coeff1[allowed] - raw.coeff1[allowed]).max() < 1e-12

    # The visible difference: BDDpy's array holds zeros where BDD's holds the
    # forbidden values, so that is all the raw array should differ by.
    assert (model.coeff1[~allowed] == 0).all()
    assert np.abs(raw.coeff1[~allowed]).max() > 1e-4


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def test_multiqd_operator_file_is_written(case, tmp_path):
    """
    Only structural checks: the coefficients legitimately differ from the
    Fortran's, so byte identity is neither achievable nor desirable here.
    """
    from bddpy.operators import multiqd

    _, _, _, model, _ = case
    written = tmp_path / 'test.sop'
    with legacy_constants.legacy():
        multiqd.write(model, str(written))

    text = written.read_text()
    assert 'eps_' in text
    assert '# Energies' in text


def test_mctdh_operator_file_can_be_written(case, tmp_path):
    """
    The file BDD cannot produce: it aborts with a format/variable-type
    mismatch as soon as an off-diagonal zeroth-order constant clears the print
    threshold, which re-expansion guarantees.
    """
    from bddpy.operators import mctdh

    _, _, _, model, _ = case
    written = tmp_path / 'test.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(written))

    text = written.read_text()
    assert 'eps_' in text
    assert 'Zeroth-order potential: off-diagonal couplings' in text
