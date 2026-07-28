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


# ---------------------------------------------------------------------------
# The expansion centre
# ---------------------------------------------------------------------------


def test_minimum_matches_the_fortran(case):
    """
    Located by SciPy's BFGS rather than BDD's hand-rolled one, so agreement is
    to the convergence tolerance rather than to machine precision.
    """
    _, _, _, model, reference = case
    np.testing.assert_allclose(model.qmin, reference['qmin_re'], atol=1e-6)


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
    uses: the *unmasked* coefficient array.

    BDDpy's own re-expansion deliberately differs -- see
    test_reexpansion_uses_the_model_not_the_raw_fit -- so this is the only way
    to compare the shift formula directly.
    """
    config, system, _, _, reference = case

    raw = VibronicModel(
        energies=unexpanded.energies.copy(),
        frequencies=unexpanded.frequencies,
        coeff1=unexpanded.coeff1_fitted.copy(),
        coeff2=unexpanded.coeff2_fitted.copy(),
        energies_off=unexpanded.energies_off.copy(),
        masks=unexpanded.masks, system=system, config=config)

    reexpand.reexpand(raw, state=1, qmin=reference['qmin_re'])

    difference = np.abs(raw.coeff1 - reference['coeff1']).max()
    assert difference / np.abs(reference['coeff1']).max() < 1e-8
    np.testing.assert_allclose(raw.energies_off, reference['e0_off'],
                               atol=1e-10)


def test_reexpansion_uses_the_model_not_the_raw_fit(case, reference=None):
    """
    A deliberate divergence from BDD.

    The Taylor shift mixes orders within a mode -- the new order-k coefficient
    draws on every order n >= k -- so re-expanding an array that still contains
    symmetry-forbidden values lets them contaminate allowed ones. BDD does
    exactly that, because it keeps the forbidden values in coeff1 and masks
    only at evaluation time. On this case the contamination reaches 1.9e-3 eV,
    nearly four times the 5e-4 eV operator print threshold, so it does reach
    the operator file.

    BDDpy re-expands the model, in which forbidden coefficients are already
    zero.
    """
    _, _, _, model, ref = case

    difference = np.abs(model.coeff1 - ref['coeff1']).max()
    assert difference > 1e-4, (
        'BDDpy now agrees with the Fortran here, which means it has started '
        'propagating symmetry-forbidden coefficients through the Taylor shift')

    assert (model.coeff1[~model.masks.coeff1] == 0).all()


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
