"""
Tests of the re-expansion, on constructed models where the answer is known
analytically.

The exactness of the transformation is the property worth testing hardest: it
is what distinguishes a change of expansion centre from a refit, and it holds
independently of any reference output.
"""

import numpy as np
import pytest

from bddpy import reexpand
from bddpy.model import VibronicModel
from bddpy.reexpand import ReexpansionError


def _model(nsta=2, nmodes=2, order=4):
    return VibronicModel(
        energies=np.linspace(0.0, 2.0, nsta),
        frequencies=np.linspace(0.1, 0.3, nmodes),
        coeff1=np.zeros((nmodes, nsta, nsta, order)),
        coeff2=np.zeros((nmodes, nmodes, nsta, nsta)),
    )


class TestShiftedOneMode:
    """The binomial identity the whole transformation rests on."""

    def test_zero_shift_changes_nothing(self):
        coefficients = np.array([0.3, -0.2, 0.05, 0.01])
        constant, shifted = reexpand._shifted_one_mode(coefficients, 0.0, 4)

        assert constant == 0.0
        np.testing.assert_allclose(shifted, coefficients)

    def test_reproduces_the_polynomial_at_the_new_origin(self):
        """
        Shifting and then evaluating at Q - q must give the same value as
        evaluating the original at Q, for any Q.
        """
        import math

        coefficients = np.array([0.3, -0.2, 0.05, 0.01])
        order, shift = 4, 0.7

        constant, shifted = reexpand._shifted_one_mode(coefficients, shift,
                                                       order)

        def evaluate(values, x):
            return sum(values[n - 1] * x ** n / math.factorial(n)
                       for n in range(1, order + 1))

        for point in (-1.5, -0.3, 0.0, 0.8, 2.1):
            original = evaluate(coefficients, point)
            moved = constant + evaluate(shifted, point - shift)
            assert moved == pytest.approx(original, abs=1e-12)

    def test_shifting_twice_equals_shifting_once(self):
        """The shifts compose, as a change of origin must."""
        import math

        coefficients = np.array([0.3, -0.2, 0.05, 0.01])
        order = 4

        first_constant, once = reexpand._shifted_one_mode(coefficients, 0.4,
                                                          order)
        second_constant, twice = reexpand._shifted_one_mode(once, 0.3, order)
        direct_constant, direct = reexpand._shifted_one_mode(coefficients, 0.7,
                                                             order)

        np.testing.assert_allclose(twice, direct, atol=1e-12)
        assert first_constant + second_constant == pytest.approx(
            direct_constant, abs=1e-12)


class TestFindMinimum:

    def test_finds_the_minimum_of_a_displaced_harmonic_well(self):
        """
        A single state with a linear term has its minimum at
        Q = -kappa / omega, which is available in closed form.
        """
        model = _model(nsta=1, nmodes=1, order=2)
        kappa = 0.08
        model.coeff1[0, 0, 0, 0] = kappa

        qmin, energy = reexpand.find_minimum(model, state=1)

        expected = -kappa / model.frequencies[0]
        assert qmin[0] == pytest.approx(expected, abs=1e-6)
        assert energy == pytest.approx(
            -0.5 * kappa ** 2 / model.frequencies[0], abs=1e-8)

    def test_origin_is_already_a_minimum_when_there_is_no_gradient(self):
        model = _model(nsta=1, nmodes=2, order=2)
        qmin, _ = reexpand.find_minimum(model, state=1)
        np.testing.assert_allclose(qmin, 0.0, atol=1e-6)

    def test_out_of_range_state_is_rejected(self):
        model = _model(nsta=2)
        with pytest.raises(ValueError, match='out of range'):
            reexpand.find_minimum(model, state=5)

    def test_unbound_surface_fails_rather_than_returning_nonsense(self):
        """A surface with negative curvature has no minimum to find."""
        model = _model(nsta=1, nmodes=1, order=2)
        # Drive the total curvature negative.
        model.coeff1[0, 0, 0, 1] = -5.0 * model.frequencies[0]

        with pytest.raises((ReexpansionError, ValueError)):
            reexpand.find_minimum(model, state=1)


class TestReexpand:

    @pytest.fixture
    def model(self):
        built = _model(nsta=2, nmodes=2, order=3)
        built.coeff1[0, 0, 0, 0] = 0.09
        built.coeff1[1, 1, 1, 0] = -0.05
        built.coeff1[0, 0, 1, 0] = built.coeff1[0, 1, 0, 0] = 0.04
        built.coeff1[1, 0, 0, 2] = 0.02
        built.coeff2[0, 1, 0, 0] = built.coeff2[1, 0, 0, 0] = 0.03
        return built

    def test_surfaces_are_unchanged(self, model):
        """The defining property: this is a change of origin, not a refit."""
        import copy

        original = copy.deepcopy(model)
        qmin = reexpand.reexpand(model, state=1)

        rng = np.random.RandomState(0)
        grid = rng.uniform(-2.0, 2.0, (64, model.nmodes))

        np.testing.assert_allclose(model.adiabatic(grid - qmin),
                                   original.adiabatic(grid), atol=1e-10)

    def test_diabatic_matrix_is_unchanged_too(self, model):
        import copy

        original = copy.deepcopy(model)
        qmin = reexpand.reexpand(model, state=1)

        rng = np.random.RandomState(1)
        grid = rng.uniform(-1.5, 1.5, (32, model.nmodes))

        np.testing.assert_allclose(model.diabatic(grid - qmin),
                                   original.diabatic(grid), atol=1e-10)

    def test_bilinear_coefficients_are_untouched(self, model):
        import copy

        original = copy.deepcopy(model)
        reexpand.reexpand(model, state=1)
        np.testing.assert_array_equal(model.coeff2, original.coeff2)

    def test_an_explicit_centre_is_honoured(self, model):
        centre = np.array([0.3, -0.2])
        qmin = reexpand.reexpand(model, state=1, qmin=centre)
        np.testing.assert_array_equal(qmin, centre)

    def test_zero_shift_is_a_no_op(self, model):
        import copy

        original = copy.deepcopy(model)
        reexpand.reexpand(model, state=1, qmin=np.zeros(model.nmodes))

        np.testing.assert_allclose(model.coeff1, original.coeff1, atol=1e-14)
        np.testing.assert_allclose(model.energies, original.energies,
                                   atol=1e-14)
        assert not np.any(model.energies_off)

    def test_records_what_it_did(self, model):
        reexpand.reexpand(model, state=2)
        assert model.reexpanded_state == 2
        assert model.qmin is not None

    def test_diagnostics_report_an_exact_round_trip(self, model):
        import copy

        original = copy.deepcopy(model)
        qmin = reexpand.reexpand(model, state=1)
        result = reexpand.diagnostics(model, original, 1, qmin)

        assert result['roundtrip_error'] < 1e-10
        assert result['adiabatic_gradient_norm'] < 1e-6

        text = reexpand.describe(result)
        assert 'Re-expansion' in text


class TestDecoupledState:
    """
    When the chosen state is decoupled from the others, the diabatic and
    adiabatic pictures coincide at the minimum and its on-diagonal first-order
    coefficients must vanish there. That is the case the documentation singles
    out, and it is worth pinning because it is the only one in which the
    intuitive expectation holds.
    """

    def test_gradient_vanishes_for_a_decoupled_state(self):
        model = _model(nsta=2, nmodes=2, order=2)
        model.coeff1[0, 0, 0, 0] = 0.06
        model.coeff1[1, 0, 0, 0] = -0.03
        # No coupling between the two states at all.

        reexpand.reexpand(model, state=1)

        np.testing.assert_allclose(model.coeff1[:, 0, 0, 0], 0.0, atol=1e-8)

    def test_gradient_need_not_vanish_for_a_coupled_state(self):
        model = _model(nsta=2, nmodes=2, order=2)
        model.coeff1[0, 0, 0, 0] = 0.06
        model.coeff1[0, 0, 1, 0] = model.coeff1[0, 1, 0, 0] = 0.12

        reexpand.reexpand(model, state=1)

        # The adiabatic gradient vanishes; the diabatic one does not.
        assert np.abs(model.coeff1[:, 0, 0, 0]).max() > 1e-6
