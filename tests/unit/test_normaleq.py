"""
Tests of the least-squares solvers.

The ch3 reference decks use one-dimensional cuts only, so the bilinear path is
not exercised by any regression case. It is tested here on constructed data
where the right answer is known.
"""

import numpy as np
import pytest

from bddpy import tolerances
from bddpy.fitting import normaleq


class TestDesignMatrices:

    def test_polynomial_design_has_no_constant_column(self):
        """
        The reference value is subtracted before fitting, so the expansion must
        vanish at the origin. A constant column would let it drift.
        """
        design = normaleq.polynomial_design([1.0, 2.0], order=3)
        assert design.shape == (2, 3)
        np.testing.assert_allclose(design[0], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(design[1], [2.0, 4.0, 8.0])

    def test_design_with_constant_starts_at_order_zero(self):
        design = normaleq.polynomial_design_with_constant([2.0], order=2)
        np.testing.assert_allclose(design[0], [1.0, 2.0, 4.0])


class TestWeights:

    def test_zero_factor_gives_unit_weights(self):
        values = np.array([1.0, 5.0, 2.0])
        np.testing.assert_allclose(normaleq.weights(values, 0.0), 1.0)

    def test_weights_favour_the_minimum(self):
        values = np.array([0.0, 1.0, 2.0])
        weights = normaleq.weights(values, 1.0)

        assert weights[0] == pytest.approx(1.0)
        assert weights[0] > weights[1] > weights[2]

    def test_weight_form_matches_the_definition(self):
        values = np.array([0.0, 1.0])
        weights = normaleq.weights(values, 0.5)
        np.testing.assert_allclose(weights, np.exp(-0.5 * values) ** 2)


class TestSolvers:

    @pytest.fixture
    def problem(self):
        rng = np.random.RandomState(0)
        coordinates = np.linspace(-2.0, 2.0, 25)
        design = normaleq.polynomial_design(coordinates, order=4)
        truth = np.array([0.3, -1.2, 0.05, 0.01])
        values = design @ truth + rng.normal(scale=1e-6, size=len(coordinates))
        return design, values, truth

    @pytest.mark.parametrize('method', normaleq.METHODS)
    def test_recovers_the_generating_coefficients(self, problem, method):
        design, values, truth = problem
        result = normaleq.solve(design, values, method=method)
        np.testing.assert_allclose(result.coefficients, truth, atol=1e-5)
        assert not result.rank_deficient

    def test_methods_agree_on_a_well_conditioned_problem(self, problem):
        design, values, _ = problem
        stable = normaleq.solve(design, values, method='lstsq')
        classic = normaleq.solve(design, values, method='normal_equations')
        np.testing.assert_allclose(stable.coefficients, classic.coefficients,
                                   rtol=1e-8)

    def test_normal_equations_square_the_condition_number(self, problem):
        """
        The reason the stable solver is the default. For a Vandermonde design
        matrix the squaring is severe, and it worsens with expansion order.
        """
        design, _, _ = problem
        condition = np.linalg.cond(design)
        squared = np.linalg.cond(design.T @ design)
        assert squared == pytest.approx(condition ** 2, rel=1e-6)

    def test_weighting_changes_the_answer(self, problem):
        design, values, _ = problem
        weights = normaleq.weights(values, 1.0)

        unweighted = normaleq.solve(design, values, method='lstsq')
        weighted = normaleq.solve(design, values, weight=weights,
                                  method='lstsq')
        assert not np.allclose(unweighted.coefficients, weighted.coefficients)

    def test_rank_deficiency_is_reported(self):
        """A duplicated column leaves a direction undetermined by the data."""
        design = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        values = np.array([1.0, 2.0, 3.0])

        for method in normaleq.METHODS:
            result = normaleq.solve(design, values, method=method)
            assert result.rank_deficient, method

    def test_absolute_cutoff_is_used_not_a_relative_one(self):
        """
        BDD discards singular values below an absolute 1e-10, whereas
        numpy.linalg.pinv would use a cutoff relative to the largest singular
        value. On a badly scaled problem the two disagree about whether the fit
        is rank deficient.
        """
        design = np.diag([1e6, 1e-12])
        values = np.array([1.0, 1.0])

        result = normaleq.solve(design, values, method='normal_equations')
        assert result.rank_deficient

        # A relative cutoff at numpy's default would also drop it here, so
        # check the threshold is genuinely consulted by loosening it.
        with tolerances.override(svd_inverse_cutoff=1e-30):
            loose = normaleq.solve(design, values, method='normal_equations')
        assert not loose.rank_deficient

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match='unknown solver method'):
            normaleq.solve(np.eye(2), np.ones(2), method='magic')


class TestBilinearCoefficient:
    """
    The single bilinear parameter. BDD solves this two different ways, neither
    of them the exact least-squares solution that is available in closed form.
    """

    @pytest.fixture
    def data(self):
        rng = np.random.RandomState(1)
        q1 = np.linspace(-3.0, 3.0, 21)
        q2 = q1.copy()                       # a diagonal 2D cut
        products = q1 * q2
        residuals = 0.37 * products + rng.normal(scale=0.01, size=len(q1))
        return products, residuals

    def test_exact_recovers_a_noiseless_coefficient(self):
        products = np.array([1.0, 4.0, 9.0])
        residuals = 0.5 * products
        assert normaleq.bilinear_coefficient(products, residuals) == \
            pytest.approx(0.5)

    def test_ratio_also_exact_when_the_model_fits_perfectly(self):
        """
        BDD's estimator is exact for noiseless data, which is presumably why it
        went unnoticed.
        """
        products = np.array([1.0, 4.0, 9.0])
        residuals = 0.5 * products
        assert normaleq.bilinear_coefficient(
            products, residuals, method='ratio') == pytest.approx(0.5)

    def test_exact_minimises_the_squared_error_and_the_ratio_does_not(self, data):
        """
        The substantive claim. With any residual error BDD's ``nmeq_bilinear``
        computes sum(r)/sum(p), which weights each point by p rather than p**2
        and is not the least-squares estimator.
        """
        products, residuals = data

        exact = normaleq.bilinear_coefficient(products, residuals)
        ratio = normaleq.bilinear_coefficient(products, residuals,
                                              method='ratio')

        def sse(coefficient):
            return float(np.sum((residuals - coefficient * products) ** 2))

        assert exact != pytest.approx(ratio)
        assert sse(exact) < sse(ratio)

    def test_exact_beats_any_perturbation(self, data):
        """It is a genuine minimum, not merely better than one alternative."""
        products, residuals = data
        exact = normaleq.bilinear_coefficient(products, residuals)

        def sse(coefficient):
            return float(np.sum((residuals - coefficient * products) ** 2))

        for delta in (-1e-3, -1e-5, 1e-5, 1e-3):
            assert sse(exact) <= sse(exact + delta)

    def test_degenerate_input_gives_zero(self):
        products = np.zeros(5)
        residuals = np.ones(5)
        assert normaleq.bilinear_coefficient(products, residuals) == 0.0
        assert normaleq.bilinear_coefficient(products, residuals,
                                             method='ratio') == 0.0

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match='unknown bilinear method'):
            normaleq.bilinear_coefficient([1.0], [1.0], method='magic')
