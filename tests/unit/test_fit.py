"""
Tests of the fitting machinery on constructed data.

The reference decks use one-dimensional cuts only, so the bilinear path has no
regression coverage. Here a model is chosen, data is generated from it exactly,
and the fit must recover it. That also verifies round-trip consistency between
:func:`bddpy.fit` and :class:`bddpy.model.VibronicModel`, which the
Fortran comparison alone cannot.
"""

import numpy as np
import pytest

from bddpy import constants
from bddpy.config import KdcConfig
from bddpy.data import DiabaticData
from bddpy.fitting import fit, indices
from bddpy.model import VibronicModel
from bddpy.system import System


def _system(frequencies=(0.15, 0.20, 0.45)):
    """
    Water: three atoms, and therefore exactly three vibrational modes.

    The mode vectors are arbitrary -- the fit never looks at them, only at the
    normal coordinates -- but the count must be 3N-6, which System enforces.
    """
    nmodes = len(frequencies)
    coords = np.array([[0.0, 0.0, 0.117],
                       [0.0, 0.757, -0.469],
                       [0.0, -0.757, -0.469]]) * constants.active.ANG2BOHR
    masses = constants.masses_from_labels(['O', 'H', 'H'])

    rng = np.random.RandomState(0)
    modes = rng.normal(size=(9, nmodes))

    return System.from_arrays(
        labels=['O', 'H', 'H'],
        numbers=np.array([8, 1, 1]),
        coords=coords,
        masses=masses,
        frequencies=np.array(frequencies),
        modes=modes,
    )


def _make_data(model, qvec, reference_energies):
    """Generate exact ab initio data from a model, in Hartree."""
    hartree = constants.active.EH2EV
    matrices = model.diabatic(qvec.T)                    # (ngeom, nsta, nsta)

    diabpot = matrices.transpose(1, 2, 0) / hartree
    # Undo the referencing: the fit expects absolute diagonal energies.
    diagonal = np.arange(model.nsta)
    diabpot[diagonal, diagonal, :] += reference_energies[0]

    return DiabaticData(qvec=qvec, diabpot=diabpot)


def _one_mode_grid(nmodes, mode, values):
    """Points displaced along a single mode."""
    grid = np.zeros((nmodes, len(values)))
    grid[mode] = values
    return grid


def _two_mode_grid(nmodes, first, second, values):
    """Points on a diagonal cut through two modes."""
    grid = np.zeros((nmodes, len(values)))
    grid[first] = values / np.sqrt(2.0)
    grid[second] = values / np.sqrt(2.0)
    return grid


class TestOneModeRoundTrip:

    @pytest.fixture
    def setup(self):
        system = _system()
        nsta, order = 2, 4
        reference = np.array([-100.0, -99.7])

        truth = VibronicModel(
            energies=(reference - reference[0]) * constants.active.EH2EV,
            frequencies=system.frequencies,
            coeff1=np.zeros((system.nmodes, nsta, nsta, order)),
            coeff2=np.zeros((system.nmodes, system.nmodes, nsta, nsta)),
        )
        # A first-order intrastate gradient, an interstate coupling, and an
        # anharmonic correction.
        truth.coeff1[0, 0, 0, 0] = 0.20
        truth.coeff1[0, 1, 1, 0] = -0.15
        truth.coeff1[0, 0, 1, 0] = truth.coeff1[0, 1, 0, 0] = 0.08
        truth.coeff1[1, 0, 0, 2] = 0.03

        values = np.linspace(-2.0, 2.0, 21)
        values = values[np.abs(values) > 1e-3]
        qvec = np.hstack([_one_mode_grid(system.nmodes, 0, values),
                          _one_mode_grid(system.nmodes, 1, values)])

        data = _make_data(truth, qvec, reference)
        config = KdcConfig(q0_energies=reference, order=order)
        return system, config, data, truth

    def test_recovers_the_generating_coefficients(self, setup):
        system, config, data, truth = setup
        model = fit(system, config, data)
        np.testing.assert_allclose(model.coeff1, truth.coeff1, atol=1e-8)

    def test_recovers_the_vertical_energies(self, setup):
        system, config, data, truth = setup
        model = fit(system, config, data)
        np.testing.assert_allclose(model.energies, truth.energies, atol=1e-10)

    def test_exact_data_gives_a_vanishing_rmsd(self, setup):
        system, config, data, _ = setup
        model = fit(system, config, data)
        assert model.rmsd < 1e-8

    def test_model_reproduces_the_input_data(self, setup):
        system, config, data, _ = setup
        model = fit(system, config, data)
        residuals = model.residuals(data, reference_energy=config.q0_energies[0])
        assert np.abs(residuals).max() < 1e-8

    @pytest.mark.parametrize('method', ['lstsq', 'normal_equations'])
    def test_both_solvers_recover_the_model(self, setup, method):
        system, config, data, truth = setup
        model = fit(system, config, data, method=method)
        np.testing.assert_allclose(model.coeff1, truth.coeff1, atol=1e-7)


class TestTwoModeRoundTrip:
    """
    The bilinear path, which no reference deck covers.
    """

    @pytest.fixture
    def setup(self):
        system = _system()
        nsta, order = 2, 2
        reference = np.array([-100.0, -99.5])

        truth = VibronicModel(
            energies=(reference - reference[0]) * constants.active.EH2EV,
            frequencies=system.frequencies,
            coeff1=np.zeros((system.nmodes, nsta, nsta, order)),
            coeff2=np.zeros((system.nmodes, system.nmodes, nsta, nsta)),
        )
        truth.coeff1[0, 0, 0, 0] = 0.10
        truth.coeff1[1, 1, 1, 0] = -0.05

        gamma = 0.042
        truth.coeff2[0, 1, 0, 0] = truth.coeff2[1, 0, 0, 0] = gamma

        values = np.linspace(-2.0, 2.0, 15)
        values = values[np.abs(values) > 1e-3]
        qvec = np.hstack([
            _one_mode_grid(system.nmodes, 0, values),
            _one_mode_grid(system.nmodes, 1, values),
            _two_mode_grid(system.nmodes, 0, 1, values),
        ])

        data = _make_data(truth, qvec, reference)
        config = KdcConfig(q0_energies=reference, order=order)
        return system, config, data, truth, gamma

    def test_points_are_classified_as_one_and_two_mode(self, setup):
        _, _, data, _, _ = setup
        one_mode, two_mode, unused, _origin = indices.classify(data.qvec)

        assert set(one_mode) == {0, 1}
        assert set(two_mode) == {(0, 1)}
        assert len(unused) == 0

    def test_recovers_the_bilinear_coefficient(self, setup):
        system, config, data, _, gamma = setup
        model = fit(system, config, data)
        assert model.coeff2[0, 1, 0, 0] == pytest.approx(gamma, abs=1e-8)

    def test_bilinear_coefficient_is_symmetrised(self, setup):
        system, config, data, _, gamma = setup
        model = fit(system, config, data)
        assert model.coeff2[1, 0, 0, 0] == pytest.approx(gamma, abs=1e-8)

    def test_one_mode_coefficients_are_unaffected(self, setup):
        system, config, data, truth, _ = setup
        model = fit(system, config, data)
        np.testing.assert_allclose(model.coeff1, truth.coeff1, atol=1e-8)

    def test_exact_data_gives_a_vanishing_rmsd(self, setup):
        system, config, data, _, _ = setup
        model = fit(system, config, data)
        assert model.rmsd < 1e-8

    def test_two_mode_rmsd_is_reported_per_pair(self, setup):
        system, config, data, _, _ = setup
        model = fit(system, config, data)
        assert set(model.rmsd_2mode) == {(0, 1)}

    def test_bdd_ratio_estimator_is_worse_on_noisy_data(self, setup):
        """
        With exact data both estimators agree. Adding noise separates them, and
        the closed-form solution must give the lower RMSD.
        """
        system, config, data, _, _ = setup

        rng = np.random.RandomState(2)
        noisy = DiabaticData(
            qvec=data.qvec,
            diabpot=data.diabpot + rng.normal(scale=1e-5,
                                              size=data.diabpot.shape))
        noisy.symmetrise()

        exact = fit(system, config, noisy, bilinear_method='exact')
        ratio = fit(system, config, noisy, bilinear_method='ratio')

        assert exact.rmsd <= ratio.rmsd


class TestPointClassification:

    def test_over_displaced_points_are_excluded_and_the_origin_is_kept(self):
        """
        A point with more than two modes displaced lies on no cut and is
        dropped. A point with none displaced is the opposite case -- it lies
        on every cut, and constrains the constant term they share -- so it is
        returned separately rather than counted as unused.
        """
        qvec = np.array([
            [0.0, 1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ])
        one_mode, two_mode, unused, origin = indices.classify(qvec)

        assert set(one_mode) == {0, 1}
        assert set(two_mode) == {(0, 1)}
        np.testing.assert_array_equal(unused, [4])
        np.testing.assert_array_equal(origin, [0])

    def test_threshold_is_configurable(self):
        from bddpy import tolerances

        qvec = np.array([[1.0], [1e-5]])
        one_mode, _, _, _origin = indices.classify(qvec)
        assert set(one_mode) == {0}

        with tolerances.override(mode_displacement=1e-9):
            _, two_mode, _, _origin = indices.classify(qvec)
        assert set(two_mode) == {(0, 1)}

    def test_describe_mentions_modes_without_points(self):
        qvec = np.array([[1.0], [0.0], [0.0]])
        one_mode, two_mode, unused, _origin = indices.classify(qvec)
        text = indices.describe(one_mode, two_mode, unused, nmodes=3)
        assert 'modes with no points' in text


class TestUnfittedModes:
    """
    A mode with no ab initio points must fall back to the harmonic
    approximation, not to a flat potential.

    BDD subtracts the harmonic baseline from every mode unconditionally, so an
    unsampled mode ends up with a stored second-order coefficient of exactly
    -omega. Its diagonal potential is then 0.5*omega*Q**2 - 0.5*omega*Q**2 = 0
    and the mode has no restoring force at all. This arises whenever a subset
    of modes is sampled, which is a common way to run these calculations.
    """

    @pytest.fixture
    def model(self):
        system = _system()
        nsta, order = 2, 2
        reference = np.array([-100.0, -99.7])

        truth = VibronicModel(
            energies=(reference - reference[0]) * constants.active.EH2EV,
            frequencies=system.frequencies,
            coeff1=np.zeros((system.nmodes, nsta, nsta, order)),
            coeff2=np.zeros((system.nmodes, system.nmodes, nsta, nsta)),
        )
        truth.coeff1[0, 0, 0, 0] = 0.20

        values = np.linspace(-2.0, 2.0, 15)
        values = values[np.abs(values) > 1e-3]
        # Only mode 0 is sampled; modes 1 and 2 have no points.
        qvec = _one_mode_grid(system.nmodes, 0, values)

        data = _make_data(truth, qvec, reference)
        config = KdcConfig(q0_energies=reference, order=order)
        return system, fit(system, config, data)

    def test_unsampled_modes_have_no_stored_coefficients(self, model):
        _, fitted = model
        assert (fitted.coeff1[1] == 0).all()
        assert (fitted.coeff1[2] == 0).all()

    def test_unsampled_modes_keep_their_harmonic_potential(self, model):
        system, fitted = model
        for mode in (1, 2):
            q = np.zeros(system.nmodes)
            q[mode] = 1.5
            expected = 0.5 * system.frequencies[mode] * 1.5 ** 2
            assert fitted.diabatic(q)[0, 0] == pytest.approx(expected)

    def test_sampled_mode_is_unaffected(self, model):
        _, fitted = model
        assert fitted.coeff1[0, 0, 0, 0] == pytest.approx(0.20, abs=1e-9)
