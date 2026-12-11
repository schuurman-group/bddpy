"""
Tests of the diabatic dipole expansion.

There is no reference deck for this and there cannot usefully be one: BDD's
GRaCI parser allocates the dipole array and never fills it, so the dipole data
is identically zero on the path BDDpy targets, and BDD's dipole coefficients
are shifted by one order in any case. The expansion is therefore tested by
constructing data from a known expansion and recovering it.
"""

import math

import numpy as np
import pytest

from bddpy import fit
from bddpy.config import KdcConfig
from bddpy.data import DiabaticData
from bddpy.fitting import fit_one_mode_dipole, indices
from bddpy.operators import mctdh, multiqd
from tests.unit.test_fit import _one_mode_grid, _system


def _dipole_data(nsta, nmodes, values, qvec, reference):
    """
    Build dipole data from a known expansion.

    ``values`` maps a power to its coefficient array, following the same ``n!``
    convention the fit uses, so recovering ``values`` is the test.
    """
    ngeom = qvec.shape[1]
    dipoles = np.zeros((nsta, nsta, 3, ngeom))
    dipoles += reference[:, :, :, None]

    for power, array in values.items():
        weight = qvec ** power / math.factorial(power)
        dipoles += np.einsum('mn,mijc->ijcn', weight, array)

    return dipoles


@pytest.fixture
def case():
    system = _system()
    nsta, nmodes, order = 2, system.nmodes, 4

    rng = np.random.RandomState(0)
    reference = rng.uniform(-0.5, 0.5, (nsta, nsta, 3))
    reference = 0.5 * (reference + reference.transpose(1, 0, 2))

    truth = {power: np.zeros((nmodes, nsta, nsta, 3))
             for power in (1, 3, 4)}
    truth[1][0, 0, 0, 2] = 0.31
    truth[1][0, 0, 1, 0] = truth[1][0, 1, 0, 0] = 0.17
    truth[3][1, 1, 1, 1] = 0.05
    truth[4][0, 0, 0, 0] = 0.02

    values = np.linspace(-2.0, 2.0, 19)
    values = values[np.abs(values) > 1e-3]
    qvec = np.hstack([_one_mode_grid(nmodes, mode, values)
                      for mode in range(nmodes)])

    dipoles = _dipole_data(nsta, nmodes, truth, qvec, reference)
    data = DiabaticData(qvec=qvec,
                        diabpot=np.zeros((nsta, nsta, qvec.shape[1])),
                        diabdip=dipoles)

    return system, data, truth, reference, order


class TestRecovery:

    def test_recovers_the_generating_coefficients(self, case):
        _, data, truth, _, order = case
        one_mode, _, _, _origin = indices.classify(data.qvec)
        fitted = fit_one_mode_dipole(data, one_mode, order)

        for power, array in truth.items():
            np.testing.assert_allclose(fitted[power], array, atol=1e-8,
                                       err_msg=f'order {power}')

    def test_orders_are_not_shifted(self, case):
        """
        The specific defect in BDD. Its design matrix has no constant column,
        so ``coeff(1)`` is the linear coefficient, but ``fill_coeffs1d_dipole``
        reads ``coeff(2)`` as the first-order term -- taking every coefficient
        one order too high and discarding the linear one entirely.

        Here a pure first-order expansion must appear at first order and
        nowhere else.
        """
        system, data, _, reference, order = case
        nsta, nmodes = 2, system.nmodes

        truth = {1: np.zeros((nmodes, nsta, nsta, 3))}
        truth[1][0, 0, 0, 0] = 0.4

        values = np.linspace(-2.0, 2.0, 15)
        values = values[np.abs(values) > 1e-3]
        qvec = _one_mode_grid(nmodes, 0, values)

        plain = DiabaticData(
            qvec=qvec,
            diabpot=np.zeros((nsta, nsta, qvec.shape[1])),
            diabdip=_dipole_data(nsta, nmodes, truth, qvec,
                                 np.zeros((nsta, nsta, 3))))

        one_mode, _, _, _origin = indices.classify(plain.qvec)
        fitted = fit_one_mode_dipole(plain, one_mode, order)

        assert fitted[1][0, 0, 0, 0] == pytest.approx(0.4, abs=1e-8)
        assert np.abs(fitted[3]).max() < 1e-8
        assert np.abs(fitted[4]).max() < 1e-8

    def test_constant_term_is_fitted_and_discarded(self, case):
        """
        The dipole data is not referenced to its value at the origin, unlike
        the potential, so the fit needs a constant term to absorb it. That
        constant must not leak into the reported coefficients.
        """
        system, _, _, _, order = case
        nsta, nmodes = 2, system.nmodes

        values = np.linspace(-2.0, 2.0, 15)
        values = values[np.abs(values) > 1e-3]
        qvec = _one_mode_grid(nmodes, 0, values)

        # A constant dipole, with no dependence on Q at all.
        constant = np.full((nsta, nsta, 3), 0.75)
        dipoles = np.repeat(constant[:, :, :, None], qvec.shape[1], axis=3)

        data = DiabaticData(qvec=qvec,
                            diabpot=np.zeros((nsta, nsta, qvec.shape[1])),
                            diabdip=dipoles)

        one_mode, _, _, _origin = indices.classify(data.qvec)
        fitted = fit_one_mode_dipole(data, one_mode, order)

        for array in fitted.values():
            assert np.abs(array).max() < 1e-8

    def test_matrices_are_symmetric(self, case):
        _, data, _, _, order = case
        one_mode, _, _, _origin = indices.classify(data.qvec)
        fitted = fit_one_mode_dipole(data, one_mode, order)

        for power in (1, 3, 4):
            np.testing.assert_allclose(
                fitted[power], fitted[power].transpose(0, 2, 1, 3), atol=1e-12)

    def test_data_without_dipoles_is_rejected(self, case):
        _, data, _, _, order = case
        plain = DiabaticData(qvec=data.qvec, diabpot=data.diabpot)
        one_mode, _, _, _origin = indices.classify(plain.qvec)

        with pytest.raises(ValueError, match='no diabatic dipole'):
            fit_one_mode_dipole(plain, one_mode, order)


class TestModelEvaluation:

    def test_model_reproduces_the_input_dipoles(self, case):
        system, data, _, reference, order = case
        config = KdcConfig(q0_energies=np.array([-100.0, -99.5]), order=order,
                           q0_dipole=reference)

        model = fit(system, config, data)

        assert model.has_dipoles
        predicted = model.dipole(data.qvec.T)
        actual = data.diabdip.transpose(3, 0, 1, 2)
        assert np.abs(predicted - actual).max() < 1e-8

    def test_dipole_requires_a_fitted_expansion(self):
        from bddpy.model import VibronicModel

        model = VibronicModel(energies=np.zeros(1), frequencies=np.zeros(1),
                              coeff1=np.zeros((1, 1, 1, 1)),
                              coeff2=np.zeros((1, 1, 1, 1)))
        with pytest.raises(ValueError, match='no dipole expansion'):
            model.dipole(np.zeros(1))


class TestOperatorWriters:
    """
    Both writers refuse dipoles rather than emitting output nobody has checked.
    """

    @pytest.mark.parametrize('writer', [mctdh, multiqd])
    def test_writers_decline_dipoles(self, case, writer, tmp_path):
        system, data, _, reference, order = case
        config = KdcConfig(q0_energies=np.array([-100.0, -99.5]), order=order,
                           q0_dipole=reference)
        model = fit(system, config, data)

        with pytest.raises(NotImplementedError, match='dipole expansion'):
            writer.write(model, str(tmp_path / 'x'))

    def test_writers_still_work_without_dipoles(self, case, tmp_path):
        system, data, _, _, order = case
        plain = DiabaticData(qvec=data.qvec, diabpot=data.diabpot)
        config = KdcConfig(q0_energies=np.array([-100.0, -99.5]), order=order)
        model = fit(system, config, plain)

        mctdh.write(model, str(tmp_path / 'a.op'))
        assert (tmp_path / 'a.op').exists()
