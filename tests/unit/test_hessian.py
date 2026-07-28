"""
Tests of the frequency file readers and format detection.
"""

import os

import numpy as np
import pytest

from bddpy import constants, hessian


DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
CH3_AOFORCE = os.path.abspath(os.path.join(DATA, 'ch3', 'aoforce.out'))


def test_detects_turbomole():
    assert hessian.detect_format(CH3_AOFORCE) == 'turbomole'


def test_detection_is_not_confused_by_control_keywords():
    """
    Turbomole output is full of $-prefixed control-file keywords, so a loose
    ORCA test keying on '$hessian' misidentifies an aoforce file. Detection
    must use the program banner, as BDD's is* functions do.
    """
    with open(CH3_AOFORCE, errors='replace') as handle:
        text = handle.read()
    assert '$' in text, 'fixture no longer exercises this case'
    assert hessian.detect_format(CH3_AOFORCE) == 'turbomole'


def test_detection_rejects_unknown_file(tmp_path):
    path = tmp_path / 'nonsense.out'
    path.write_text('this is not a frequency calculation\n')
    with pytest.raises(hessian.HessianFormatError, match='could not identify'):
        hessian.detect_format(str(path))


def test_detection_rejects_missing_file(tmp_path):
    with pytest.raises(hessian.HessianFormatError, match='no such'):
        hessian.detect_format(str(tmp_path / 'absent.out'))


def test_directory_without_fcm_is_not_cfour(tmp_path):
    with pytest.raises(hessian.HessianFormatError, match='no FCM'):
        hessian.detect_format(str(tmp_path))


def test_unported_format_fails_informatively(tmp_path):
    path = tmp_path / 'orca.hess'
    path.write_text('\n$orca_hessian_file\n\n$act_atom\n  0\n')
    assert hessian.detect_format(str(path)) == 'orca'
    with pytest.raises(NotImplementedError, match='has not been ported'):
        hessian.read(str(path))


class TestCh3Aoforce:
    """
    The methyl radical reference case. Values are checked against the
    aoforce output itself, so a parsing slip cannot pass.
    """

    @pytest.fixture
    def data(self):
        return hessian.read(CH3_AOFORCE)

    def test_geometry(self, data):
        assert data.natm == 4
        assert data.labels == ['C', 'H', 'H', 'H']
        np.testing.assert_array_equal(data.numbers, [6, 1, 1, 1])
        assert data.coords.shape == (4, 3)
        # Coordinates are held in Bohr, as printed by aoforce.
        np.testing.assert_allclose(data.coords[1], [0.0, 0.0, 2.03957520],
                                   atol=1e-8)

    def test_masses_come_from_the_bdd_table(self, data):
        """
        Masses must be looked up from BDD's table by atomic number, not read
        from the file, so that isotope handling matches.
        """
        np.testing.assert_allclose(
            data.masses,
            [constants.active.mass('C')] + [constants.active.mass('H')] * 3)

    def test_zero_frequency_modes_are_dropped(self, data):
        """3N = 12 modes are printed; the 6 translations and rotations go."""
        assert data.nmodes == 6

    def test_frequencies(self, data):
        wavenumbers = data.frequencies / constants.active.INVCM2EV
        np.testing.assert_allclose(
            wavenumbers,
            [537.12, 1408.17, 1408.19, 3110.03, 3285.37, 3285.52],
            atol=1e-8)

    def test_frequencies_are_in_electron_volts(self, data):
        assert data.frequencies[0] == pytest.approx(537.12 * constants.active.INVCM2EV)

    def test_modes_are_mass_weighted(self, data):
        """
        aoforce prints unweighted displacements, normalised to unity. After
        weighting by sqrt(mass) the columns are no longer unit norm, which is
        the observable signature that the weighting was applied.
        """
        norms = np.linalg.norm(data.modes, axis=0)
        assert np.all(norms > 1.0)

    def test_mode_shape(self, data):
        assert data.modes.shape == (data.ncoo, data.nmodes)

    def test_program_symmetry_labels_are_captured(self, data):
        # This calculation was run without symmetry, so aoforce labels
        # everything 'a'. Captured verbatim; BDDpy assigns its own.
        assert data.mode_labels == ['a'] * 6

    def test_coordinate_masses(self, data):
        expanded = data.coordinate_masses()
        assert expanded.shape == (data.ncoo,)
        np.testing.assert_allclose(expanded[0:3], data.masses[0])
