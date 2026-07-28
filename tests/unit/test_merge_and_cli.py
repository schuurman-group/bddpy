"""
Tests of model merging, plotting, and the command line entry points.
"""

import os

import numpy as np
import pytest

from bddpy import merge, plot
from bddpy.config import KdcConfig
from bddpy.data import DiabaticData
from bddpy.fitting import masks as _masks
from bddpy.model import VibronicModel


def _model(nsta, nmodes=2, order=2, offset=0.0):
    built = VibronicModel(
        energies=offset + np.linspace(0.0, nsta - 1.0, nsta),
        frequencies=np.linspace(0.1, 0.2, nmodes),
        coeff1=np.zeros((nmodes, nsta, nsta, order)),
        coeff2=np.zeros((nmodes, nmodes, nsta, nsta)),
    )
    built.coeff1[0, 0, 0, 0] = 0.1 + offset
    built.masks = _masks.build(np.zeros(nsta, dtype=int),
                               np.zeros(nmodes, dtype=int), order)
    return built


class TestMerge:

    def test_states_are_concatenated(self):
        merged = merge.merge(_model(2), _model(3, offset=5.0))
        assert merged.nsta == 5
        assert merged.nmodes == 2

    def test_energies_are_concatenated_in_order(self):
        first, second = _model(2), _model(3, offset=5.0)
        merged = merge.merge(first, second)

        np.testing.assert_array_equal(merged.energies[:2], first.energies)
        np.testing.assert_array_equal(merged.energies[2:], second.energies)

    def test_the_two_groups_are_uncoupled(self):
        """
        The defining property. Any coupling between the two sets has to be
        added afterwards, by a spin-orbit or transition dipole operator.
        """
        merged = merge.merge(_model(2), _model(3, offset=5.0))

        assert not merged.coeff1[:, :2, 2:, :].any()
        assert not merged.coeff1[:, 2:, :2, :].any()
        assert not merged.energies_off[:2, 2:].any()

    def test_each_block_keeps_its_own_coefficients(self):
        first, second = _model(2), _model(3, offset=5.0)
        merged = merge.merge(first, second)

        np.testing.assert_array_equal(merged.coeff1[:, :2, :2, :],
                                      first.coeff1)
        np.testing.assert_array_equal(merged.coeff1[:, 2:, 2:, :],
                                      second.coeff1)

    def test_masks_forbid_the_off_diagonal_blocks(self):
        merged = merge.merge(_model(2), _model(3, offset=5.0))
        assert merged.masks is not None
        assert not merged.masks.coeff1[:, :2, 2:, :].any()

    def test_surfaces_are_the_union_of_the_two_sets(self):
        """
        A block diagonal matrix has the eigenvalues of its blocks, so the
        merged model's surfaces must be exactly the two originals' together.
        """
        first, second = _model(2), _model(3, offset=5.0)
        merged = merge.merge(first, second)

        rng = np.random.RandomState(0)
        grid = rng.uniform(-2.0, 2.0, (16, merged.nmodes))

        expected = np.sort(np.hstack([first.adiabatic(grid),
                                      second.adiabatic(grid)]), axis=1)
        np.testing.assert_allclose(merged.adiabatic(grid), expected,
                                   atol=1e-12)

    def test_mismatched_modes_are_rejected(self):
        with pytest.raises(ValueError, match='different numbers of normal'):
            merge.merge(_model(2, nmodes=2), _model(2, nmodes=3))

    def test_mismatched_order_is_rejected(self):
        with pytest.raises(ValueError, match='different expansion orders'):
            merge.merge(_model(2, order=2), _model(2, order=4))

    def test_mismatched_frequencies_are_rejected(self):
        """
        Merging models fitted over different vibrational problems is
        meaningless, and would otherwise fail silently.
        """
        first, second = _model(2), _model(2)
        second.frequencies = second.frequencies + 0.01

        with pytest.raises(ValueError, match='different normal modes'):
            merge.merge(first, second)


class TestPlot:
    """
    Matplotlib is optional, so these skip when it is absent. The coordinate
    helpers are tested regardless, since they are pure NumPy.
    """

    def test_cut_coordinates_scan_one_mode(self):
        model = _model(2, nmodes=3)
        values, qvec = plot.cut_coordinates(model, 1, span=3.0, npoints=51)

        assert values[0] == -3.0 and values[-1] == 3.0
        np.testing.assert_allclose(qvec[:, 1], values)
        assert not qvec[:, 0].any()
        assert not qvec[:, 2].any()

    def test_diagonal_cut_matches_the_generation_convention(self):
        """
        The abscissa has to mean the same thing here as it does in the
        generated geometries, or the ab initio points land in the wrong place.
        """
        model = _model(2, nmodes=3)
        values, qvec = plot.cut_coordinates(model, 0, 2, span=2.0, npoints=11)

        np.testing.assert_allclose(qvec[:, 0], values / np.sqrt(2.0))
        np.testing.assert_allclose(np.linalg.norm(qvec, axis=1),
                                   np.abs(values))

    def test_asymmetric_span(self):
        model = _model(2)
        values, _ = plot.cut_coordinates(model, 0, span=(-1.0, 4.0),
                                         npoints=11)
        assert values[0] == -1.0 and values[-1] == 4.0

    def test_ab_initio_points_are_selected_by_cut(self):
        model = _model(2, nmodes=2)

        qvec = np.zeros((2, 6))
        qvec[0, :3] = [-1.0, 1.0, 2.0]          # on the mode-0 cut
        qvec[1, 3:] = [-1.0, 1.0, 2.0]          # on the mode-1 cut

        data = DiabaticData(qvec=qvec, diabpot=np.zeros((2, 2, 6)))
        model.config = KdcConfig(q0_energies=np.zeros(2))

        values, energies = plot.ab_initio_points(data, model, 0)
        assert len(values) == 3
        np.testing.assert_allclose(values, [-1.0, 1.0, 2.0])
        assert energies.shape == (3, 2)

    def test_no_points_on_an_unsampled_cut(self):
        model = _model(2, nmodes=3)
        model.config = KdcConfig(q0_energies=np.zeros(2))
        data = DiabaticData(qvec=np.zeros((3, 2)),
                            diabpot=np.zeros((2, 2, 2)))

        values, energies = plot.ab_initio_points(data, model, 2)
        assert len(values) == 0
        assert energies.shape == (0, 2)

    def test_plot_cut_produces_an_axis(self):
        pytest.importorskip('matplotlib')
        import matplotlib
        matplotlib.use('Agg')

        model = _model(3, nmodes=2)
        axis = plot.plot_cut(model, 0, span=2.0, npoints=51)
        assert len(axis.lines) == 3

    def test_unknown_representation_is_rejected(self):
        pytest.importorskip('matplotlib')
        import matplotlib
        matplotlib.use('Agg')

        model = _model(2)
        with pytest.raises(ValueError, match='unknown representation'):
            plot.plot_cut(model, 0, representation='quasidiabatic')


class TestCommandLine:

    DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..',
                                        'data', 'ch3'))

    def test_kdc_runs_end_to_end(self, tmp_path, monkeypatch):
        from bddpy.cli import kdc

        monkeypatch.chdir(tmp_path)
        stem = str(tmp_path / 'out')

        assert kdc.main([os.path.join(self.DATA, 'kdc_c2v.inp'),
                         '-o', stem]) == 0

        assert os.path.exists(stem + '.op')
        assert os.path.exists(stem + '.log')
        assert os.path.exists(stem + '.h5')

    def test_kdc_resolves_paths_relative_to_the_deck(self, tmp_path,
                                                    monkeypatch):
        """
        The deck names its frequency file and data files relatively, so running
        it from anywhere has to work. BDD resolves nothing and must be run from
        the directory holding the data.
        """
        from bddpy.io import inputfile

        monkeypatch.chdir(tmp_path)
        config = inputfile.read(os.path.join(self.DATA, 'kdc_c2v.inp'))

        assert os.path.exists(config.freqfile)
        assert all(os.path.exists(name) for name in config.bdfiles)

    def test_displace_runs_end_to_end(self, tmp_path, monkeypatch):
        from bddpy.cli import displace as cli

        monkeypatch.chdir(tmp_path)
        assert cli.main([
            '-f', os.path.join(self.DATA, 'aoforce_c2v.out'),
            '-c', '1mode', '-s', '0.5', '-n', '2',
            '-d', str(tmp_path / 'geoms')]) == 0

        written = sorted(os.listdir(tmp_path / 'geoms'))
        assert 'q0.xyz' in written
        assert 'q1r.xyz' in written and 'q1l.xyz' in written

    def test_mergeop_round_trips_through_hdf5(self, tmp_path, monkeypatch):
        from bddpy.cli import kdc, mergeop

        monkeypatch.chdir(tmp_path)
        stem = str(tmp_path / 'a')
        kdc.main([os.path.join(self.DATA, 'kdc_c2v.inp'), '-o', stem])

        # Merging a model with a copy of itself doubles the state count.
        import shutil
        shutil.copy(stem + '.h5', str(tmp_path / 'b.h5'))

        assert mergeop.main([stem + '.h5', str(tmp_path / 'b.h5'),
                             '-o', str(tmp_path / 'merged')]) == 0
        assert os.path.exists(str(tmp_path / 'merged.op'))

    def test_mergeop_rejects_the_same_file_twice(self, tmp_path):
        from bddpy.cli import mergeop

        with pytest.raises(SystemExit):
            mergeop.main(['x.h5', 'x.h5'])
