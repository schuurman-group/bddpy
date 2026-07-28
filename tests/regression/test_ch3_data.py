"""
Phase 2 regression: the ab initio data as BDDpy assembles it must match what
the Fortran assembled from the same files.

The comparison is against the Fortran's *internal* arrays, read back out of the
binary ``.dat`` file, rather than against any formatted output. That makes the
test sensitive to every step of the ingestion: which geometries are kept, in
what order, how their normal-mode coordinates are computed, and how the
diabatic matrices are read.
"""

import os

import numpy as np
import pytest

from bddpy import tolerances
from bddpy.io import graci_output, inputfile
from bddpy.system import System
from tests.fortran_dat import read as read_dat


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


@pytest.fixture(scope='module')
def config():
    return inputfile.read(os.path.join(CH3, 'kdc.inp'))


@pytest.fixture(scope='module')
def system(config):
    return System.from_hessian(os.path.join(CH3, config.freqfile),
                              symmetry=False)


@pytest.fixture(scope='module')
def data(config, system):
    return graci_output.read_many(
        config.bdfiles, system, config.nsta,
        label_stem=config.label_stem, removed=config.removed_points)


@pytest.fixture(scope='module')
def reference():
    return read_dat(os.path.join(CH3, 'kdc.dat.ref'))


def test_dimensions_match(data, system, reference):
    assert system.nmodes == reference['nmodes']
    assert data.nsta == reference['nsta']
    assert system.natm == reference['natm']
    assert system.ncoo == reference['ncoo']


def test_geometry_count_matches(data, reference):
    """
    Sensitive to the Q0 skip and to the point-deletion bookkeeping: the
    reference geometry of every cut carries no diabatic potential and must be
    dropped, without being counted for the 'rm' indices.
    """
    assert data.ngeom == reference['ngeom']


def test_diabatic_potentials_are_bit_for_bit_identical(data, reference):
    """
    Both codes read the same decimal text, so these must agree exactly. Any
    difference at all indicates a parsing error rather than rounding.
    """
    difference = np.abs(data.diabpot - reference['diabpot']).max()
    assert difference <= tolerances.validation.diabatic_potential
    assert np.array_equal(data.diabpot, reference['diabpot'])


def test_diabatic_potentials_are_symmetric(data):
    """Only the upper triangle is printed; the reader must symmetrise it."""
    np.testing.assert_array_equal(data.diabpot,
                                  data.diabpot.transpose(1, 0, 2))


def test_normal_coordinates_match(data, reference):
    """
    Not bit-for-bit: the Cartesian-to-normal-mode transformation is built by a
    different sequence of operations than BDD's, and the Gram-Schmidt dot
    products sum in a different order. The residual is sub-ULP relative to the
    matrices involved, and nine orders of magnitude below the 1e-6 Hartree
    quantisation already present in the parsed potentials.
    """
    difference = np.abs(data.qvec - reference['qvec']).max()
    assert difference < tolerances.validation.normal_coordinate


def test_geometries_are_in_the_same_order(data, reference):
    """
    A permutation of the geometries would leave the fit unchanged but break
    the point-deletion indices, so the ordering is pinned explicitly rather
    than compared as a set.
    """
    np.testing.assert_allclose(data.qvec[:, 0], reference['qvec'][:, 0],
                               atol=tolerances.validation.normal_coordinate)
    np.testing.assert_allclose(data.qvec[:, -1], reference['qvec'][:, -1],
                               atol=tolerances.validation.normal_coordinate)


def test_transformation_matrices_match(system, reference):
    scale = np.abs(reference['coonm']).max()
    difference = np.abs(system.coonm - reference['coonm']).max()
    assert difference / scale < 1e-14


def test_frequencies_are_bit_for_bit_identical(system, reference):
    assert np.array_equal(system.frequencies, reference['freq'])


def test_reference_geometry_matches(system, reference):
    np.testing.assert_array_equal(system.coords.reshape(-1),
                                  reference['xcoo0'])


def test_every_point_lies_on_a_one_mode_cut(data):
    """
    The ch3 deck uses 1D cuts only, so exactly one mode should be displaced at
    each geometry. A point classified as belonging to no cut, or to two, would
    be silently dropped from the fit later.
    """
    assert set(np.unique(data.cut_dimensions())) == {1}


def test_point_removal_shifts_the_remaining_indices(config, system):
    """
    Deleting a point must remove that geometry and no other. Checked by
    re-reading one file with an exclusion and comparing against the full read.
    """
    path = config.bdfiles[0]
    full = graci_output.read(path, system, config.nsta)
    trimmed = graci_output.read(path, system, config.nsta, removed=[3])

    assert trimmed.ngeom == full.ngeom - 1
    kept = np.delete(np.arange(full.ngeom), 2)      # 'rm 3' is one-based
    np.testing.assert_array_equal(trimmed.diabpot, full.diabpot[:, :, kept])


def test_program_detection(config):
    assert graci_output.detect_program(config.bdfiles[0]) == 'graci'
