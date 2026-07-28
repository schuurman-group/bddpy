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

from bddpy import constants, tolerances
from bddpy.io import graci_output, inputfile
from bddpy.system import System
from tests import legacy_constants
from tests.fortran_dat import read as read_dat


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


@pytest.fixture(scope='module')
def config():
    return inputfile.read(os.path.join(CH3, 'kdc.inp'))


@pytest.fixture(scope='module')
def system(config):
    """
    Built with BDD's constants, since everything here is compared against the
    Fortran. BDDpy's default set uses current CODATA conversions and IUPAC
    masses, which change the normal modes and hence the normal coordinates.
    """
    with legacy_constants.legacy():
        yield System.from_hessian(os.path.join(CH3, config.freqfile),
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


class TestPointDeletion:
    """
    The semantics of `rm` in a set file, as documented in docs/set_files.md.

    These are easy to get subtly wrong and a mistake is invisible: deleting the
    wrong point still produces a perfectly plausible fit. Every claim the
    documentation makes is pinned here.
    """

    def test_removes_exactly_the_named_point(self, config, system):
        path = config.bdfiles[0]
        full = graci_output.read(path, system, config.nsta)
        trimmed = graci_output.read(path, system, config.nsta, removed=[3])

        assert trimmed.ngeom == full.ngeom - 1
        kept = np.delete(np.arange(full.ngeom), 2)     # one-based
        np.testing.assert_array_equal(trimmed.diabpot, full.diabpot[:, :, kept])

    def test_indices_are_one_based(self, config, system):
        """`rm 1` removes the first displaced geometry, not the second."""
        path = config.bdfiles[0]
        full = graci_output.read(path, system, config.nsta)
        trimmed = graci_output.read(path, system, config.nsta, removed=[1])

        np.testing.assert_array_equal(trimmed.diabpot, full.diabpot[:, :, 1:])

    def test_numbering_skips_the_reference_geometry(self, config, system):
        """
        The Q0 point of each cut carries no diabatic potential and is not
        numbered, so point 1 is the first *displaced* geometry. Its normal
        coordinate is therefore non-zero.
        """
        full = graci_output.read(config.bdfiles[0], system, config.nsta)
        assert np.linalg.norm(full.qvec[:, 0]) > 0.1

    def test_indices_refer_to_the_original_numbering(self, config, system):
        """
        `rm 3 4` removes the third and fourth points. It does not remove the
        third, renumber, and then remove whatever has become the fourth.
        """
        path = config.bdfiles[0]
        full = graci_output.read(path, system, config.nsta)
        trimmed = graci_output.read(path, system, config.nsta, removed=[3, 4])

        assert trimmed.ngeom == full.ngeom - 2
        kept = np.delete(np.arange(full.ngeom), [2, 3])
        np.testing.assert_array_equal(trimmed.diabpot, full.diabpot[:, :, kept])

    def test_numbering_is_per_file(self, config, system):
        """
        An index refers to a position within its own file. Removing point 1 of
        the first file must not disturb the second.
        """
        both = graci_output.read_many(config.bdfiles[:2], system, config.nsta)
        first_only = graci_output.read_many(
            config.bdfiles[:2], system, config.nsta, removed={0: [1]})

        assert first_only.ngeom == both.ngeom - 1
        second = graci_output.read(config.bdfiles[1], system, config.nsta)
        np.testing.assert_array_equal(
            first_only.diabpot[:, :, -second.ngeom:], second.diabpot)

    def test_out_of_range_index_is_an_error(self, config, system):
        """
        A deliberate departure from BDD. The Fortran subtracts the number of rm
        entries from the geometry count unconditionally but only skips indices
        that match, so an unmatched index under-allocates diabpot and qvec and
        the parser writes past the end of both. Confirmed against kdc.x: a
        two-file set with `rm 9999` gave ngeom = 63 for 64 parsed geometries,
        exited 0, and reported nothing.

        Since this arises from a typo in an rm list, refusing to proceed is far
        better than fitting corrupted data.
        """
        with pytest.raises(graci_output.GraciOutputError, match='9999'):
            graci_output.read(config.bdfiles[0], system, config.nsta,
                              removed=[9999])

    def test_last_valid_index_is_accepted(self, config, system):
        """The boundary: the final displaced geometry must be removable."""
        path = config.bdfiles[0]
        full = graci_output.read(path, system, config.nsta)
        trimmed = graci_output.read(path, system, config.nsta,
                                    removed=[full.ngeom])

        assert trimmed.ngeom == full.ngeom - 1
        np.testing.assert_array_equal(trimmed.diabpot, full.diabpot[:, :, :-1])


def test_program_detection(config):
    assert graci_output.detect_program(config.bdfiles[0]) == 'graci'
