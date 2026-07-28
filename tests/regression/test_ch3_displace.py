"""
Phase 7 regression: generation of the displaced geometries.

Both cut schemes are compared against the Fortran file by file. The two-mode
case is the more interesting one, since the set of files that exists at all is
decided by the symmetry masks.
"""

import os

import numpy as np
import pytest

from bddpy import displace
from bddpy.fitting import masks as _masks
from bddpy.symmetry import classify
from bddpy.system import System
from tests import legacy_constants


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')

STATE_LABELS = ['B1', 'A1', 'B2', 'A1', 'A1', 'A1', 'B2']


@pytest.fixture(scope='module')
def system():
    with legacy_constants.legacy():
        yield System.from_hessian(os.path.join(CH3, 'aoforce_c2v.out'))


@pytest.fixture(scope='module')
def masks(system):
    irreps = classify.state_irreps(system.frame.group, STATE_LABELS)
    return _masks.build(irreps, system.mode_irreps, 2)


def _compare(directory, cuts, system, tmp_path):
    """Write the cuts and compare every file against the reference."""
    with legacy_constants.legacy():
        displace.write_all(cuts, system, str(tmp_path))

    reference = os.path.join(CH3, directory)
    expected = sorted(os.listdir(reference))
    produced = sorted(os.listdir(str(tmp_path)))

    assert produced == expected

    for name in expected:
        written = (tmp_path / name).read_text()
        original = open(os.path.join(reference, name)).read()
        assert written == original, name

    return expected


def test_one_mode_cuts_are_byte_identical(system, tmp_path):
    with legacy_constants.legacy():
        cuts = displace.generate(system, '1mode', step=0.5, npoints=4)
    names = _compare('geoms_ref', cuts, system, tmp_path)

    # Two half-cuts per mode, plus the reference geometry.
    assert len(names) == 2 * system.nmodes + 1


def test_two_mode_cuts_are_byte_identical(system, masks, tmp_path):
    with legacy_constants.legacy():
        cuts = displace.generate(system, '2mode', step=0.5, npoints=3,
                                 masks=masks)
    _compare('geoms2_ref', cuts, system, tmp_path)


def test_full_two_mode_scheme_needs_every_pair_for_this_system(system, masks):
    """
    ch3 spans a1, b1 and b2 in both its states and its modes, so for every mode
    pair there is some state pair whose bilinear coefficient is allowed. All
    fifteen pairs therefore need a cut -- which is what the Fortran produces
    too, 31 files being 15 pairs times two halves plus the reference.
    """
    with legacy_constants.legacy():
        cuts = displace.generate(system, '2mode', step=0.5, npoints=3,
                                 masks=masks)

    pairs = {cut.modes for cut in cuts}
    assert len(pairs) == system.nmodes * (system.nmodes - 1) // 2


def test_on_diagonal_scheme_needs_far_fewer_cuts(system, masks):
    """
    The scheme that does reduce. An on-diagonal bilinear coefficient needs
    Gamma_m1 (x) Gamma_m2 to be totally symmetric, so only pairs of modes
    sharing an irrep qualify -- and that rule is independent of the electronic
    state, which is why it can be evaluated once.
    """
    with legacy_constants.legacy():
        reduced = displace.generate(system, '2mode_ondiag', step=0.5,
                                    npoints=3, masks=masks)
        full = displace.generate(system, '2mode', step=0.5, npoints=3,
                                 masks=masks)

    assert len(reduced) < len(full)

    labels = system.mode_symmetry_labels()
    for cut in reduced:
        first, second = cut.modes
        assert labels[first] == labels[second], (first, second)


def test_half_cuts_start_at_the_reference_geometry(system):
    """
    Required by the propagative diabatisation: each chain has to be walked
    outwards from a common, already-diabatised starting point.
    """
    with legacy_constants.legacy():
        cuts = displace.generate(system, '1mode', step=0.5, npoints=4)

    for cut in cuts:
        np.testing.assert_allclose(cut.qvec[:, 0], 0.0, atol=1e-14)


def test_the_two_halves_run_in_opposite_directions(system):
    with legacy_constants.legacy():
        cuts = displace.generate(system, '1mode', step=0.5, npoints=4)

    right = next(c for c in cuts if c.modes == (0,) and c.direction == 'r')
    left = next(c for c in cuts if c.modes == (0,) and c.direction == 'l')

    np.testing.assert_allclose(right.qvec, -left.qvec, atol=1e-14)
    assert right.qvec[0, -1] > 0.0


def test_diagonal_cuts_are_scaled_so_the_step_means_the_same_thing(system,
                                                                   masks):
    """
    Both modes move by step/sqrt(2), so the distance travelled per point
    matches a one-dimensional cut and the abscissa is comparable.
    """
    with legacy_constants.legacy():
        cuts = displace.generate(system, '2mode', step=0.5, npoints=3,
                                 masks=masks)

    cut = next(c for c in cuts if c.direction == 'r')
    first, second = cut.modes

    assert cut.qvec[first, 1] == pytest.approx(0.5 / np.sqrt(2.0))
    assert cut.qvec[second, 1] == pytest.approx(0.5 / np.sqrt(2.0))
    assert np.linalg.norm(cut.qvec[:, 1]) == pytest.approx(0.5)


def test_generated_geometries_round_trip_through_the_transformation(system):
    """The Cartesian geometries must map back to the coordinates asked for."""
    with legacy_constants.legacy():
        cuts = displace.generate(system, '1mode', step=0.5, npoints=4)
        cut = cuts[0]
        recovered = system.to_normal(cut.coords)

    np.testing.assert_allclose(recovered, cut.qvec.T, atol=1e-9)


def test_comment_line_stays_blank(system, tmp_path):
    """
    GRaCI's multi-geometry xyz reader keeps any line with more than one token
    and treats it as an atom, so a descriptive comment would be parsed as a
    coordinate and silently corrupt the geometry.
    """
    with legacy_constants.legacy():
        cuts = displace.generate(system, '1mode', step=0.5, npoints=2)
        displace.write_all(cuts[:1], system, str(tmp_path), reference=False)

    path = tmp_path / f'{cuts[0].name}.xyz'
    lines = path.read_text().splitlines()

    assert len(lines[1].split()) <= 1


def test_unknown_scheme_is_rejected(system):
    with pytest.raises(ValueError, match='unknown cut scheme'):
        displace.generate(system, 'spiral')


def test_invalid_step_and_point_count_are_rejected(system):
    with pytest.raises(ValueError, match='step size must be positive'):
        displace.generate(system, '1mode', step=0.0)
    with pytest.raises(ValueError, match='at least one point'):
        displace.generate(system, '1mode', npoints=0)


def test_scheme_aliases(system):
    with legacy_constants.legacy():
        first = displace.generate(system, '1mode', npoints=2)
        second = displace.generate(system, 'all_1d', npoints=2)
    assert [c.name for c in first] == [c.name for c in second]
