"""
Tests of the constant sets.

The two sets exist because BDD's values contain defects that BDDpy fixes, so
the tests pin both the fixes and the fact that LEGACY still reproduces BDD.
"""

import math

import numpy as np
import pytest

from bddpy import constants
from tests.legacy_constants import LEGACY
from tests import legacy_constants


def test_default_is_modern():
    assert constants.active is constants.MODERN


def test_using_restores_the_previous_set():
    before = constants.active
    with legacy_constants.legacy():
        assert constants.active is LEGACY
    assert constants.active is before


def test_using_restores_on_exception():
    before = constants.active
    with pytest.raises(RuntimeError):
        with legacy_constants.legacy():
            raise RuntimeError('boom')
    assert constants.active is before


def test_use_accepts_the_shipped_name():
    before = constants.active
    try:
        assert constants.use('modern') is constants.MODERN
    finally:
        constants.use(before)


def test_legacy_is_not_shipped():
    """
    BDD's constants live in the test suite, not the package. Anyone needing
    BDD's arithmetic should use BDD.
    """
    assert not hasattr(constants, 'LEGACY')
    with pytest.raises(ValueError, match='ships only'):
        constants.use('legacy')


def test_unknown_set_name_is_rejected():
    with pytest.raises(ValueError, match='unknown constant set'):
        constants.use('newtonian')


# ---------------------------------------------------------------------------
# The normal coordinate scaling
# ---------------------------------------------------------------------------


def test_modern_scaling_is_derived_from_its_definition():
    """
    NM_SCALE = ANG2BOHR * sqrt(MU2ME / EH2EV). Deriving it rather than storing
    a literal is what stops it drifting from the constants it is built from.
    """
    expected = constants.MODERN.ANG2BOHR * math.sqrt(
        constants.MODERN.MU2ME / constants.MODERN.EH2EV)
    assert constants.MODERN.NM_SCALE == pytest.approx(expected, rel=1e-15)


def test_legacy_scaling_reproduces_bdd_literal():
    """LEGACY exists to match BDD's arithmetic, including where it is wrong."""
    assert LEGACY.NM_SCALE == 15.4644


def test_bdd_scaling_literal_disagrees_with_its_own_constants():
    """
    The defect that motivated the split. BDD's own constants imply 15.4670,
    but nm2xmat uses 15.4644 -- wrong by 1.7e-4 relative, so BDD's
    "dimensionless" normal coordinates are systematically off by 0.017%.
    """
    implied = LEGACY.ANG2BOHR * math.sqrt(
        LEGACY.MU2ME / LEGACY.EH2EV)
    assert implied == pytest.approx(15.4670, abs=1e-4)

    error = abs(LEGACY.NM_SCALE - implied) / implied
    assert 1e-4 < error < 2e-4


def test_modern_scaling_fixes_the_discrepancy():
    implied = constants.MODERN.ANG2BOHR * math.sqrt(
        constants.MODERN.MU2ME / constants.MODERN.EH2EV)
    assert constants.MODERN.NM_SCALE == implied


# ---------------------------------------------------------------------------
# Masses
# ---------------------------------------------------------------------------


def test_deuterium_is_consistent_in_both_lookups():
    """
    BDD gave deuterium two different masses: num2mass(1, iso=1) returned
    2.01410 while lbl2mass('D') returned 2.01410177811, and which applied
    depended on the frequency file format. Both routes must now agree.
    """
    for constant_set in (constants.MODERN, LEGACY):
        by_label = constant_set.mass('D')
        by_number = constant_set.mass_from_number(1, iso=1)
        assert by_label == by_number, constant_set.name


def test_masses_are_case_insensitive():
    assert constants.MODERN.mass('mg') == constants.MODERN.mass('Mg')
    assert constants.MODERN.mass('MG') == constants.MODERN.mass('Mg')


def test_modern_covers_far_more_elements_than_legacy():
    """
    BDD aborted on any element outside a set of seven, which is a hard failure
    for perfectly ordinary molecules.
    """
    assert len(LEGACY.masses) == 7
    assert len(constants.MODERN.masses) > 50

    for element in ('F', 'Cl', 'Br', 'I', 'Si', 'P', 'Fe'):
        assert constants.MODERN.mass(element) > 0

    with pytest.raises(constants.UnsupportedElementError):
        LEGACY.mass('F')


def test_unknown_element_raises():
    with pytest.raises(constants.UnsupportedElementError, match='Unobtainium'):
        constants.MODERN.mass('Unobtainium')


def test_label_and_number_round_trip():
    for element in ('H', 'C', 'N', 'O', 'S', 'Fe'):
        number = constants.MODERN.number(element)
        assert constants.MODERN.label(number) == element


def test_label_lookup_never_returns_deuterium():
    """D shares hydrogen's atomic number, so a reverse lookup must give H."""
    assert constants.MODERN.label(1) == 'H'


def test_mass_helpers_use_the_active_set():
    with legacy_constants.legacy():
        legacy_masses = constants.masses_from_labels(['C', 'H'])
    modern_masses = constants.masses_from_labels(['C', 'H'])

    assert legacy_masses[0] == 12.0107
    assert modern_masses[0] == 12.011
    assert not np.array_equal(legacy_masses, modern_masses)


def test_masses_from_numbers_handles_isotopes():
    masses = constants.masses_from_numbers([1, 1], iso=[0, 1])
    assert masses[0] == constants.MODERN.mass('H')
    assert masses[1] == constants.MODERN.mass('D')


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------


def test_reciprocal_conversions_are_consistent():
    for constant_set in (constants.MODERN, LEGACY):
        assert constant_set.ANG2BOHR * constant_set.BOHR2ANG == pytest.approx(
            1.0, rel=1e-15)
        assert constant_set.EH2EV * constant_set.EV2EH == pytest.approx(
            1.0, rel=1e-15)


def test_modern_conversions_are_self_consistent():
    """AU2WN must agree with EH2EV and INVCM2EV, or one of them is stale."""
    implied = constants.MODERN.EH2EV / constants.MODERN.INVCM2EV
    assert implied == pytest.approx(constants.MODERN.AU2WN, rel=1e-9)


def test_legacy_conversions_are_less_consistent_than_modern():
    """
    The same self-consistency check on BDD's values, kept as a record of why
    the values were updated rather than as a demand on LEGACY.
    """
    implied = LEGACY.EH2EV / LEGACY.INVCM2EV
    legacy_error = abs(implied - LEGACY.AU2WN) / LEGACY.AU2WN

    modern_implied = constants.MODERN.EH2EV / constants.MODERN.INVCM2EV
    modern_error = abs(
        modern_implied - constants.MODERN.AU2WN) / constants.MODERN.AU2WN

    assert modern_error < legacy_error
