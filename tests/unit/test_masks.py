"""
Tests of the symmetry masks.

The masks decide which coupling coefficients may be non-zero, so an error here
changes the physics of the fitted Hamiltonian without producing any warning.
They are checked against selection rules derived by hand, not against the
implementation.
"""

import numpy as np
import pytest

from bddpy.fitting import masks
from bddpy.symmetry import irreps as ir


def _c2v(labels):
    return ir.irrep_ids('C2v', labels)


class TestOneModeSelectionRules:
    """
    The coefficient of Q_m**n in W_ij is allowed iff
    Gamma_i (x) Gamma_j (x) Gamma_m**n contains the totally symmetric irrep.
    """

    def test_totally_symmetric_element_allows_only_even_powers_of_a_non_symmetric_mode(self):
        states = _c2v(['A1'])
        modes = _c2v(['B1'])
        built = masks.build(states, modes, order=4)

        allowed = built.coeff1[0, 0, 0, :]
        # orders 1, 2, 3, 4 -> odd orders forbidden, even allowed
        np.testing.assert_array_equal(allowed, [False, True, False, True])

    def test_totally_symmetric_mode_is_always_allowed(self):
        states = _c2v(['A1', 'B1'])
        modes = _c2v(['A1'])
        built = masks.build(states, modes, order=3)

        # Diagonal elements: every order allowed.
        assert built.coeff1[0, 0, 0, :].all()
        assert built.coeff1[0, 1, 1, :].all()
        # Off-diagonal A1/B1: never, at any order, since a1 cannot connect them.
        assert not built.coeff1[0, 0, 1, :].any()

    def test_linear_coupling_requires_the_product_irrep(self):
        """
        The textbook rule: a mode couples two states at linear order only if
        its irrep equals the direct product of the state irreps.
        """
        states = _c2v(['A1', 'B1'])
        modes = _c2v(['A1', 'A2', 'B1', 'B2'])
        built = masks.build(states, modes, order=1)

        linear = built.coeff1[:, 0, 1, 0]
        np.testing.assert_array_equal(linear, [False, False, True, False])

    def test_diagonal_elements_allow_totally_symmetric_modes_at_first_order(self):
        """Only a1 modes have a gradient on a diabatic diagonal in C2v."""
        states = _c2v(['B1'])
        modes = _c2v(['A1', 'A2', 'B1', 'B2'])
        built = masks.build(states, modes, order=1)

        np.testing.assert_array_equal(built.coeff1[:, 0, 0, 0],
                                      [True, False, False, False])

    def test_mask_is_symmetric_in_the_state_pair(self):
        states = _c2v(['A1', 'B1', 'B2'])
        modes = _c2v(['A1', 'B1', 'B2'])
        built = masks.build(states, modes, order=4)
        np.testing.assert_array_equal(built.coeff1,
                                      built.coeff1.transpose(0, 2, 1, 3))


class TestBilinearSelectionRules:

    def test_bilinear_requires_the_mode_product_to_match(self):
        states = _c2v(['A1'])
        modes = _c2v(['A1', 'B1', 'B2'])
        built = masks.build(states, modes, order=2)

        # a1 x a1 = a1, allowed on a totally symmetric element.
        # b1 x b2 = a2, forbidden. b1 x b1 would be a1 but is a diagonal term.
        assert built.coeff2[1, 2, 0, 0] == False
        states_a2 = _c2v(['A2'])
        built_a2 = masks.build(_c2v(['A1', 'A2']), modes, order=2)
        assert built_a2.coeff2[1, 2, 0, 1] == True

    def test_diagonal_mode_pair_is_never_a_bilinear_term(self):
        """Q_m**2 belongs to the one-mode expansion at order two."""
        states = _c2v(['A1'])
        modes = _c2v(['A1', 'B1'])
        built = masks.build(states, modes, order=2)

        diagonal = np.arange(len(modes))
        assert not built.coeff2[diagonal, diagonal].any()

    def test_mask_is_symmetric_in_both_pairs(self):
        states = _c2v(['A1', 'B1', 'B2'])
        modes = _c2v(['A1', 'B1', 'B2', 'A2'])
        built = masks.build(states, modes, order=2)

        np.testing.assert_array_equal(built.coeff2,
                                      built.coeff2.transpose(1, 0, 2, 3))
        np.testing.assert_array_equal(built.coeff2,
                                      built.coeff2.transpose(0, 1, 3, 2))


class TestCutMask:

    def test_cut_needed_only_where_a_bilinear_coefficient_is_allowed(self):
        states = _c2v(['A1'])
        modes = _c2v(['A1', 'A1', 'B1'])
        built = masks.build(states, modes, order=2)

        # a1 x a1 couples on the totally symmetric element; a1 x b1 does not.
        assert built.cut[0, 1]
        assert not built.cut[0, 2]

    def test_cut_mask_is_symmetric_with_a_false_diagonal(self):
        states = _c2v(['A1', 'B2'])
        modes = _c2v(['A1', 'B1', 'B2'])
        built = masks.build(states, modes, order=2)

        np.testing.assert_array_equal(built.cut, built.cut.T)
        assert not np.diag(built.cut).any()


class TestC1:
    """With no symmetry every coefficient is allowed except the excluded diagonal."""

    def test_everything_allowed(self):
        states = np.zeros(3, dtype=int)
        modes = np.zeros(4, dtype=int)
        built = masks.build(states, modes, order=5)

        assert built.coeff1.all()

        offdiagonal = ~np.eye(4, dtype=bool)
        assert built.coeff2[offdiagonal].all()


class TestDipoleMasks:

    def test_dipole_component_irrep_enters_the_product(self):
        """
        A dipole matrix element is allowed when the component's own irrep
        completes the product, so the rules differ from the potential's.
        """
        states = _c2v(['A1'])
        modes = _c2v(['A1'])
        components = _c2v(['B1', 'B2', 'A1'])          # x, y, z in C2v
        built = masks.build(states, modes, order=4, dipole_irreps=components)

        assert built.has_dipoles
        # z is totally symmetric, so a first-order a1 term survives.
        assert built.dip1[0, 0, 0, 2]
        # x and y are not, so they do not.
        assert not built.dip1[0, 0, 0, 0]
        assert not built.dip1[0, 0, 0, 1]

    def test_odd_and_even_dipole_orders_differ(self):
        """
        dip3 and dip4 must not be equal for a non-symmetric mode: an odd power
        contributes the mode's irrep and an even power does not.
        """
        states = _c2v(['A1'])
        modes = _c2v(['B1'])
        components = _c2v(['B1', 'B2', 'A1'])
        built = masks.build(states, modes, order=4, dipole_irreps=components)

        assert not np.array_equal(built.dip3, built.dip4)
        # x is b1, the mode is b1, so an odd power completes the product.
        assert built.dip3[0, 0, 0, 0]
        assert not built.dip4[0, 0, 0, 0]

    def test_dipole_masks_absent_unless_requested(self):
        built = masks.build(_c2v(['A1']), _c2v(['A1']), order=2)
        assert not built.has_dipoles
        assert built.dip1 is None


class TestCounts:

    def test_counts_are_of_distinct_parameters(self):
        """
        The arrays are symmetric in both the mode and state pairs, so a raw sum
        over-counts. Counting must give one entry per independent parameter.
        """
        states = np.zeros(2, dtype=int)
        modes = np.zeros(3, dtype=int)
        built = masks.build(states, modes, order=1)

        # 3 modes x 3 state pairs (11, 12, 22) x 1 order
        assert built.counts()['coeff1'] == 9
        # 3 mode pairs x 3 state pairs
        assert built.counts()['coeff2'] == 9


class TestForbiddenDiagnostics:

    def test_finds_forbidden_but_nonzero_entries(self):
        mask = np.array([[True, False], [False, True]])
        values = np.array([[0.5, 0.02], [0.02, 0.5]])

        found = masks.forbidden_but_nonzero(values, mask, 0.01)
        assert len(found[0]) == 2

        none = masks.forbidden_but_nonzero(values, mask, 0.1)
        assert len(none[0]) == 0
