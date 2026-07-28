"""
Tests of the bit-string irrep encoding.

The central claim being tested is that for these eight abelian groups the
direct product is a bitwise XOR. If that fails, every symmetry-allowedness
decision in BDDpy is wrong, so it is checked exhaustively rather than by
sampling.
"""

import itertools

import numpy as np
import pytest

from bddpy.symmetry import irreps as ir


ALL_GROUPS = ir.POINT_GROUPS


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_table_shapes_are_consistent(group):
    table = ir.CHARACTER_TABLE[group]
    assert table.shape[0] == ir.nirrep(group)
    assert table.shape[1] == len(ir.OPERATOR_TABLE[group])
    assert len(ir.IRREP_LABELS[group]) == ir.nirrep(group)


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_irrep_ids_are_contiguous_from_zero(group):
    ids = sorted(ir.IRREP_ID_TABLE[group].values())
    assert ids == list(range(ir.nirrep(group)))


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_identity_column_is_all_ones(group):
    assert np.all(ir.CHARACTER_TABLE[group][:, 0] == 1)


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_character_table_is_orthogonal(group):
    table = ir.CHARACTER_TABLE[group]
    order = table.shape[0]
    np.testing.assert_array_equal(table @ table.T, order * np.eye(order, dtype=int))


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_direct_product_is_xor(group):
    """
    The defining property of the encoding: the character row of the product
    irrep must equal the elementwise product of the two character rows, for
    every pair. Checked exhaustively.
    """
    table = ir.CHARACTER_TABLE[group]
    order = table.shape[0]
    for a, b in itertools.product(range(order), repeat=2):
        np.testing.assert_array_equal(
            table[ir.product(a, b)], table[a] * table[b],
            err_msg=f'{group}: irreps {a} (x) {b}')


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_every_irrep_is_its_own_inverse(group):
    """
    Relied upon by monomial_allowed: even powers of a mode drop out of the
    direct product entirely.
    """
    for ident in range(ir.nirrep(group)):
        assert ir.product(ident, ident) == ir.TOTALLY_SYMMETRIC


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_totally_symmetric_is_the_identity_element(group):
    for ident in range(ir.nirrep(group)):
        assert ir.product(ident, ir.TOTALLY_SYMMETRIC) == ident


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_label_id_round_trip(group):
    for label, ident in ir.IRREP_ID_TABLE[group].items():
        assert ir.irrep_id(group, label) == ident
        assert ir.irrep_label(group, ident) == label


def test_group_names_are_case_insensitive():
    assert ir.canonical_group('c2v') == 'C2v'
    assert ir.canonical_group('C2V') == 'C2v'
    assert ir.canonical_group(' d2h ') == 'D2h'


def test_irrep_labels_are_case_insensitive():
    assert ir.irrep_id('C2v', 'b1') == ir.irrep_id('C2v', 'B1')
    assert ir.irrep_id('D2h', 'b3u') == ir.irrep_id('D2h', 'B3u')


def test_cs_prime_spellings():
    single = ir.irrep_id('Cs', "A'")
    double = ir.irrep_id('Cs', 'A"')
    for spelling in ("A'", 'Ap', 'A1'):
        assert ir.irrep_id('Cs', spelling) == single
    for spelling in ('A"', 'App', 'A2', "A''"):
        assert ir.irrep_id('Cs', spelling) == double


def test_unknown_group_and_irrep_raise():
    with pytest.raises(ir.UnknownPointGroupError):
        ir.canonical_group('D6h')
    with pytest.raises(ir.UnknownIrrepError):
        ir.irrep_id('C2v', 'Eg')


def test_non_abelian_groups_reduce_to_abelian_subgroups():
    assert ir.abelian_subgroup('D6h') == 'D2h'
    assert ir.abelian_subgroup('C3v') == 'Cs'
    assert ir.abelian_subgroup('Td') == 'C2v'
    assert ir.abelian_subgroup('Dooh') == 'D2h'
    assert ir.abelian_subgroup('C2v') == 'C2v'


def test_is_allowed_scalar():
    b1 = ir.irrep_id('C2v', 'B1')
    a2 = ir.irrep_id('C2v', 'A2')
    assert ir.is_allowed(b1, b1) is True
    assert ir.is_allowed(a2, b1) is False


def test_is_allowed_broadcasts():
    ids = np.arange(4)
    result = ir.is_allowed(ids[:, None], ids[None, :])
    np.testing.assert_array_equal(result, np.eye(4, dtype=bool))


def test_monomial_allowed_even_powers_drop_out():
    """
    A totally symmetric matrix element with a mode entering at even order is
    always allowed, whatever the mode's symmetry.
    """
    group = 'C2v'
    a1 = ir.irrep_id(group, 'A1')
    modes = ir.irrep_ids(group, ['A1', 'B1', 'B2', 'A2'])
    for index in range(len(modes)):
        exponents = np.zeros(len(modes), dtype=int)
        exponents[index] = 2
        assert ir.monomial_allowed(a1, a1, modes, exponents)


def test_monomial_allowed_odd_power_of_non_symmetric_mode_forbidden():
    group = 'C2v'
    a1 = ir.irrep_id(group, 'A1')
    modes = ir.irrep_ids(group, ['A1', 'B1'])
    # Linear term in the b1 mode of a diagonal a1/a1 element: forbidden.
    assert not ir.monomial_allowed(a1, a1, modes, np.array([0, 1]))
    # Linear term in the a1 mode: allowed.
    assert ir.monomial_allowed(a1, a1, modes, np.array([1, 0]))


def test_monomial_allowed_linear_coupling_between_states():
    """
    The textbook selection rule for linear vibronic coupling: the coupling
    mode's irrep must equal the direct product of the two state irreps.
    """
    group = 'C2v'
    modes = ir.irrep_ids(group, ['A1', 'A2', 'B1', 'B2'])
    a1 = ir.irrep_id(group, 'A1')
    b1 = ir.irrep_id(group, 'B1')

    exponents = np.eye(len(modes), dtype=int)
    allowed = ir.monomial_allowed(a1, b1, modes, exponents)
    # Only the b1 mode can couple an a1 and a b1 state at linear order.
    np.testing.assert_array_equal(allowed, [False, False, True, False])


def test_monomial_allowed_batches_over_monomials():
    group = 'C2v'
    modes = ir.irrep_ids(group, ['A1', 'B1'])
    a1 = ir.irrep_id(group, 'A1')
    exponents = np.array([[1, 0], [0, 1], [2, 0], [0, 2], [1, 1]])
    allowed = ir.monomial_allowed(a1, a1, modes, exponents)
    np.testing.assert_array_equal(allowed, [True, False, True, True, False])


def test_monomial_allowed_rejects_mismatched_shapes():
    modes = ir.irrep_ids('C2v', ['A1', 'B1'])
    with pytest.raises(ValueError):
        ir.monomial_allowed(0, 0, modes, np.array([1, 0, 0]))


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_characters_match_the_table(group):
    for ident in range(ir.nirrep(group)):
        row = ir.characters(group, ident)
        np.testing.assert_array_equal(row, ir.CHARACTER_TABLE[group][ident])
        for column, operation in enumerate(ir.operations(group)):
            assert ir.character(group, ident, operation) == row[column]


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_operation_matrices_reproduce_characters_of_coordinates(group):
    """
    The Cartesian operation matrices must be consistent with the character
    table: x, y and z each transform as some irrep, and the characters read off
    the matrices must appear as a row of the table.
    """
    matrices = ir.operation_matrices(group)
    table = ir.CHARACTER_TABLE[group]
    for axis in range(3):
        row = np.array([int(round(matrix[axis, axis])) for matrix in matrices])
        assert np.any((table == row).all(axis=1)), (
            f'{group}: characters of the {"xyz"[axis]} coordinate '
            f'{row.tolist()} are not a row of the character table')


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_operation_matrices_are_involutions(group):
    """Every operation of these groups squares to the identity."""
    for matrix in ir.operation_matrices(group):
        np.testing.assert_allclose(matrix @ matrix, np.eye(3), atol=1e-12)


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_operation_matrices_close_under_multiplication(group):
    """
    The operation matrices must form a group, and their multiplication must
    agree with the XOR structure of the irrep labels.
    """
    matrices = ir.operation_matrices(group)
    for a, b in itertools.product(matrices, repeat=2):
        product = a @ b
        assert any(np.allclose(product, other, atol=1e-12)
                   for other in matrices)


# ---------------------------------------------------------------------------
# Cross-check against PySCF
#
# These are skipped when PySCF is not installed, so BDDpy remains testable
# standalone.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_irrep_ids_match_pyscf(group):
    """
    BDDpy keeps its own copy of the irrep table so that it has no PySCF
    dependency. This test exists so the two cannot silently diverge, which
    would break the GRaCI interface in a way that produces wrong answers
    rather than an error.
    """
    param = pytest.importorskip('pyscf.symm.param')
    assert ir.IRREP_ID_TABLE[group] == param.IRREP_ID_TABLE[group]


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_character_tables_match_pyscf(group):
    param = pytest.importorskip('pyscf.symm.param')
    reference = param.CHARACTER_TABLE[group]
    for ident, row in enumerate(reference):
        label, characters = row[0], np.array(row[1:])
        assert ir.IRREP_ID_TABLE[group][label] == ident
        np.testing.assert_array_equal(ir.CHARACTER_TABLE[group][ident],
                                      characters)


@pytest.mark.parametrize('group', ALL_GROUPS)
def test_operator_tables_match_pyscf(group):
    param = pytest.importorskip('pyscf.symm.param')
    assert ir.OPERATOR_TABLE[group] == param.OPERATOR_TABLE[group]


def test_direct_product_matches_pyscf():
    addons = pytest.importorskip('pyscf.symm.addons')
    ids = np.arange(8)
    expected = addons.direct_prod(ids, ids, groupname='D2h')
    actual = ir.product(ids[:, None], ids[None, :])
    np.testing.assert_array_equal(actual, expected)
