"""
Bit-string representation of abelian point group irreducible representations.

Every irrep of an abelian point group is one-dimensional, and for the eight
groups supported here the irrep group is isomorphic to (Z/2)^n. Labelling the
irreps with n-bit integers in the right order therefore makes the direct
product a bitwise XOR::

    Gamma_a (x) Gamma_b  ==  a ^ b

and makes the totally symmetric irrep the integer zero. A term is
symmetry-allowed exactly when the XOR of all participating irreps vanishes.

The encoding used is PySCF's ``IRREP_ID_TABLE`` (``pyscf/symm/param.py``),
adopted verbatim so that irreps can be passed between BDDpy and GRaCI without
conversion. BDDpy keeps its own copy so that standalone use requires nothing
beyond NumPy and SciPy; ``tests/unit/test_irreps.py`` asserts that the two
agree whenever PySCF is importable, so they cannot silently diverge.

Operation naming
----------------

Operation names follow PySCF. All operations of these groups are diagonal in
the standard orientation, and the name states which Cartesian axes are
negated:

===========  =====================================  ====================
Name         Meaning                                Acts as
===========  =====================================  ====================
``E``        identity                               diag(+1, +1, +1)
``C2x``      two-fold rotation about x              diag(+1, -1, -1)
``C2y``      two-fold rotation about y              diag(-1, +1, -1)
``C2z``      two-fold rotation about z              diag(-1, -1, +1)
``i``        inversion                              diag(-1, -1, -1)
``sx``       reflection in the plane normal to x    diag(-1, +1, +1)
``sy``       reflection in the plane normal to y    diag(+1, -1, +1)
``sz``       reflection in the plane normal to z    diag(+1, +1, -1)
===========  =====================================  ====================

So ``sx`` is the mirror plane conventionally written sigma(yz). This matters:
the C2v labels B1 and B2 differ only in their behaviour under the two mirror
planes, so a molecule placed in the xz plane rather than the yz plane has its
B1 and B2 labels exchanged. BDDpy therefore always reports the orientation it
used; see :mod:`bddpy.symmetry.detect`.
"""

import numpy as np

#: Supported point groups, in PySCF's order (largest first).
POINT_GROUPS = ('D2h', 'C2h', 'C2v', 'D2', 'Cs', 'Ci', 'C2', 'C1')

#: Symmetry operations of each group, ordered to match :data:`CHARACTER_TABLE`.
OPERATOR_TABLE = {
    'D2h': ('E', 'C2x', 'C2y', 'C2z', 'i', 'sx', 'sy', 'sz'),
    'C2h': ('E',               'C2z', 'i',             'sz'),
    'C2v': ('E',               'C2z',      'sx', 'sy'      ),
    'D2':  ('E', 'C2x', 'C2y', 'C2z'                       ),
    'Cs':  ('E',                                       'sz'),
    'Ci':  ('E',                      'i'                  ),
    'C2':  ('E',               'C2z'                       ),
    'C1':  ('E',                                           ),
}

#: Cartesian representation matrices of the symmetry operations. Every
#: operation of every supported group is diagonal in the standard orientation.
OPERATION_MATRICES = {
    'E':   np.diag([ 1.0,  1.0,  1.0]),
    'C2x': np.diag([ 1.0, -1.0, -1.0]),
    'C2y': np.diag([-1.0,  1.0, -1.0]),
    'C2z': np.diag([-1.0, -1.0,  1.0]),
    'i':   np.diag([-1.0, -1.0, -1.0]),
    'sx':  np.diag([-1.0,  1.0,  1.0]),
    'sy':  np.diag([ 1.0, -1.0,  1.0]),
    'sz':  np.diag([ 1.0,  1.0, -1.0]),
}

#: Irrep label -> bit-string id, per group. PySCF's ``IRREP_ID_TABLE``.
IRREP_ID_TABLE = {
    'D2h': {'Ag':  0,   # 000
            'B1g': 1,   # 001
            'B2g': 2,   # 010
            'B3g': 3,   # 011
            'Au':  4,   # 100
            'B1u': 5,   # 101
            'B2u': 6,   # 110
            'B3u': 7},  # 111
    'C2h': {'Ag':  0,   # 00
            'Bg':  1,   # 01
            'Au':  2,   # 10
            'Bu':  3},  # 11
    'C2v': {'A1':  0,   # 00
            'A2':  1,   # 01
            'B1':  2,   # 10
            'B2':  3},  # 11
    'D2':  {'A':   0,   # 00
            'B1':  1,   # 01
            'B2':  2,   # 10
            'B3':  3},  # 11
    'Cs':  {"A'":  0,   # 0
            'A"':  1},  # 1
    'Ci':  {'Ag':  0,   # 0
            'Au':  1},  # 1
    'C2':  {'A':   0,   # 0
            'B':   1},  # 1
    'C1':  {'A':   0},  # 0
}

#: Bit-string id -> irrep label, per group. Index of the tuple is the id.
IRREP_LABELS = {
    grp: tuple(lbl for lbl, _ in sorted(table.items(), key=lambda kv: kv[1]))
    for grp, table in IRREP_ID_TABLE.items()
}

#: Character tables as integer arrays of shape ``(nirrep, nops)``. Row index
#: is the irrep's bit-string id; column order matches :data:`OPERATOR_TABLE`.
CHARACTER_TABLE = {
    #                E  C2x C2y C2z  i   sx  sy  sz
    'D2h': np.array([[1,  1,  1,  1,  1,  1,  1,  1],   # Ag  000
                     [1, -1, -1,  1,  1, -1, -1,  1],   # B1g 001
                     [1, -1,  1, -1,  1, -1,  1, -1],   # B2g 010
                     [1,  1, -1, -1,  1,  1, -1, -1],   # B3g 011
                     [1,  1,  1,  1, -1, -1, -1, -1],   # Au  100
                     [1, -1, -1,  1, -1,  1,  1, -1],   # B1u 101
                     [1, -1,  1, -1, -1,  1, -1,  1],   # B2u 110
                     [1,  1, -1, -1, -1, -1,  1,  1]]), # B3u 111
    #                E  C2z  i   sz
    'C2h': np.array([[1,  1,  1,  1],                   # Ag  00
                     [1, -1,  1, -1],                   # Bg  01
                     [1,  1, -1, -1],                   # Au  10
                     [1, -1, -1,  1]]),                 # Bu  11
    #                E  C2z sx  sy
    'C2v': np.array([[1,  1,  1,  1],                   # A1  00
                     [1,  1, -1, -1],                   # A2  01
                     [1, -1, -1,  1],                   # B1  10
                     [1, -1,  1, -1]]),                 # B2  11
    #                E  C2x C2y C2z
    'D2':  np.array([[1,  1,  1,  1],                   # A   00
                     [1, -1, -1,  1],                   # B1  01
                     [1, -1,  1, -1],                   # B2  10
                     [1,  1, -1, -1]]),                 # B3  11
    #                E  sz
    'Cs':  np.array([[1,  1],                           # A'  0
                     [1, -1]]),                         # A"  1
    #                E   i
    'Ci':  np.array([[1,  1],                           # Ag  0
                     [1, -1]]),                         # Au  1
    #                E  C2z
    'C2':  np.array([[1,  1],                           # A   0
                     [1, -1]]),                         # B   1
    #                E
    'C1':  np.array([[1]]),                             # A   0
}

#: The totally symmetric irrep, in every group.
TOTALLY_SYMMETRIC = 0

#: Largest abelian subgroup of each non-abelian group PySCF may report. Used
#: to reduce a detected non-abelian group to one BDDpy can handle.
_ABELIAN_SUBGROUP = {
    'Dooh': 'D2h',
    'Coov': 'C2v',
    'SO3':  'D2h',
    'D6h':  'D2h', 'D5h': 'C2v', 'D4h': 'D2h', 'D3h': 'C2v',
    'D6':   'D2',  'D5':  'C2',  'D4':  'D2',  'D3':  'C2',
    'D6d':  'D2',  'D5d': 'C2h', 'D4d': 'D2',  'D3d': 'C2h',
    'C6h':  'C2h', 'C5h': 'Cs',  'C4h': 'C2h', 'C3h': 'Cs',
    'C6v':  'C2v', 'C5v': 'C2v', 'C4v': 'C2v', 'C3v': 'Cs',
    'C6':   'C2',  'C5':  'C1',  'C4':  'C2',  'C3':  'C1',
    'S6':   'Ci',  'S4':  'C2',
    'T':    'D2',  'Td':  'C2v', 'Th':  'D2h', 'O':   'D2',  'Oh': 'D2h',
    'I':    'C2',  'Ih':  'Ci',
}

#: Case-insensitive lookup from a group name to its canonical spelling.
_GROUP_ALIASES = {grp.lower(): grp for grp in POINT_GROUPS}


class UnknownPointGroupError(ValueError):
    """Raised for a point group BDDpy does not support."""


class UnknownIrrepError(ValueError):
    """Raised for an irrep label that is not valid in the given group."""


def canonical_group(group):
    """
    Canonical spelling of a point group name.

    Accepts any capitalisation, so ``'c2v'``, ``'C2V'`` and ``'C2v'`` are
    equivalent.

    Raises
    ------
    UnknownPointGroupError
        If the group is not one of the eight supported abelian groups. Use
        :func:`abelian_subgroup` first to reduce a non-abelian group.
    """
    try:
        return _GROUP_ALIASES[str(group).strip().lower()]
    except KeyError:
        raise UnknownPointGroupError(
            f'unsupported point group {group!r}; BDDpy supports the abelian '
            f'groups {", ".join(POINT_GROUPS)}') from None


def abelian_subgroup(group):
    """
    Reduce a point group to the largest abelian subgroup BDDpy supports.

    Supported abelian groups are returned unchanged. Non-abelian groups are
    mapped to their largest supported abelian subgroup, which is the same
    reduction PySCF applies internally.

    Returns
    -------
    str
        The canonical name of the abelian group to use.

    Raises
    ------
    UnknownPointGroupError
        If the group is not recognised at all.
    """
    name = str(group).strip()
    lowered = name.lower()

    if lowered in _GROUP_ALIASES:
        return _GROUP_ALIASES[lowered]

    for full, sub in _ABELIAN_SUBGROUP.items():
        if full.lower() == lowered:
            return sub

    raise UnknownPointGroupError(f'unrecognised point group {group!r}')


def canonical_irrep_label(group, label):
    """
    Canonical spelling of an irrep label within a group.

    Tolerates the spelling variations that appear in quantum chemistry output
    and in hand-written input files: any capitalisation, and the several ways
    of writing the Cs primes (``A'``/``Ap``/``A1``, ``A"``/``App``/``A2``).
    """
    grp = canonical_group(group)
    table = IRREP_ID_TABLE[grp]

    text = str(label).strip()
    if text in table:
        return text

    # Case-insensitive match.
    folded = text.lower().replace(' ', '')
    for candidate in table:
        if candidate.lower() == folded:
            return candidate

    # Cs prime variants.
    if grp == 'Cs':
        single = {"a'", 'ap', 'a1', "a`", 'aprime'}
        double = {'a"', 'app', 'a2', "a''", 'adoubleprime', 'a”'}
        if folded in single:
            return "A'"
        if folded in double:
            return 'A"'

    raise UnknownIrrepError(
        f'{label!r} is not an irrep of {grp}; expected one of '
        f'{", ".join(IRREP_LABELS[grp])}')


def nirrep(group):
    """Number of irreps in a group."""
    return len(IRREP_ID_TABLE[canonical_group(group)])


def operations(group):
    """Names of the symmetry operations of a group, in character-table order."""
    return OPERATOR_TABLE[canonical_group(group)]


def operation_matrices(group):
    """
    Cartesian representation matrices of a group's operations.

    Returns
    -------
    numpy.ndarray, shape (nops, 3, 3)
        In the same order as :func:`operations`.
    """
    return np.array([OPERATION_MATRICES[op] for op in operations(group)])


def irrep_id(group, label):
    """Bit-string id of an irrep given its label."""
    grp = canonical_group(group)
    return IRREP_ID_TABLE[grp][canonical_irrep_label(grp, label)]


def irrep_label(group, ident):
    """Label of an irrep given its bit-string id."""
    grp = canonical_group(group)
    labels = IRREP_LABELS[grp]
    ident = int(ident)
    if not 0 <= ident < len(labels):
        raise UnknownIrrepError(
            f'irrep id {ident} out of range for {grp} '
            f'(valid ids 0..{len(labels) - 1})')
    return labels[ident]


def irrep_ids(group, labels):
    """
    Bit-string ids for a sequence of irrep labels.

    Returns
    -------
    numpy.ndarray of int
    """
    grp = canonical_group(group)
    return np.array([irrep_id(grp, lbl) for lbl in labels], dtype=int)


def irrep_labels(group, ids):
    """Labels for a sequence of bit-string irrep ids."""
    grp = canonical_group(group)
    return [irrep_label(grp, i) for i in np.asarray(ids).ravel()]


def product(a, b):
    """
    Direct product of two irreps.

    For an abelian group this is a bitwise XOR of the bit-string ids. Accepts
    scalars or arrays and broadcasts.
    """
    return np.bitwise_xor(a, b)


def product_all(irreps, axis=None):
    """
    Direct product of a collection of irreps.

    Parameters
    ----------
    irreps : array_like of int
    axis : int, optional
        Axis to reduce over. Defaults to reducing the flattened input.

    Returns
    -------
    int or numpy.ndarray
    """
    arr = np.asarray(irreps, dtype=int)
    if arr.size == 0:
        return TOTALLY_SYMMETRIC
    if axis is None:
        return int(np.bitwise_xor.reduce(arr, axis=None))
    return np.bitwise_xor.reduce(arr, axis=axis)


def is_allowed(*irreps):
    """
    Whether a product of irreps contains the totally symmetric irrep.

    For an abelian group the product of one-dimensional irreps is a single
    irrep, so this is simply the test that the XOR of all arguments vanishes.

    Accepts scalars or arrays; arrays are broadcast against one another and the
    result has the broadcast shape.

    Examples
    --------
    >>> is_allowed(irrep_id('C2v', 'B1'), irrep_id('C2v', 'B1'))
    True
    >>> is_allowed(irrep_id('C2v', 'A2'), irrep_id('C2v', 'B1'))
    False
    """
    if not irreps:
        return True

    result = np.asarray(irreps[0], dtype=int)
    for other in irreps[1:]:
        result = np.bitwise_xor(result, np.asarray(other, dtype=int))

    allowed = result == TOTALLY_SYMMETRIC
    return bool(allowed) if np.isscalar(allowed) or allowed.ndim == 0 else allowed


def monomial_allowed(state_i, state_j, mode_irreps, exponents,
                     operator_irrep=TOTALLY_SYMMETRIC):
    """
    Whether the coefficient of a monomial in the diabatic potential expansion
    is allowed by symmetry.

    The coefficient of ``prod_m Q_m**a_m`` in ``W_ij`` is non-zero only if

    .. math::

        \\Gamma_i \\otimes \\Gamma_j \\otimes
        \\bigotimes_m \\Gamma_m^{\\otimes a_m} \\supset \\Gamma_{TS}

    Because every irrep of an abelian group is its own inverse, an even power
    of a mode contributes the totally symmetric irrep and drops out, while an
    odd power contributes that mode's irrep exactly once. The test therefore
    reduces to an XOR over the odd-exponent modes.

    Parameters
    ----------
    state_i, state_j : int or array_like of int
        Bit-string irreps of the two electronic states.
    mode_irreps : array_like of int, shape (nmodes,)
        Bit-string irreps of the normal modes.
    exponents : array_like of int, shape (..., nmodes)
        Exponent of each mode in the monomial. Broadcasting over leading axes
        allows many monomials to be tested at once.
    operator_irrep : int or array_like of int, optional
        Irrep of an additional operator, used for dipole expansions where the
        Cartesian component carries an irrep. Defaults to totally symmetric.

    Returns
    -------
    bool or numpy.ndarray of bool
    """
    modes = np.asarray(mode_irreps, dtype=int)
    powers = np.asarray(exponents, dtype=int)

    if powers.shape[-1] != modes.shape[0]:
        raise ValueError(
            f'exponents last axis ({powers.shape[-1]}) must match the number '
            f'of modes ({modes.shape[0]})')

    # Only odd powers contribute; even powers give Gamma (x) Gamma = Gamma_TS.
    contributing = np.where(powers % 2 == 1, modes, TOTALLY_SYMMETRIC)
    mode_product = np.bitwise_xor.reduce(contributing, axis=-1)

    return is_allowed(state_i, state_j, mode_product, operator_irrep)


def character(group, ident, operation):
    """Character of an irrep under a named symmetry operation."""
    grp = canonical_group(group)
    ops = OPERATOR_TABLE[grp]
    try:
        col = ops.index(operation)
    except ValueError:
        raise ValueError(
            f'{operation!r} is not an operation of {grp}; '
            f'expected one of {", ".join(ops)}') from None
    return int(CHARACTER_TABLE[grp][int(ident), col])


def characters(group, ident):
    """
    Full character row of an irrep.

    Returns
    -------
    numpy.ndarray of int, shape (nops,)
        In the order given by :func:`operations`.
    """
    grp = canonical_group(group)
    return CHARACTER_TABLE[grp][int(ident)].copy()
