"""
Symmetry handling for BDDpy.

Irreducible representations of the eight supported abelian point groups are
represented as bit strings, so that the direct product is a bitwise XOR and the
totally symmetric irrep is zero. See :mod:`bddpy.symmetry.irreps`.
"""

from bddpy.symmetry.irreps import (
    POINT_GROUPS,
    OPERATOR_TABLE,
    OPERATION_MATRICES,
    IRREP_ID_TABLE,
    IRREP_LABELS,
    CHARACTER_TABLE,
    TOTALLY_SYMMETRIC,
    UnknownPointGroupError,
    UnknownIrrepError,
    canonical_group,
    canonical_irrep_label,
    nirrep,
    irrep_id,
    irrep_label,
    irrep_ids,
    irrep_labels,
    product,
    product_all,
    is_allowed,
    monomial_allowed,
    character,
    characters,
    operations,
    operation_matrices,
    abelian_subgroup,
)

__all__ = [
    'POINT_GROUPS',
    'OPERATOR_TABLE',
    'OPERATION_MATRICES',
    'IRREP_ID_TABLE',
    'IRREP_LABELS',
    'CHARACTER_TABLE',
    'TOTALLY_SYMMETRIC',
    'UnknownPointGroupError',
    'UnknownIrrepError',
    'canonical_group',
    'canonical_irrep_label',
    'nirrep',
    'irrep_id',
    'irrep_label',
    'irrep_ids',
    'irrep_labels',
    'product',
    'product_all',
    'is_allowed',
    'monomial_allowed',
    'character',
    'characters',
    'operations',
    'operation_matrices',
    'abelian_subgroup',
]
