"""
Merging of two vibronic coupling Hamiltonians.

Corresponds to BDD's ``mergeop``. Two models fitted over the same normal modes
are combined into one whose electronic states are the union of theirs, with no
coupling between the two sets. That is what you want when two groups of states
were fitted separately -- singlets and triplets, say, or two symmetry blocks --
and are to be propagated together.

The merged model is block diagonal by construction. Any coupling between the
two groups has to come from somewhere else, typically a spin-orbit or
transition dipole operator added afterwards.
"""

import numpy as np

from bddpy.model import VibronicModel


def merge(first, second, tol=1e-8):
    """
    Combine two models into one over the union of their electronic states.

    Parameters
    ----------
    first, second : bddpy.model.VibronicModel
        Must share the same normal modes and expansion order. Their vertical
        excitation energies must be on a common scale, since they are simply
        concatenated.
    tol : float
        Tolerance on the agreement of the two frequency sets.

    Returns
    -------
    bddpy.model.VibronicModel

    Raises
    ------
    ValueError
        If the two models are not compatible.
    """
    if first.nmodes != second.nmodes:
        raise ValueError(
            f'the models have different numbers of normal modes '
            f'({first.nmodes} and {second.nmodes})')

    if first.order != second.order:
        raise ValueError(
            f'the models have different expansion orders '
            f'({first.order} and {second.order})')

    difference = np.abs(first.frequencies - second.frequencies).max()
    if difference > tol:
        raise ValueError(
            f'the models were fitted over different normal modes: their '
            f'frequencies differ by up to {difference:.3e} eV. Merging is only '
            f'meaningful when both describe the same vibrational problem.')

    nmodes, order = first.nmodes, first.order
    left, right = first.nsta, second.nsta
    total = left + right

    energies = np.concatenate([first.energies, second.energies])

    energies_off = np.zeros((total, total))
    energies_off[:left, :left] = first.energies_off
    energies_off[left:, left:] = second.energies_off

    coeff1 = np.zeros((nmodes, total, total, order))
    coeff1[:, :left, :left, :] = first.coeff1
    coeff1[:, left:, left:, :] = second.coeff1

    coeff2 = np.zeros((nmodes, nmodes, total, total))
    coeff2[:, :, :left, :left] = first.coeff2
    coeff2[:, :, left:, left:] = second.coeff2

    merged = VibronicModel(
        energies=energies,
        frequencies=first.frequencies,
        coeff1=coeff1,
        coeff2=coeff2,
        energies_off=energies_off,
        system=first.system,
    )
    merged.masks = _merge_masks(first, second, total)
    merged.coeff1_fitted = coeff1.copy()
    merged.coeff2_fitted = coeff2.copy()

    return merged


def _merge_masks(first, second, total):
    """
    Combine the symmetry masks, if both models carry them.

    The off-diagonal blocks are left False: the two groups of states are
    uncoupled by construction, so no coefficient linking them is allowed,
    whatever their symmetries would permit.
    """
    if first.masks is None or second.masks is None:
        return None

    from bddpy.fitting.masks import SymmetryMasks

    nmodes, order = first.nmodes, first.order
    left = first.nsta

    coeff1 = np.zeros((nmodes, total, total, order), dtype=bool)
    coeff1[:, :left, :left, :] = first.masks.coeff1
    coeff1[:, left:, left:, :] = second.masks.coeff1

    coeff2 = np.zeros((nmodes, nmodes, total, total), dtype=bool)
    coeff2[:, :, :left, :left] = first.masks.coeff2
    coeff2[:, :, left:, left:] = second.masks.coeff2

    return SymmetryMasks(coeff1=coeff1, coeff2=coeff2,
                         cut=first.masks.cut | second.masks.cut)
