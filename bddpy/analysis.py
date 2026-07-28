"""
Diagnostics derived from a fitted Hamiltonian.

Corresponds to BDD's ``kdc/parinfo.f90``: effective frequencies, effective
frequency-weighted first-order coupling coefficients, and a ranking of the
normal modes by their likely spectroscopic importance.
"""

import dataclasses

import numpy as np

from bddpy import tolerances


@dataclasses.dataclass
class ParameterAnalysis:
    """
    Derived quantities describing a fitted model.

    Attributes
    ----------
    effective_frequencies : numpy.ndarray, shape (nmodes, nsta)
        Effective harmonic frequency of each mode on each diabatic surface,
        in eV.
    imaginary : numpy.ndarray of bool, shape (nmodes, nsta)
        Where the effective frequency is imaginary, meaning the diabatic
        surface has negative curvature along that mode.
    weighted_diagonal : numpy.ndarray, shape (nmodes, nsta)
        First-order intrastate coupling divided by the effective frequency.
        Dimensionless, and a direct measure of how far the mode's minimum
        shifts on excitation.
    weighted_offdiagonal : numpy.ndarray, shape (nmodes, nsta, nsta, 2)
        First-order interstate coupling divided by the effective frequency of
        each of the two states involved.
    importance : numpy.ndarray, shape (nmodes, nsta)
        Largest weighted coupling involving each mode and state, used for the
        ranking.
    """

    effective_frequencies: np.ndarray
    imaginary: np.ndarray
    weighted_diagonal: np.ndarray
    weighted_offdiagonal: np.ndarray
    importance: np.ndarray

    def ranked_modes(self, state):
        """
        Mode indices for one state, most spectroscopically important first.

        Ties keep their original order, so the result is deterministic.
        """
        return np.argsort(-self.importance[:, state], kind='stable')


def analyse(model):
    """
    Compute the derived diagnostics for a fitted model.

    Parameters
    ----------
    model : bddpy.model.VibronicModel

    Returns
    -------
    ParameterAnalysis
    """
    nmodes, nsta = model.nmodes, model.nsta
    frequencies = model.frequencies

    # The stored second-order coefficient is the anharmonic remainder, so the
    # total curvature is omega + coeff1, and the effective frequency is the
    # geometric mean of that with omega.
    if model.order >= 2:
        curvature = frequencies[:, None] ** 2 + \
            model.coeff1[:, np.arange(nsta), np.arange(nsta), 1] * \
            frequencies[:, None]
    else:
        curvature = np.tile((frequencies ** 2)[:, None], (1, nsta))

    imaginary = curvature < 0.0
    effective = np.sqrt(np.abs(curvature))

    # A vanishing effective frequency would divide by zero below. It means the
    # surface is flat along that mode, so the weighted coupling is undefined
    # rather than infinite.
    safe = np.where(effective > 0.0, effective, np.inf)

    first_order = model.coeff1[:, :, :, 0]
    weighted_diagonal = first_order[:, np.arange(nsta), np.arange(nsta)] / safe

    weighted_offdiagonal = np.zeros((nmodes, nsta, nsta, 2))
    weighted_offdiagonal[:, :, :, 0] = first_order / safe[:, :, None]
    weighted_offdiagonal[:, :, :, 1] = first_order / safe[:, None, :]

    importance = _importance(model, weighted_diagonal, weighted_offdiagonal)

    return ParameterAnalysis(
        effective_frequencies=effective,
        imaginary=imaginary,
        weighted_diagonal=weighted_diagonal,
        weighted_offdiagonal=weighted_offdiagonal,
        importance=importance,
    )


def _importance(model, weighted_diagonal, weighted_offdiagonal):
    """
    Largest weighted first-order coupling involving each mode and state.

    Only symmetry-allowed couplings count: a mode that cannot couple to a state
    at first order is not spectroscopically active through it, whatever the
    fitted value happens to be.
    """
    nmodes, nsta = model.nmodes, model.nsta
    result = np.zeros((nmodes, nsta))

    mask = model.masks.coeff1[:, :, :, 0] if model.masks is not None else \
        np.ones((nmodes, nsta, nsta), dtype=bool)

    diagonal = np.arange(nsta)
    allowed_diagonal = mask[:, diagonal, diagonal]
    result = np.where(allowed_diagonal, np.abs(weighted_diagonal), result)

    for lower in range(nsta - 1):
        for upper in range(lower + 1, nsta):
            active = mask[:, lower, upper]
            value = np.maximum(np.abs(weighted_offdiagonal[:, lower, upper, 0]),
                               np.abs(weighted_offdiagonal[:, lower, upper, 1]))
            value = np.where(active, value, 0.0)
            result[:, lower] = np.maximum(result[:, lower], value)
            result[:, upper] = np.maximum(result[:, upper], value)

    return result


def symmetry_violations(model, threshold=None):
    """
    Fitted coefficients that symmetry requires to vanish but which did not.

    A large value means the symmetry assignment, the ab initio data or the
    diabatisation is wrong, so these are worth reporting prominently rather
    than being silently zeroed.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    threshold : float, optional
        In eV. Defaults to
        :attr:`bddpy.tolerances.Thresholds.symmetry_violation`.

    Returns
    -------
    list of tuple
        ``(mode, state1, state2, order, value)``, largest first.
    """
    if model.masks is None or getattr(model, 'coeff1_fitted', None) is None:
        return []

    if threshold is None:
        threshold = tolerances.thresholds.symmetry_violation

    offending = ~model.masks.coeff1 & (np.abs(model.coeff1_fitted) > threshold)

    found = []
    for mode, first, second, index in zip(*np.nonzero(offending)):
        if second < first:
            continue
        found.append((int(mode), int(first), int(second), int(index) + 1,
                      float(model.coeff1_fitted[mode, first, second, index])))

    found.sort(key=lambda entry: -abs(entry[-1]))
    return found
