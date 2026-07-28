"""
Re-expansion of the fitted Hamiltonian about a new origin.

Corresponds to BDD's ``kdc/reexpand.f90`` together with ``opt/geomopt.f90``.

The fit is performed about the reference geometry, which is usually the ground
state minimum of some other electronic structure calculation and need not be a
stationary point of the fitted model. Re-expanding about the minimum of one of
the model's own adiabatic surfaces gives a Hamiltonian referenced to a
physically meaningful geometry.

The re-expansion is exact, not a refit. The model is a polynomial of finite
total degree, so shifting the expansion centre stays within the same monomial
basis: the bilinear coefficients are unchanged, and the one-mode coefficients
and zeroth-order constants follow from the binomial theorem.

Because ``W_ij(Qmin)`` is generally non-zero for ``i != j``, re-expansion
introduces off-diagonal zeroth-order constants that the original expansion did
not have.
"""

import math

import numpy as np
from scipy import optimize

from bddpy import tolerances


class ReexpansionError(RuntimeError):
    """Raised when the minimum could not be located."""


def find_minimum(model, state, start=None, tol=None):
    """
    Locate the minimum of one adiabatic surface in normal-mode coordinates.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    state : int
        One-based index of the adiabatic surface, ordered by energy at each
        geometry.
    start : array_like, shape (nmodes,), optional
        Starting point. Defaults to the reference geometry.
    tol : float, optional
        Gradient-norm convergence tolerance. Defaults to
        :attr:`bddpy.tolerances.Thresholds.reexpand_grad`.

    Returns
    -------
    qmin : numpy.ndarray, shape (nmodes,)
    energy : float
        The adiabatic energy there, in eV.

    Raises
    ------
    ReexpansionError
        If the optimisation does not converge.
    """
    if not 1 <= state <= model.nsta:
        raise ValueError(
            f'state {state} is out of range for a {model.nsta}-state model')

    if tol is None:
        tol = tolerances.thresholds.reexpand_grad

    index = state - 1
    start = np.zeros(model.nmodes) if start is None else np.asarray(start,
                                                                    dtype=float)

    def energy_and_gradient(q):
        """
        Adiabatic energy and its gradient.

        The gradient follows from the Hellmann-Feynman theorem: with ``c`` the
        eigenvector of the diabatic matrix belonging to this surface,
        ``dV/dQ_m = c^T (dW/dQ_m) c``. That avoids differentiating the
        eigenvector, which is ill conditioned near a crossing.
        """
        values, vectors = np.linalg.eigh(model.diabatic(q))
        vector = vectors[:, index]

        gradient = np.array([
            vector @ model.gradient(q, mode) @ vector
            for mode in range(model.nmodes)])

        return values[index], gradient

    result = optimize.minimize(energy_and_gradient, start, jac=True,
                               method='BFGS',
                               options={'gtol': tol, 'maxiter': 2000})

    if not result.success:
        # SciPy reports failure when the line search stalls, which happens
        # routinely once the gradient is at the level of the eigensolver's own
        # noise. Accept the point if the gradient is genuinely small.
        slack = tolerances.thresholds.reexpand_grad_slack
        if np.linalg.norm(result.jac) > slack * tol:
            raise ReexpansionError(
                f'the minimisation of adiabatic state {state} did not '
                f'converge: {result.message} (final gradient norm '
                f'{np.linalg.norm(result.jac):.3e})')

    _check_is_a_minimum(model, index, result.x, result.fun, state)

    return result.x, float(result.fun)


def _check_is_a_minimum(model, index, point, energy, state, step=1e-3):
    """
    Confirm that a stationary point is a minimum rather than a maximum or a
    saddle.

    A gradient-based optimiser cannot tell the difference: started at a
    stationary point it converges there immediately, whatever its character.
    That is not hypothetical here, because the reference geometry is a
    stationary point of every totally symmetric surface by construction, and
    an excited state is quite often a maximum along some mode there.

    The check displaces along each mode in turn and looks for a lower energy.
    BDD performs no such check and will happily re-expand about a maximum.
    """
    displaced = np.repeat(point[None, :], 2 * model.nmodes, axis=0)
    for mode in range(model.nmodes):
        displaced[2 * mode, mode] += step
        displaced[2 * mode + 1, mode] -= step

    energies = model.adiabatic(displaced)[:, index]
    lowest = energies.min()

    if lowest < energy - 1e-10:
        mode = int(np.argmin(energies)) // 2
        raise ReexpansionError(
            f'the stationary point found for adiabatic state {state} is not a '
            f'minimum: displacing along mode {mode + 1} by {step} lowers the '
            f'energy by {energy - lowest:.3e} eV. The surface has negative '
            f'curvature there, so there is no minimum to re-expand about.')


def _shifted_one_mode(coefficients, shift, order):
    """
    Shift a one-mode Taylor expansion to a new origin.

    With the expansion written ``sum_n a_n Q^n / n!``, moving the origin to
    ``q`` gives ``sum_k a'_k (Q - q)^k / k!`` with

    .. math::

        a'_k = \\sum_{n \\ge k} \\frac{a_n}{(n-k)!} q^{n-k}

    and a constant term ``sum_n a_n q^n / n!``. This is just the binomial
    theorem; the expansion is exact because the polynomial has finite degree.

    Parameters
    ----------
    coefficients : numpy.ndarray, shape (order,)
        The ``a_n``, which in BDD's storage convention are ``n!`` times the
        polynomial coefficients.
    shift : float
    order : int

    Returns
    -------
    constant : float
    shifted : numpy.ndarray, shape (order,)
    """
    shifted = np.zeros(order)
    for k in range(1, order + 1):
        total = 0.0
        for n in range(k, order + 1):
            total += (coefficients[n - 1] / math.factorial(n - k)
                      * shift ** (n - k))
        shifted[k - 1] = total

    constant = sum(coefficients[n - 1] / math.factorial(n) * shift ** n
                   for n in range(1, order + 1))

    return constant, shifted


def reexpand(model, state=1, qmin=None):
    """
    Re-expand a fitted model about the minimum of an adiabatic surface.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
        Modified in place.
    state : int, optional
        One-based adiabatic state whose minimum becomes the new origin.
    qmin : array_like, optional
        Use this centre instead of locating one. Mainly for testing.

    Returns
    -------
    qmin : numpy.ndarray, shape (nmodes,)
        The new expansion centre.

    Notes
    -----
    The bilinear coefficients are untouched: a bilinear term shifted in origin
    contributes only to the linear and constant terms, both of which are
    accounted for here.

    The on-diagonal first-order coefficients of the chosen state vanish at the
    new origin only when the diabatic and adiabatic representations coincide
    there, which is the case when that state is decoupled from the others by
    symmetry. Otherwise they reflect the gradient of the *diabatic* ``W_ss``
    at the adiabatic minimum, which is generally non-zero.
    """
    if qmin is None:
        qmin, _ = find_minimum(model, state)
    qmin = np.asarray(qmin, dtype=float)

    nsta, nmodes, order = model.nsta, model.nmodes, model.order

    energies = model.energies.copy()
    energies_off = np.zeros((nsta, nsta))
    coeff1 = np.zeros_like(model.coeff1)

    for first in range(nsta):
        for second in range(first, nsta):
            diagonal = first == second

            constant = energies[first] if diagonal else 0.0

            for mode in range(nmodes):
                effective = model.coeff1[mode, first, second, :].copy()
                # The harmonic baseline is carried separately, so fold it in
                # before shifting and take it back out afterwards.
                if diagonal and order >= 2:
                    effective[1] += model.frequencies[mode]

                per_mode, shifted = _shifted_one_mode(effective, qmin[mode],
                                                      order)
                constant += per_mode

                coeff1[mode, first, second, :] = shifted
                if diagonal and order >= 2:
                    coeff1[mode, first, second, 1] -= model.frequencies[mode]

            # Bilinear terms contribute to the constant and to the new linear
            # coefficients, but are themselves unchanged.
            bilinear = model.coeff2[:, :, first, second]
            constant += 0.5 * qmin @ bilinear @ qmin
            coeff1[:, first, second, 0] += bilinear @ qmin

            if diagonal:
                energies[first] = constant
            else:
                energies_off[first, second] = constant
                energies_off[second, first] = constant
                coeff1[:, second, first, :] = coeff1[:, first, second, :]

    model.energies = energies
    model.energies_off = energies_off
    model.coeff1 = coeff1
    model.qmin = qmin
    model.reexpanded_state = state

    return qmin


def diagnostics(model, original, state, qmin):
    """
    Check that a re-expansion did what it should.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
        The re-expanded model.
    original : bddpy.model.VibronicModel
        The model before re-expansion.
    state : int
        One-based state the expansion centre was taken from.
    qmin : array_like

    Returns
    -------
    dict
        Diagnostic quantities, all in eV unless noted.
    """
    qmin = np.asarray(qmin, dtype=float)
    index = state - 1
    origin = np.zeros(model.nmodes)

    values, vectors = np.linalg.eigh(original.diabatic(qmin))
    vector = vectors[:, index]

    adiabatic_gradient = np.array([
        vector @ original.gradient(qmin, mode) @ vector
        for mode in range(model.nmodes)])

    diabatic_gradient = np.array([
        original.gradient(qmin, mode)[index, index]
        for mode in range(model.nmodes)])

    coupling = original.diabatic(qmin)[index, :].copy()
    coupling[index] = 0.0

    # The re-expansion is exact, so the two models must agree everywhere. This
    # is the check that does not depend on any reference output.
    rng = np.random.RandomState(0)
    grid = rng.uniform(-2.0, 2.0, (32, model.nmodes))
    roundtrip = np.abs(model.adiabatic(grid - qmin)
                       - original.adiabatic(grid)).max()

    return {
        'qmin': qmin,
        'adiabatic_gradient_norm': float(np.linalg.norm(adiabatic_gradient)),
        'diabatic_gradient_norm': float(np.linalg.norm(diabatic_gradient)),
        'max_residual_coupling': float(np.abs(coupling).max()),
        'adiabatic_energies': values,
        'energy_lowering': float(original.adiabatic(origin)[index]
                                 - values[index]),
        'roundtrip_error': float(roundtrip),
    }


def describe(result):
    """Human-readable summary of :func:`diagnostics`, for the log file."""
    lines = ['Re-expansion about the minimum of an adiabatic surface:']
    lines.append(f'    energy lowering from Q0     : '
                 f'{result["energy_lowering"]:12.6f} eV')
    lines.append(f'    |grad| of the adiabatic state: '
                 f'{result["adiabatic_gradient_norm"]:12.3e} eV')
    lines.append(f'    |grad| of the diabatic state : '
                 f'{result["diabatic_gradient_norm"]:12.3e} eV')
    lines.append(f'    max residual coupling        : '
                 f'{result["max_residual_coupling"]:12.3e} eV')
    lines.append(f'    round-trip error on a grid   : '
                 f'{result["roundtrip_error"]:12.3e} eV')

    if result['adiabatic_gradient_norm'] > 1e-4:
        lines.append('    WARNING: the adiabatic gradient does not vanish; '
                     'the minimisation may not have converged.')

    if result['diabatic_gradient_norm'] > 1e-4:
        lines.append('    Note: the diabatic gradient is non-zero, which is '
                     'expected unless this state is')
        lines.append('    decoupled from the others by symmetry at the new '
                     'origin.')

    return '\n'.join(lines)


def write_minimum_xyz(system, qmin, path='reexpand_qmin.xyz'):
    """Write the Cartesian geometry corresponding to the new expansion centre."""
    coords = system.to_cartesian(qmin)

    with open(path, 'w') as handle:
        handle.write(f'{system.natm}\n')
        handle.write('re-expansion centre Qmin\n')
        for atom in range(system.natm):
            handle.write(f'{system.labels[atom]:2s}' +
                         ''.join(f'  {value:12.7f}' for value in coords[atom]) +
                         '\n')
