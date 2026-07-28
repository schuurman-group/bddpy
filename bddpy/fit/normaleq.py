"""
Linear least-squares solvers for the expansion coefficients.

Two methods are available.

``'lstsq'`` (the default)
    Solve the least-squares problem directly from an SVD of the design matrix.

``'normal_equations'``
    Form ``X^T X``, invert it through an SVD with an absolute singular value
    cutoff, and multiply. This is what BDD does (``nmeq1d`` in
    ``kdc/nmeqmod.f90`` together with ``invert_matrix`` in
    ``utilities/utils.f90``), and it is available so that the regression suite
    can reproduce the Fortran's arithmetic.

The default differs deliberately. Forming the normal equations squares the
condition number of the design matrix, and for a polynomial fit the design
matrix is a Vandermonde -- notoriously ill-conditioned, and increasingly so
with the expansion order. At BDD's default order of six the squared condition
number can reach the point where the leading digits of the high-order
coefficients are not determined by the data. Solving from the SVD of ``X``
itself avoids the squaring entirely at no extra cost.
"""

import numpy as np

from bddpy import tolerances


#: Available solver methods.
METHODS = ('lstsq', 'normal_equations')


class SolverResult:
    """
    Outcome of a least-squares solve.

    Attributes
    ----------
    coefficients : numpy.ndarray, shape (nparam,)
    rank_deficient : bool
        Whether the fit was rank deficient, so that a pseudo-inverse was used
        and some directions in parameter space are undetermined by the data.
    """

    __slots__ = ('coefficients', 'rank_deficient')

    def __init__(self, coefficients, rank_deficient):
        self.coefficients = coefficients
        self.rank_deficient = rank_deficient


def weights(values, factor):
    """
    Exponential weights emphasising the low-energy region of a cut.

    Reproduces BDD's weighting: ``w_i = exp(-factor * (y_i - min y))**2``,
    applied to both the design matrix and the right-hand side, so the effective
    weight on each squared residual is ``w_i**2``.

    Parameters
    ----------
    values : array_like, shape (npoints,)
        The data being fitted, used to locate the minimum.
    factor : float
        Zero gives a unit weight for every point.

    Returns
    -------
    numpy.ndarray, shape (npoints,)
    """
    values = np.asarray(values, dtype=float)
    if not factor:
        return np.ones_like(values)
    return np.exp(-factor * (values - values.min())) ** 2


def solve(design, values, weight=None, method='lstsq'):
    """
    Solve a linear least-squares problem.

    Parameters
    ----------
    design : array_like, shape (npoints, nparam)
    values : array_like, shape (npoints,)
    weight : array_like, shape (npoints,), optional
        Per-point weights, applied to both sides.
    method : str, optional
        One of :data:`METHODS`.

    Returns
    -------
    SolverResult
    """
    design = np.asarray(design, dtype=float)
    values = np.asarray(values, dtype=float)

    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        design = design * weight[:, None]
        values = values * weight

    if method == 'lstsq':
        return _solve_lstsq(design, values)
    if method == 'normal_equations':
        return _solve_normal_equations(design, values)
    raise ValueError(
        f'unknown solver method {method!r}; expected one of '
        f'{", ".join(METHODS)}')


def _solve_lstsq(design, values):
    """Solve from an SVD of the design matrix, without squaring its condition."""
    nparam = design.shape[1]
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    return SolverResult(coefficients, rank_deficient=rank < nparam)


def _solve_normal_equations(design, values):
    """
    Solve via the normal equations, reproducing BDD.

    The inverse of ``X^T X`` is formed from its SVD with singular values below
    an **absolute** threshold discarded, giving a Moore-Penrose pseudo-inverse.
    The threshold is absolute rather than relative to the largest singular
    value, which is what BDD's ``invert_matrix`` does; ``numpy.linalg.pinv``
    would apply a relative cutoff and so decide differently which fits are rank
    deficient.
    """
    cutoff = tolerances.thresholds.svd_inverse_cutoff

    gram = design.T @ design
    left, singular, right = np.linalg.svd(gram)

    small = np.abs(singular) < cutoff
    reciprocal = np.where(small, 0.0, 1.0 / np.where(small, 1.0, singular))

    inverse = (right.T * reciprocal) @ left.T
    coefficients = inverse @ (design.T @ values)

    return SolverResult(coefficients, rank_deficient=bool(small.any()))


def polynomial_design(coordinates, order):
    """
    Design matrix for a polynomial with no constant term.

    Column ``j`` holds ``q**(j + 1)``, so the fit passes through the origin.
    That is required here because the reference value has already been
    subtracted from the data, making ``W(0) = 0`` by construction.

    Parameters
    ----------
    coordinates : array_like, shape (npoints,)
    order : int

    Returns
    -------
    numpy.ndarray, shape (npoints, order)
    """
    coordinates = np.asarray(coordinates, dtype=float)
    powers = np.arange(1, order + 1)
    return coordinates[:, None] ** powers[None, :]


def polynomial_design_with_constant(coordinates, order):
    """
    Design matrix for a polynomial including a constant term.

    Used for the dipole expansions, where the reference value is not subtracted
    beforehand and the constant is fitted and then discarded.

    Returns
    -------
    numpy.ndarray, shape (npoints, order + 1)
    """
    coordinates = np.asarray(coordinates, dtype=float)
    powers = np.arange(0, order + 1)
    return coordinates[:, None] ** powers[None, :]


def bilinear_coefficient(products, residuals, method='exact'):
    """
    Coefficient of a single bilinear term ``c * Q_m1 * Q_m2``.

    Parameters
    ----------
    products : array_like, shape (npoints,)
        The products ``Q_m1 * Q_m2`` at each point.
    residuals : array_like, shape (npoints,)
        The data with all one-mode contributions already removed.
    method : str, optional
        ``'exact'`` gives the least-squares solution in closed form.
        ``'ratio'`` reproduces BDD's ``nmeq_bilinear``.

    Returns
    -------
    float

    Notes
    -----
    With one linear parameter the least-squares solution is available in closed
    form, so no iteration is needed:

    .. math::

        c = \\frac{\\sum_i r_i p_i}{\\sum_i p_i^2}

    BDD does not use it. For the diabatic potential it minimises the RMSD with
    a Nelder-Mead simplex over this single parameter, converging to a tolerance
    of 1e-8 on the RMSD rather than solving exactly. For the dipoles it uses
    ``nmeq_bilinear``, which computes ``sum(r) / sum(p)``. That ratio is exact
    only when the model reproduces the data perfectly; with any residual error
    it is not the least-squares estimator and is not even consistent, since it
    weights every point by ``p_i`` rather than ``p_i**2``.

    BDDpy uses the closed form for both.
    """
    products = np.asarray(products, dtype=float)
    residuals = np.asarray(residuals, dtype=float)

    if method == 'exact':
        denominator = products @ products
        if denominator == 0.0:
            return 0.0
        return float((residuals @ products) / denominator)

    if method == 'ratio':
        denominator = products.sum()
        if denominator == 0.0:
            return 0.0
        return float(residuals.sum() / denominator)

    raise ValueError(f'unknown bilinear method {method!r}')
