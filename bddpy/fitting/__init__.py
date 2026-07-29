"""
Determination of the vibronic coupling Hamiltonian expansion coefficients.

Corresponds to BDD's ``kdc/nmeqmod.f90``. The one-mode terms are fitted first,
mode by mode and matrix element by matrix element; the bilinear terms are then
fitted to what the one-mode expansions leave behind, which is why the order
matters.
"""

import math

import numpy as np

from bddpy import constants, tolerances
from bddpy.fitting import indices as _indices
from bddpy.fitting import masks as _masks
from bddpy.fitting import normaleq
from bddpy.model import VibronicModel
from bddpy import transform as _transform
from bddpy import reexpand as _reexpand

__all__ = ['fit', 'fit_one_mode', 'fit_two_mode', 'indices', 'masks',
           'normaleq']

indices = _indices
masks = _masks


def fit(system, config, data, method='lstsq', bilinear_method='exact'):
    """
    Fit a vibronic coupling Hamiltonian to ab initio diabatic potentials.

    Parameters
    ----------
    system : bddpy.system.System
    config : bddpy.config.KdcConfig
    data : bddpy.data.DiabaticData
    method : str, optional
        Least-squares method for the one-mode fits; see
        :mod:`bddpy.fitting.normaleq`.
    bilinear_method : str, optional
        ``'exact'`` for the closed-form least-squares solution, ``'ratio'`` to
        reproduce BDD's estimator.

    Returns
    -------
    bddpy.model.VibronicModel
    """
    nsta = config.nsta
    nmodes = system.nmodes

    # Separate on- and off-diagonal orders, when asked for, share one array:
    # coeff1 is sized by the larger one-mode order and the mask does the rest.
    order = config.order
    requested = [r for r in (config.diag_order, config.offdiag_order)
                 if r is not None]
    if requested:
        order = max(int(r[0]) for r in requested)

    q0 = np.asarray(config.q0_energies, dtype=float)
    q0_off = np.zeros((nsta, nsta))

    # Pre-fit transformations, in the order BDD applies them. Each assumes the
    # previous has run: a transformation rotates the shifted potentials, and
    # block diagonalisation operates on the already-transformed ones.
    if config.shifts is not None:
        _transform.apply_shifts(data, config.shifts)

    if config.transformation is not None:
        q0, q0_off = _transform.apply_transformation(
            data, config.transformation, q0)

    blockdiag_transformations = None
    blockdiag_breakdowns = []
    if config.blocks is not None:
        blockdiag_transformations, blockdiag_breakdowns = \
            _transform.block_diagonalise(
                data, config.blocks, algorithm=config.blockdiag_algorithm)

    one_mode, two_mode, unused = _indices.classify(data.qvec)

    coeff1 = np.zeros((nmodes, nsta, nsta, order))
    coeff2 = np.zeros((nmodes, nmodes, nsta, nsta))
    rank_deficient = []

    fit_one_mode(coeff1, data, one_mode, q0, q0_off, order,
                 weight=config.weight, method=method,
                 rank_deficient=rank_deficient)

    # Bilinear terms are fitted to the residual left by the one-mode
    # expansions, so this must follow the one-mode fits. Coefficients are
    # still in Hartree at this point.
    symmetry_masks = _build_masks(system, config, order)
    fit_two_mode(coeff2, coeff1, data, two_mode, q0, q0_off, order,
                 mask=symmetry_masks.coeff2 if symmetry_masks else None,
                 method=bilinear_method)

    # Fits are performed in Hartree; convert once, then remove the harmonic
    # baseline from the diagonal second-order term, which the model carries
    # separately. The order matters: the frequencies are already in eV.
    hartree_to_ev = constants.active.EH2EV
    coeff1 *= hartree_to_ev
    coeff2 *= hartree_to_ev

    # Remove the harmonic baseline from the diagonal second-order term, which
    # the model carries separately: the fit returns the full curvature, and
    # 0.5*omega*Q**2 is already present, so the stored coefficient must be the
    # anharmonic remainder.
    #
    # Only modes that were actually fitted are adjusted. BDD subtracts from
    # every mode unconditionally, so a mode with no ab initio points -- which
    # happens whenever a subset of modes is sampled -- ends up with a stored
    # coefficient of exactly -omega. Its diagonal potential is then
    # 0.5*omega*Q**2 - 0.5*omega*Q**2 = 0: the mode becomes completely flat
    # rather than falling back to the harmonic approximation.
    if order >= 2:
        diagonal = np.arange(nsta)
        baseline = np.zeros(nmodes)
        for mode in one_mode:
            baseline[mode] = system.frequencies[mode]
        coeff1[:, diagonal, diagonal, 1] -= baseline[:, None]

    energies = (q0 - q0[0]) * hartree_to_ev

    # Every matrix element is fitted, including those symmetry forbids, so that
    # a large forbidden value can be reported as the diagnostic it is. The
    # model itself must not contain them, so they are zeroed here and the raw
    # values kept separately.
    #
    # BDD instead keeps the forbidden values in coeff1 and skips them inside
    # pot() at evaluation time. That gives the same potential but means the
    # stored coefficients are not the model's coefficients, which is a trap for
    # anything reading them directly.
    fitted1, fitted2 = coeff1.copy(), coeff2.copy()
    if symmetry_masks is not None:
        coeff1 = np.where(symmetry_masks.coeff1, coeff1, 0.0)
        coeff2 = np.where(symmetry_masks.coeff2, coeff2, 0.0)

    model = VibronicModel(
        energies=energies,
        frequencies=system.frequencies,
        coeff1=coeff1,
        coeff2=coeff2,
        energies_off=q0_off * hartree_to_ev,
        masks=symmetry_masks,
        system=system,
        config=config,
    )
    model.coeff1_fitted = fitted1
    model.coeff2_fitted = fitted2

    if data.has_dipoles:
        model.dipoles = fit_one_mode_dipole(data, one_mode, order,
                                            method=method)
        model.dipole_reference = config.q0_dipole
    else:
        model.dipoles = None
        model.dipole_reference = config.q0_dipole

    model.rmsd, model.rmsd_1mode, model.rmsd_2mode = _rmsd(
        model, data, one_mode, two_mode, q0[0])

    # Re-expansion happens after the fit and after the RMSDs are computed: it
    # is an exact change of expansion centre, so it cannot change how well the
    # model reproduces the data.
    model.reexpand_diagnostics = None
    if config.reexpand is not None:
        import copy
        before = copy.deepcopy(model)
        centre = _reexpand.reexpand(model, state=config.reexpand)
        model.reexpand_diagnostics = _reexpand.diagnostics(
            model, before, config.reexpand, centre)
    model.rank_deficient = rank_deficient
    model.unused_points = unused
    model.blockdiag_transformations = blockdiag_transformations
    model.blockdiag_breakdowns = blockdiag_breakdowns

    return model


def _build_masks(system, config, order):
    """Build the symmetry masks, if the symmetry information is available."""
    state_irreps = config.state_irreps
    if state_irreps is None and config.state_labels and system.frame is not None:
        from bddpy.symmetry import classify as _classify
        state_irreps = _classify.state_irreps(system.frame.group,
                                              config.state_labels)

    if state_irreps is None or system.mode_irreps is None:
        return None

    dipole_irreps = None
    if config.fit_dipoles and config.dipole_labels and system.frame is not None:
        from bddpy.symmetry import irreps as _ir
        dipole_irreps = _ir.irrep_ids(system.frame.group, config.dipole_labels)

    return _masks.build(state_irreps, system.mode_irreps, order,
                        dipole_irreps=dipole_irreps,
                        diag_order=config.diag_order,
                        offdiag_order=config.offdiag_order)


def fit_one_mode(coeff1, data, one_mode, q0, q0_off, order,
                 weight=None, method='lstsq', rank_deficient=None):
    """
    Fit the one-mode Taylor expansions.

    Each diabatic matrix element is fitted independently along each cut, to a
    polynomial with no constant term: the reference value is subtracted first,
    so the expansion vanishes at the reference geometry by construction.

    Coefficients are stored scaled by ``n!``, matching BDD's convention, and
    remain in Hartree.

    Parameters
    ----------
    coeff1 : numpy.ndarray, shape (nmodes, nsta, nsta, order)
        Filled in place.
    data : bddpy.data.DiabaticData
    one_mode : dict
        Mode index to point indices, from :func:`bddpy.fitting.indices.classify`.
    q0 : numpy.ndarray, shape (nsta,)
        Reference energies in Hartree.
    q0_off : numpy.ndarray, shape (nsta, nsta)
        Off-diagonal reference constants in Hartree.
    order : int
    weight : float, optional
        Exponential weighting factor. Applied only to diagonal elements, as in
        BDD: an off-diagonal element has no meaningful minimum to weight
        towards.
    method : str, optional
    rank_deficient : list, optional
        Appended to with a record of any fit that needed a pseudo-inverse.
    """
    nsta = coeff1.shape[1]
    factorials = np.array([math.factorial(n) for n in range(1, order + 1)])

    for mode, points in sorted(one_mode.items()):
        coordinates = data.qvec[mode, points]
        design = normaleq.polynomial_design(coordinates, order)

        for first in range(nsta):
            for second in range(first, nsta):
                values = data.diabpot[first, second, points].copy()
                values -= q0[first] if first == second else q0_off[first, second]

                factor = weight if (weight and first == second) else 0.0
                weights = normaleq.weights(values, factor)

                result = normaleq.solve(design, values, weight=weights,
                                        method=method)
                if result.rank_deficient and rank_deficient is not None:
                    rank_deficient.append((mode, first, second))

                scaled = result.coefficients * factorials
                coeff1[mode, first, second, :] = scaled
                coeff1[mode, second, first, :] = scaled


def fit_one_mode_dipole(data, one_mode, order, method='lstsq'):
    """
    Fit the one-mode expansions of the diabatic dipole matrix.

    Unlike the potential, the dipole data is not referenced to its value at the
    reference geometry, so the fit must include a constant term. That constant
    is discarded: the reference dipole matrix is supplied separately, via
    ``$q0_dipole``.

    Parameters
    ----------
    data : bddpy.data.DiabaticData
        Must carry dipoles.
    one_mode : dict
    order : int
    method : str

    Returns
    -------
    dict
        ``{1: dip1, 2: dip2, 3: dip3, 4: dip4}`` with ``dip1``, ``dip3`` and
        ``dip4`` of shape ``(nmodes, nsta, nsta, 3)`` and ``dip2`` of shape
        ``(nmodes, nmodes, nsta, nsta, 3)``. Coefficients follow BDD's
        convention of carrying a factor ``n!``.

    Notes
    -----
    BDD gets this wrong. It builds the design matrix from the powers
    ``x**1 .. x**order`` with no constant column, so ``coeff(1)`` is the linear
    coefficient -- but ``fill_coeffs1d_dipole`` then reads ``coeff(2)`` as the
    first-order term, ``coeff(3)`` as the second, and so on. Every dipole
    expansion coefficient is therefore taken one order too high, and the actual
    linear term is discarded. Its ``fill_coeffs1d_dipole`` also declares the
    argument as ``dimension(order+1)`` while the caller allocates ``order``
    elements, which is what allows the shifted indexing to go unnoticed.

    That defect cannot be observed through BDD's GRaCI interface in any case:
    ``parse_gracifiles`` allocates ``diabdip`` and never fills it, so the
    dipole data is identically zero on that path.
    """
    if not data.has_dipoles:
        raise ValueError('the data carries no diabatic dipole matrices')

    nsta = data.nsta
    nmodes = data.qvec.shape[0]

    dip1 = np.zeros((nmodes, nsta, nsta, 3))
    dip2 = np.zeros((nmodes, nmodes, nsta, nsta, 3))
    dip3 = np.zeros((nmodes, nsta, nsta, 3))
    dip4 = np.zeros((nmodes, nsta, nsta, 3))

    # Coefficient n of the polynomial maps to the stored array scaled by n!,
    # matching the convention used for the potential.
    targets = {1: (dip1, 1), 2: (dip2, 2), 3: (dip3, 6), 4: (dip4, 24)}

    for mode, points in sorted(one_mode.items()):
        coordinates = data.qvec[mode, points]
        design = normaleq.polynomial_design_with_constant(coordinates, order)

        for first in range(nsta):
            for second in range(first, nsta):
                for component in range(3):
                    values = data.diabdip[first, second, component, points]
                    result = normaleq.solve(design, values, method=method)

                    for power, (array, scale) in targets.items():
                        if power > order:
                            continue
                        # Column `power` of the design matrix is x**power,
                        # because column 0 is the constant.
                        value = result.coefficients[power] * scale
                        if power == 2:
                            array[mode, mode, first, second, component] = value
                            array[mode, mode, second, first, component] = value
                        else:
                            array[mode, first, second, component] = value
                            array[mode, second, first, component] = value

    return {1: dip1, 2: dip2, 3: dip3, 4: dip4}


def fit_two_mode(coeff2, coeff1, data, two_mode, q0, q0_off, order,
                 mask=None, method='exact'):
    """
    Fit the bilinear coupling coefficients.

    The one-mode expansions are evaluated at each two-dimensional cut point and
    subtracted, leaving a residual that the bilinear term alone must describe.
    With a single linear parameter the least-squares solution is available in
    closed form; see :func:`bddpy.fitting.normaleq.bilinear_coefficient`.

    Parameters
    ----------
    coeff2 : numpy.ndarray, shape (nmodes, nmodes, nsta, nsta)
        Filled in place, symmetrised over both index pairs.
    coeff1 : numpy.ndarray
        One-mode coefficients, in Hartree, scaled by ``n!``.
    mask : numpy.ndarray of bool, optional
        Symmetry mask; forbidden coefficients are left at zero and not fitted.
    """
    nsta = coeff2.shape[2]

    for (first_mode, second_mode), points in sorted(two_mode.items()):
        q1 = data.qvec[first_mode, points]
        q2 = data.qvec[second_mode, points]
        products = q1 * q2

        for first in range(nsta):
            for second in range(first, nsta):
                if mask is not None and not mask[first_mode, second_mode,
                                                 first, second]:
                    continue

                values = data.diabpot[first, second, points].copy()
                values -= q0[first] if first == second else q0_off[first, second]

                # Remove the one-mode contributions of both modes, including
                # the harmonic baseline carried on the diagonal.
                values -= _one_mode_contribution(
                    coeff1, first_mode, first, second, q1, order)
                values -= _one_mode_contribution(
                    coeff1, second_mode, first, second, q2, order)

                value = normaleq.bilinear_coefficient(products, values,
                                                      method=method)

                for a, b in ((first_mode, second_mode),
                             (second_mode, first_mode)):
                    coeff2[a, b, first, second] = value
                    coeff2[a, b, second, first] = value


def _one_mode_contribution(coeff1, mode, first, second, coordinates, order):
    """Value of one mode's Taylor expansion at a set of coordinates."""
    total = np.zeros_like(coordinates)
    for index in range(order):
        power = index + 1
        total += (coeff1[mode, first, second, index] *
                  coordinates ** power / math.factorial(power))
    return total


def _rmsd(model, data, one_mode, two_mode, reference_energy):
    """
    Root-mean-square deviation of the model from the ab initio data.

    The comparison is between **adiabatic** energies -- the eigenvalues of the
    model's diabatic matrix against those of the ab initio one -- both
    referenced to the lowest state at the reference geometry, in eV. That
    follows BDD's ``calc_rmsd``, and it is the meaningful quantity: the
    individual diabatic matrix elements are only defined up to the choice of
    diabatisation, whereas the adiabatic energies are observable.

    Reported overall, per one-mode cut, and per two-mode cut.

    Notes
    -----
    BDD's version of this routine contains two defects, both fixed here.

    Its two-mode accumulation sits *outside* the loop over geometries
    (``nmeqmod.f90:1188-1216``), so each mode pair contributes only its final
    point instead of all of them. Because the total RMSD is summed from the
    per-pair values before they are normalised, the total is wrong too for any
    calculation using two-dimensional cuts.

    Its per-pair values are then divided by ``ndat * nsta`` without taking a
    square root, unlike the total and the per-mode values, so they are
    mean-square rather than root-mean-square and are not comparable with the
    other numbers in the same table.

    A calculation with one-dimensional cuts only, which is the common case, is
    unaffected by either.
    """
    hartree_to_ev = constants.active.EH2EV

    model_adiabatic = model.adiabatic(data.qvec.T)              # (ngeom, nsta)

    reference = np.linalg.eigvalsh(data.diabpot.transpose(2, 0, 1))
    reference = (reference - reference_energy) * hartree_to_ev

    squared = (model_adiabatic - reference) ** 2

    def rms(points):
        if len(points) == 0:
            return 0.0
        return float(np.sqrt(squared[points].sum() / squared[points].size))

    overall = rms(np.arange(data.ngeom))
    per_mode = {mode: rms(points) for mode, points in one_mode.items()}
    per_pair = {pair: rms(points) for pair, points in two_mode.items()}

    return overall, per_mode, per_pair
