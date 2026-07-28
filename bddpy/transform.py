"""
Transformations applied to the ab initio diabatic potentials before fitting.

Corresponds to BDD's ``kdc/transform.f90``. Three are available, and they are
applied in this order because each assumes the previous has already run:

``shifts``
    Add constant offsets to the diabatic matrix elements.

``transformation``
    Apply a constant, geometry-independent orthogonal transformation. Diabatic
    states are only defined up to such a transformation, so this is a free
    choice that can be used to make a fit better conditioned or more
    interpretable.

``block diagonalisation``
    Decouple groups of states from one another by the transformation of
    Cederbaum, Schirmer and Meyer that is closest to the identity
    (*J. Phys. A* **22**, 2427, 1989).
"""

import warnings

import numpy as np

from bddpy import constants, tolerances


class BlockDiagonalisationWarning(UserWarning):
    """Raised when a block diagonalisation is not well defined at some geometry."""


#: Available block diagonalisation algorithms.
BLOCKDIAG_ALGORITHMS = ('invsqrt', 'svd')


def apply_shifts(data, shifts):
    """
    Add constant shifts to the diabatic potential matrix.

    Parameters
    ----------
    data : bddpy.data.DiabaticData
        Modified in place.
    shifts : array_like, shape (nsta, nsta)
        Shifts in **eV**, as read from the input file. They are converted to
        Hartree here, since the ab initio data is in Hartree.

    Returns
    -------
    bddpy.data.DiabaticData
    """
    shifts = np.asarray(shifts, dtype=float)
    if shifts.shape != (data.nsta, data.nsta):
        raise ValueError(
            f'shifts must have shape ({data.nsta}, {data.nsta}), '
            f'got {shifts.shape}')

    data.diabpot += (shifts / constants.active.EH2EV)[:, :, None]
    return data


def apply_transformation(data, matrix, q0_energies, tol=None):
    """
    Apply a constant orthogonal transformation to the diabatic potentials.

    Every geometry is transformed as ``W' = U^T W U``, and so is the reference
    matrix. Because the model takes ``W(Q0) = diag(q0_energies)``, the
    transformed reference is generally not diagonal: its diagonal replaces the
    reference energies and its off-diagonal part becomes a set of zeroth-order
    constants that the model must carry explicitly.

    Parameters
    ----------
    data : bddpy.data.DiabaticData
        Modified in place, dipoles included when present.
    matrix : array_like, shape (nsta, nsta)
        The transformation ``U``. Must be orthogonal.
    q0_energies : array_like, shape (nsta,)
        Reference energies in Hartree.
    tol : float, optional
        Maximum permitted deviation of ``U^T U`` from the identity. Defaults to
        :attr:`bddpy.tolerances.Thresholds.orthogonality`.

    Returns
    -------
    q0_energies : numpy.ndarray, shape (nsta,)
        Updated diagonal of the transformed reference matrix, in Hartree.
    q0_off : numpy.ndarray, shape (nsta, nsta)
        Off-diagonal part of the transformed reference matrix, in Hartree,
        with a zero diagonal.
    """
    matrix = np.asarray(matrix, dtype=float)
    q0_energies = np.asarray(q0_energies, dtype=float)
    nsta = data.nsta

    if matrix.shape != (nsta, nsta):
        raise ValueError(
            f'the transformation must have shape ({nsta}, {nsta}), '
            f'got {matrix.shape}')

    if tol is None:
        tol = tolerances.thresholds.orthogonality

    deviation = np.abs(matrix.T @ matrix - np.eye(nsta)).max()
    if deviation > tol:
        raise ValueError(
            f'the $transformation matrix is not orthogonal: the largest '
            f'deviation of U^T U from the identity is {deviation:.3e}, above '
            f'the tolerance of {tol:g}. An incompletely specified block is the '
            f'usual cause, since U starts from the identity and only the '
            f'elements that differ from it need be given.')

    data.diabpot = np.einsum('ki,kln,lj->ijn', matrix, data.diabpot, matrix)
    if data.has_dipoles:
        data.diabdip = np.einsum('ki,klcn,lj->ijcn', matrix, data.diabdip,
                                 matrix)

    reference = matrix.T @ np.diag(q0_energies) @ matrix

    updated = np.diag(reference).copy()
    off_diagonal = reference - np.diag(np.diag(reference))

    return updated, off_diagonal


def block_diagonalise(data, blocks, algorithm='svd'):
    """
    Decouple groups of diabatic states from one another.

    At every geometry a transformation ``T`` is found that makes the diabatic
    matrix block diagonal with respect to the given grouping, subject to
    ``||T - 1||`` being minimal, and the potential is transformed as
    ``W' = T^T W T``.

    Parameters
    ----------
    data : bddpy.data.DiabaticData
        Modified in place.
    blocks : sequence of sequence of int
        State groupings, one-based. Must be pairwise disjoint.
    algorithm : str
        ``'invsqrt'`` or ``'svd'``. The two are equivalent in exact arithmetic
        but not in floating point; see the module notes. ``'svd'`` is the
        default and the one to trust.

    Returns
    -------
    numpy.ndarray, shape (nsta, nsta, ngeom)
        The transformation applied at each geometry.

    Warns
    -----
    A warning is issued for any geometry at which a diagonal block of the
    eigenvector matrix is near singular, since the block diagonalisation is
    then not meaningful there whichever algorithm is used.
    """
    if algorithm not in BLOCKDIAG_ALGORITHMS:
        raise ValueError(
            f'unknown block diagonalisation algorithm {algorithm!r}; expected '
            f'one of {", ".join(BLOCKDIAG_ALGORITHMS)}')

    nsta = data.nsta
    groups = [np.asarray(block, dtype=int) - 1 for block in blocks]

    seen = np.zeros(nsta, dtype=int)
    for index, block in enumerate(groups, start=1):
        if np.any(block < 0) or np.any(block >= nsta):
            raise ValueError(
                f'block {index} contains a state index outside 1..{nsta}')
        if np.any(seen[block]):
            raise ValueError(
                'the sets of state indices given to $blockdiag are not '
                'disjoint')
        seen[block] = index

    build = (_transformation_invsqrt if algorithm == 'invsqrt'
             else _transformation_svd)
    threshold = tolerances.thresholds.blockdiag_singular

    transformations = np.zeros((nsta, nsta, data.ngeom))
    degenerate = []

    for point in range(data.ngeom):
        matrix = data.diabpot[:, :, point]

        _, eigenvectors = np.linalg.eigh(matrix)
        smallest = min(
            np.linalg.svd(eigenvectors[np.ix_(block, block)],
                          compute_uv=False).min()
            for block in groups)
        if smallest < threshold:
            degenerate.append((point, float(smallest)))

        transformation = build(matrix, groups)
        transformations[:, :, point] = transformation
        data.diabpot[:, :, point] = (transformation.T @ matrix
                                     @ transformation)

    if degenerate:
        worst = min(value for _, value in degenerate)
        warnings.warn(
            f'the block diagonalisation broke down at {len(degenerate)} of '
            f'{data.ngeom} geometries: a diagonal block of the eigenvector '
            f'matrix is singular there (smallest singular value {worst:.2e}), '
            f'meaning at least one electronic state has essentially no '
            f'character in the block it was assigned to. The transformation '
            f'returned at those points is far from the identity and is not '
            f'meaningful. Check the block assignment against the state '
            f'characters, or exclude those points.',
            BlockDiagonalisationWarning, stacklevel=2)

    return transformations, degenerate


def _block_diagonal_part(matrix, groups):
    """Zero everything outside the given diagonal blocks."""
    result = np.zeros_like(matrix)
    for block in groups:
        result[np.ix_(block, block)] = matrix[np.ix_(block, block)]
    return result


def _transformation_invsqrt(matrix, groups):
    """
    Block diagonalising transformation via an inverse square root.

    With ``S`` the eigenvectors of the matrix and ``S_BD`` its block-diagonal
    part, ``T = S S_BD^T (S_BD S_BD^T)^{-1/2}``. This is Cederbaum, Schirmer
    and Meyer's equation 7.
    """
    _, eigenvectors = np.linalg.eigh(matrix)

    block_diagonal = _block_diagonal_part(eigenvectors, groups)
    left = eigenvectors @ block_diagonal.T
    right = _inverse_square_root(block_diagonal @ block_diagonal.T)

    return left @ right


def _transformation_svd(matrix, groups):
    """
    Block diagonalising transformation via a singular value decomposition.

    Each diagonal block of the eigenvector matrix is replaced by the orthogonal
    factor of its polar decomposition, obtained from its SVD as ``V U^T``.

    This is the same transformation as :func:`_transformation_invsqrt` in exact
    arithmetic. Writing the SVD of the whole block-diagonal matrix as
    ``S_BD = W Sigma Z^T``, the inverse-square-root form reduces to
    ``S_BD^T (S_BD S_BD^T)^{-1/2} = Z W^T``, and because ``S_BD`` is block
    diagonal that factorises blockwise into exactly the ``V U^T`` built here.

    They part company in floating point. The inverse-square-root form has to
    invert the singular values, so it fails when a diagonal block is singular,
    whereas ``V U^T`` stays orthogonal however small the singular values are.
    On the ch3 test case the two agree at 433 of 464 geometries and differ at
    the 31 where a block is near singular.
    """
    _, eigenvectors = np.linalg.eigh(matrix)

    factor = np.zeros_like(eigenvectors)
    for block in groups:
        sub = eigenvectors[np.ix_(block, block)]
        left, _, right_transposed = np.linalg.svd(sub)
        factor[np.ix_(block, block)] = right_transposed.T @ left.T

    return eigenvectors @ factor


def _inverse_square_root(matrix, tol=None):
    """
    Inverse square root of a symmetric positive semi-definite matrix.

    Eigenvalues below the threshold in magnitude are treated as zero and give a
    zero contribution, rather than an infinity.
    """
    if tol is None:
        tol = tolerances.thresholds.svd_inverse_cutoff

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    negative = (eigenvalues < 0.0) & (np.abs(eigenvalues) > tol)
    if np.any(negative):
        raise ValueError(
            f'cannot take the inverse square root of a matrix with a negative '
            f'eigenvalue ({eigenvalues[negative].min():.3e}); the block '
            f'structure may be inconsistent with the electronic states')

    scale = np.where(np.abs(eigenvalues) > tol,
                     1.0 / np.sqrt(np.abs(eigenvalues)), 0.0)

    return (eigenvectors * scale) @ eigenvectors.T


def cartesian_gradients(model, system):
    """
    Gradient and derivative coupling vectors in Cartesian coordinates.

    The first-order coupling coefficients are contravariant in the normal
    coordinates, so converting them to Cartesians uses ``coonm`` transposed.
    Each vector is normalised, with its norm reported separately, since only
    the direction is usually of interest when visualising them.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    system : bddpy.system.System

    Returns
    -------
    dict
        ``(state1, state2)`` -- both zero-based, equal for a gradient -- to
        ``(norm, vector)``, with the vector of shape ``(natm, 3)``.
    """
    result = {}
    first_order = model.coeff1[:, :, :, 0]

    for first in range(model.nsta):
        for second in range(first, model.nsta):
            vector = system.coonm.T @ first_order[:, first, second]
            norm = float(np.linalg.norm(vector))
            if norm > 0.0:
                vector = vector / norm
            result[(first, second)] = (norm, vector.reshape(system.natm, 3))

    return result


def write_cartesian_gradients(model, system, directory='cartgrad'):
    """
    Write gradient and derivative coupling vectors as xyz files.

    Reproduces BDD's ``write_cartgrad``, one file per state for the gradients
    and one per state pair for the couplings, with the vector's norm recorded
    in the comment line.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    system : bddpy.system.System
    directory : str
        Created if absent. Unlike BDD, existing contents are left alone rather
        than removed with a shell ``rm -rf``.
    """
    import os

    os.makedirs(directory, exist_ok=True)

    geometry = system.coords_angstrom
    vectors = cartesian_gradients(model, system)

    for (first, second), (norm, vector) in vectors.items():
        if first == second:
            path = os.path.join(directory, f'grad_{first + 1}.xyz')
        else:
            path = os.path.join(directory,
                                f'nact_{first + 1}_{second + 1}.xyz')

        with open(path, 'w') as handle:
            handle.write(f'{system.natm}\n')
            handle.write(f'norm: {norm:9.6f}\n')
            for atom in range(system.natm):
                values = list(geometry[atom]) + list(vector[atom])
                handle.write(f'{system.labels[atom]:2s}' +
                             ''.join(f'  {value:12.7f}' for value in values) +
                             '\n')
