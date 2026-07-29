"""
Symmetry masks: which expansion coefficients are allowed to be non-zero.

Replaces BDD's ``create_mask``, ``getnpar`` and ``get_cutmask``
(``symmetry/symmetry.f90``), roughly 400 lines of nested loops over a character
table, with a handful of vectorised XOR reductions. The selection rule is the
one derived in :mod:`bddpy.symmetry.irreps`: the coefficient of a monomial in
``W_ij`` survives only if the XOR of the two state irreps and the irreps of the
odd-power modes vanishes.
"""

import dataclasses

import numpy as np

from bddpy.symmetry import irreps as _ir


@dataclasses.dataclass
class SymmetryMasks:
    """
    Boolean masks marking the symmetry-allowed expansion coefficients.

    Attributes
    ----------
    coeff1 : numpy.ndarray of bool, shape (nmodes, nsta, nsta, order)
        One-mode terms. ``coeff1[m, i, j, n - 1]`` is the coefficient of
        ``Q_m**n`` in ``W_ij``.
    coeff2 : numpy.ndarray of bool, shape (nmodes, nmodes, nsta, nsta)
        Bilinear terms ``Q_m1 Q_m2`` in ``W_ij``. The diagonal ``m1 == m2`` is
        always False: those terms belong to ``coeff1`` at order two.
    cut : numpy.ndarray of bool, shape (nmodes, nmodes)
        Mode pairs for which at least one bilinear coefficient is allowed, and
        which therefore need a two-dimensional cut.
    dip1, dip3, dip4 : numpy.ndarray of bool, shape (nmodes, nsta, nsta, 3)
        Dipole expansion terms of order one, three and four in a single mode.
    dip2 : numpy.ndarray of bool, shape (nmodes, nmodes, nsta, nsta, 3)
        Dipole terms bilinear in two modes. Unlike ``coeff2`` the diagonal is
        meaningful and is populated, since it carries the ``Q_m**2`` term of the
        dipole expansion.
    """

    coeff1: np.ndarray
    coeff2: np.ndarray
    cut: np.ndarray
    dip1: object = None
    dip2: object = None
    dip3: object = None
    dip4: object = None

    @property
    def has_dipoles(self):
        """Whether dipole masks were built."""
        return self.dip1 is not None

    def counts(self):
        """
        Number of *distinct* allowed coefficients of each kind.

        The stored arrays are symmetric in both the mode pair and the state
        pair, so a raw sum over-counts. Only the strict upper triangle in the
        modes and the upper triangle including the diagonal in the states are
        counted, which is one entry per independent parameter.
        """
        nmodes = self.coeff2.shape[0]
        nsta = self.coeff2.shape[2]

        state_upper = np.triu_indices(nsta)
        mode_upper = np.triu_indices(nmodes, k=1)

        result = {
            'coeff1': int(self.coeff1[:, state_upper[0], state_upper[1], :].sum()),
            'coeff2': int(
                self.coeff2[mode_upper[0], mode_upper[1]][:, state_upper[0],
                                                          state_upper[1]].sum()),
        }
        if self.has_dipoles:
            result['dip1'] = int(self.dip1.sum())
            result['dip2'] = int(self.dip2.sum())
            result['dip3'] = int(self.dip3.sum())
            result['dip4'] = int(self.dip4.sum())
        return result


def build(state_irreps, mode_irreps, order, dipole_irreps=None,
          diag_order=None, offdiag_order=None):
    """
    Build the symmetry masks.

    Parameters
    ----------
    state_irreps : array_like of int, shape (nsta,)
        Bit-string irreps of the electronic states.
    mode_irreps : array_like of int, shape (nmodes,)
        Bit-string irreps of the normal modes.
    order : int
        Highest order of the one-mode expansions.
    dipole_irreps : array_like of int, shape (3,), optional
        Bit-string irreps of the x, y and z dipole components. When given, the
        dipole masks are built too.
    diag_order, offdiag_order : sequence of int, optional
        ``[one-mode order, two-mode order]`` for the on- and off-diagonal
        elements of the diabatic potential matrix respectively. Terms above
        the requested order are masked out, so the two blocks can be expanded
        to different orders without changing any array shape: ``order`` still
        sets the extent of ``coeff1``. The two-mode entry is 0 or 2, a
        diagonal 2D cut being unable to determine anything beyond the single
        bilinear term.

    Returns
    -------
    SymmetryMasks
    """
    states = np.asarray(state_irreps, dtype=int).reshape(-1)
    modes = np.asarray(mode_irreps, dtype=int).reshape(-1)
    nsta = len(states)
    nmodes = len(modes)

    # Irrep of every state pair: pair[i, j] = Gamma_i (x) Gamma_j.
    pair = np.bitwise_xor(states[:, None], states[None, :])

    # An even power of a mode contributes the totally symmetric irrep and drops
    # out; an odd power contributes the mode's irrep once. So the mode's
    # contribution at order n depends only on the parity of n.
    orders = np.arange(1, order + 1)
    mode_at_order = np.where(orders[None, :] % 2 == 1, modes[:, None], 0)

    # coeff1[m, i, j, n] allowed  <=>  pair[i, j] ^ mode_at_order[m, n] == 0
    coeff1 = (pair[None, :, :, None] ^ mode_at_order[:, None, None, :]) == 0

    # coeff2[m1, m2, i, j] allowed <=> pair[i, j] ^ modes[m1] ^ modes[m2] == 0
    mode_pair = np.bitwise_xor(modes[:, None], modes[None, :])
    coeff2 = (pair[None, None, :, :] ^ mode_pair[:, :, None, None]) == 0

    # A mode with itself is a Q**2 term, which lives in coeff1 at order two.
    diagonal = np.arange(nmodes)
    coeff2[diagonal, diagonal, :, :] = False

    # Requested expansion orders, applied separately to the on- and
    # off-diagonal elements of W. Masking rather than reshaping keeps every
    # array the same shape whatever orders are asked for.
    if diag_order is not None or offdiag_order is not None:
        on_diag = np.eye(nsta, dtype=bool)
        blocks = ((on_diag, diag_order), (~on_diag, offdiag_order))

        for selector, requested in blocks:
            if requested is None:
                continue
            one_mode, two_mode = int(requested[0]), int(requested[1])

            above = orders > one_mode
            coeff1[:, selector, :] &= ~above[None, None, :]

            if two_mode == 0:
                coeff2[:, :, selector] = False

    # A 2D cut is needed for any mode pair with at least one allowed coefficient.
    cut = coeff2.any(axis=(2, 3))

    masks = SymmetryMasks(coeff1=coeff1, coeff2=coeff2, cut=cut)

    if dipole_irreps is not None:
        components = np.asarray(dipole_irreps, dtype=int).reshape(3)
        # The dipole component carries an irrep of its own, which enters every
        # product.
        with_component = pair[:, :, None] ^ components[None, None, :]

        def one_mode(power):
            """Mask for a term of the given power in a single mode."""
            contribution = modes if power % 2 == 1 else np.zeros_like(modes)
            return (with_component[None, :, :, :]
                    ^ contribution[:, None, None, None]) == 0

        masks.dip1 = one_mode(1)
        masks.dip3 = one_mode(3)
        masks.dip4 = one_mode(4)
        masks.dip2 = (with_component[None, None, :, :, :]
                      ^ mode_pair[:, :, None, None, None]) == 0

    return masks


def forbidden_but_nonzero(coefficients, mask, threshold):
    """
    Locate fitted coefficients that symmetry requires to vanish but which did
    not.

    A large value here means the symmetry assignment, the ab initio data or the
    diabatisation is wrong, so it is worth reporting rather than quietly
    zeroing.

    Parameters
    ----------
    coefficients : numpy.ndarray
    mask : numpy.ndarray of bool
        Same shape; True where the coefficient is allowed.
    threshold : float

    Returns
    -------
    numpy.ndarray
        Indices of the offending entries, as returned by ``numpy.nonzero``.
    """
    return np.nonzero(~mask & (np.abs(coefficients) > threshold))
