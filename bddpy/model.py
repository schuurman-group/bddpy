"""
The vibronic coupling Hamiltonian itself.

:class:`VibronicModel` holds the fitted expansion coefficients and evaluates
the diabatic and adiabatic potentials. It corresponds to BDD's ``parameters``
module together with ``potfuncs/potfuncs.f90``.

The model is

.. math::

    W_{ij}(Q) = \\delta_{ij}\\Big[E_i + \\sum_m \\tfrac12 \\omega_m Q_m^2\\Big]
              + E^{\\rm off}_{ij}
              + \\sum_m \\sum_n \\frac{1}{n!} c^{(1)}_{m,i,j,n} Q_m^n
              + \\tfrac12 \\sum_{m_1 m_2} c^{(2)}_{m_1 m_2 i j} Q_{m_1} Q_{m_2}

with energies and frequencies in eV and ``Q`` dimensionless.

Two storage conventions are inherited from BDD and matter when reading the
arrays directly: ``coeff1[m, i, j, n - 1]`` holds ``n!`` times the polynomial
coefficient, and the diagonal second-order entry has the harmonic baseline
``omega_m`` subtracted, since that part is carried separately.
"""

import dataclasses
import math

import numpy as np


@dataclasses.dataclass
class VibronicModel:
    """
    A fitted vibronic coupling Hamiltonian.

    Attributes
    ----------
    energies : numpy.ndarray, shape (nsta,)
        Vertical excitation energies relative to the lowest state, in eV.
    frequencies : numpy.ndarray, shape (nmodes,)
        Harmonic frequencies in eV.
    coeff1 : numpy.ndarray, shape (nmodes, nsta, nsta, order)
        One-mode coupling coefficients, in eV, scaled by ``n!``.
    coeff2 : numpy.ndarray, shape (nmodes, nmodes, nsta, nsta)
        Bilinear coupling coefficients, in eV.
    energies_off : numpy.ndarray, shape (nsta, nsta)
        Off-diagonal zeroth-order constants, in eV. Zero unless a constant
        unitary transformation or a re-expansion introduced them.
    masks : bddpy.fitting.masks.SymmetryMasks or None
    system : bddpy.system.System or None
    rmsd : float
        Root-mean-square deviation of the fit, in eV.
    """

    energies: np.ndarray
    frequencies: np.ndarray
    coeff1: np.ndarray
    coeff2: np.ndarray
    energies_off: object = None
    masks: object = None
    system: object = None
    rmsd: float = 0.0
    rmsd_1mode: object = None
    rmsd_2mode: object = None
    qmin: object = None
    reexpanded_state: object = None
    config: object = None
    dipoles: object = None
    dipole_reference: object = None

    def __post_init__(self):
        self.energies = np.asarray(self.energies, dtype=float)
        self.frequencies = np.asarray(self.frequencies, dtype=float)
        self.coeff1 = np.asarray(self.coeff1, dtype=float)
        self.coeff2 = np.asarray(self.coeff2, dtype=float)
        if self.energies_off is None:
            self.energies_off = np.zeros((self.nsta, self.nsta))
        else:
            self.energies_off = np.asarray(self.energies_off, dtype=float)

    @property
    def nsta(self):
        """Number of electronic states."""
        return len(self.energies)

    @property
    def nmodes(self):
        """Number of normal modes."""
        return len(self.frequencies)

    @property
    def order(self):
        """Order of the one-mode expansions."""
        return self.coeff1.shape[3]

    # -- evaluation ---------------------------------------------------------

    def diabatic(self, q):
        """
        Diabatic potential matrix.

        Parameters
        ----------
        q : array_like, shape (nmodes,) or (npoints, nmodes)

        Returns
        -------
        numpy.ndarray, shape (nsta, nsta) or (npoints, nsta, nsta)
            In eV.
        """
        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        points = np.atleast_2d(q)

        npoints = points.shape[0]
        result = np.zeros((npoints, self.nsta, self.nsta))

        # Zeroth order.
        diagonal = np.arange(self.nsta)
        result[:, diagonal, diagonal] = self.energies
        result += self.energies_off

        # Harmonic baseline, common to every diabatic state.
        harmonic = 0.5 * (points ** 2) @ self.frequencies
        result[:, diagonal, diagonal] += harmonic[:, None]

        # One-mode terms. coeff1 carries a factor n!, which cancels the 1/n!.
        for index in range(self.order):
            power = index + 1
            weight = points ** power / math.factorial(power)
            result += np.einsum('pm,mij->pij', weight, self.coeff1[:, :, :, index])

        # Bilinear terms.
        outer = points[:, :, None] * points[:, None, :]
        result += 0.5 * np.einsum('pab,abij->pij', outer, self.coeff2)

        return result[0] if single else result

    def adiabatic(self, q):
        """
        Adiabatic potential energies, by diagonalising the diabatic matrix.

        Returns
        -------
        numpy.ndarray, shape (nsta,) or (npoints, nsta)
            In eV, in ascending order.
        """
        return np.linalg.eigvalsh(self.diabatic(q))

    def adt(self, q):
        """
        Adiabatic-to-diabatic transformation matrix.

        Returns
        -------
        numpy.ndarray, shape (nsta, nsta) or (npoints, nsta, nsta)
            Columns are the eigenvectors of the diabatic matrix.
        """
        _, vectors = np.linalg.eigh(self.diabatic(q))
        return vectors

    def gradient(self, q, mode):
        """
        Derivative of the diabatic potential matrix with respect to one normal
        coordinate.

        Parameters
        ----------
        q : array_like, shape (nmodes,)
        mode : int

        Returns
        -------
        numpy.ndarray, shape (nsta, nsta)
        """
        q = np.asarray(q, dtype=float).reshape(-1)
        result = np.zeros((self.nsta, self.nsta))

        diagonal = np.arange(self.nsta)
        result[diagonal, diagonal] += self.frequencies[mode] * q[mode]

        for index in range(self.order):
            power = index + 1
            factor = q[mode] ** (power - 1) / math.factorial(power - 1)
            result += factor * self.coeff1[mode, :, :, index]

        result += np.einsum('a,aij->ij', q, self.coeff2[mode])

        return result

    @property
    def has_dipoles(self):
        """Whether a diabatic dipole expansion was fitted."""
        return self.dipoles is not None

    def dipole(self, q):
        """
        Diabatic dipole matrix.

        Parameters
        ----------
        q : array_like, shape (nmodes,) or (npoints, nmodes)

        Returns
        -------
        numpy.ndarray, shape (nsta, nsta, 3) or (npoints, nsta, nsta, 3)
            In atomic units.

        Raises
        ------
        ValueError
            If no dipole expansion was fitted.
        """
        if not self.has_dipoles:
            raise ValueError('this model carries no dipole expansion')

        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        points = np.atleast_2d(q)

        result = np.zeros((len(points), self.nsta, self.nsta, 3))
        if self.dipole_reference is not None:
            result += self.dipole_reference

        for power, array in sorted(self.dipoles.items()):
            scale = math.factorial(power)
            if power == 2:
                outer = points[:, :, None] * points[:, None, :]
                result += np.einsum('pab,abijc->pijc', outer, array) / scale
            else:
                weight = points ** power
                result += np.einsum('pm,mijc->pijc', weight, array) / scale

        return result[0] if single else result

    # -- diagnostics --------------------------------------------------------

    def residuals(self, data, reference_energy=None):
        """
        Difference between the model and the ab initio adiabatic energies.

        Adiabatic rather than diabatic, because the individual diabatic matrix
        elements depend on the choice of diabatisation whereas the adiabatic
        energies do not.

        Parameters
        ----------
        data : bddpy.data.DiabaticData
        reference_energy : float, optional
            Energy in Hartree that the adiabatic energies are referenced to.
            Defaults to the lowest reference-geometry energy of the fit.

        Returns
        -------
        numpy.ndarray, shape (npoints, nsta)
            In eV.
        """
        from bddpy import constants

        if reference_energy is None:
            if self.config is None:
                raise ValueError(
                    'reference_energy is required when the model carries no '
                    'configuration')
            reference_energy = self.config.q0_energies[0]

        model = self.adiabatic(data.qvec.T)
        reference = np.linalg.eigvalsh(data.diabpot.transpose(2, 0, 1))
        reference = (reference - reference_energy) * constants.active.EH2EV

        return model - reference

    def describe(self):
        """Short human-readable summary."""
        lines = [
            f'Vibronic coupling Hamiltonian: {self.nsta} states, '
            f'{self.nmodes} modes, order {self.order}',
            f'Fit RMSD: {self.rmsd:.6e} eV',
            'Vertical excitation energies (eV):',
        ]
        for index, energy in enumerate(self.energies):
            lines.append(f'    state {index + 1:3d}: {energy:12.6f}')
        return '\n'.join(lines)
