"""
Molecular system: geometry, masses, normal modes and the transformations
between Cartesian and dimensionless normal coordinates.

Corresponds to BDD's ``sysinfo`` module together with the parts of ``ioqc``
that post-process the parsed normal modes (``getnmodes``, ``getmodes``'s
orthogonalisation step, and ``nm2xmat``).
"""

import dataclasses

import numpy as np

from bddpy import constants
from bddpy import hessian as _hessian
from bddpy import tolerances
from bddpy.symmetry import classify as _classify
from bddpy.symmetry import detect as _detect


def _gram_schmidt(vectors):
    """
    Orthonormalise the columns of a matrix by modified Gram-Schmidt.

    Each overlap is taken against the partially orthogonalised vector rather
    than the original, which is the numerically stable variant. BDD's
    ``nmortho`` (``ioqc/ioqc.f90:1964``) does the same, so this is a faithful
    translation rather than a change.

    The one addition is the guard against a vanishing norm: BDD divides
    unconditionally, so a linearly dependent set of modes silently yields
    infinities rather than an error.

    Parameters
    ----------
    vectors : numpy.ndarray, shape (ncoo, nmodes)

    Returns
    -------
    numpy.ndarray, same shape
    """
    result = np.array(vectors, dtype=float, copy=True)
    for column in range(result.shape[1]):
        for previous in range(column):
            overlap = result[:, column] @ result[:, previous]
            result[:, column] -= overlap * result[:, previous]
        norm = np.sqrt(result[:, column] @ result[:, column])
        if norm <= 0.0:
            raise ValueError(
                f'normal mode {column + 1} is linearly dependent on the '
                f'preceding modes, so the set cannot be orthonormalised')
        result[:, column] /= norm
    return result


def count_vibrational_modes(coords, masses, tol=None):
    """
    Number of vibrational degrees of freedom.

    Reproduces BDD's ``getnmodes``: diagonalise the moment of inertia tensor
    about the origin and count its zero eigenvalues, giving ``3N - 6`` for a
    nonlinear molecule and ``3N - 5`` for a linear one.

    Parameters
    ----------
    coords : array_like, shape (natm, 3)
        Geometry in Bohr.
    masses : array_like, shape (natm,)
        Masses in u.
    tol : float, optional
        Threshold below which an inertia eigenvalue counts as zero. Defaults
        to :attr:`bddpy.tolerances.Thresholds.inertia_zero`.

    Returns
    -------
    int
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    masses = np.asarray(masses, dtype=float).reshape(-1)
    tol = tolerances.thresholds.inertia_zero if tol is None else tol

    inertia = np.zeros((3, 3))
    for mass, (x, y, z) in zip(masses, coords):
        inertia[0, 0] += mass * (y * y + z * z)
        inertia[1, 1] += mass * (x * x + z * z)
        inertia[2, 2] += mass * (x * x + y * y)
        inertia[0, 1] -= mass * x * y
        inertia[0, 2] -= mass * x * z
        inertia[1, 2] -= mass * y * z
    inertia[1, 0] = inertia[0, 1]
    inertia[2, 0] = inertia[0, 2]
    inertia[2, 1] = inertia[1, 2]

    eigenvalues = np.linalg.eigvalsh(inertia)
    nzero = int(np.sum(np.abs(eigenvalues) < tol))

    ncoo = 3 * len(masses)
    if nzero == 0:
        return ncoo - 6
    if nzero == 1:
        return ncoo - 5
    raise ValueError(
        f'{nzero} vanishing moments of inertia; BDD handles only nonlinear '
        f'and linear molecules')


@dataclasses.dataclass
class System:
    """
    A molecule together with its normal modes.

    The two transformation matrices follow BDD's convention
    (``ioqc/ioqc.f90:2049``)::

        x = nmcoo @ Q            Cartesian displacement from normal coordinates
        Q = coonm @ (x - x0)     normal coordinates from Cartesian displacement

    with ``x`` in **Angstrom**, ``Q`` dimensionless, frequencies in eV and
    masses in u. Note that :attr:`coords` is stored in Bohr, matching BDD's
    ``xcoo0``, while the transformations operate on Angstrom -- BDD converts at
    each use site, and the same convention is kept here to avoid introducing a
    discrepancy.

    Attributes
    ----------
    labels : list of str
    numbers : numpy.ndarray of int, shape (natm,)
    coords : numpy.ndarray, shape (natm, 3)
        Reference geometry in Bohr.
    masses : numpy.ndarray, shape (natm,)
        Masses in u.
    frequencies : numpy.ndarray, shape (nmodes,)
        Harmonic frequencies in eV.
    nmcoo : numpy.ndarray, shape (ncoo, nmodes)
    coonm : numpy.ndarray, shape (nmodes, ncoo)
    modes : numpy.ndarray, shape (ncoo, nmodes)
        Orthonormal mass-weighted normal mode vectors, before the scaling to
        dimensionless normal coordinates. Retained because the symmetry
        analysis and the ``modes.xyz`` output both need them.
    frame : bddpy.symmetry.detect.SymmetryFrame or None
    mode_irreps : numpy.ndarray of int, shape (nmodes,) or None
    """

    labels: list
    numbers: np.ndarray
    coords: np.ndarray
    masses: np.ndarray
    frequencies: np.ndarray
    nmcoo: np.ndarray
    coonm: np.ndarray
    modes: np.ndarray
    frame: object = None
    mode_irreps: object = None
    mode_assignment: object = None
    source: str = ''
    constants: object = None
    """
    The constant set in force when this system was built.

    Recorded rather than read from the global at report time: a system built
    under one set and described under another would convert frequencies with
    the wrong factor and misreport which constants produced it.
    """
    program_mode_labels: object = None
    """
    Symmetry labels as printed by the program that produced the frequencies.

    Retained only so that ``modes.xyz`` reproduces BDD's output exactly when no
    symmetry analysis has been run. BDDpy's own assignments are used in
    preference whenever they are available, and are more trustworthy: a
    frequency calculation run without symmetry labels everything ``a``.
    """

    # -- construction -------------------------------------------------------

    @classmethod
    def from_hessian(cls, path, fmt=None, point_group=None, axes=None,
                     origin=None, symmetry=True):
        """
        Build a system from a quantum chemistry frequency calculation.

        Parameters
        ----------
        path : str
            Frequency output file, or a CFOUR directory.
        fmt : str, optional
            Force a reader instead of detecting the format.
        point_group : str, optional
            Pin the point group instead of detecting it.
        axes : array_like, shape (3, 3), optional
            Pin the symmetry frame orientation. Requires ``point_group``.
            Supplying this is the safe choice when irrep labels come from
            elsewhere, since Mulliken labels are orientation-dependent.
        origin : array_like, shape (3,), optional
            Symmetry origin of the pinned frame, in Angstrom.
        symmetry : bool, optional
            Whether to run the symmetry analysis at all. Set False for a plain
            C1 treatment.

        Returns
        -------
        System
        """
        data = _hessian.read(path, fmt=fmt)
        return cls.from_hessian_data(data, point_group=point_group, axes=axes,
                                     origin=origin, symmetry=symmetry)

    @classmethod
    def from_hessian_data(cls, data, point_group=None, axes=None, origin=None,
                          symmetry=True):
        """Build a system from an already-parsed :class:`~bddpy.hessian.HessianData`."""
        system = cls.from_arrays(
            labels=data.labels,
            numbers=data.numbers,
            coords=data.coords,
            masses=data.masses,
            frequencies=data.frequencies,
            modes=data.modes,
            source=f'{data.source_format}: {data.path}',
        )
        system.program_mode_labels = list(data.mode_labels)
        if symmetry:
            system.assign_symmetry(point_group=point_group, axes=axes,
                                   origin=origin)
        return system

    @classmethod
    def from_arrays(cls, labels, numbers, coords, masses, frequencies, modes,
                    source=''):
        """
        Build a system directly from arrays.

        This is the entry point GRaCI uses, and the one that keeps the library
        interface independent of any file format.

        Parameters
        ----------
        coords : array_like, shape (natm, 3)
            Reference geometry in Bohr.
        masses : array_like, shape (natm,)
            Masses in u.
        frequencies : array_like, shape (nmodes,)
            Harmonic frequencies in eV.
        modes : array_like, shape (ncoo, nmodes)
            Mass-weighted Cartesian normal mode vectors, one per column. They
            are orthonormalised here, so they need not arrive orthonormal.
        """
        numbers = np.asarray(numbers, dtype=int).reshape(-1)
        coords = np.asarray(coords, dtype=float).reshape(-1, 3)
        masses = np.asarray(masses, dtype=float).reshape(-1)
        frequencies = np.asarray(frequencies, dtype=float).reshape(-1)
        modes = np.asarray(modes, dtype=float)

        natm = len(numbers)
        ncoo = 3 * natm
        if coords.shape != (natm, 3):
            raise ValueError(f'coords must have shape ({natm}, 3)')
        if masses.shape != (natm,):
            raise ValueError(f'masses must have shape ({natm},)')
        if modes.shape[0] != ncoo:
            raise ValueError(f'modes must have {ncoo} rows, got {modes.shape[0]}')
        if modes.shape[1] != len(frequencies):
            raise ValueError(
                f'modes has {modes.shape[1]} columns but there are '
                f'{len(frequencies)} frequencies')

        expected = count_vibrational_modes(coords, masses)
        if modes.shape[1] != expected:
            raise ValueError(
                f'expected {expected} vibrational modes for this geometry, '
                f'got {modes.shape[1]}; the zero-frequency translations and '
                f'rotations may not have been removed')

        modes = _gram_schmidt(modes)
        nmcoo, coonm = _transformation_matrices(modes, frequencies, masses)

        return cls(
            constants=constants.active,
            labels=list(labels),
            numbers=numbers,
            coords=coords,
            masses=masses,
            frequencies=frequencies,
            nmcoo=nmcoo,
            coonm=coonm,
            modes=modes,
            source=source,
        )

    # -- derived quantities -------------------------------------------------

    @property
    def _constants(self):
        """The constant set to use for reporting, falling back to the active one."""
        return self.constants if self.constants is not None else constants.active

    @property
    def natm(self):
        """Number of atoms."""
        return len(self.numbers)

    @property
    def ncoo(self):
        """Number of Cartesian coordinates."""
        return 3 * self.natm

    @property
    def nmodes(self):
        """Number of vibrational modes."""
        return len(self.frequencies)

    @property
    def coords_angstrom(self):
        """Reference geometry in Angstrom."""
        return self.coords * self._constants.BOHR2ANG

    def coordinate_masses(self):
        """Masses repeated per Cartesian coordinate, shape ``(ncoo,)``."""
        return np.repeat(self.masses, 3)

    def cartesian_modes(self):
        """
        Normal modes as unweighted Cartesian displacements, shape
        ``(nmodes, natm, 3)``.

        This is the form the symmetry analysis needs, and the form written to
        ``modes.xyz``.
        """
        unweighted = self.modes / np.sqrt(self.coordinate_masses())[:, None]
        return unweighted.T.reshape(self.nmodes, self.natm, 3)

    # -- coordinate transformations -----------------------------------------

    def to_normal(self, coords_angstrom):
        """
        Convert a Cartesian geometry to dimensionless normal coordinates.

        Parameters
        ----------
        coords_angstrom : array_like, shape (natm, 3) or (ngeom, natm, 3)
            Geometry in **Angstrom**.

        Returns
        -------
        numpy.ndarray, shape (nmodes,) or (ngeom, nmodes)
        """
        coords = np.asarray(coords_angstrom, dtype=float)
        displacement = coords.reshape(-1, self.ncoo) - \
            self.coords_angstrom.reshape(self.ncoo)
        result = displacement @ self.coonm.T
        return result[0] if coords.ndim == 2 else result

    def to_cartesian(self, q):
        """
        Convert dimensionless normal coordinates to a Cartesian geometry.

        Parameters
        ----------
        q : array_like, shape (nmodes,) or (ngeom, nmodes)

        Returns
        -------
        numpy.ndarray, shape (natm, 3) or (ngeom, natm, 3)
            Geometry in **Angstrom**.
        """
        q = np.asarray(q, dtype=float)
        displacement = np.atleast_2d(q) @ self.nmcoo.T
        coords = displacement + self.coords_angstrom.reshape(self.ncoo)
        result = coords.reshape(-1, self.natm, 3)
        return result[0] if q.ndim == 1 else result

    # -- symmetry -----------------------------------------------------------

    def assign_symmetry(self, point_group=None, axes=None, origin=None,
                        symmetrise=True):
        """
        Detect the point group and assign every normal mode to an irrep.

        Populates :attr:`frame`, :attr:`mode_irreps` and
        :attr:`mode_assignment`.

        Parameters
        ----------
        point_group : str, optional
            Pin the group instead of detecting it. A non-abelian group is
            reduced to its largest abelian subgroup.
        axes : array_like, shape (3, 3), optional
            Pin the orientation. Requires ``point_group``. When given, the
            frame is verified against the geometry and a mismatch is an error,
            since a wrong orientation would silently change which coupling
            coefficients are allowed.
        origin : array_like, shape (3,), optional
            Symmetry origin of the pinned frame, in Angstrom. Defaults to the
            coordinate origin, which is only right if the geometry happens to
            be centred there. A caller pinning a frame computed elsewhere --
            PySCF's ``mol._symm_orig``, say -- must pass the matching origin,
            since PySCF leaves the geometry in the frame it was given.
        symmetrise : bool, optional
            Whether to symmetry-adapt degenerate blocks whose modes are not
            already symmetry-adapted.

        Returns
        -------
        bddpy.symmetry.classify.ModeAssignment
        """
        from bddpy.symmetry import irreps as _ir

        angstrom = self.coords_angstrom

        if axes is not None:
            if point_group is None:
                raise ValueError('axes requires point_group to be given too')
            frame = _detect.frame_from_axes(
                _ir.abelian_subgroup(point_group), axes, origin=origin)
            failing = _detect.verify_frame(frame, angstrom, self.numbers)
            if failing:
                raise ValueError(
                    f'the supplied {frame.group} frame is inconsistent with '
                    f'the geometry: operation(s) {", ".join(failing)} do not '
                    f'map the molecule onto itself')
        elif point_group is not None:
            # Reorients into the requested group's own canonical setting; the
            # detected orientation is generally not a valid one for a subgroup.
            frame = _detect.frame_for_group(point_group, angstrom, self.numbers)
        else:
            frame = _detect.detect(angstrom, self.numbers)

        assignment = _classify.classify_modes(
            frame, angstrom, self.numbers, self.cartesian_modes(),
            frequencies=self.frequencies, symmetrise=symmetrise)

        # Symmetry adaptation may have rotated modes within a degenerate
        # block, so fold the result back in and rebuild the transformations.
        if assignment.symmetrised.any():
            weighted = assignment.modes.reshape(self.nmodes, self.ncoo).T
            self.modes = weighted * np.sqrt(self.coordinate_masses())[:, None]
            self.nmcoo, self.coonm = _transformation_matrices(
                self.modes, self.frequencies, self.masses)

        self.frame = frame
        self.mode_irreps = assignment.irreps
        self.mode_assignment = assignment
        return assignment

    @property
    def point_group(self):
        """Point group name, or ``'C1'`` if no symmetry analysis has been run."""
        return 'C1' if self.frame is None else self.frame.group

    def mode_symmetry_labels(self):
        """
        Mulliken labels of the normal modes.

        BDDpy's own assignments where a symmetry analysis has been run,
        otherwise whatever the frequency program printed.
        """
        if self.mode_assignment is not None:
            return self.mode_assignment.labels(self.frame.group)
        if self.program_mode_labels:
            return list(self.program_mode_labels)
        return ['A'] * self.nmodes

    # -- output -------------------------------------------------------------

    def write_modes_xyz(self, path='modes.xyz'):
        """
        Write the normal modes in BDD's ``modes.xyz`` format.

        Reproduces ``ioqc/ioqc.f90:2005`` (``wrmodes``): one frame per mode,
        with the reference geometry in Angstrom followed by the unweighted
        Cartesian displacement of that mode.
        """
        labels = self.mode_symmetry_labels()
        geometry = self.coords_angstrom
        displacements = self.cartesian_modes()

        with open(path, 'w') as handle:
            for index in range(self.nmodes):
                wavenumbers = self.frequencies[index] / self._constants.INVCM2EV
                handle.write(f'{self.natm}\n')
                handle.write(f'Q{index + 1}, {labels[index]}, '
                             f'{wavenumbers:10.4f} cm-1\n')
                for atom in range(self.natm):
                    values = list(geometry[atom]) + list(displacements[index, atom])
                    handle.write(f'{self.labels[atom]:2s}' +
                                 ''.join(f'  {value:12.7f}' for value in values) +
                                 '\n')

    def describe(self):
        """Multi-line human-readable summary, for the log file."""
        lines = [f'System: {self.natm} atoms, {self.nmodes} vibrational modes']
        if self.source:
            lines.append(f'Normal modes from   : {self.source}')
        if self.frame is not None:
            lines.append('')
            lines.append(self.frame.describe())
            lines.append('')
            lines.append(self.mode_assignment.describe(
                self.frame.group,
                frequencies=self.frequencies / self._constants.INVCM2EV))
        return '\n'.join(lines)


def _transformation_matrices(modes, frequencies, masses):
    """
    Build the Cartesian/normal coordinate transformation matrices.

    Reproduces BDD's ``nm2xmat`` (``ioqc/ioqc.f90:2054``)::

        nmcoo[j, i] = modes[j, i] / (NM_SCALE * sqrt(freq[i] * mass[j]))
        coonm[i, j] = modes[j, i] *  NM_SCALE * sqrt(freq[i] * mass[j])

    with frequencies in eV, masses in u and the Cartesian side in Angstrom.

    Returns
    -------
    nmcoo : numpy.ndarray, shape (ncoo, nmodes)
    coonm : numpy.ndarray, shape (nmodes, ncoo)
    """
    coordinate_masses = np.repeat(np.asarray(masses, dtype=float), 3)
    scale = constants.active.NM_SCALE * np.sqrt(
        np.outer(coordinate_masses, np.asarray(frequencies, dtype=float)))

    nmcoo = modes / scale
    coonm = (modes * scale).T
    return nmcoo, coonm
