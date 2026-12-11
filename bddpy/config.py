"""
Configuration for a KDC calculation.

:class:`KdcConfig` is the whole of BDDpy's configuration surface. Reading a
``$keyword`` input file produces one; GRaCI builds one directly. Keeping a
single representation is what stops the standalone and embedded paths from
drifting apart.
"""

import dataclasses

import numpy as np


#: Operator file formats.
OPERATOR_FORMATS = ('mctdh', 'multiqd')

#: Block diagonalisation algorithms.
#:
#: BDDpy defaults to ``svd``. BDD's code defaults to ``invsqrt`` while its
#: documentation claims ``svd``; the documentation has the better of the
#: argument. The two are equivalent in exact arithmetic, but the
#: inverse-square-root form has to invert the singular values of the
#: block-diagonal part of the eigenvector matrix, so it fails wherever a
#: diagonal block is singular. On the ch3 test case the two agree at 433 of
#: 464 geometries and disagree at the 31 where a block is near singular.
BLOCKDIAG_ALGORITHMS = ('svd', 'invsqrt')


class ConfigError(ValueError):
    """Raised when a configuration is incomplete or self-inconsistent."""


@dataclasses.dataclass
class KdcConfig:
    """
    Everything needed to fit a vibronic coupling Hamiltonian, apart from the
    ab initio data itself.

    Attributes
    ----------
    q0_energies : numpy.ndarray, shape (nsta,)
        Adiabatic energies at the reference geometry, in **Hartree**. Also
        determines the number of electronic states.
    order : int
        Order of the one-mode Taylor expansions.
    freqfile : str
        Frequency file, for standalone use. Empty when the normal modes are
        supplied directly.
    bdfiles : list of str
        Output files holding the diabatic potentials, for standalone use.
    removed_points : dict
        Per-file lists of ab initio point indices to exclude from the fit,
        keyed by the file's position in ``bdfiles``. Points are numbered from
        one, counting only displaced geometries.
    point_group : str
        Requested point group, or empty to detect it.
    state_labels : list of str
        Mulliken labels of the electronic states, or empty to take them from
        elsewhere. Superseded by ``state_irreps`` when that is given.
    state_irreps : numpy.ndarray of int or None
        Bit-string irreps of the electronic states. This is what GRaCI
        supplies, and it avoids the orientation ambiguity that labels carry.
    axes : numpy.ndarray, shape (3, 3), or None
        Pinned symmetry frame orientation.
    shifts : numpy.ndarray, shape (nsta, nsta) or None
        Zeroth-order shifts of the diabatic potential matrix, in eV,
        symmetrised.
    transformation : numpy.ndarray, shape (nsta, nsta) or None
        Constant unitary transformation applied to the diabatic potential at
        every geometry before fitting. Not symmetrised.
    reexpand : int or None
        Adiabatic state whose minimum becomes the new expansion centre, or
        None to expand about Q0. One-based.
    blocks : list of list of int or None
        State groupings for block diagonalisation, one-based.
    blockdiag_algorithm : str
    weight : float or None
        Exponential weighting factor for the normal equations fit, or None for
        an unweighted fit.
    dipole_labels : list of str
        Symmetry labels of the x, y and z dipole components.
    q0_dipole : numpy.ndarray, shape (nsta, nsta, 3) or None
        Diabatic dipole matrix at the reference geometry, in atomic units.
    operator_format : str
    operator_states : list of int or None
        States to include in the operator file, one-based. None means all.
    constrain_bound : bool
        Re-solve any diagonal one-mode expansion whose curvature is negative
        at the edge of its sampled range, adding a penalty that pushes the
        curvature back to a small positive value. Off by default: it trades
        accuracy on the cut for a potential that does not turn over, and
        which of those you want depends on what the model is for.
    cartgrad : bool
        Write gradient and non-adiabatic coupling vectors to xyz files.
    label_stem : str
        Label stem used to select sections when parsing GRaCI output.
    """

    q0_energies: np.ndarray
    order: int = 6

    #: ``[one-mode order, two-mode order]`` for the on- and off-diagonal
    #: elements of W. When either is given, terms above the requested order
    #: are masked out and :attr:`order` is taken as the larger of the two
    #: one-mode orders. The two-mode entry must be 0 or 2: a diagonal 2D cut
    #: samples only the line Q_a = Q_b, where terms of equal total degree are
    #: indistinguishable, so only the bilinear term is determined by it.
    diag_order: object = None
    offdiag_order: object = None

    freqfile: str = ''
    bdfiles: list = dataclasses.field(default_factory=list)
    removed_points: dict = dataclasses.field(default_factory=dict)

    point_group: str = ''
    state_labels: list = dataclasses.field(default_factory=list)
    state_irreps: object = None
    axes: object = None

    shifts: object = None
    transformation: object = None
    reexpand: object = None
    blocks: object = None
    blockdiag_algorithm: str = 'svd'
    weight: object = None

    dipole_labels: list = dataclasses.field(default_factory=list)
    q0_dipole: object = None

    operator_format: str = 'mctdh'
    operator_states: object = None
    constrain_bound: bool = False
    cartgrad: bool = False
    label_stem: str = ''

    source: str = ''

    def __post_init__(self):
        self.q0_energies = np.asarray(self.q0_energies, dtype=float).reshape(-1)
        if self.state_irreps is not None:
            self.state_irreps = np.asarray(self.state_irreps, dtype=int).reshape(-1)
        if self.axes is not None:
            self.axes = np.asarray(self.axes, dtype=float).reshape(3, 3)

    # -- derived ------------------------------------------------------------

    @property
    def nsta(self):
        """Number of electronic states."""
        return len(self.q0_energies)

    @property
    def fit_dipoles(self):
        """Whether diabatic dipole expansions are to be fitted."""
        return bool(self.dipole_labels) or self.q0_dipole is not None

    @property
    def blockdiag(self):
        """Whether block diagonalisation is requested."""
        return self.blocks is not None

    # -- validation ---------------------------------------------------------

    def validate(self, standalone=False):
        """
        Check the configuration for completeness and internal consistency.

        Reproduces the checks at the end of BDD's ``rdinpfile_kdc``, plus a few
        that BDD performs later or not at all.

        Parameters
        ----------
        standalone : bool
            Whether to additionally require the inputs that only standalone use
            needs, namely a frequency file and a point group. When embedded in
            GRaCI both are supplied programmatically.

        Raises
        ------
        ConfigError
        """
        nsta = self.nsta
        if nsta == 0:
            raise ConfigError('no reference (Q0) energies were given, so the '
                              'number of electronic states is unknown')

        if standalone and not self.freqfile:
            raise ConfigError('The name of the frequency calculation file has '
                              'not been given')

        if self.order < 1:
            raise ConfigError(f'the expansion order must be at least 1, '
                              f'got {self.order}')

        if self.state_irreps is not None:
            if len(self.state_irreps) != nsta:
                raise ConfigError(
                    f'{len(self.state_irreps)} state irreps given for '
                    f'{nsta} states')
        elif self.state_labels:
            if len(self.state_labels) != nsta or any(
                    not label for label in self.state_labels):
                raise ConfigError('Not all state symmetries have been given')
        elif standalone and self.point_group not in ('', 'c1', 'C1'):
            raise ConfigError('Not all state symmetries have been given')

        if self.fit_dipoles:
            if len(self.dipole_labels) != 3 or any(
                    not label for label in self.dipole_labels):
                raise ConfigError('Not all dipole component symmetries have '
                                  'been given')
            if self.q0_dipole is None or not np.any(self.q0_dipole):
                raise ConfigError('The Q0 dipole matrix elements have not '
                                  'been given')

        if self.operator_format not in OPERATOR_FORMATS:
            raise ConfigError(
                f'unrecognised operator file type: {self.operator_format!r}; '
                f'expected one of {", ".join(OPERATOR_FORMATS)}')

        if self.blockdiag_algorithm not in BLOCKDIAG_ALGORITHMS:
            raise ConfigError(
                f'unrecognised block diagonalisation algorithm: '
                f'{self.blockdiag_algorithm!r}; expected one of '
                f'{", ".join(BLOCKDIAG_ALGORITHMS)}')

        if self.operator_states is not None:
            if any(not 1 <= state <= nsta for state in self.operator_states):
                raise ConfigError(
                    f'$opstates indices must lie between 1 and {nsta}')
            if (self.operator_format == 'mctdh'
                    and len(self.operator_states) < nsta):
                raise ConfigError(
                    'Currently, printing a reduced number of states to an '
                    'MCTDH operator file is not supported')

        if self.blocks is not None:
            flat = [state for block in self.blocks for state in block]
            if any(not 1 <= state <= nsta for state in flat):
                raise ConfigError(
                    f'$blockdiag state indices must lie between 1 and {nsta}')
            if len(set(flat)) != len(flat):
                raise ConfigError('$blockdiag blocks share one or more states')

        if self.transformation is not None:
            from bddpy import tolerances
            product = self.transformation.T @ self.transformation
            deviation = np.abs(product - np.eye(nsta)).max()
            if deviation > tolerances.thresholds.orthogonality:
                raise ConfigError(
                    f'the $transformation matrix is not orthogonal: the '
                    f'largest deviation of U^T U from the identity is '
                    f'{deviation:.3e}')

        for name in ('diag_order', 'offdiag_order'):
            requested = getattr(self, name)
            if requested is None:
                continue
            if len(requested) != 2:
                raise ConfigError(
                    f'{name} takes [one-mode order, two-mode order], got '
                    f'{list(requested)}')
            if int(requested[0]) < 1:
                raise ConfigError(
                    f'{name}: the one-mode order must be at least 1')
            if int(requested[1]) not in (0, 2):
                raise ConfigError(
                    f'{name}: the two-mode order must be 0 or 2, got '
                    f'{int(requested[1])}. The 2-mode cuts displace both '
                    f'modes equally, so they sample only the line '
                    f'Q_a = Q_b, where terms of equal total degree are '
                    f'indistinguishable; only the bilinear term is '
                    f'determined by that data.')

        if self.reexpand is not None:
            if not 1 <= self.reexpand <= nsta:
                raise ConfigError('Invalid state index given with $reexpand')
            if self.fit_dipoles:
                raise ConfigError(
                    '$reexpand is not currently compatible with the fitting '
                    'of diabatic dipole expansions')
            if self.transformation is not None:
                raise ConfigError('$transformation is not currently '
                                  'compatible with $reexpand')

        return self
