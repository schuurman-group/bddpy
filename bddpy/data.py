"""
Ab initio diabatic data.

:class:`DiabaticData` holds the diabatic potential matrices at the displaced
geometries together with their normal-mode coordinates. It is what the fit
consumes, and it is deliberately format-agnostic: GRaCI populates one directly
from arrays, while standalone use populates one by parsing output files.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass
class DiabaticData:
    """
    Diabatic potentials sampled along cuts through normal-mode space.

    Attributes
    ----------
    qvec : numpy.ndarray, shape (nmodes, ngeom)
        Normal-mode coordinates of each geometry, dimensionless.
    diabpot : numpy.ndarray, shape (nsta, nsta, ngeom)
        Diabatic potential matrix at each geometry, in **Hartree**.
    diabdip : numpy.ndarray, shape (nsta, nsta, 3, ngeom) or None
        Diabatic dipole matrices, in atomic units.
    origin : list of str
        Per-geometry provenance, for diagnostics.
    """

    qvec: np.ndarray
    diabpot: np.ndarray
    diabdip: object = None
    origin: list = dataclasses.field(default_factory=list)

    def __post_init__(self):
        self.qvec = np.asarray(self.qvec, dtype=float)
        self.diabpot = np.asarray(self.diabpot, dtype=float)

        if self.qvec.ndim != 2:
            raise ValueError(
                f'qvec must have shape (nmodes, ngeom), got {self.qvec.shape}')
        if self.diabpot.ndim != 3:
            raise ValueError(
                f'diabpot must have shape (nsta, nsta, ngeom), got '
                f'{self.diabpot.shape}')
        if self.diabpot.shape[0] != self.diabpot.shape[1]:
            raise ValueError(
                f'diabpot must be square in its first two axes, got '
                f'{self.diabpot.shape}')
        if self.diabpot.shape[2] != self.qvec.shape[1]:
            raise ValueError(
                f'qvec has {self.qvec.shape[1]} geometries but diabpot has '
                f'{self.diabpot.shape[2]}')

        if self.diabdip is not None:
            self.diabdip = np.asarray(self.diabdip, dtype=float)
            expected = (self.nsta, self.nsta, 3, self.ngeom)
            if self.diabdip.shape != expected:
                raise ValueError(
                    f'diabdip must have shape {expected}, got '
                    f'{self.diabdip.shape}')

    @property
    def nmodes(self):
        """Number of normal modes."""
        return self.qvec.shape[0]

    @property
    def ngeom(self):
        """Number of displaced geometries."""
        return self.qvec.shape[1]

    @property
    def nsta(self):
        """Number of electronic states."""
        return self.diabpot.shape[0]

    @property
    def has_dipoles(self):
        """Whether diabatic dipole data is present."""
        return self.diabdip is not None

    def displaced_modes(self, threshold=None):
        """
        Which modes are displaced at each geometry.

        Returns
        -------
        numpy.ndarray of bool, shape (nmodes, ngeom)
        """
        from bddpy import tolerances
        if threshold is None:
            threshold = tolerances.thresholds.mode_displacement
        return np.abs(self.qvec) > threshold

    def cut_dimensions(self, threshold=None):
        """
        Number of displaced modes at each geometry.

        One for a point on a 1-mode cut, two for a diagonal 2-mode cut.

        Returns
        -------
        numpy.ndarray of int, shape (ngeom,)
        """
        return self.displaced_modes(threshold).sum(axis=0)

    def symmetrise(self):
        """
        Force the diabatic matrices to be exactly symmetric.

        Parsed output is symmetric only to the precision it was printed at.
        """
        self.diabpot = 0.5 * (self.diabpot +
                              self.diabpot.transpose(1, 0, 2))
        if self.diabdip is not None:
            self.diabdip = 0.5 * (self.diabdip +
                                  self.diabdip.transpose(1, 0, 2, 3))
        return self

    @classmethod
    def concatenate(cls, parts):
        """
        Join several :class:`DiabaticData` records end to end.

        Used to assemble the cuts, which are computed independently.
        """
        parts = [part for part in parts if part is not None and part.ngeom]
        if not parts:
            raise ValueError('nothing to concatenate')

        nmodes = parts[0].nmodes
        nsta = parts[0].nsta
        for part in parts:
            if part.nmodes != nmodes or part.nsta != nsta:
                raise ValueError(
                    'cannot concatenate records with different numbers of '
                    'modes or states')

        with_dipoles = [part.has_dipoles for part in parts]
        if any(with_dipoles) and not all(with_dipoles):
            raise ValueError(
                'cannot concatenate records where only some carry dipoles')

        return cls(
            qvec=np.concatenate([part.qvec for part in parts], axis=1),
            diabpot=np.concatenate([part.diabpot for part in parts], axis=2),
            diabdip=(np.concatenate([part.diabdip for part in parts], axis=3)
                     if all(with_dipoles) else None),
            origin=[name for part in parts for name in
                    (part.origin or [''] * part.ngeom)],
        )
