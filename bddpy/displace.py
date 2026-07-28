"""
Generation of the displaced geometries a fit needs.

Corresponds to BDD's ``displace/displace.f90``. Three cut schemes are
available:

``1mode``
    A one-dimensional cut along every normal mode. Determines all the one-mode
    Taylor coefficients.

``2mode``
    Diagonal two-dimensional cuts for every mode pair with a symmetry-allowed
    bilinear coefficient, on or off the diagonal of the diabatic matrix.

``2mode_ondiag``
    The same, restricted to pairs needed for the *on-diagonal* bilinear
    coefficients. A smaller set, and often enough.

Each cut is generated as two half-cuts, one in each direction from the
reference geometry, and each half-cut begins at the reference geometry itself.
That is not merely a filing convention: the diabatisation is propagative, so
each half-cut is a chain that must be walked outwards from a common starting
point. It is also the natural unit of parallelism, since the half-cuts are
independent of one another.
"""

import dataclasses
import os

import numpy as np

from bddpy import constants


#: Recognised cut schemes, with the aliases BDD accepts.
SCHEMES = {
    '1mode': '1mode',
    'all_1d': '1mode',
    '2mode': '2mode',
    '2mode_ondiag': '2mode_ondiag',
    'gamma_diag_2d': '2mode_ondiag',
}


@dataclasses.dataclass
class Cut:
    """
    One half-cut: a chain of geometries walking outwards from the reference.

    Attributes
    ----------
    modes : tuple of int
        Zero-based indices of the displaced modes; one entry for a
        one-dimensional cut, two for a diagonal two-dimensional one.
    direction : str
        ``'r'`` or ``'l'``.
    qvec : numpy.ndarray, shape (nmodes, npoints)
        Normal-mode coordinates, starting at the reference geometry.
    coords : numpy.ndarray, shape (npoints, natm, 3)
        Cartesian geometries in Angstrom.
    """

    modes: tuple
    direction: str
    qvec: np.ndarray
    coords: np.ndarray

    @property
    def name(self):
        """
        BDD's filename stem for this cut.

        ``q3r`` for the positive half of the cut along mode 3, ``q2r_q5r`` for
        the positive half of the diagonal cut through modes 2 and 5.
        """
        return '_'.join(f'q{mode + 1}{self.direction}' for mode in self.modes)

    @property
    def npoints(self):
        """Number of geometries, including the reference."""
        return self.qvec.shape[1]


def _resolve(scheme):
    try:
        return SCHEMES[str(scheme).strip().lower()]
    except KeyError:
        raise ValueError(
            f'unknown cut scheme {scheme!r}; expected one of '
            f'{", ".join(sorted(set(SCHEMES.values())))}') from None


def generate(system, scheme='1mode', step=0.5, npoints=10, masks=None):
    """
    Generate the displaced geometries for a cut scheme.

    Parameters
    ----------
    system : bddpy.system.System
    scheme : str
        One of :data:`SCHEMES`.
    step : float
        Displacement increment in dimensionless normal coordinates.
    npoints : int
        Number of displaced points in each direction, so each half-cut holds
        ``npoints + 1`` geometries counting the reference.
    masks : bddpy.fitting.masks.SymmetryMasks, optional
        Required for the two-dimensional schemes, which use the symmetry masks
        to decide which mode pairs need a cut. Without them every pair is
        taken, which is correct but wasteful.

    Returns
    -------
    list of Cut
    """
    scheme = _resolve(scheme)

    if step <= 0.0:
        raise ValueError(f'the step size must be positive, got {step}')
    if npoints < 1:
        raise ValueError(f'at least one point per direction is needed, '
                         f'got {npoints}')

    if scheme == '1mode':
        pairs = [(mode,) for mode in range(system.nmodes)]
    else:
        pairs = _mode_pairs(system, scheme, masks)

    cuts = []
    for modes in pairs:
        for direction in ('r', 'l'):
            cuts.append(_build(system, modes, direction, step, npoints))
    return cuts


def _mode_pairs(system, scheme, masks):
    """Mode pairs needing a two-dimensional cut."""
    if masks is None:
        return [(first, second)
                for first in range(system.nmodes - 1)
                for second in range(first + 1, system.nmodes)]

    if scheme == '2mode':
        needed = masks.cut
    else:
        # The on-diagonal bilinear selection rule is Gamma_m1 (x) Gamma_m2
        # containing the totally symmetric irrep, which does not depend on the
        # electronic state at all, so any state gives the same answer.
        needed = masks.coeff2[:, :, 0, 0]

    return [(first, second)
            for first in range(system.nmodes - 1)
            for second in range(first + 1, system.nmodes)
            if needed[first, second]]


def _build(system, modes, direction, step, npoints):
    """Build one half-cut."""
    sign = 1 if direction == 'r' else -1

    # A diagonal cut displaces both modes by step/sqrt(2), so that the distance
    # travelled per point matches a one-dimensional cut.
    scale = 1.0 / np.sqrt(len(modes))

    qvec = np.zeros((system.nmodes, npoints + 1))
    for point in range(npoints + 1):
        for mode in modes:
            qvec[mode, point] = sign * point * step * scale

    return Cut(modes=tuple(modes), direction=direction, qvec=qvec,
               coords=system.to_cartesian(qvec.T))


def write_cut(cut, system, path, comment=' '):
    """
    Write a half-cut as a concatenated xyz file.

    For each geometry: an atom count, a comment line, then one line per atom.

    The comment line **must not** carry a description of the geometry, however
    useful that would be. GRaCI's multi-geometry xyz reader keeps every line
    with more than one whitespace-separated token and treats it as an atom
    (``graci/io/parse.py:654``), so anything more than a single word there is
    parsed as a coordinate and corrupts the geometry silently. The default is a
    single space, which is what Fortran's list-directed ``write(unit,*)``
    produces and what GRaCI discards.
    """
    with open(path, 'w') as handle:
        for point in range(cut.npoints):
            handle.write(f'{system.natm}\n')
            handle.write(f'{comment}\n')
            for atom in range(system.natm):
                values = cut.coords[point, atom]
                handle.write(f'{system.labels[atom]:2s}' +
                             ''.join(f'  {value:12.7f}' for value in values) +
                             '\n')


def write_all(cuts, system, directory='geoms', reference=True):
    """
    Write every half-cut, and optionally the reference geometry, to a directory.

    Parameters
    ----------
    cuts : sequence of Cut
    system : bddpy.system.System
    directory : str
        Created if absent. Unlike BDD, existing contents are left alone rather
        than being removed with a shell ``rm -rf``.
    reference : bool
        Also write ``q0.xyz``.

    Returns
    -------
    list of str
        The paths written.
    """
    os.makedirs(directory, exist_ok=True)
    written = []

    if reference:
        path = os.path.join(directory, 'q0.xyz')
        origin = Cut(modes=(), direction='r',
                     qvec=np.zeros((system.nmodes, 1)),
                     coords=system.coords_angstrom[None, :, :])
        write_cut(origin, system, path)
        written.append(path)

    for cut in cuts:
        path = os.path.join(directory, f'{cut.name}.xyz')
        write_cut(cut, system, path)
        written.append(path)

    return written


def describe(cuts, system):
    """Human-readable summary of a set of cuts, for the log file."""
    one_dimensional = [cut for cut in cuts if len(cut.modes) == 1]
    two_dimensional = [cut for cut in cuts if len(cut.modes) == 2]

    lines = ['Displaced geometries:']
    total = sum(cut.npoints - 1 for cut in cuts)
    lines.append(f'    {len(cuts)} half-cuts, {total} displaced geometries')

    if one_dimensional:
        lines.append(f'    1-mode cuts : {len(one_dimensional) // 2} modes')
    if two_dimensional:
        pairs = sorted({cut.modes for cut in two_dimensional})
        lines.append(f'    2-mode cuts : {len(pairs)} mode pairs')
        for first, second in pairs:
            lines.append(f'        modes {first + 1}, {second + 1}')

    skipped = system.nmodes * (system.nmodes - 1) // 2 - \
        len({cut.modes for cut in two_dimensional})
    if two_dimensional and skipped > 0:
        lines.append(f'    {skipped} mode pair(s) need no cut: their bilinear '
                     f'coefficients vanish by symmetry')

    return '\n'.join(lines)
