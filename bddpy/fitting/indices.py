"""
Assignment of ab initio points to the cuts they belong to.

Replaces BDD's ``get_indices_1mode`` and ``get_indices_2modes``
(``kdc/nmeqmod.f90``). A geometry belongs to a one-mode cut if exactly one
normal coordinate is displaced, and to a two-mode cut if exactly two are.
Points with no displaced mode, or with three or more, take part in no fit.
"""

import numpy as np

from bddpy import tolerances


def classify(qvec, threshold=None):
    """
    Group ab initio points by the cut they lie on.

    Parameters
    ----------
    qvec : array_like, shape (nmodes, ngeom)
    threshold : float, optional
        A coordinate larger than this counts as displaced. Defaults to
        :attr:`bddpy.tolerances.Thresholds.mode_displacement`.

    Returns
    -------
    one_mode : dict
        Mode index to an array of point indices.
    two_mode : dict
        ``(m1, m2)`` with ``m1 < m2`` to an array of point indices.
    unused : numpy.ndarray
        Indices of points belonging to no cut.
    origin : numpy.ndarray
        Indices of points at the expansion origin, with no mode displaced.
        These lie on every cut rather than none, and constrain the constant
        term shared by all of them, so they are kept apart from ``unused``.
    """
    qvec = np.asarray(qvec, dtype=float)
    if threshold is None:
        threshold = tolerances.thresholds.mode_displacement

    displaced = np.abs(qvec) > threshold
    count = displaced.sum(axis=0)

    one_mode = {}
    for point in np.nonzero(count == 1)[0]:
        mode = int(np.argmax(displaced[:, point]))
        one_mode.setdefault(mode, []).append(int(point))

    two_mode = {}
    for point in np.nonzero(count == 2)[0]:
        first, second = (int(value) for value in np.nonzero(displaced[:, point])[0])
        two_mode.setdefault((first, second), []).append(int(point))

    one_mode = {mode: np.array(points, dtype=int)
                for mode, points in one_mode.items()}
    two_mode = {pair: np.array(points, dtype=int)
                for pair, points in two_mode.items()}
    origin = np.nonzero(count == 0)[0]
    unused = np.nonzero(count > 2)[0]

    return one_mode, two_mode, unused, origin


def describe(one_mode, two_mode, unused, nmodes, origin=None):
    """Human-readable summary of the point classification, for the log file."""
    lines = ['Ab initio point distribution:']

    covered = sorted(one_mode)
    lines.append(f'    1-mode cuts   : {len(covered)} of {nmodes} modes')
    for mode in covered:
        lines.append(f'        mode {mode + 1:3d}: {len(one_mode[mode])} points')

    missing = [mode + 1 for mode in range(nmodes) if mode not in one_mode]
    if missing:
        lines.append(
            f'    modes with no points: '
            f'{", ".join(str(value) for value in missing)}')

    if two_mode:
        lines.append(f'    2-mode cuts   : {len(two_mode)} mode pairs')
        for (first, second), points in sorted(two_mode.items()):
            lines.append(f'        modes {first + 1:3d},{second + 1:3d}: '
                         f'{len(points)} points')

    if origin is not None and len(origin):
        lines.append(f'    origin points : {len(origin)} '
                     f'(on every cut; constrain the constant term)')

    if len(unused):
        lines.append(f'    points on no cut: {len(unused)} (excluded from the fit)')

    return '\n'.join(lines)
