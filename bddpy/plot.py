"""
Plotting of fitted potentials against the ab initio data.

Corresponds to BDD's ``pltkdc``, and to the f2py-backed ``python/pltkdc.py``
that shipped alongside it. Nothing is compiled here: the model evaluates itself
in NumPy, so the Fortran potential library the old script called through f2py
is no longer needed.

Matplotlib is imported lazily, so it is an optional dependency: everything else
in BDDpy works without it.
"""

import numpy as np

from bddpy import tolerances


def cut_coordinates(model, mode, second=None, span=7.0, npoints=1000):
    """
    A grid of normal-mode coordinates along a cut.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    mode : int
        Zero-based index of the mode to scan.
    second : int, optional
        A second mode, giving a diagonal cut through both.
    span : float or tuple
        Range of the scan. A scalar gives ``(-span, span)``.
    npoints : int

    Returns
    -------
    values : numpy.ndarray, shape (npoints,)
        The scan coordinate.
    qvec : numpy.ndarray, shape (npoints, nmodes)
    """
    try:
        low, high = span
    except TypeError:
        low, high = -span, span

    values = np.linspace(low, high, npoints)
    qvec = np.zeros((npoints, model.nmodes))

    if second is None:
        qvec[:, mode] = values
    else:
        # Match the convention used when generating diagonal cuts, so that the
        # abscissa means the same thing in both.
        qvec[:, mode] = values / np.sqrt(2.0)
        qvec[:, second] = values / np.sqrt(2.0)

    return values, qvec


def ab_initio_points(data, model, mode, second=None, threshold=None,
                     representation='adiabatic'):
    """
    The ab initio points lying on a given cut.

    Parameters
    ----------
    data : bddpy.data.DiabaticData
    model : bddpy.model.VibronicModel
    mode, second : int
        As for :func:`cut_coordinates`.
    threshold : float, optional
        Displacement threshold. Defaults to
        :attr:`bddpy.tolerances.Thresholds.mode_displacement`.
    representation : str, optional
        ``'adiabatic'`` for the eigenvalues of the ab initio diabatic matrix,
        ``'diabatic'`` for its diagonal.

    Returns
    -------
    values : numpy.ndarray, shape (npoints,)
        The scan coordinate at each point, sorted.
    energies : numpy.ndarray, shape (npoints, nsta)
        In eV, referenced as the model is, in the requested representation.

    Notes
    -----
    The representation must match whatever the curves are drawn in. These
    plots exist to judge a fit, and that only means something if the points
    are the quantity the fit saw: overlaying adiabatic points on diabatic
    curves shows the diabatic-adiabatic difference, not the fit error. Where
    the coupling is strong the two differ by an eV and the fit looks broken
    when it is not.
    """
    from bddpy import constants

    if threshold is None:
        threshold = tolerances.thresholds.mode_displacement

    displaced = np.abs(data.qvec) > threshold
    wanted = {mode} if second is None else {mode, second}

    selected = [point for point in range(data.ngeom)
                if set(np.nonzero(displaced[:, point])[0]) == wanted]
    if not selected:
        return np.zeros(0), np.zeros((0, data.nsta))

    selected = np.array(selected)

    if second is None:
        values = data.qvec[mode, selected]
    else:
        values = np.sqrt(2.0) * data.qvec[mode, selected]

    block = data.diabpot[:, :, selected].transpose(2, 0, 1)

    if representation == 'diabatic':
        energies = np.diagonal(block, axis1=1, axis2=2)
    elif representation == 'adiabatic':
        energies = np.linalg.eigvalsh(block)
    else:
        raise ValueError(
            f'unknown representation {representation!r}; expected '
            f'"adiabatic" or "diabatic"')

    reference = (model.config.q0_energies[0] if model.config is not None
                 else energies.min())
    energies = (energies - reference) * constants.active.EH2EV

    order = np.argsort(values)
    return values[order], energies[order]


def plot_cut(model, mode, second=None, data=None, states=None,
             representation='adiabatic', span=7.0, npoints=1000, axis=None):
    """
    Plot the model potentials along a cut, optionally with the ab initio data.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    mode : int
        Zero-based index of the mode to scan.
    second : int, optional
        Second mode, for a diagonal cut.
    data : bddpy.data.DiabaticData, optional
        Ab initio points to overlay. Only those lying on this cut are shown.
    states : sequence of int, optional
        Zero-based state indices to plot. Defaults to all.
    representation : str
        ``'adiabatic'`` or ``'diabatic'``.
    span, npoints : as for :func:`cut_coordinates`
    axis : matplotlib axis, optional

    Returns
    -------
    matplotlib axis
    """
    import matplotlib.pyplot as plt

    if representation not in ('adiabatic', 'diabatic'):
        raise ValueError(
            f'unknown representation {representation!r}; expected '
            f'"adiabatic" or "diabatic"')

    if axis is None:
        _, axis = plt.subplots(figsize=(6.0, 4.5))

    states = range(model.nsta) if states is None else states

    values, qvec = cut_coordinates(model, mode, second, span, npoints)

    if representation == 'adiabatic':
        curves = model.adiabatic(qvec)
    else:
        matrices = model.diabatic(qvec)
        curves = np.diagonal(matrices, axis1=1, axis2=2)

    for state in states:
        axis.plot(values, curves[:, state], lw=1.4,
                  label=f'state {state + 1}')

    if data is not None:
        points, energies = ab_initio_points(data, model, mode, second,
                                            representation=representation)
        if len(points):
            for state in states:
                axis.plot(points, energies[:, state], 'o', ms=3.0,
                          mfc='none', mew=0.9)

    label = f'Q{mode + 1}' if second is None else f'Q{mode + 1} = Q{second + 1}'
    axis.set_xlabel(label)
    axis.set_ylabel('energy / eV')
    axis.set_title(f'{representation} potentials along {label}')

    return axis


def plot_coupling(model, first, second, mode, span=7.0, npoints=1000,
                  axis=None):
    """
    Plot one off-diagonal element of the diabatic potential along a cut.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    first, second : int
        Zero-based state indices.
    mode : int
    """
    import matplotlib.pyplot as plt

    if axis is None:
        _, axis = plt.subplots(figsize=(6.0, 4.5))

    values, qvec = cut_coordinates(model, mode, span=span, npoints=npoints)
    matrices = model.diabatic(qvec)

    axis.plot(values, matrices[:, first, second], lw=1.4)
    axis.axhline(0.0, color='0.6', lw=0.8)
    axis.set_xlabel(f'Q{mode + 1}')
    axis.set_ylabel('coupling / eV')
    axis.set_title(f'diabatic coupling W({first + 1},{second + 1})')

    return axis


def plot_dipole(model, first, second, mode, component=2, span=7.0,
                npoints=1000, axis=None):
    """
    Plot one element of the diabatic dipole matrix along a cut.

    Parameters
    ----------
    component : int
        0, 1 or 2 for x, y or z.
    """
    import matplotlib.pyplot as plt

    if not model.has_dipoles:
        raise ValueError('this model carries no dipole expansion')

    if axis is None:
        _, axis = plt.subplots(figsize=(6.0, 4.5))

    values, qvec = cut_coordinates(model, mode, span=span, npoints=npoints)
    dipoles = model.dipole(qvec)

    axis.plot(values, dipoles[:, first, second, component], lw=1.4)
    axis.set_xlabel(f'Q{mode + 1}')
    axis.set_ylabel('dipole / a.u.')
    axis.set_title(f'diabatic dipole {"xyz"[component]}'
                   f'({first + 1},{second + 1})')

    return axis


def save(axis, path):
    """Save the figure an axis belongs to."""
    axis.figure.tight_layout()
    axis.figure.savefig(path)
    return path
