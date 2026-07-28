"""Operator file writers."""

from bddpy.operators import mctdh
from bddpy.operators import multiqd

__all__ = ['mctdh', 'multiqd', 'write']


def write(model, path, fmt='mctdh', states=None, threshold=None):
    """
    Write an operator file in the requested format.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    path : str
    fmt : str
        ``'mctdh'`` or ``'multiqd'``.
    states : sequence of int, optional
        One-based indices of the electronic states to include. MultiQD only;
        MCTDH requires all of them.
    threshold : float, optional
        Parameters below this magnitude, in eV, are omitted.
    """
    if fmt == 'mctdh':
        if states is not None and len(states) < model.nsta:
            raise ValueError(
                'the MCTDH format requires every electronic state; use '
                'multiqd to write a reduced set')
        return mctdh.write(model, path, threshold=threshold)

    if fmt == 'multiqd':
        return multiqd.write(model, path, states=states, threshold=threshold)

    raise ValueError(f'unknown operator file format: {fmt!r}')
