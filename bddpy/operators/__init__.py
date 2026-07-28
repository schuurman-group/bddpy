"""Operator file writers."""

from bddpy.operators import mctdh

__all__ = ['mctdh', 'write']


def write(model, path, fmt='mctdh', threshold=None):
    """
    Write an operator file in the requested format.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    path : str
    fmt : str
        ``'mctdh'`` or ``'multiqd'``.
    threshold : float, optional
        Parameters below this magnitude, in eV, are omitted.
    """
    if fmt == 'mctdh':
        return mctdh.write(model, path, threshold=threshold)
    raise ValueError(f'unknown operator file format: {fmt!r}')
