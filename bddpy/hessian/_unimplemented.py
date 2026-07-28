"""
Placeholder for frequency readers that have not been ported yet.

Kept as an explicit, informative failure rather than a missing attribute, so
that a user handing BDDpy a format it cannot yet read is told exactly that
rather than seeing an ImportError or a silently wrong result.
"""

from bddpy.hessian import HessianFormatError


#: Ported readers, by format name.
IMPLEMENTED = ('turbomole',)

#: Formats recognised by the detector but not yet ported.
PENDING = {
    'gaussian': 'Gaussian 98 and later output',
    'cfour': 'CFOUR FCM files',
    'orca': 'ORCA .hess files',
    'hessian': 'generic Hessian files',
}


def read(path, fmt):
    """Raise a clear error for a recognised but unported format."""
    if fmt in PENDING:
        raise NotImplementedError(
            f'the {fmt} reader ({PENDING[fmt]}) has not been ported yet; '
            f'{path} was correctly identified as {fmt}. Ported so far: '
            f'{", ".join(IMPLEMENTED)}.')

    raise HessianFormatError(f'unknown frequency file format: {fmt!r}')
