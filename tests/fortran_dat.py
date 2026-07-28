"""
Reader for BDD's binary parameter file, used only by the regression suite.

The Fortran writes ``kdc.dat`` as a sequential unformatted file, so each record
is a 4-byte record length, the payload, and the same length repeated. Reading
it gives direct access to the Fortran's *internal* arrays -- ``qvec``,
``diabpot``, the fitted coefficients and the symmetry masks -- which is a far
sharper regression target than the formatted output.

The record order is that of ``wrbinfile`` in ``kdc/kdc.f90:2000``. BDDpy itself
writes HDF5 instead; this reader exists purely to compare against the Fortran.
"""

import numpy as np


class DatFormatError(ValueError):
    """Raised when a .dat file does not have the expected structure."""


class FortranRecordReader:
    """Sequential reader for Fortran unformatted records."""

    def __init__(self, path):
        with open(path, 'rb') as handle:
            self._data = handle.read()
        self._offset = 0

    def record(self):
        """Return the next record's payload as raw bytes."""
        if self._offset + 4 > len(self._data):
            raise DatFormatError('end of file reached while reading a record')

        length = int(np.frombuffer(
            self._data, dtype='<i4', count=1, offset=self._offset)[0])
        start = self._offset + 4
        end = start + length

        trailer = int(np.frombuffer(
            self._data, dtype='<i4', count=1, offset=end)[0])
        if trailer != length:
            raise DatFormatError(
                f'record length markers disagree: {length} vs {trailer}; the '
                f'file is not sequential unformatted, or the record layout '
                f'has changed')

        self._offset = end + 4
        return self._data[start:end]

    def ints(self, count):
        """Read a record of ``count`` default-kind integers."""
        return np.frombuffer(self.record(), dtype='<i4', count=count)

    def int(self):
        """Read a record holding a single integer."""
        return int(self.ints(1)[0])

    def logical(self):
        """Read a record holding a single default-kind logical."""
        return bool(self.ints(1)[0])

    def doubles(self, count):
        """Read a record of ``count`` double precision reals."""
        return np.frombuffer(self.record(), dtype='<f8', count=count)

    def array(self, shape, dtype='<f8'):
        """
        Read a record holding an array.

        Fortran arrays are column-major, so the record is reshaped in Fortran
        order.
        """
        count = int(np.prod(shape))
        values = np.frombuffer(self.record(), dtype=dtype, count=count)
        return values.reshape(shape, order='F')


def read(path):
    """
    Read a BDD ``.dat`` file.

    Returns
    -------
    dict
        Keys mirror the Fortran variable names.
    """
    reader = FortranRecordReader(path)
    result = {}

    result['nmodes'] = nmodes = reader.int()
    result['nsta'] = nsta = reader.int()
    result['ncoo'] = ncoo = reader.int()
    result['natm'] = natm = reader.int()
    result['ngeom'] = ngeom = reader.int()
    result['order1'] = order1 = reader.int()
    result['ldipfit'] = ldipfit = reader.logical()

    result['xcoo0'] = reader.doubles(ncoo)
    result['atnum'] = reader.ints(natm)

    result['nmcoo'] = reader.array((ncoo, nmodes))
    result['coonm'] = reader.array((nmodes, ncoo))

    result['e0'] = reader.doubles(nsta)

    result['lreexpand'] = reader.logical()
    result['ireexpand_state'] = reader.int()
    result['e0_off'] = reader.array((nsta, nsta))
    result['qmin_re'] = reader.doubles(nmodes)

    result['freq'] = reader.doubles(nmodes)

    result['coeff1'] = reader.array((nmodes, nsta, nsta, order1))
    result['coeff2'] = reader.array((nmodes, nmodes, nsta, nsta))

    result['coeff1_mask'] = reader.array((nmodes, nsta, nsta, order1),
                                         dtype='<i4')
    result['coeff2_mask'] = reader.array((nmodes, nmodes, nsta, nsta),
                                         dtype='<i4')

    result['q0pot'] = reader.doubles(nsta)
    result['diabpot'] = reader.array((nsta, nsta, ngeom))
    result['qvec'] = reader.array((nmodes, ngeom))

    if ldipfit:
        result['dip0'] = reader.array((nsta, nsta, 3))
        result['dip1'] = reader.array((nmodes, nsta, nsta, 3))
        result['dip2'] = reader.array((nmodes, nmodes, nsta, nsta, 3))
        result['dip3'] = reader.array((nmodes, nsta, nsta, 3))
        result['dip4'] = reader.array((nmodes, nsta, nsta, 3))
        result['dip1_mask'] = reader.array((nmodes, nsta, nsta, 3), dtype='<i4')
        result['dip2_mask'] = reader.array((nmodes, nmodes, nsta, nsta, 3),
                                           dtype='<i4')
        result['dip3_mask'] = reader.array((nmodes, nsta, nsta, 3), dtype='<i4')
        result['dip4_mask'] = reader.array((nmodes, nsta, nsta, 3), dtype='<i4')
        result['diabdip'] = reader.array((nsta, nsta, 3, ngeom))

    return result
