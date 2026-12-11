"""
HDF5 storage for a fitted model and its ab initio data.

Replaces BDD's binary ``.dat`` file, which was a bare sequence of Fortran
unformatted records: readable only by code that already knew the exact order
and shape of every array, and silently misread by anything compiled with a
different integer kind or record marker convention.

The HDF5 layout is self-describing, so a file can be inspected with ``h5dump``
or ``h5py`` without reference to the code that wrote it, and it carries the
symmetry information and the constant set that BDD's format had no room for.
"""

import numpy as np

from bddpy import constants


#: Bumped when the layout changes incompatibly.
FORMAT_VERSION = 1


def save(path, model, data=None, system=None, config=None):
    """
    Write a model, and optionally the data it was fitted to, to an HDF5 file.

    Parameters
    ----------
    path : str
    model : bddpy.model.VibronicModel
    data : bddpy.data.DiabaticData, optional
    system : bddpy.system.System, optional
        Defaults to the one carried by the model.
    config : bddpy.config.KdcConfig, optional
        Defaults to the one carried by the model.
    """
    import h5py

    system = system if system is not None else model.system
    config = config if config is not None else model.config

    with h5py.File(path, 'w') as handle:
        handle.attrs['format'] = 'bddpy'
        handle.attrs['format_version'] = FORMAT_VERSION
        handle.attrs['constants'] = constants.active.name

        _save_model(handle.create_group('model'), model)

        if system is not None:
            _save_system(handle.create_group('system'), system)
        if data is not None:
            _save_data(handle.create_group('data'), data)
        if config is not None:
            _save_config(handle.create_group('config'), config)


# Arrays this large are worth chunking and deflating; below it the chunk
# overhead costs more than the compression saves.
_COMPRESS_ABOVE = 4096


def _dataset(group, name, data, **kwargs):
    """create_dataset, deflating anything big enough to be worth it.

    The bilinear arrays go as nmodes**2 * nsta**2 and are all zero whenever the
    expansion has no two-mode terms, which on a 72-mode 23-state chain is 44 MB
    of a 58 MB file. h5py decompresses transparently, so nothing that reads
    these files needs to know.
    """
    array = np.asarray(data)
    if array.size >= _COMPRESS_ABOVE and 'compression' not in kwargs:
        kwargs['compression'] = 'gzip'
        kwargs['compression_opts'] = 4
        kwargs['shuffle'] = True
    return group.create_dataset(name, data=data, **kwargs)


def _save_model(group, model):
    _dataset(group, 'energies', model.energies)
    _dataset(group, 'frequencies', model.frequencies)
    _dataset(group, 'coeff1', model.coeff1)
    _dataset(group, 'coeff2', model.coeff2)
    _dataset(group, 'energies_off', model.energies_off)

    group['energies'].attrs['units'] = 'eV'
    group['frequencies'].attrs['units'] = 'eV'
    group['coeff1'].attrs['units'] = 'eV'
    group['coeff1'].attrs['convention'] = (
        'coeff1[m, i, j, n-1] holds n! times the polynomial coefficient of '
        'Q_m**n in W_ij; the diagonal n=2 entry has the harmonic baseline '
        'omega_m subtracted')
    group['coeff2'].attrs['units'] = 'eV'

    group.attrs['rmsd'] = model.rmsd
    group.attrs['rmsd_units'] = 'eV'

    # The raw fit, before symmetry-forbidden coefficients were zeroed.
    if getattr(model, 'coeff1_fitted', None) is not None:
        _dataset(group, 'coeff1_fitted', model.coeff1_fitted)
        _dataset(group, 'coeff2_fitted', model.coeff2_fitted)
        group['coeff1_fitted'].attrs['note'] = (
            'as fitted, including coefficients that symmetry forbids; the '
            'model uses coeff1, in which those are zero')

    if model.masks is not None:
        masks = group.create_group('masks')
        _dataset(masks, 'coeff1', model.masks.coeff1)
        _dataset(masks, 'coeff2', model.masks.coeff2)
        _dataset(masks, 'cut', model.masks.cut)
        masks.attrs['note'] = 'True where a coefficient is allowed by symmetry'

    if model.rmsd_1mode:
        modes = sorted(model.rmsd_1mode)
        _dataset(group, 'rmsd_1mode_modes', np.array(modes, dtype=int))
        _dataset(group, 'rmsd_1mode', np.array([model.rmsd_1mode[m]
                                            for m in modes]))

    if model.rmsd_2mode:
        pairs = sorted(model.rmsd_2mode)
        _dataset(group, 'rmsd_2mode_pairs', np.array(pairs, dtype=int))
        _dataset(group, 'rmsd_2mode', np.array([model.rmsd_2mode[p]
                                            for p in pairs]))


def _save_system(group, system):
    _dataset(group, 'numbers', system.numbers)
    _dataset(group, 'coords', system.coords)
    _dataset(group, 'masses', system.masses)
    _dataset(group, 'frequencies', system.frequencies)
    _dataset(group, 'modes', system.modes)
    _dataset(group, 'nmcoo', system.nmcoo)
    _dataset(group, 'coonm', system.coonm)
    _dataset(group, 'labels', np.array(system.labels, dtype='S4'))

    group['coords'].attrs['units'] = 'Bohr'
    group['masses'].attrs['units'] = 'u'
    group['frequencies'].attrs['units'] = 'eV'
    group['coonm'].attrs['convention'] = 'Q = coonm @ (x - x0), x in Angstrom'

    if system.frame is not None:
        group.attrs['point_group'] = system.frame.group
        group.attrs['detected_point_group'] = system.frame.detected_group
        group.attrs['frame_source'] = system.frame.source
        _dataset(group, 'frame_axes', system.frame.axes)
        _dataset(group, 'frame_origin', system.frame.origin)
        group['frame_axes'].attrs['note'] = (
            'rows are the x, y and z basis vectors of the symmetry frame in '
            'the input frame; irrep labels are defined relative to these')

    if system.mode_irreps is not None:
        _dataset(group, 'mode_irreps', system.mode_irreps)
        group['mode_irreps'].attrs['encoding'] = (
            'bit-string irrep ids, PySCF IRREP_ID_TABLE convention; the direct '
            'product is a bitwise XOR')


def _save_data(group, data):
    _dataset(group, 'qvec', data.qvec)
    _dataset(group, 'diabpot', data.diabpot)
    group['diabpot'].attrs['units'] = 'Hartree'
    group['qvec'].attrs['units'] = 'dimensionless normal coordinates'

    if data.has_dipoles:
        _dataset(group, 'diabdip', data.diabdip)
        group['diabdip'].attrs['units'] = 'atomic units'

    if data.origin:
        _dataset(group, 'origin', np.array(data.origin, dtype='S128'))


def _save_config(group, config):
    group.attrs['order'] = config.order
    group.attrs['operator_format'] = config.operator_format
    group.attrs['blockdiag_algorithm'] = config.blockdiag_algorithm
    _dataset(group, 'q0_energies', config.q0_energies)
    group['q0_energies'].attrs['units'] = 'Hartree'

    if config.point_group:
        group.attrs['requested_point_group'] = config.point_group
    if config.state_irreps is not None:
        _dataset(group, 'state_irreps', config.state_irreps)
    if config.weight is not None:
        group.attrs['weight'] = config.weight


def load(path):
    """
    Read back a file written by :func:`save`.

    Returns
    -------
    dict
        Nested dictionaries mirroring the file's groups, with attributes under
        the key ``'attrs'``.
    """
    import h5py

    def walk(node):
        result = {'attrs': dict(node.attrs)}
        for name, item in node.items():
            if isinstance(item, h5py.Group):
                result[name] = walk(item)
            else:
                value = item[()]
                result[name] = value
        return result

    with h5py.File(path, 'r') as handle:
        if handle.attrs.get('format') != 'bddpy':
            raise ValueError(f'{path} is not a BDDpy parameter file')
        return walk(handle)
