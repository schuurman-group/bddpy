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


def _save_model(group, model):
    group.create_dataset('energies', data=model.energies)
    group.create_dataset('frequencies', data=model.frequencies)
    group.create_dataset('coeff1', data=model.coeff1)
    group.create_dataset('coeff2', data=model.coeff2)
    group.create_dataset('energies_off', data=model.energies_off)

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
        group.create_dataset('coeff1_fitted', data=model.coeff1_fitted)
        group.create_dataset('coeff2_fitted', data=model.coeff2_fitted)
        group['coeff1_fitted'].attrs['note'] = (
            'as fitted, including coefficients that symmetry forbids; the '
            'model uses coeff1, in which those are zero')

    if model.masks is not None:
        masks = group.create_group('masks')
        masks.create_dataset('coeff1', data=model.masks.coeff1)
        masks.create_dataset('coeff2', data=model.masks.coeff2)
        masks.create_dataset('cut', data=model.masks.cut)
        masks.attrs['note'] = 'True where a coefficient is allowed by symmetry'

    if model.rmsd_1mode:
        modes = sorted(model.rmsd_1mode)
        group.create_dataset('rmsd_1mode_modes',
                             data=np.array(modes, dtype=int))
        group.create_dataset('rmsd_1mode',
                             data=np.array([model.rmsd_1mode[m]
                                            for m in modes]))

    if model.rmsd_2mode:
        pairs = sorted(model.rmsd_2mode)
        group.create_dataset('rmsd_2mode_pairs',
                             data=np.array(pairs, dtype=int))
        group.create_dataset('rmsd_2mode',
                             data=np.array([model.rmsd_2mode[p]
                                            for p in pairs]))


def _save_system(group, system):
    group.create_dataset('numbers', data=system.numbers)
    group.create_dataset('coords', data=system.coords)
    group.create_dataset('masses', data=system.masses)
    group.create_dataset('frequencies', data=system.frequencies)
    group.create_dataset('modes', data=system.modes)
    group.create_dataset('nmcoo', data=system.nmcoo)
    group.create_dataset('coonm', data=system.coonm)
    group.create_dataset('labels',
                         data=np.array(system.labels, dtype='S4'))

    group['coords'].attrs['units'] = 'Bohr'
    group['masses'].attrs['units'] = 'u'
    group['frequencies'].attrs['units'] = 'eV'
    group['coonm'].attrs['convention'] = 'Q = coonm @ (x - x0), x in Angstrom'

    if system.frame is not None:
        group.attrs['point_group'] = system.frame.group
        group.attrs['detected_point_group'] = system.frame.detected_group
        group.attrs['frame_source'] = system.frame.source
        group.create_dataset('frame_axes', data=system.frame.axes)
        group.create_dataset('frame_origin', data=system.frame.origin)
        group['frame_axes'].attrs['note'] = (
            'rows are the x, y and z basis vectors of the symmetry frame in '
            'the input frame; irrep labels are defined relative to these')

    if system.mode_irreps is not None:
        group.create_dataset('mode_irreps', data=system.mode_irreps)
        group['mode_irreps'].attrs['encoding'] = (
            'bit-string irrep ids, PySCF IRREP_ID_TABLE convention; the direct '
            'product is a bitwise XOR')


def _save_data(group, data):
    group.create_dataset('qvec', data=data.qvec)
    group.create_dataset('diabpot', data=data.diabpot)
    group['diabpot'].attrs['units'] = 'Hartree'
    group['qvec'].attrs['units'] = 'dimensionless normal coordinates'

    if data.has_dipoles:
        group.create_dataset('diabdip', data=data.diabdip)
        group['diabdip'].attrs['units'] = 'atomic units'

    if data.origin:
        group.create_dataset('origin',
                             data=np.array(data.origin, dtype='S128'))


def _save_config(group, config):
    group.attrs['order'] = config.order
    group.attrs['operator_format'] = config.operator_format
    group.attrs['blockdiag_algorithm'] = config.blockdiag_algorithm
    group.create_dataset('q0_energies', data=config.q0_energies)
    group['q0_energies'].attrs['units'] = 'Hartree'

    if config.point_group:
        group.attrs['requested_point_group'] = config.point_group
    if config.state_irreps is not None:
        group.create_dataset('state_irreps', data=config.state_irreps)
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
