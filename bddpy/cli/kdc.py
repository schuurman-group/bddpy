"""
``bdd-kdc``: fit a vibronic coupling Hamiltonian from an input deck.

Mirrors the Fortran ``kdc.x``, reading the same ``$keyword`` input files and
writing the same operator file, alongside a log and an HDF5 parameter file.
"""

import argparse
import os
import sys

from bddpy import fit, transform
from bddpy.config import ConfigError
from bddpy.io import graci_output, inputfile, logfile, store
from bddpy.operators import write as write_operator
from bddpy.system import System


def build(config, base):
    """Run a fit described by a configuration. Returns the model and data."""
    system = System.from_hessian(
        config.freqfile,
        point_group=config.point_group or None,
        axes=config.axes,
        symmetry=True)

    data = graci_output.read_many(
        config.bdfiles, system, config.nsta,
        label_stem=config.label_stem, removed=config.removed_points)

    model = fit(system, config, data)
    return system, data, model


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='bdd-kdc',
        description='Fit a vibronic coupling Hamiltonian to ab initio '
                    'diabatic potentials.')
    parser.add_argument('input', help='input file; .inp is appended if needed')
    parser.add_argument('-o', '--output', metavar='STEM',
                        help='output file stem (default: the input stem)')
    parser.add_argument('--solver', choices=('lstsq', 'normal_equations'),
                        default='lstsq',
                        help='least-squares method for the one-mode fits')

    args = parser.parse_args(argv)

    try:
        config = inputfile.read(args.input)
        config.validate(standalone=True)
    except (inputfile.InputFileError, ConfigError) as error:
        parser.exit(1, f'bdd-kdc: {error}\n')

    stem = args.output or os.path.splitext(config.source)[0]

    try:
        system, data, model = build(config, stem)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f'bdd-kdc: {error}\n')

    suffix = '.op' if config.operator_format == 'mctdh' else '.sop'
    write_operator(model, stem + suffix, fmt=config.operator_format,
                   states=config.operator_states)
    logfile.write(model, stem + '.log', data=data)
    store.save(stem + '.h5', model, data=data)

    if config.cartgrad:
        transform.write_cartesian_gradients(model, system)

    print(f'operator file : {stem + suffix}')
    print(f'log           : {stem}.log')
    print(f'parameters    : {stem}.h5')
    print(f'fit RMSD      : {model.rmsd:.4e} eV')
    return 0


if __name__ == '__main__':
    sys.exit(main())
