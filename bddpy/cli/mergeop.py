"""
``bdd-mergeop``: merge two fitted Hamiltonians into one.

Mirrors the Fortran ``mergeop.x``, but reads HDF5 parameter files rather than
Fortran unformatted ones.
"""

import argparse
import sys

import numpy as np

from bddpy.merge import merge
from bddpy.model import VibronicModel
from bddpy.io import store
from bddpy.operators import write as write_operator


def _load(path):
    """Rebuild a model from an HDF5 parameter file."""
    contents = store.load(path)
    block = contents['model']

    model = VibronicModel(
        energies=block['energies'],
        frequencies=block['frequencies'],
        coeff1=block['coeff1'],
        coeff2=block['coeff2'],
        energies_off=block['energies_off'],
    )

    if 'masks' in block:
        from bddpy.fitting.masks import SymmetryMasks
        model.masks = SymmetryMasks(coeff1=block['masks']['coeff1'],
                                    coeff2=block['masks']['coeff2'],
                                    cut=block['masks']['cut'])
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='bdd-mergeop',
        description='Merge two vibronic coupling Hamiltonians fitted over the '
                    'same normal modes into one with no coupling between '
                    'their state sets.')
    parser.add_argument('first', help='first HDF5 parameter file')
    parser.add_argument('second', help='second HDF5 parameter file')
    parser.add_argument('-o', '--output', default='merged',
                        help='output stem (default: merged)')
    parser.add_argument('--format', dest='fmt', default='mctdh',
                        choices=('mctdh', 'multiqd'))

    args = parser.parse_args(argv)

    if args.first == args.second:
        parser.exit(1, 'bdd-mergeop: the two parameter files are the same\n')

    try:
        model = merge(_load(args.first), _load(args.second))
    except ValueError as error:
        parser.exit(1, f'bdd-mergeop: {error}\n')

    suffix = '.op' if args.fmt == 'mctdh' else '.sop'
    write_operator(model, args.output + suffix, fmt=args.fmt)

    print(f'merged {model.nsta} states over {model.nmodes} modes')
    print(f'operator file: {args.output + suffix}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
