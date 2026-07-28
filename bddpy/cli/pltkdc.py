"""
``bdd-pltkdc``: plot fitted potentials against the ab initio data.

Mirrors the Fortran ``pltkdc.x`` and the f2py-backed script that shipped with
it, but evaluates the model in NumPy, so nothing needs compiling.
"""

import argparse
import sys

from bddpy import plot
from bddpy.cli.mergeop import _load
from bddpy.data import DiabaticData
from bddpy.io import store


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='bdd-pltkdc',
        description='Plot fitted vibronic potentials along a normal mode cut.')
    parser.add_argument('parameters', help='HDF5 parameter file')
    parser.add_argument('-m', '--mode', type=int, required=True,
                        help='mode to scan, one-based')
    parser.add_argument('-m2', '--mode2', type=int,
                        help='second mode, for a diagonal cut')
    parser.add_argument('-r', '--range', type=float, nargs=2,
                        default=(-7.0, 7.0), metavar=('LOW', 'HIGH'))
    parser.add_argument('-n', '--npoints', type=int, default=1000)
    parser.add_argument('--diabatic', action='store_true',
                        help='plot diabatic rather than adiabatic potentials')
    parser.add_argument('--coupling', type=int, nargs=2, metavar=('I', 'J'),
                        help='plot the diabatic coupling between two states')
    parser.add_argument('--no-points', action='store_true',
                        help='omit the ab initio data')
    parser.add_argument('-o', '--output', help='output file (default: show)')

    args = parser.parse_args(argv)

    model = _load(args.parameters)

    contents = store.load(args.parameters)
    data = None
    if not args.no_points and 'data' in contents:
        data = DiabaticData(qvec=contents['data']['qvec'],
                            diabpot=contents['data']['diabpot'])

    mode = args.mode - 1
    second = None if args.mode2 is None else args.mode2 - 1

    if args.coupling:
        axis = plot.plot_coupling(model, args.coupling[0] - 1,
                                  args.coupling[1] - 1, mode,
                                  span=tuple(args.range), npoints=args.npoints)
    else:
        axis = plot.plot_cut(
            model, mode, second, data=data,
            representation='diabatic' if args.diabatic else 'adiabatic',
            span=tuple(args.range), npoints=args.npoints)

    if args.output:
        plot.save(axis, args.output)
        print(f'wrote {args.output}')
    else:
        import matplotlib.pyplot as plt
        plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
