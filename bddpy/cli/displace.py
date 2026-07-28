"""
``bdd-displace``: generate the displaced geometries a fit needs.

Mirrors the Fortran ``displace.x``.
"""

import argparse
import sys

from bddpy import displace as _displace
from bddpy.fitting import masks as _masks
from bddpy.io import inputfile
from bddpy.symmetry import classify
from bddpy.system import System


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='bdd-displace',
        description='Generate displaced geometries along normal modes.')
    parser.add_argument('input', nargs='?',
                        help='a kdc-style input file supplying $freqfile')
    parser.add_argument('-f', '--freqfile',
                        help='frequency file, instead of an input file')
    parser.add_argument('-c', '--cut', default='1mode',
                        choices=sorted(set(_displace.SCHEMES)),
                        help='cut scheme (default: 1mode)')
    parser.add_argument('-s', '--step', type=float, default=0.5,
                        help='step size in dimensionless normal coordinates')
    parser.add_argument('-n', '--npoints', type=int, default=10,
                        help='points per direction')
    parser.add_argument('-d', '--directory', default='geoms',
                        help='output directory (default: geoms)')

    args = parser.parse_args(argv)

    freqfile, config = args.freqfile, None
    if args.input:
        config = inputfile.read(args.input)
        freqfile = freqfile or config.freqfile
    if not freqfile:
        parser.exit(1, 'bdd-displace: no frequency file given\n')

    system = System.from_hessian(
        freqfile,
        point_group=(config.point_group or None) if config else None)

    masks = None
    if args.cut != '1mode' and config is not None and config.state_labels:
        irreps = classify.state_irreps(system.frame.group, config.state_labels)
        masks = _masks.build(irreps, system.mode_irreps, 2)

    cuts = _displace.generate(system, args.cut, step=args.step,
                              npoints=args.npoints, masks=masks)
    written = _displace.write_all(cuts, system, args.directory)

    print(_displace.describe(cuts, system))
    print(f'wrote {len(written)} files to {args.directory}/')
    return 0


if __name__ == '__main__':
    sys.exit(main())
