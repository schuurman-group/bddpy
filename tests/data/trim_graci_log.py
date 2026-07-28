#!/usr/bin/env python3
"""
Trim a GRaCI output file down to the blocks BDDpy's reader consumes.

A full GRaCI log is around a megabyte, most of which is CI output that the
diabatic potential reader never looks at. This keeps only the banner, the
section headers, the Cartesian geometries and the diabatic potential matrices,
preserving every retained line byte-for-byte so that the trimmed file exercises
the parser exactly as the original does.

Usage::

    ./trim_graci_log.py <natm> <nsta> <input.log> <output.log>

The trimmed files under ``ch3/output`` were produced this way. Regenerate them
from a full calculation if the GRaCI output format changes.
"""

import sys


BANNER = 'GRaCI'
SECTION = 'DFT/MRCI(2) computation'
GEOMETRY = 'Cartesian Coordinates'
DIABPOT = 'Diabatic potential matrix elements'


def trim(lines, natm, nsta):
    """Return only the lines the reader needs, in their original order."""
    kept = []
    index = 0
    seen_banner = False

    while index < len(lines):
        line = lines[index]

        if not seen_banner and BANNER in line:
            kept.append(line)
            seen_banner = True
            index += 1
            continue

        if SECTION in line:
            kept.append(line)
            index += 1
            continue

        if GEOMETRY in line:
            # header, underline, then one line per atom
            kept.extend(lines[index:index + 2 + natm])
            index += 2 + natm
            continue

        if DIABPOT in line:
            # header, rule, block label, rule, then the upper triangle
            count = 4 + nsta * (nsta + 1) // 2
            kept.extend(lines[index:index + count])
            index += count
            continue

        index += 1

    return kept


def main(argv):
    if len(argv) != 5:
        print(__doc__)
        return 1

    natm, nsta = int(argv[1]), int(argv[2])
    with open(argv[3], errors='replace') as handle:
        lines = handle.read().splitlines()

    kept = trim(lines, natm, nsta)
    with open(argv[4], 'w') as handle:
        handle.write('\n'.join(kept) + '\n')

    print(f'{argv[3]}: {len(lines)} -> {len(kept)} lines')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
