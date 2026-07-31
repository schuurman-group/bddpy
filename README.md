# bddpy

Construction of vibronic coupling (KDC) Hamiltonians from diabatic potential
matrices obtained by block diagonalisation diabatisation.

bddpy is a pure-Python port of the [BDD](https://github.com/schuurman-group/BDD)
Fortran package. It has no compiled dependencies: NumPy, SciPy and h5py only.

It can be used in two ways:

- **Standalone**, reading the same `$keyword` input files as the original
  `kdc.x`, `displace.x`, `pltkdc.x` and `mergeop.x` programs.
- **As a library**, with diabatic potential data passed in directly as arrays.
  This is how [GRaCI](https://github.com/schuurman-group/graci) drives it.

## Status

Under active development. See `docs/port_plan.md` for the porting roadmap and
the current phase.

## Installation

    pip install -e .

## Standalone use

Four entry points, mirroring the Fortran executables:

    bdd-displace -f freq.out -c 1mode -s 0.5 -n 10   # generate the cuts
    bdd-kdc pyrazine.inp                             # fit the Hamiltonian
    bdd-pltkdc pyrazine.h5 -m 3                      # plot a cut
    bdd-mergeop a.h5 b.h5 -o merged                  # merge two models

`bdd-kdc` reads the same `$keyword` decks as the Fortran `kdc.x` and writes the
same operator files. Paths inside a deck are resolved relative to the deck, so
it can be run from any directory.

## Library use

```python
import bddpy

system = bddpy.System.from_hessian("freq.out")

config = bddpy.KdcConfig(
    order        = 4,
    q0_energies  = e0,        # (nsta,)      Hartree
    state_irreps = irreps,    # (nsta,)      bit-string irrep ids
)

data = bddpy.DiabaticData(
    qvec    = qvec,           # (nmodes, ngeom)
    diabpot = diabpot,        # (nsta, nsta, ngeom)  Hartree
)

model = bddpy.fit(system, config, data)
model.write_operator("pyrazine.op", fmt="mctdh")
```

## Symmetry

Irreducible representations of the eight supported abelian point groups (C1,
Ci, C2, Cs, C2h, C2v, D2, D2h) are represented internally as bit strings using
PySCF's `IRREP_ID_TABLE` convention, so that the direct product is a bitwise
XOR and the totally symmetric irrep is zero. A term is symmetry-allowed iff the
XOR of all participating irreps vanishes.

Point groups and normal-mode symmetries are detected automatically, but the
molecular orientation used is always reported explicitly and may be pinned,
since Mulliken labels are orientation-dependent.

## Numerical conventions

bddpy uses current CODATA conversion factors and IUPAC standard atomic weights,
with derived quantities computed from their definitions. It deliberately does
**not** reproduce the constants hard-coded in the Fortran BDD package, two of
which are wrong:

- The normal-coordinate scaling is written as a literal `15.4644`, where its
  own definition gives `15.4670` — so BDD's "dimensionless" normal coordinates
  are systematically stretched by 0.017%.
- Deuterium has two different masses depending on which lookup is used, with
  the frequency file format deciding which applies.

Results therefore differ from BDD's by order 1e-4 relative. Anyone needing
BDD's exact arithmetic should use BDD; the regression suite substitutes its
constants (from `tests/legacy_constants.py`) when comparing against Fortran
reference output.

All thresholds and tolerances are collected in `bddpy.tolerances` and can be
overridden globally or with a context manager.
