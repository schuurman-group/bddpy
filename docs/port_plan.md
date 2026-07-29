# BDDpy — Port Plan

Port of the BDD Fortran package to a standalone pure-Python library, plus
integration into GRaCI so that diabatic state construction and KDC Hamiltonian
production are handled internally.

## 1. Agreed scope

**BDDpy**: new standalone repository, pure Python (NumPy + SciPy + h5py). No
compiled dependencies, no f2py, no Fortran.

| Ported | Retired |
|---|---|
| `kdc` (fit, block diag, re-expansion, transformation, operator writers) | `blockdiag/` |
| `ioqc` (Hessian/frequency parsers) | `multi/` (77 files, biorthogonal MO tooling) |
| `symmetry` (→ bit-string irreps) | `wfoverlaps`, `detparsing`, `mooverlaps`, `pacher`, `tamura` |
| `potfuncs`, `opt/geomopt` (→ SciPy) | `scripts/runchain.py` |
| `displace`, `pltkdc`, `mergeop` | `python/bdd_potlib.f90` + `build_potlib.sh` (f2py path) |
| `utilities`, `iomodules` | |

The retired block is superseded by GRaCI's `graci/interfaces/overlap/bdd.py`
plus `liboverlap`, which already compute P-BDD ADT matrices from wavefunction
overlaps.

**Dual interface**: the existing `$keyword` input-file format keeps working
unchanged for standalone use; a Python API accepts the same information as
objects and arrays.

**Sequencing**: standalone port validated against `kdc.x` first, with the API
designed in from the start. GRaCI integration second.

---

## 2. Package layout

```
bddpy/
├── pyproject.toml
├── README.md
├── bddpy/
│   ├── __init__.py           # public API re-exports
│   ├── symmetry/
│   │   ├── irreps.py         # bit-string irrep tables, XOR products
│   │   ├── detect.py         # point-group detection, standard orientation
│   │   └── classify.py       # normal-mode + state symmetry assignment
│   ├── system.py             # System: geometry, masses, normal modes, freqs
│   ├── hessian/
│   │   ├── __init__.py       # format dispatch (was ioqc/freqtype)
│   │   ├── gaussian.py
│   │   ├── cfour.py          # FCM
│   │   ├── turbomole.py      # aoforce
│   │   ├── orca.py           # .hess
│   │   └── hessfile.py       # generic
│   ├── model.py              # VibronicModel: parameters + evaluation
│   ├── fit/
│   │   ├── indices.py        # point → (mode | mode pair) assignment
│   │   ├── onemode.py        # 1-mode Taylor fits
│   │   ├── twomode.py        # bilinear fits
│   │   └── normaleq.py       # normal-equations solver, SVD pseudo-inverse
│   ├── transform.py          # shifts, constant unitary U, block diagonalisation
│   ├── reexpand.py           # Taylor re-expansion about Qmin
│   ├── analysis.py           # effective freqs, weighted params, mode ranking
│   ├── displace.py           # cut generation (1D, diag-2D)
│   ├── operators/
│   │   ├── mctdh.py          # .op writer
│   │   ├── multiqd.py        # .sop writer
│   │   └── merge.py          # was mergeop
│   ├── io/
│   │   ├── inputfile.py      # $keyword parser (back-compat)
│   │   ├── logfile.py        # .log writer
│   │   ├── store.py          # HDF5 (replaces Fortran unformatted .dat)
│   │   └── graci_output.py   # legacy GRaCI text-output parser
│   ├── plot.py               # was pltkdc
│   └── cli/
│       ├── kdc.py
│       ├── displace.py
│       ├── pltkdc.py
│       └── mergeop.py
└── tests/
    ├── regression/           # reference cases vs. Fortran kdc.x
    └── unit/
```

---

## 3. Symmetry layer (bit strings)

### 3.1 Representation

An irrep is an `n`-bit unsigned integer, adopting **PySCF's `IRREP_ID_TABLE`
convention verbatim** (`pyscf/symm/param.py:49`, commented "bin for XOR"):

```
D2h  Ag 000  B1g 001  B2g 010  B3g 011  Au 100  B1u 101  B2u 110  B3u 111
C2v  A1  00  A2   01  B1   10  B2   11
C2h  Ag  00  Bg   01  Au   10  Bu   11
D2   A   00  B1   01  B2   10  B3   11
Cs   A'   0  A"    1
Ci   Ag   0  Au    1
C2   A    0  B     1
C1   A    0
```

BDDpy owns its own copy of this table (~40 lines) so that standalone use needs
nothing beyond NumPy/SciPy. A test asserts agreement with PySCF's table
whenever PySCF is importable, so the two cannot silently diverge.

The eight groups are exactly BDD's supported set and exactly PySCF's abelian
set, so there is no conversion at the GRaCI boundary.

### 3.2 Operations

```python
product(a, b)          -> a ^ b
totally_symmetric      -> 0
is_allowed(*irreps)    -> reduce(xor, irreps) == 0
```

Every irrep of an abelian group is its own inverse (Γ⊗Γ = Γ_TS), so an even
power of a mode contributes nothing to a direct product and an odd power
contributes its irrep exactly once. The coefficient of `W_ij` multiplying the
monomial `∏_m Q_m^{a_m}` is symmetry-allowed iff

```
Γ_i ^ Γ_j ^ XOR{ Γ_m : a_m odd }  ==  0
```

For the dipole expansion, XOR in the irrep of the Cartesian component too.

### 3.3 What this replaces

| Fortran | Lines | Replacement |
|---|---|---|
| `getcharacters` (symmetry.f90:358-620) | ~260 | static table + label→id dict |
| `integralsym` (symmetry.f90:261-349) | ~90 | one XOR-reduce, ~5 lines |
| `cleanirreps` (symmetry.f90:624-686) | ~60 | small label canonicalisation dict |
| `create_mask` (symmetry.f90:50-257) | ~210 | vectorised `np.bitwise_xor.reduce` |
| `getnpar` (symmetry.f90:715-863) | ~150 | `mask.sum()` |
| `get_cutmask` (symmetry.f90:867-901) | ~35 | bitmask over mode pairs |

Roughly 900 lines of Fortran → well under 150 lines of Python. Masks
(`coeff1_mask`, `coeff2_mask`, `dip1_mask`…`dip4_mask`, `cut_mask`) become
NumPy boolean arrays built by broadcasting XOR over integer irrep arrays,
rather than nested loops.

`$blockdiag` block membership and 2D-cut selection also become bitmask
operations.

### 3.4 Mode and state symmetry assignment

Classification falls out of the same machinery and needs no separate
representation:

1. Detect the point group from the reference geometry; reduce to the largest
   abelian subgroup if non-abelian.
2. Apply each operation in `OPERATOR_TABLE[group]` to the mass-weighted normal
   mode vector.
3. Read off the ±1 character row.
4. Match against `CHARACTER_TABLE[group]` — the row index **is** the bit string.

Identical procedure for electronic states when symmetry labels are supplied;
when embedded in GRaCI, state irreps come directly from the PySCF molecule
object (`mol_obj.irrep_name` / `orbsym`) and are already in this encoding.

### 3.5 Orientation safety

Mulliken labels are orientation-dependent (C2v `B1`/`B2` swap between the xz
and yz planes) and PySCF reorients molecules into its own standard frame.
Auto-classification therefore creates a new failure mode: mode irreps in
BDDpy's detected frame mixed with state irreps from a `$state_sym` block
written against a differently-oriented calculation. The XOR test would run
cleanly and silently produce the wrong set of allowed coefficients.

Per the agreed design — consistent with PySCF where possible, explicit where
it matters:

- BDDpy **always** logs the point group, the standard orientation it placed
  the molecule in, the axis assignment, and the resulting mode irreps.
- The orientation is **explicitly stated** in the API and in the input file
  (`$orientation` / `axes=` keyword), not merely inferred. Auto-detection
  fills it in and reports it; the user can pin it.
- Any user-supplied `$state_sym` is cross-checked against the detected frame
  where determinable, and a mismatch is an error, not a warning.
- Embedded in GRaCI this is safe by construction (modes and states resolve
  against the same PySCF molecule object), but the same logging applies.

### 3.6 Consequence

Bit-string irreps hard-code the abelian assumption (XOR is the direct product
only for (Z/2)^n). Non-abelian support would be a rewrite of this layer, not
an extension. Agreed as "later if ever" — Jahn-Teller systems would change the
Hamiltonian forms anyway.

---

## 4. Model definition

The fitted model, matching `potfuncs/potfuncs.f90:112` (`pot`):

```
W_ij(Q) = δ_ij [ E_i + Σ_m ½ ω_m Q_m² ]
        + E_off,ij
        + Σ_n Σ_m (1/n!) · c1[m,i,j,n] · Q_m^n
        + ½ Σ_{m1,m2} c2[m1,m2,i,j] · Q_m1 Q_m2
```

with `E` in eV, `ω` in eV, `Q` dimensionless.

Storage convention: `c1[m,i,j,n]` holds `n!` × the polynomial coefficient
(`pot` divides by `n!`), and the diagonal `n=2` entry has the harmonic
baseline `ω_m` subtracted (`nmeqmod.f90:51`).

---

## 5. Module-by-module mapping

### 5.1 `ioqc` → `bddpy.hessian` + `bddpy.system`

Format detection (`freqtype`, `isg98`/`iscfour`/`ishessian`/`isaoforce`/
`isorcahess`) becomes a dispatch over small per-format sniffers. Each parser
returns a common `HessianData` record: atom labels, atomic numbers, Cartesian
reference geometry, masses, frequencies, normal-mode vectors.

`getdim`, `getxcoo0`, `getnmodes`, `getmodes`, `nm2xmat` fold into a `System`
class holding `nmcoo` / `coonm` (the mass- and frequency-weighted normal mode
transformation matrices).

All five formats retained: Gaussian, CFOUR (`FCM`), Turbomole (`aoforce`),
ORCA (`.hess`), generic Hessian.

### 5.2 `symmetry` → `bddpy.symmetry`

As section 3.

### 5.3 `kdc` input handling → `bddpy.io.inputfile`

`rdinpfile_kdc` (kdc.f90:309-800, ~490 lines of hand-rolled keyword parsing)
and `parsemod.rdinp` become a single tokenising parser producing a
`KdcConfig` dataclass. Every current keyword retained:

`$freqfile $point_group $q0_ener $state_sym $bdfiles $order $opfile
$opstates $weight $shifts $transformation $reexpand $blockdiag
$blockdiag_algorithm $cartgrad $dip_sym $q0_dipole`

plus set-file handling with per-file `rm` point exclusion
(`rdfilenames_setfile`).

The `KdcConfig` dataclass **is** the Python API surface — the input file
parser is one of several ways to construct it. This is what keeps standalone
and embedded use from diverging.

### 5.4 Data ingestion

Three population routes onto the same internal arrays (`diabpot[nsta,nsta,ngeom]`,
`qvec[nmodes,ngeom]`, optionally `diabdip[nsta,nsta,3,ngeom]`):

1. **Python objects** (GRaCI, primary) — arrays passed directly.
2. **Legacy GRaCI text output** (`parse_gracifiles`, kdc.f90:1155-1440) —
   retained in `bddpy.io.graci_output` so existing output files still work.
3. **Legacy blockdiag log files** (`parse_bdfiles`) — retained for old data.

### 5.5 Fitting → `bddpy.fit`

- `get_indices_1mode` / `get_indices_2modes` → point classification by
  "exactly one (or two) |Q_m| > 1e-4".
- `nmeq1d` → weighted normal-equations solve (see §6 for fidelity traps).
- `fit_1mode_terms_potential` / `_dipole`, `fit_2mode_terms_potential` /
  `_dipole` → vectorised over (mode, state pair).
- `fill_coeffs1d_*` / `fill_coeffs2d_*` → the `n!` and dipole scaling
  conventions.
- `calc_rmsd`, `rmsd_2mode` → fit diagnostics.

The per-(mode, state-pair) loops build independent small design matrices; these
can be batched into a single stacked solve, but the first implementation should
mirror the Fortran loop structure so discrepancies are localisable. Optimise
after validation.

### 5.6 `transform.f90` → `bddpy.transform`

- `shift` — zeroth-order shifts.
- `transform_diabpot` — constant unitary U with orthogonality check; must
  also transform the Q0 matrix and dipoles consistently and populate
  `q0pot_off`.
- `blockdiag`, `block_diag_trans`, `block_diag_trans_svd` — Cederbaum-
  Schirmer-Meyer block diagonalisation, both `svd` and `invsqrt` algorithms.
  `sqrt_matrix` / `invsqrt_matrix` → `scipy.linalg.sqrtm` / eigendecomposition.

### 5.7 `reexpand.f90` + `opt/geomopt.f90` → `bddpy.reexpand`

- `optimise` (BFGS with Hellmann-Feynman analytic gradient, custom line
  search) → `scipy.optimize.minimize(method='BFGS', jac=...)`.
- `taylor_shift_diag` / `taylor_shift_offdiag` — exact analytical change of
  expansion centre, including the harmonic fold-in/fold-out at order 2
  (reexpand.f90:205, 231).
- `reexpand_diagnostics`, `write_reexpand_log`, `reexpand_qmin.xyz`.

The custom line search tolerates near-converged `dsyev` noise (`|grad| < 100 ×
tol_g` treated as converged on Armijo failure). SciPy's BFGS will not
reproduce this behaviour exactly, so `Qmin` will differ slightly — see §6.

### 5.8 `parinfo.f90` → `bddpy.analysis`

`effective_freqs`, `weighted_pars`, `rank_modes` — straightforward
translation, feeds the log file.

### 5.9 `opermod.f90` → `bddpy.operators`

`wroper_mctdh` (720 lines) and `wroper_multiqd` (295 lines) become template-
driven writers. `get_nzpar` (parameter counting under the 5e-4 eV threshold)
becomes a mask reduction. Both formats retained; `.op` and `.sop` output must
be **byte-identical** to the Fortran where the numbers agree — this is the
strongest single regression signal available, so it is worth the formatting
fidelity.

### 5.10 `potfuncs.f90` → `bddpy.model`

`pot`, `adiabaticpot`, `diabaticpot`, `adtmatrix`, `adiabaticgrad`,
`dpot_dq`, `diabdip` become methods on `VibronicModel`, vectorised over grids
of `Q` so `plot.py` needs no loop.

### 5.11 `displace.f90` → `bddpy.displace`

Cut generation for `1mode` / `2mode` / `2mode_ondiag`, with the 2D cuts
selected by the symmetry cut-mask and each normal coordinate displaced by
`step/√2` on the diagonal. Writes `geoms/q<n>r.xyz` etc. for standalone use;
returns coordinate arrays directly for the GRaCI path.

### 5.12 `pltkdc.f90` / `python/pltkdc.py` → `bddpy.plot`

Pure Python via `VibronicModel`, dropping the f2py `bdd_potlib` shim entirely.
Existing CLI options preserved.

### 5.13 `.dat` → `bddpy.io.store`

HDF5 replacing Fortran unformatted records: system data, normal modes, the
full parameter set, and the ab initio reference points. Self-describing, and
GRaCI already depends on h5py.

---

## 6. Numerical fidelity — specific traps

These were found by reading the source and each will silently change results
if translated naively.

1. **`invert_matrix` uses an absolute SVD cutoff** of `1e-10` on the singular
   values (`utils.f90:370-400`), not a relative one. `np.linalg.pinv` defaults
   to a *relative* `rcond × σ_max`. Must use the absolute threshold, and must
   set the "pseudoinverse was used" warning flag on the same condition.

2. **Physical constants are hardcoded at low precision**: `ang2bohr =
   1.88972612`, `eh2ev = 27.2113845`, `invcm2ev = 1.23985e-4`, `mu2me =
   1822.888486` (`include/constants.f90`). Using `scipy.constants` shifts
   results at ~1e-8. Reuse the BDD values exactly for validation; revisit
   afterwards as a deliberate, separately-validated change.

3. **Atomic masses are hardcoded for H, D, C, N, O, Mg, S only**
   (`num2mass`/`lbl2mass`, ioqc.f90:977-1060) and abort otherwise. Keep the
   identical table for validation — changing masses changes the normal modes
   and therefore everything downstream. Extending the table is a good
   follow-up but must be a separate, flagged change.

4. **Fit units**: 1-mode and 2-mode fits are performed in Hartree, then
   `coeff1`/`coeff2` are multiplied by `eh2ev`, and only then is `ω_m` (eV)
   subtracted from the diagonal order-2 coefficient (`nmeqmod.f90:39-52`).
   Order matters.

5. **Coefficient storage conventions differ between potential and dipole**:
   potential `c1[...,n] = n! × poly_coeff[n]` with no constant term fitted;
   dipole `dip1 = c[2]`, `dip2 = 2·c[3]`, `dip3 = 6·c[4]`, `dip4 = 24·c[5]`
   with a constant term at `c[1]` that is fitted and discarded
   (`fill_coeffs1d_dipole`).

6. **Weighting**: `wsq = exp(-wfac·(y - min y))²`, applied to *both* `y` and
   the rows of `X`, so the effective normal-equations weight is `wsq²`.
   Off-diagonal elements are always fitted with `wfac = 0`
   (`fit_1mode_terms_potential:158-163`).

7. **`nmeq1d` mutates its `y` argument** in place. Harmless in the Fortran
   (a slice is passed) but a trap if translated to a NumPy view.

8. **Point classification threshold** is `1e-4` in dimensionless normal
   coordinates, both for "is this Q0" at parse time and for "how many modes
   are displaced" at fit time.

9. **2-mode fit subtracts both the harmonic baseline and the 1-mode
   contributions** before fitting, with a `/eh2ev` conversion inline
   (`nmeqmod.f90:955`).

10. **`$reexpand` will not reproduce bit-for-bit.** The custom line search has
    a deliberate noise tolerance SciPy's BFGS does not share, so `Qmin` will
    differ in the last digits and propagate into the re-expanded coefficients.
    Validate this feature on the *physics* (gradient norms at `Qmin`,
    adiabatic eigenvalues, residual couplings — all already reported by
    `reexpand_diagnostics`) rather than on digits.

11. **The text-output path loses precision, and validation must account for
    it.** GRaCI prints diabatic potential matrix elements to six decimal
    places, while its checkpoint file stores them at full double precision.
    Verified on `~/projects/ch3/bdd/graci/q1r`: the checkpoint holds
    `-39.6700025328` where the log prints `-39.670003`, and the two sets agree
    exactly after rounding the checkpoint values to 6 dp.

    That is ~5e-7 Hartree, or ~1.4e-5 eV, of quantisation noise on every input
    datum -- larger than the 1e-6 eV tolerance proposed below for operator
    parameters. Two consequences:

    * **Validation against the Fortran must use the text path**, so that both
      codes see byte-identical inputs. Compared that way the tolerances below
      are meaningful.
    * **The production GRaCI-integrated path will not reproduce Fortran
      results to 1e-6 eV**, because it consumes full-precision arrays instead.
      That is an improvement, not a regression, but it must not be mistaken
      for a port bug. Expect fitted parameters to shift by order 1e-5 eV.

### Proposed tolerances

| Quantity | Tolerance |
|---|---|
| Operator-file parameters | 1e-6 eV absolute |
| Fit RMSDs | 1e-8 |
| Effective frequencies | 1e-6 eV |
| `Qmin` (`$reexpand`) | 1e-4 dimensionless; diagnostics compared on physics |
| Adiabatic energies on a test grid | 1e-8 eV |

Rationale: LAPACK `dgesvd` and SciPy's SVD will differ in the last few digits
regardless, so bit-for-bit is not a reachable target. The above are tight
enough that any real translation error shows up immediately.

---

## 7. Public API

```python
import bddpy

# --- standalone, from an input file (existing format) --------------
model = bddpy.kdc.run("pyrazine.inp")

# --- library use ---------------------------------------------------
system = bddpy.System.from_hessian("freq.out")     # or .from_arrays(...)

config = bddpy.KdcConfig(
    order        = 4,
    q0_energies  = e0,                # (nsta,) Hartree
    state_irreps = irreps,            # (nsta,) bit-string ints
    weight       = 0.5,
    blockdiag    = [[0, 1], [2, 3, 4]],
    reexpand     = 0,
)

data = bddpy.DiabaticData(
    qvec    = qvec,                   # (nmodes, ngeom)
    diabpot = diabpot,                # (nsta, nsta, ngeom) Hartree
    diabdip = diabdip,                # optional (nsta, nsta, 3, ngeom)
)

model = bddpy.fit(system, config, data)   # -> VibronicModel

model.write_operator("pyrazine.op", fmt="mctdh")
model.write_log("pyrazine.log")
model.save("pyrazine.h5")

# --- evaluation ----------------------------------------------------
W = model.diabatic(q)          # (nsta, nsta) or batched over q
V = model.adiabatic(q)
U = model.adt(q)

# --- cut generation ------------------------------------------------
cuts = bddpy.displace(system, scheme="2mode", step=0.5, npoints=10)
# -> list of Cut(mode_indices, direction, qvec[:, npnts], xyz[npnts, natm, 3])
```

`System`, `KdcConfig`, `DiabaticData` and `VibronicModel` are the whole
contract. GRaCI only needs these four.

---

## 8. GRaCI integration

### 8.1 The `Pbdd` object

A `Pbdd` class, registered in `graci/core/params.py` as a **postci** object. The
name is for the *propagative* BDD, and leaves the existing
`graci/interfaces/overlap/bdd.py` — which performs a single
reference/displacement BDD step — undisturbed. Two modules called `bdd` would
otherwise collide in `graci/io/chkpt.py`, which builds its `comp_objs` tuple by
`getattr(globals()[obj_class.lower()], obj_class)` over `params.valid_objs`.

It is driven by one keyword:

```
reference = <dftmrci2 label>
```

so an input file is an ordinary DFT/MRCI(2) calculation at the reference
geometry with a `$pbdd` section bringing up the rear. Nothing in the file is an
inert template. That matters: the earlier `scf_label`/`ci_label` sketch needed
template sections the driver had to be taught to skip, and `Driver.run` calls
`mol_obj.run()` on every Molecule section before matching any of them, so a
template Molecule with no usable geometry fails before the BDD object is
reached at all.

The reference **must** be a `Dftmrci2`. Diabatisation of any kind is a
DFT/MRCI(2) feature: `diabatic` and `adt_type` appear only in `dftmrci2_kword`,
and `graci/methods/dftmrci.py` imports neither the BDD nor the QDPT interface.
`check_input` rejects anything else unconditionally, without reference to
`adt_type`.

`get_postscf_objs` gains a `reference` branch alongside `couple_groups`,
mirroring the way si_objs already check for `final_label` or `bra_label`.

`adt_type` moves from `dftmrci2_kword` onto `Pbdd`. `diabatic` disappears as a
user keyword entirely, since running a `$pbdd` section *is* the request to
diabatise. Both remain attributes of the CI objects at run time — `Pbdd` sets
them on the copies it makes — so nothing inside `dftmrci2.run` changes.

### 8.2 Two run modes

Exactly one of these is given; `check_input` errors if both or neither are set,
which follows GRaCI's habit of exiting on ambiguous input rather than applying
a silent precedence rule.

**`hessian_file`** — the full pipeline. BDDpy parses the Hessian, builds the
`System`, generates the half-cuts, fits, and writes the operator file.

**`path_file`** — a plain list of Cartesian geometries, run as a single path.
There is no Hessian, so no normal modes, no **Q**, and therefore **no fit and no
operator file**: the deliverable is the diabatic potential matrices along the
path. Named `path_file` rather than `xyz_file` to avoid colliding with the
`$molecule` keyword of that name, which means something different.

In both modes the `$molecule` reference geometry is always the head of the
chain, re-run in C1 with diabatisation disabled at point 0.

BDDpy is not needed for the path mode at all. That is not currently exploited —
the import is unconditional — but guarding it at the fit rather than at module
import would let `path_file` runs work without BDDpy installed.

### 8.3 Flow

1. The reference `Dftmrci2` runs as an ordinary CI section, with `use_sym` on
   and per-irrep `nstates`. This fixes the coordinate frame (§8.4) and supplies
   the state symmetries, `q0_ener`, and every method setting the cuts inherit.
2. `Pbdd` checks that the reference retained its wavefunctions and re-runs it if
   not (§8.5).
3. The Hessian is read, its geometry and normal modes are rotated into the
   reference frame, and the point group is checked against PySCF's (§8.4).
4. `bddpy.displace.generate` produces the half-cuts.
5. Each cut is walked point by point (§8.6), in C1 with `nstates` flattened to
   the reference total, `diabatic` on except at point 0.
6. `ci_obj.diabpot` is harvested in memory from each point, with **Q** obtained
   from `coonm` rather than re-derived from the geometries. No text parsing, and
   full double precision — GRaCI's printed output quantises to six decimals,
   about 1.4e-5 eV.
7. State irreps are mapped from the reference onto the flat C1 list by
   wavefunction overlap (§8.5).
8. A `DiabaticData` is assembled and passed to `bddpy.fit`; outputs are written
   per §8.9.

Steps 1, 5 and 6 were confirmed against the hand-run `~/projects/ch3/bdd`
calculation before any of this was designed. `graci/q0.inp` runs the reference
with `use_sym = True` and `nstates = [4 0 1 2]`; `graci/q1r.inp` and its
siblings run each half-cut with `use_sym = False`, `nstates = [7]`,
`diabatic = True`, `adt_type = qdpt`. The first geometry in `q1r.xyz` is
byte-identical to `q0.xyz`, which is why each cut re-runs the reference point
for itself. The corresponding `kdc.inp` declares `$point_group = c1` with every
state labelled `A`, discarding the symmetry the Q0 run had already produced —
deriving both mode and state symmetries automatically removes that manual step
and the opportunity for error in it.

### 8.4 The coordinate frame

Two frames are in play and they do not agree by default: the frequency
program's and the GRaCI input geometry's.

PySCF does **not** reorient the molecule when symmetry is on. `atom_coords()`
returns the input geometry unchanged; the symmetry frame is recorded separately
as `mol._symm_orig` and `mol._symm_axes`, and state irreps are assigned with
respect to it. This was verified directly, on a CH3 geometry deliberately
rotated and translated away from any canonical setting. It also explains why
`Molecule.coords_updated()` is called nowhere: it can never fire.

That convention is exactly BDDpy's `SymmetryFrame` — `(coords - origin) @
axes.T`, rows of `axes` being the frame's basis vectors in the input frame. On
the rotated CH3 test, PySCF's `_symm_orig` and BDDpy's independently detected
origin agree to seven digits, and the axes differ only by a sign on two rows,
which is a direction convention rather than an axis assignment and so cannot
exchange B1 and B2.

So the geometry never moves, and two consequences follow. The reference
calculation and each cut's C1 point 0 sit at literally identical coordinates, so
the `smo` concern of §8.5 does not arise there. And the only alignment needed is
between the **Hessian file** and the GRaCI input geometry, which are independent
files in unrelated frames: `Pbdd` matches them by atom order, aligns them
(Kabsch), rotates the normal modes by the same rotation, and errors if the
residual is not small.

What does still matter is the irrep convention. Mulliken labels are
orientation-dependent, state irreps come from PySCF's frame, mode irreps from
BDDpy's, and the fit's symmetry masks are products of the two: if the two
disagree on which axis is *x*, B1 and B2 exchange, masks are wrong, and
parameters are silently zeroed or silently allowed. `Pbdd` therefore **pins**
BDDpy to PySCF's frame, passing `mol._symm_axes` and `mol._symm_orig` through to
`System.assign_symmetry`, rather than letting BDDpy detect its own and comparing
afterwards. Comparison is the weaker option: for a symmetric or spherical top
the in-plane axis choice is a search over degenerate candidates, so two correct
implementations can legitimately disagree — and CH3, the reference system, is
exactly that case.

One wrinkle: PySCF does not guarantee a right-handed `_symm_axes`, and BDDpy
requires one — on CH3 in its canonical orientation PySCF returns
`diag(-1, 1, 1)`. `Pbdd` negates a row when the determinant is negative. That is
safe rather than merely convenient: every operation of the eight abelian groups
is diagonal in the symmetry frame, diagonal matrices commute with the sign flip,
so the operations and every irrep character are unchanged. A sign flip changes
the direction of an axis, not which axis is which, and so cannot exchange B1
and B2.

Pinning is safe because `assign_symmetry` verifies a supplied frame against the
geometry and raises when an operation of the group fails to hold. BDDpy adopts
PySCF's conventions deliberately to make this work: `bddpy/symmetry/irreps.py`
uses PySCF's `IRREP_ID_TABLE` verbatim and `bddpy/symmetry/detect.py` follows
`pyscf/symm/geom.py`. The group is checked against `mol_obj.topgroup`, which
cannot tie; a mismatch is an error.

### 8.5 State symmetries, by wavefunction overlap

The reference runs with symmetry and per-irrep `nstates`; the cuts run in C1
with one flat list. Recovering the irrep of each flat state by energy ordering
is fragile wherever states are near-degenerate, so it is done by overlap
instead.

The existing primitives do not accept the pair directly: `overlap_st` exits when
`bra_obj.n_irrep() != ket_obj.n_irrep()`, and `overlap()` indexes both objects
with a single shared irrep. But nothing below them knows about symmetry —
`overlap()` touches only `nmo`, `det_strings`, `vec_det` and `scf.mol.asym`, and
`overlap_c` takes raw determinant bit strings, coefficient matrices and the MO
overlap. So a C1 *view* of a symmetric object can be built directly:

* concatenate `det_strings['adiabatic']` along axis 2 — `n_int` depends only on
  `nmo` so the arrays are conformable, and determinants of different irreps are
  disjoint by construction, so no deduplication is needed;
* assemble `vec_det['adiabatic']` block-diagonally into
  `(sum ndet, sum nstates)`, zero off-block.

Calling `overlap()` on that view with `irrep=0` needs no Fortran changes, and
the concatenation order *is* the flat-index to (irrep, root) table. Point 0 of
any cut is already the C1 reference, so no additional calculation is required.

This works only if both calculations sit at the same geometry **in the same
frame**: `smo` comes from `intor_cross`, which is an overlap between basis
functions at their actual positions, so two rotated copies produce numbers that
are reduced and meaningless rather than an error. §8.4 is a prerequisite here,
not an independent concern.

One prerequisite on the reference: `extract_wf` fires only on
`save_wf or diabatic`, so a plain reference run leaves `vec_det` as `None`.
Postci objects run after every CI object, so `Pbdd` cannot set the flag
retroactively — it detects `vec_det is None`, re-runs the reference with
`save_wf = True`, and says so in the output.

### 8.6 Walking a cut

Points within a cut are necessarily serial: the diabatisation is propagative, so
the ADT at geometry *n* is built from overlaps with *n-1*.

Each point gets its **own copy** of the Molecule, Scf and CI objects, with an
incremented label. Updating one object's geometry in place does not work: the
chain is object-to-object in memory — `bdd.adt(guess, self)` reads the previous
object's `vec_det` and `adt`, and `smo` is computed from both SCF objects' MOs —
so point *n* needs point *n-1*'s CI **and** SCF objects alive and populated.
Mutating in place destroys the reference before it is used, and overwrites
`mrci_wfn`, orphaning the previous point's bitci scratch. Distinct labels also
give one chkpt entry per geometry, as in the hand-run's `Dftmrci2.doublet1`,
`doublet10`, ….

`Pbdd` calls `mol.run()`, `scf.run()`, `eri_mo.run()` and `ci.run()` itself.
The driver's inner loop is not reusable as it stands, because the AO→MO
transformation lives in `Driver.run` rather than in `ci.run`. This duplicates
logic that could drift from the driver and should be factored out eventually;
doing it by hand is accepted for now.

`Pbdd` also owns the lifetime of the determinant expansions. `dftmrci2.run`
used to free the guess object's the moment it had diabatised, under a comment
saying that this belonged in the diabatisation class once one existed; that is
this class. Only the object walking the chain knows when a geometry is finished
with — its successor must have been run *and* the diagnostics computed from it —
so the release now lives in `Pbdd.walk_chain`. This is why `diabatic` and
`adt_type` had to leave `dftmrci2_kword` rather than merely being discouraged:
driving them by hand would now leak every geometry's expansions.

Passing the previous SCF object directly also sidesteps `graci/io/parse.py`,
where multi-geometry SCF guess chaining is disabled by `if i > 0 and False:`.
That was introduced as commit `a0ac1f9`, "fixed typo parse.py" (2025-01-09),
which is not what the commit did, and nobody presently knows why it is off.

### 8.7 Chain diagnostics

`adt = S^-1 (S S^T)^(1/2)` returns a well-formed matrix from a badly conditioned
overlap, so a broken chain does not announce itself. Each step reports the
smallest singular value of S and `|det S|`, warning below `overlap_warn`.

It does **not** warn on `min |S_ii|`, though that is printed. Adiabatic states
routinely exchange between neighbouring geometries, which sends `min |S_ii|` to
zero while the state space is perfectly well described — that exchange is
exactly what the diabatisation absorbs. On the CH3 test run `min |S_ii|` ranges
over 0.00000–0.99936 across 24 steps while the smallest singular value never
leaves 0.996–0.999; warning on the diagonal would have cried wolf on a third of
them. Both singular measures are permutation-invariant and fall only when a
state genuinely enters or leaves the window.

Point 0 of every chain is separately checked against the reference calculation,
which is the precondition for §8.5: it confirms the flattening kept the same
set of states. The tolerance is loose (`ener_tol`, 1e-3 Hartree) because the
reference runs with symmetry and the chain in C1, so their reference spaces are
selected differently — on CH3/cc-pVDZ they differ by 5e-5 Hartree.

### 8.8 Keywords

| keyword | type / default | notes |
|---|---|---|
| `label` | str | |
| `reference` | str, required | must resolve to a `Dftmrci2` |
| `hessian_file` | str, `None` | mode 1 |
| `path_file` | str, `None` | mode 2 |
| `adt_type` | `qdpt` \| `bdd`, `qdpt` | matches `Dftmrci2`'s own default |
| `norm_thresh` | float, 0.999 | presently hardcoded in `overlap/bdd.py` |
| `det_thresh` | float, 1e-6 | presently hardcoded in `overlap/bdd.py` |
| `overlap_warn` | float | §8.7 |
| `cut_scheme` | `1mode` \| `2mode` \| `2mode_ondiag`, `1mode` | |
| `stepsize` | float, 0.5 | |
| `npoints` | int, 10 | per direction |
| `diag_order` | list, `[6, 2]` | on-diagonal elements of **W** |
| `offdiag_order` | list, `[6, 2]` | off-diagonal elements of **W** |
| `weight` | float, `None` | |
| `reexpand` | int, `None` | |
| `blocks` | list of lists, `None` | |
| `blockdiag_algorithm` | `svd` \| `invsqrt`, `svd` | |
| `cartgrad` | bool, `False` | |
| `point_group` | str, `None` | override |
| `state_irreps` | list, `None` | override; the escape hatch for §8.5 |
| `op_file` | str, `None` | MCTDH |
| `sop_file` | str, `None` | MultiQD |
| `opstates` | list, `None` | |
| `h5_file` | str, `None` | §8.9 |
| `print_potentials` | bool, `False` | §8.9 |
| `print_couplings` | bool, `False` | §8.9 |

The cut and fit keywords apply to `hessian_file` mode only; `check_input`
rejects them in path mode rather than ignoring them.

`diag_order` and `offdiag_order` replace kdc's single `$order`, and each is a
list over expansion dimensionality: `[6, 2]` is sixth order in the one-mode
terms and bilinear in the two-mode terms. Splitting on-diagonal from
off-diagonal costs nothing — `coeff1` is already
`(nmodes, nsta, nsta, order)` and `masks.build` already produces a boolean of
that shape, so a per-block order cap is a condition added to the mask builder,
with no change to array shapes, the design matrices or the solvers.

A scalar is shorthand for one-mode terms only: `diag_order = 6` means `[6, 0]`.

Element 1 is restricted to `{0, 2}`. A value of 1 is accepted and normalised to
0, since a term linear in two modes is a one-mode term and so 1 requests
nothing 0 does not. 0 is useful in its own right, giving inter-state coupling
with no bilinear part. Anything above 2 is **rejected**, and the message must
say why it is rejected: `displace._build` displaces both modes of a 2-mode cut
identically, so the whole two-mode data set lies on the line Q_a = Q_b, where
Q_a^m Q_b^n contributes q^(m+n) and terms of equal total degree are
indistinguishable. Bilinear is fittable only because degree 2 has exactly one
two-mode term. Degree 3 has two, and an anti-diagonal cut (Q_a = -Q_b) would
separate them — the diagonal gives their sum and the anti-diagonal their
difference. Degree 4 has three terms and those two cuts give only two
equations, so it needs a genuine 2D grid. Rejecting rather than fitting matters
because the underdetermined case does not fail: it returns an arbitrary split
between coefficients that looks entirely reasonable.

The check belongs in GRaCI's `check_input`, so it fires at parse time rather
than after every CI calculation has run, mirrored in `KdcConfig.validate` for
standalone use.

**Deliberately not exposed in the first pass:** `shifts`, `transformation`,
dipoles (`q0_dipole`, `dipole_labels`), point removal, a mode subset, and
per-mode `stepsize`/`npoints`. The first two are `nsta x nsta` matrices and
`parse.py`'s nested-list syntax makes them unpleasant past a handful of states;
the rest are control nobody has yet wanted. BDDpy retains all of them, so
exposing any later is a keyword addition rather than new capability. `axes` is
not exposed at all, since §8.4 pins it. Dipole fitting, when it returns, is
qdpt-only: diabatic densities are built only for that `adt_type`.

### 8.9 Output

Naming a file selects its writer, so kdc's `operator_format` never surfaces as a
keyword: `op_file` writes MCTDH, `sop_file` writes MultiQD, and setting both
writes both.

`h5_file` calls `bddpy.io.store.save`, which writes `model`, `system`, `data`
and `config` groups in one file. This is what serves users who want to fit
functional forms of their own: the `data` group holds `qvec` and `diabpot` as
datasets, and `system` carries `modes`, `frequencies` and `nmcoo`, which is
enough to transform back to Cartesians. In path mode `data` and `system` are
written and `model` is not.

`print_potentials` and `print_couplings` dump the harvested surfaces as text,
one file per cut, with the two half-cuts joined into a single curve running
through the reference geometry. Energies are in eV relative to the reference
ground state, and where a model was fitted its values are written alongside the
ab initio ones, so the residual is visible per point and the symmetry masks are
visible as exact zeros in the fitted column. These are for plotting and for
fitting functional forms of one's own; `bddpy.plot` remains available for
post-hoc work against the `.h5`.

**The expansion origin comes from point 0 of the first chain, not from the
reference calculation.** Both sit at the same geometry, but the reference runs
with symmetry and the chains in C1, and their reference spaces are selected
differently — 4.6e-5 Hartree apart on CH3/cc-pVDZ. Using the reference energies
as `q0_energies` puts that difference between the expansion origin and every
point being expanded about it: on the test case it inflated the fit RMSD from
1.8e-5 eV to 5.8e-4 eV, a factor of 32, purely as a systematic offset. The
reference calculation supplies the state symmetries; the energies come from the
same C1 calculations the potentials do.

Diabatic potentials also go to the GRaCI chkpt file. They are stored as a dict
of NumPy arrays, which `chkpt.render_dict` gives their own datasets, in
`DiabaticData`'s geometry-last layout — `qvec` is `(nmodes, ngeom)` and
`diabpot` is `(nsta, nsta, ngeom)` — so nothing is transposed on the way in or
out. No BDDpy objects may be held as attributes of `Pbdd`: `chkpt.write` walks
`__dict__`, dispatches on type, and `sys.exit`s on anything it cannot
JSON-encode, which would end the run after all the expensive work was done.

### 8.10 Parallelism (follow-up)

The natural parallel unit is one half-cut, giving `2 x nmodes` independent tasks
for a 1D scheme plus the 2D cuts. Points within a cut are serial (§8.6). The
first pass runs cuts serially; the pool follows the precedent in
`graci/tools/parameterize.py`:

- `ProcessPoolExecutor` with `mp.get_context("spawn")` — spawn rather than fork,
  given the OpenMP runtimes inside the compiled libraries;
- each worker calls `libs.lib_load('bitci')` / `libs.lib_load('overlap')`;
- each worker `chdir`s into its own directory and sets its own `PYSCF_TMPDIR`;
- `OMP_NUM_THREADS` divided across workers to avoid oversubscription.

### 8.11 Multi-node (follow-up)

A single input file confines a run to one node. Since the BDDpy API takes
in-memory arrays and does not care where they came from, a *harvest* mode
recovers multi-node use cheaply: cuts run as independent GRaCI jobs writing
chkpt files, then a `Pbdd`-only run collects `diabpot` from the chkpts and fits.
Same API, populated from disk. Writing one chkpt per cut from the start — which
falls out of each worker having its own directory — makes this nearly free, and
gives per-cut restart in the meantime.

### 8.12 What this needs from BDDpy

Two changes. The per-block order caps in `bddpy.fitting.masks.build` for
`diag_order` / `offdiag_order`, with matching validation in
`KdcConfig.validate`; and an `origin` passthrough on `System.assign_symmetry`
and `System.from_hessian`, which presently reach `frame_from_axes` without one
and so assume the symmetry origin sits at the coordinate origin. Since PySCF
leaves the geometry where it found it (§8.4), a pinned frame generally needs a
non-zero origin. Everything else is existing capability — `KdcConfig.axes`
already accepts a pinned frame, `DiabaticData` is documented as something GRaCI
populates directly, `displace.generate`'s signature is already the one `Pbdd`
calls, and `store.save` already writes the output file. The remaining gap is
Hessian formats: only Turbomole `aoforce` is ported, and the other four parsers
still raise `NotImplementedError`.

---

## 9. Validation

### 9.1 Harness

`tests/regression/` — each case is a directory containing the `kdc.x` input,
the input data files, and the Fortran-generated `.op`/`.sop`/`.log` reference
output. A pytest fixture runs BDDpy on the input and compares against the
reference at the §6 tolerances, with the operator file compared
parameter-by-parameter after parsing (not as raw text, so formatting-only
differences do not mask real ones — though byte-identity is the goal).

The Fortran BDD build is kept available during the port purely to generate
references.

### 9.2 Feature coverage

No feature ships unvalidated. Target reference cases, ideally on a small C2v
system (pyrazine or butadiene both work):

| Case | Exercises |
|---|---|
| 1D cuts, C1, no dipoles, MCTDH | baseline fit + operator writer |
| 1D cuts, C2v, MCTDH | symmetry masks, forbidden-parameter warnings |
| 2D diagonal cuts | bilinear fit, cut mask |
| `$weight` | weighted normal equations |
| `$shifts` | zeroth-order shifts |
| `$transformation` | constant unitary U, `q0pot_off`, eps parameters |
| `$blockdiag` (both algorithms) | CSM block diagonalisation |
| `$reexpand` | Taylor shift, BFGS (physics tolerances) |
| `$dip_sym` + `$q0_dipole` | dipole fits, differing scaling convention |
| MultiQD `.sop` + `$opstates` | second writer |
| Set file with `rm` exclusions | point deletion |
| Each Hessian format | five parsers |

### 9.3 Independent checks

Beyond Fortran-vs-Python diffing:

- **Symmetry**: assert the XOR table reproduces the full multiplication table
  of each group, and cross-check against PySCF's `direct_prod` when
  importable.
- **Mode classification**: on a known molecule, assert the assigned mode
  irreps match published/PySCF assignments.
- **Model round-trip**: fit a model, evaluate it on the ab initio points,
  confirm the residuals match the reported RMSD.
- **Re-expansion**: confirm the re-expanded model reproduces the original
  model's adiabatic energies on a random grid to ~1e-10 (it is an exact
  change of expansion centre, so this is a strong internal check independent
  of the Fortran).

---

## 10. Phased work plan

**Phase 1 — foundation**
Repo skeleton, `constants`, `System`, symmetry layer (bit strings, detection,
classification), Hessian parsers. Unit tests + PySCF cross-check.
*Checkpoint*: normal modes and mode irreps match the Fortran on all reference
systems.

**Phase 2 — data in**
`$keyword` input parser → `KdcConfig`; legacy GRaCI-output and blockdiag-log
parsers; `DiabaticData`.
*Checkpoint*: `qvec` and `diabpot` arrays match the Fortran bit-for-bit.

**Phase 3 — core fit**
Symmetry masks, `normaleq`, 1-mode and 2-mode fits, `VibronicModel`, RMSDs.
*Checkpoint*: coefficients match on the C1 and C2v baseline cases.

**Phase 4 — operator + log writers**
MCTDH and MultiQD writers, log file, HDF5 store.
*Checkpoint*: `.op` byte-identical on baseline cases; `.log` matching modulo
formatting.

**Phase 5 — transformations**
`$shifts`, `$transformation`, `$blockdiag` (both algorithms), `$cartgrad`.
*Checkpoint*: corresponding reference cases pass.

**Phase 6 — re-expansion + dipoles**
`$reexpand` with SciPy BFGS + diagnostics; dipole fitting.
*Checkpoint*: dipole cases bit-close; re-expansion validated on physics.

**Phase 7 — displace, plot, mergeop, CLI**
Cut generation, pure-Python plotting, operator merging, the four entry points.
*Checkpoint*: standalone BDDpy fully replaces the Fortran executables.

**Phase 8 — GRaCI integration**
`Pbdd` object, keyword parsing and validation, the frame rotation and its
symmetry checks, the reference re-run, the C1 view used for state mapping,
serial cut walking, harvest of `ci_obj.diabpot`, and the output writers. On the
BDDpy side, the per-block order caps in `masks.build`. Cuts run serially.
*Checkpoint*: a single GRaCI input file produces an operator file matching the
one from the current multi-step workflow on `~/projects/ch3/bdd`.

**Phase 9 — follow-ups**
The cut pool (§8.10) and multi-node harvest mode (§8.11); the keywords held back
in §8.8; the remaining four Hessian parsers; extended atomic mass table; CODATA
constants; batched/vectorised fitting. Each separately validated, since each
changes numbers.

---

## 11. Open items

1. Confirm the validation tolerances in §6.
2. Choose the reference system(s) for §9.2 — a molecule with an existing deck
   exercising 2D cuts, dipoles, `$blockdiag`, `$transformation` and
   `$reexpand` would let one system cover most of the matrix.
3. Repository name and location for BDDpy.
4. Whether the Fortran BDD repo gets archived or kept buildable long-term.
5. Why multi-geometry SCF guess chaining is disabled in `graci/io/parse.py`
   (§8.6). `Pbdd` does not depend on it, but the reason is unknown.
6. A `check_input`-time threshold for `overlap_warn` (§8.7). The diagnostic is
   defined; the default value is not.
7. Example Hessian files for the four unported parsers.
8. `graci/io/parse.py`'s `replicate_sections` binds `misc_objs` to
   `params.valid_objs` without copying and then calls `.remove()` on it, so a
   multi-geometry run empties the global list — 11 entries down to 1. Every
   later `type(x).__name__ in params.valid_objs` test therefore changes
   behaviour, including the `copy()` methods of Scf and the interaction
   objects. Pre-existing and unrelated to Phase 8, which forbids multi-geometry
   references, but it affects the hand-run workflow BDDpy is validated against.
