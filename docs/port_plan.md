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

### 8.1 New `Bdd` object

A `Bdd` class registered in `graci/core/params.py` (`valid_objs`, `kwords`),
parsed from a `$bdd section` block like any other GRaCI object.

Keywords:

```
hessian_file      path to a supported Hessian/frequency file
cut               1mode | 2mode | 2mode_ondiag
stepsize          displacement increment, dimensionless normal coords
npoints           points per direction
order             1-mode Taylor order
scf_label         template SCF section
ci_label          template CI section
opfile            mctdh | multiqd
opstates          states to include
weight, shifts, transformation, reexpand, blockdiag,
blockdiag_algorithm, cartgrad, dipoles      (as kdc)
point_group       optional override
state_sym         optional override
orientation       optional axis pinning (see §3.5)
nproc             worker count for the cut pool
```

### 8.2 Flow

1. `Bdd` reads the Hessian, builds the `System`, detects the point group,
   classifies mode symmetries.
2. Generates the half-cut geometry sets (`bddpy.displace`).
3. Runs the reference geometry Q0 first — this produces the reference
   wavefunctions the P-BDD chains propagate from, and `q0_ener`.
4. For each half-cut, replicates the template Molecule/Scf/CI objects per
   geometry using the existing machinery in `graci/io/parse.py:555-586`,
   chaining `guess_label` so the diabatisation propagates along the chain and
   disabling `diabatic` at point 0.
5. Harvests `ci_obj.diabpot` (per-irrep list of matrices,
   `graci/methods/cimethod.py:443-459`) and the Cartesian coordinates from
   each geometry, converting coordinates to normal-mode `Q` via `coonm`.
   **No text parsing**, and at full double precision -- see trap 11.
6. State irreps come from the Q0 calculation.

### 8.2.1 Confirmed against a worked example

The existing `~/projects/ch3/bdd` calculation confirms this design is the one
already being followed by hand:

* `graci/q0.inp` runs the reference geometry with `use_sym = True` and
  per-irrep `nstates = [4 0 1 2]`, so **the electronic state symmetries are
  already available from the Q0 run**. No user input is needed for them.
* `graci/q1r.inp` and its siblings run each half-cut with `use_sym = False`,
  `nstates = [7]`, `diabatic = True`, `adt_type = qdpt` -- symmetry off along
  the cut, one GRaCI job per half-cut. Confirms the parallel unit.
* Each half-cut checkpoint holds all of that cut's geometries as replicated
  objects (`Dftmrci2.doublet1`, `Dftmrci2.doublet10`, ...), with the diabatic
  potential stored per geometry as `NUMPY.diabpot.<irrep>.<block>`. Confirms
  the harvest path, and gives the chkpt-based multi-node route of section 8.4
  for free.

Note that the corresponding `kdc.inp` declares `$point_group = c1` with every
state labelled `A`, discarding the symmetry information that the Q0 run
already produced. Deriving both mode and state symmetries automatically
removes that manual step and the opportunity for error in it.
7. Assembles `DiabaticData`, calls `bddpy.fit`, writes `.op`/`.sop`, `.log`,
   `.h5`.

### 8.3 Parallelism

Today's parallel unit is exactly one half-cut — one GRaCI run over a
`q<n>r.xyz` / `q<n>l.xyz` file. That maps 1:1 onto a worker task, giving
`2 × nmodes` independent tasks for a 1D scheme (plus the 2D cuts). Within a
cut, points are necessarily serial: P-BDD is propagative, so the ADT at
geometry *n* is built from the overlaps with *n−1*
(`graci/interfaces/overlap/bdd.py:16-79`).

Implementation follows the existing precedent in
`graci/tools/parameterize.py:318-330` exactly:

- `ProcessPoolExecutor` with `mp.get_context("spawn")` — spawn rather than
  fork, given the OpenMP runtimes inside the compiled libs.
- Each worker calls `libs.lib_load('bitci')` / `libs.lib_load('overlap')`.
- Each worker `chdir`s into its own directory and sets its own
  `PYSCF_TMPDIR`.
- `OMP_NUM_THREADS` divided across workers to avoid oversubscription.

### 8.4 Multi-node (follow-up)

A single input file confines the run to one node. Since the BDDpy API takes
in-memory arrays, it does not care where they came from, so a *harvest* mode
recovers multi-node use at low cost: cuts run as independent GRaCI jobs
writing chkpt files, then a BDD-only run collects `diabpot` from the chkpts
and fits. Same API, populated from disk. Build after the in-memory path works.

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
`Bdd` object, keyword parsing, geometry generation, the cut pool, harvest of
`ci_obj.diabpot`, end-to-end run.
*Checkpoint*: a single GRaCI input file produces an operator file matching the
one from the current multi-step workflow.

**Phase 9 — follow-ups**
Multi-node harvest mode; extended atomic mass table; CODATA constants;
batched/vectorised fitting. Each separately validated, since each changes
numbers.

---

## 11. Open items

1. Confirm the validation tolerances in §6.
2. Choose the reference system(s) for §9.2 — a molecule with an existing deck
   exercising 2D cuts, dipoles, `$blockdiag`, `$transformation` and
   `$reexpand` would let one system cover most of the matrix.
3. Repository name and location for BDDpy.
4. Whether the Fortran BDD repo gets archived or kept buildable long-term.
