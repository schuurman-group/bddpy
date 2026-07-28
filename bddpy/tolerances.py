"""
Central registry of every numerical threshold and tolerance used by BDDpy.

Nothing in BDDpy should hard-code a numerical threshold. They all live here so
that they are discoverable, documented, and adjustable without editing the
routine that happens to use them.

Two kinds of value are collected:

``Thresholds``
    Values that affect *results*. Each is reproduced from the Fortran BDD
    package, with the originating source location recorded, so that BDDpy can
    be validated against it. Changing one changes the numbers BDDpy produces.

``ValidationTolerances``
    Values used only by the regression test harness when comparing BDDpy
    output against Fortran reference output. Changing one changes only how
    strictly the comparison is made.

Usage
-----

Read the active values::

    from bddpy import tolerances
    tolerances.thresholds.svd_inverse_cutoff

Override globally::

    tolerances.thresholds.svd_inverse_cutoff = 1e-12

Override temporarily::

    with tolerances.override(svd_inverse_cutoff=1e-12):
        ...

Restore the shipped defaults::

    tolerances.reset()
"""

import contextlib
import dataclasses


@dataclasses.dataclass
class Thresholds:
    """
    Numerical thresholds that affect computed results.

    Every default is the value used by the Fortran BDD package, with its
    source location noted, so that BDDpy reproduces BDD's behaviour exactly.
    """

    # -- linear algebra -----------------------------------------------------

    svd_inverse_cutoff: float = 1e-10
    """
    Singular values below this are treated as zero when inverting the normal
    equations matrix, giving a Moore-Penrose pseudo-inverse.

    This is an **absolute** cutoff, matching BDD ``utilities/utils.f90:370``
    (``invert_matrix``). It is deliberately *not* a relative ``rcond``-style
    cutoff as used by ``numpy.linalg.pinv``, whose default would scale with
    the largest singular value and change which fits fall back to the
    pseudo-inverse.
    """

    # -- geometry / point classification ------------------------------------

    q0_identification: float = 1e-4
    """
    A geometry whose normal-mode coordinate vector has a norm below this is
    taken to be the reference geometry Q0 and excluded from the fit.
    BDD ``kdc/kdc.f90`` (``q0thrsh``).
    """

    mode_displacement: float = 1e-4
    """
    A normal-mode coordinate with magnitude above this counts as displaced
    when deciding whether a geometry belongs to a 1-mode or 2-mode cut.
    BDD ``kdc/nmeqmod.f90`` (``get_indices_1mode``, ``get_indices_2modes``).
    """

    inertia_zero: float = 1e-10
    """
    Threshold below which a moment of inertia counts as zero, used to decide
    whether a molecule is linear and hence whether it has ``3N-5`` or ``3N-6``
    vibrational modes. BDD ``ioqc/ioqc.f90`` (``getnmodes``).
    """

    # -- transformations ----------------------------------------------------

    orthogonality: float = 1e-6
    """
    Maximum permitted deviation of ``U^T U`` from the identity for the
    constant unitary transformation supplied via ``$transformation``.
    Exceeding it is an error. BDD ``kdc/transform.f90:87``.
    """

    blockdiag_singular: float = 1e-8
    """
    A diagonal block of the eigenvector matrix whose smallest singular value
    falls below this is reported as a breakdown of the block diagonalisation.

    A singular block means the electronic states cannot be assigned to the
    requested groups at that geometry: some state has essentially no character
    in the block it was put in. Both algorithms still return a transformation,
    but it is far from the identity and the Cederbaum-Schirmer-Meyer
    minimum-distance property no longer holds, so the result is not meaningful.

    BDD does not check for this. Its ``invsqrt`` route then inverts a vanishing
    eigenvalue and produces garbage, which is why its documentation calls the
    SVD route more robust.
    """

    # -- fit diagnostics ----------------------------------------------------

    symmetry_violation: float = 1e-4
    """
    A fitted coefficient that symmetry requires to vanish provokes a warning
    if its magnitude exceeds this, in eV.
    BDD ``kdc/kdc.f90:1677`` (``check_coefficients``).
    """

    # -- operator file output -----------------------------------------------

    operator_parameter: float = 5e-4
    """
    Parameters with magnitude below this, in eV, are omitted from the operator
    file. BDD ``kdc/opermod.f90:33``.
    """

    # -- re-expansion about Qmin --------------------------------------------

    reexpand_grad: float = 1e-8
    """
    Gradient-norm convergence tolerance for the BFGS location of Qmin.
    BDD ``kdc/reexpand.f90:61,655`` (passed as ``tol_g``).
    """

    reexpand_step: float = 1e-8
    """
    Step-norm convergence tolerance for the BFGS location of Qmin.
    BDD ``opt/geomopt.f90:97`` (``xtol`` default).
    """

    reexpand_grad_slack: float = 100.0
    """
    Multiplier on :attr:`reexpand_grad` below which a gradient norm counts as
    converged even when the Armijo line search fails. This tolerates
    near-converged numerical noise from the eigensolver.
    BDD ``opt/geomopt.f90:183``.

    Note that SciPy's BFGS does not implement this behaviour, so BDDpy's Qmin
    will differ from the Fortran's in the last digits. ``$reexpand`` is
    therefore validated on physical diagnostics rather than on digits; see
    :attr:`ValidationTolerances.qmin`.
    """

    reexpand_print: float = 1e-7
    """
    Components of the Qmin difference vector below this are suppressed from
    the re-expansion diagnostic block. Reporting only.
    BDD ``kdc/reexpand.f90:512``.
    """

    # -- symmetry analysis (new in BDDpy) -----------------------------------
    #
    # The Fortran took the point group and all symmetry labels from user
    # input, so it had no need of these. BDDpy detects them, which requires
    # deciding when a geometry is invariant under an operation and when a
    # character is +-1.

    symmetry_geometry: float = 1e-4
    """
    Maximum RMS displacement, in Angstrom, for a molecular geometry to count
    as invariant under a candidate symmetry operation during point-group
    detection.
    """

    symmetry_character: float = 0.10
    """
    Maximum permitted deviation of a computed normal-mode character from
    +-1 when assigning a mode to an irrep. A mode whose character falls
    outside this of either value is reported as unassignable rather than
    silently rounded, since a wrong irrep silently changes which coupling
    coefficients are allowed.
    """


@dataclasses.dataclass
class ValidationTolerances:
    """
    Tolerances used when comparing BDDpy output against Fortran BDD reference
    output in the regression suite. These affect only test strictness.

    Bit-for-bit agreement is not a reachable target: LAPACK's ``dgesvd`` and
    SciPy's SVD differ in the last few digits regardless of how faithfully the
    algorithm is reproduced. These values are tight enough that any genuine
    translation error is caught immediately.
    """

    operator_parameter: float = 1e-6
    """Absolute tolerance on operator-file parameters, in eV."""

    rmsd: float = 1e-8
    """Absolute tolerance on reported fit RMSD values."""

    effective_frequency: float = 1e-6
    """Absolute tolerance on effective frequencies, in eV."""

    adiabatic_energy: float = 1e-8
    """
    Absolute tolerance on adiabatic energies evaluated on a test grid, in eV.
    This is the most sensitive whole-model check available.
    """

    qmin: float = 1e-4
    """
    Absolute tolerance on the re-expansion centre Qmin, in dimensionless
    normal coordinates. Looser than the others by design: see
    :attr:`Thresholds.reexpand_grad_slack`. The re-expansion is additionally
    validated on physics (gradient norms, adiabatic eigenvalues, residual
    couplings) and against the internal round-trip check below.
    """

    reexpand_roundtrip: float = 1e-10
    """
    Tolerance on the check that a re-expanded model reproduces the original
    model's adiabatic energies on a random grid. Re-expansion is an exact
    change of expansion centre, so this is a strong internal check that is
    independent of the Fortran reference.
    """

    normal_mode: float = 1e-8
    """
    Absolute tolerance on normal-mode vector components and frequencies when
    comparing Hessian parsing against the Fortran.
    """

    normal_coordinate: float = 1e-12
    """
    Absolute tolerance on the normal-mode coordinates of the ab initio points.

    Not bit-for-bit, because the Cartesian-to-normal-mode transformation is
    built by a different sequence of floating-point operations than BDD's, and
    because the Gram-Schmidt dot products sum in a different order. Observed
    agreement on the ch3 case is 2e-15, sub-ULP relative to the scale of the
    matrices involved.

    For perspective, the diabatic potentials that these coordinates label are
    themselves quantised at 1e-6 Hartree by GRaCI's output formatting, so a
    discrepancy at 1e-15 is nine orders of magnitude below the noise already
    present in the data.
    """

    diabatic_potential: float = 0.0
    """
    Tolerance on the parsed diabatic potential matrices. Zero: these are
    decimal values read from text by both codes, so they must agree exactly,
    and any difference indicates a parsing error rather than rounding.
    """


#: Active thresholds. Mutate attributes to override globally.
thresholds = Thresholds()

#: Active validation tolerances. Mutate attributes to override globally.
validation = ValidationTolerances()


def reset():
    """Restore all thresholds and validation tolerances to their defaults."""
    global thresholds, validation
    thresholds = Thresholds()
    validation = ValidationTolerances()


@contextlib.contextmanager
def override(**kwargs):
    """
    Temporarily override thresholds and/or validation tolerances.

    Keyword names are matched against :class:`Thresholds` first, then
    :class:`ValidationTolerances`.

    Examples
    --------
    >>> with override(svd_inverse_cutoff=1e-12):
    ...     pass
    """
    threshold_fields = {f.name for f in dataclasses.fields(Thresholds)}
    validation_fields = {f.name for f in dataclasses.fields(ValidationTolerances)}

    saved = {}
    for name, value in kwargs.items():
        if name in threshold_fields:
            target = thresholds
        elif name in validation_fields:
            target = validation
        else:
            raise AttributeError(f'unknown threshold or tolerance: {name!r}')
        saved[name] = (target, getattr(target, name))
        setattr(target, name, value)

    try:
        yield
    finally:
        for name, (target, value) in saved.items():
            setattr(target, name, value)
