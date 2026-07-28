"""
Writer for MCTDH operator files.

Reproduces BDD's ``wroper_mctdh`` (``kdc/opermod.f90``) exactly, including its
whitespace, so that a file written by BDDpy is byte-for-byte identical to one
written by ``kdc.x`` for the same model. The formatting is load-bearing: MCTDH
parses these files positionally in places, and byte identity is the sharpest
available check that nothing was dropped or mislabelled.

Fortran edit descriptors are reproduced through the helpers at the top of this
module rather than being open-coded, since several of BDD's quirks -- notably
writing an integer into a three-character field and then left-justifying it,
which leaves trailing spaces in the middle of a label -- would otherwise be
easy to lose.
"""

import math

import numpy as np

from bddpy import tolerances


#: Width of the rule above and below the modes block.
_RULE = 38

#: Maximum number of degrees of freedom per ``modes|`` line.
_PER_LINE = 10


def _i3(value):
    """
    An integer written to a three-character field and then left-justified.

    BDD does ``write(am,'(i3)') m`` followed by ``adjustl(am)``, which turns 1
    into ``'1  '`` -- two trailing spaces that then appear inside the label.
    """
    return f'{value:>3}'.strip().ljust(3)


def _f9_6(value):
    """A real in Fortran's ``F9.6``: nine characters, six decimals."""
    return f'{value:9.6f}'


def _f10_7(value):
    """A real in Fortran's ``F10.7``."""
    return f'{value:10.7f}'


def _modes_block(nmodes, ndof):
    """
    The ``modes|`` block naming each degree of freedom.

    The vibrational modes come first, then the electronic degree of freedom,
    then Time when a dipole expansion is present. Lines wrap after ten entries.
    """
    lines = ['-' * _RULE]

    index = 0
    nlines = math.ceil(ndof / _PER_LINE)
    for line in range(nlines):
        count = min(_PER_LINE, ndof - _PER_LINE * line)
        text = 'modes|'
        for _ in range(count):
            index += 1
            if index < nmodes + 1:
                # BDD builds ' Q' // adjustl(mode) // ' ' in a fixed-width
                # buffer and then concatenates trim() of it, so the padding it
                # just added is stripped straight back off. The separator that
                # follows carries the alignment instead: single-digit modes get
                # an extra space so two-digit ones line up.
                text = text.rstrip() + f' Q{index}' + ('  |' if index < 10
                                                       else ' |')
            elif index == nmodes + 1:
                text = text.rstrip() + ' el'
            else:
                text = text.rstrip() + '  | Time'
        lines.append(text.rstrip())

    lines.append('-' * _RULE)
    return lines


def _significant(value, mask, threshold):
    """Whether a coefficient is symmetry-allowed and above the print threshold."""
    return mask and abs(value) >= threshold


def write(model, path, threshold=None):
    """
    Write an MCTDH operator file.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    path : str
    threshold : float, optional
        Parameters smaller than this in magnitude are omitted, in eV. Defaults
        to :attr:`bddpy.tolerances.Thresholds.operator_parameter`.
    """
    if threshold is None:
        threshold = tolerances.thresholds.operator_parameter

    with open(path, 'w') as handle:
        handle.write('\n'.join(render(model, threshold)) + '\n')


def render(model, threshold):
    """
    Build the operator file as a list of lines.

    Separated from :func:`write` so that the result can be compared without
    touching the filesystem.
    """
    if getattr(model, 'has_dipoles', False):
        raise NotImplementedError(
            'writing the light-matter interaction terms of a dipole expansion '
            'is not implemented. BDD emits them, but its dipole coefficients '
            'are shifted by one order (see bddpy.fitting.fit_one_mode_dipole) '
            'and its GRaCI interface never populated the dipole data at all, '
            'so there is no correct output to reproduce and nothing to '
            'validate against. The fitted expansion is available through '
            'VibronicModel.dipole().')

    nsta = model.nsta
    nmodes = model.nmodes
    order = model.order

    masks = model.masks
    coeff1_mask = (masks.coeff1 if masks is not None
                   else np.ones(model.coeff1.shape, dtype=bool))
    coeff2_mask = (masks.coeff2 if masks is not None
                   else np.ones(model.coeff2.shape, dtype=bool))

    unit = ' , ev'
    electronic = _i3(nmodes + 1)

    lines = []

    # -- op_define ---------------------------------------------------------
    lines += [
        'op_define-section',
        'title',
        'MCTDH operator file created by KDC',
        'end-title',
        'end-op_define-section',
        '',
        'parameter-section',
    ]

    # -- parameters: frequencies and energies -------------------------------
    lines += ['', '# Frequencies']
    for mode in range(nmodes):
        lines.append(f'omega_{_i3(mode + 1)} ={_f9_6(model.frequencies[mode])}'
                     f'{unit}')

    lines += ['', '# Energies']
    for state in range(nsta):
        lines.append(f'E{_i3(state + 1)} = {_f9_6(model.energies[state])}{unit}')

    # Off-diagonal zeroth-order constants appear only when a re-expansion or a
    # constant transformation produced them.
    if model.energies_off is not None and np.any(model.energies_off):
        lines += ['', '# Off-diagonal zeroth-order constants']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                value = model.energies_off[upper, lower]
                if abs(value) < threshold:
                    continue
                lines.append(f'eps_{lower + 1}_{upper + 1} = '
                             f'{_f9_6(value)}{unit}')

    # -- parameters: one-mode coefficients ----------------------------------
    for power in range(1, order + 1):
        lines += ['', f'# Order-{power} on-diagonal one-mode coupling '
                      f'coefficients']
        for state in range(nsta):
            for mode in range(nmodes):
                value = model.coeff1[mode, state, state, power - 1]
                if not _significant(value,
                                    coeff1_mask[mode, state, state, power - 1],
                                    threshold):
                    continue
                lines.append(
                    f'tau{power}_{mode + 1}_{state + 1}_{state + 1} = '
                    f'{_f9_6(value)}{unit}')

    for power in range(1, order + 1):
        lines += ['', f'# Order-{power} off-diagonal one-mode coupling '
                      f'coefficients']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                for mode in range(nmodes):
                    value = model.coeff1[mode, upper, lower, power - 1]
                    if not _significant(
                            value, coeff1_mask[mode, upper, lower, power - 1],
                            threshold):
                        continue
                    lines.append(
                        f'tau{power}_{mode + 1}_{lower + 1}_{upper + 1} = '
                        f'{_f9_6(value)}{unit}')

    # -- parameters: bilinear coefficients ----------------------------------
    bilinear = _bilinear_terms(model, coeff2_mask, threshold)
    if bilinear:
        lines += ['', '# Order-2 on-diagonal two-mode coupling coefficients']
        for state in range(nsta):
            for second in range(nmodes - 1):
                for first in range(second + 1, nmodes):
                    value = model.coeff2[first, second, state, state]
                    if not _significant(
                            value, coeff2_mask[first, second, state, state],
                            threshold):
                        continue
                    lines.append(
                        f'eta_{second + 1}_{first + 1}_{state + 1}_'
                        f'{state + 1} = {_f9_6(value)}{unit}')

        lines += ['', '# Order-2 off-diagonal two-mode coupling coefficients']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                for second in range(nmodes - 1):
                    for first in range(second + 1, nmodes):
                        value = model.coeff2[first, second, upper, lower]
                        if not _significant(
                                value,
                                coeff2_mask[first, second, upper, lower],
                                threshold):
                            continue
                        lines.append(
                            f'eta_{second + 1}_{first + 1}_{lower + 1}_'
                            f'{upper + 1} = {_f9_6(value)}{unit}')

    lines += ['', 'end-parameter-section']

    # -- Hamiltonian --------------------------------------------------------
    lines += ['', 'hamiltonian-section', '']
    lines += _modes_block(nmodes, nmodes + 1)

    lines += ['', '# Kinetic energy']
    for mode in range(nmodes):
        lines.append(f'omega_{_i3(mode + 1)}  |{_i3(mode + 1)}  KE'.rstrip())

    lines += ['', '# Zeroth-order potential: VEEs']
    for state in range(nsta):
        lines.append(f'E{_i3(state + 1)}  |{electronic}  '
                     f'S{state + 1}&{state + 1}')

    if model.energies_off is not None and np.any(model.energies_off):
        lines += ['', '# Zeroth-order potential: off-diagonal couplings']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                if abs(model.energies_off[upper, lower]) < threshold:
                    continue
                lines.append(f'eps_{lower + 1}_{upper + 1}  |{electronic}  '
                             f'S{lower + 1}&{upper + 1}')

    lines += ['', '# Zeroth-order potential: Harmonic oscillators']
    for mode in range(nmodes):
        lines.append(f'0.5*omega_{_i3(mode + 1)}  |{_i3(mode + 1)}  q^2')

    factorial = 1
    for power in range(1, order + 1):
        factorial *= power
        lines += ['', f'# Order-{power} on-diagonal one-mode coupling '
                      f'coefficients']
        for state in range(nsta):
            for mode in range(nmodes):
                value = model.coeff1[mode, state, state, power - 1]
                if not _significant(value,
                                    coeff1_mask[mode, state, state, power - 1],
                                    threshold):
                    continue
                lines.append(
                    f'1.0/{factorial}.0*tau{power}_{mode + 1}_{state + 1}_'
                    f'{state + 1}  |{mode + 1}  q^{power}  |{electronic}  '
                    f'S{state + 1}&{state + 1}')

    factorial = 1
    for power in range(1, order + 1):
        factorial *= power
        lines += ['', f'# Order-{power} off-diagonal one-mode coupling '
                      f'coefficients']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                for mode in range(nmodes):
                    value = model.coeff1[mode, upper, lower, power - 1]
                    if not _significant(
                            value, coeff1_mask[mode, upper, lower, power - 1],
                            threshold):
                        continue
                    lines.append(
                        f'1.0/{factorial}.0*tau{power}_{mode + 1}_'
                        f'{lower + 1}_{upper + 1}  |{mode + 1}  q^{power}  '
                        f'|{electronic}  S{lower + 1}&{upper + 1}')

    if bilinear:
        lines += ['', '# Order-2 on-diagonal two-mode coupling coefficients']
        for state in range(nsta):
            for second in range(nmodes - 1):
                for first in range(second + 1, nmodes):
                    value = model.coeff2[first, second, state, state]
                    if not _significant(
                            value, coeff2_mask[first, second, state, state],
                            threshold):
                        continue
                    lines.append(
                        f'eta_{second + 1}_{first + 1}_{state + 1}_'
                        f'{state + 1}  |{second + 1}  q  |{first + 1}  q  '
                        f'|{electronic}  S{state + 1}&{state + 1}')

        lines += ['', '# Order-2 off-diagonal two-mode coupling coefficients']
        for lower in range(nsta - 1):
            for upper in range(lower + 1, nsta):
                for second in range(nmodes - 1):
                    for first in range(second + 1, nmodes):
                        value = model.coeff2[first, second, upper, lower]
                        if not _significant(
                                value,
                                coeff2_mask[first, second, upper, lower],
                                threshold):
                            continue
                        lines.append(
                            f'eta_{second + 1}_{first + 1}_{lower + 1}_'
                            f'{upper + 1}  |{second + 1}  q  |{first + 1}  q  '
                            f'|{electronic}  S{lower + 1}&{upper + 1}')

    lines += ['', 'end-hamiltonian-section']

    # -- vertical excitation operators --------------------------------------
    for state in range(2, nsta + 1):
        lines += ['', f'hamiltonian-section_excite{state}']
        lines += _modes_block(nmodes, nmodes + 1)
        lines.append(f'1.0 |{electronic}  S1&{state}')
        lines.append('end-hamiltonian-section')

    lines += ['', 'end-operator']

    return lines


def _bilinear_terms(model, mask, threshold):
    """Number of bilinear coefficients that will be written."""
    upper = np.triu_indices(model.nmodes, k=1)
    values = model.coeff2[upper[1], upper[0]]
    allowed = mask[upper[1], upper[0]]
    return int(np.count_nonzero(allowed & (np.abs(values) >= threshold)))
