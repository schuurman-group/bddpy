"""
Writer for MultiQD operator files.

Reproduces BDD's ``wroper_multiqd`` (``kdc/opermod.f90:741``). The format is
flatter than MCTDH's: there are no sections, just parameter definitions
followed by operator terms written in a bra-ket notation.

Two conventions distinguish it from the MCTDH writer.

*Reduced state sets.* ``$opstates`` selects a subset of the electronic states.
Parameter *labels* keep the original state indices, but the operator terms
renumber the selected states contiguously from one. With ``$opstates = 1,2,4``
the fourth state's energy is written ``E4`` but its operator term is
``E4 * |3><3|``.

*Hermiticity.* Off-diagonal terms are written once and marked ``+ hc`` rather
than being emitted for both index orders.
"""

import numpy as np

from bddpy import tolerances


def _i3(value):
    """An integer written to a three-character field and left-justified."""
    return f'{value:>3}'.strip().ljust(3)


def _f9_6(value):
    """A real in Fortran's ``F9.6``."""
    return f'{value:9.6f}'


def write(model, path, states=None, threshold=None):
    """
    Write a MultiQD operator file.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    path : str
    states : sequence of int, optional
        One-based indices of the electronic states to include. Defaults to all.
    threshold : float, optional
        Parameters smaller than this in magnitude are omitted, in eV.
    """
    if threshold is None:
        threshold = tolerances.thresholds.operator_parameter

    with open(path, 'w') as handle:
        handle.write('\n'.join(render(model, states, threshold)) + '\n')


def render(model, states, threshold):
    """Build the operator file as a list of lines."""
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

    if states is None:
        states = list(range(1, nsta + 1))
    selected = [state - 1 for state in states]

    # Position of each selected state in the emitted, contiguous numbering.
    position = {state: index + 1 for index, state in enumerate(selected)}

    masks = model.masks
    coeff1_mask = (masks.coeff1 if masks is not None
                   else np.ones(model.coeff1.shape, dtype=bool))
    coeff2_mask = (masks.coeff2 if masks is not None
                   else np.ones(model.coeff2.shape, dtype=bool))

    unit = ' ev  '
    lines = []

    def allowed(value, flag):
        return flag and abs(value) >= threshold

    # -- parameters ---------------------------------------------------------
    lines.append('# Frequencies')
    for mode in range(nmodes):
        lines.append(f'omega_{_i3(mode + 1)} ='
                     f'{_f9_6(model.frequencies[mode])}{unit}')

    lines += ['', '# Energies']
    for state in selected:
        lines.append(f'E{_i3(state + 1)} = {_f9_6(model.energies[state])}{unit}')

    has_offdiagonal = (model.energies_off is not None
                       and np.any(model.energies_off))
    if has_offdiagonal:
        lines += ['', '# Off-diagonal zeroth-order constants']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                value = model.energies_off[upper, lower]
                if abs(value) < threshold:
                    continue
                lines.append(f'eps_{lower + 1}_{upper + 1} = '
                             f'{_f9_6(value)}{unit}')

    for power in range(1, order + 1):
        lines += ['', f'# Order-{power} on-diagonal one-mode coupling '
                      f'coefficients']
        for state in selected:
            for mode in range(nmodes):
                value = model.coeff1[mode, state, state, power - 1]
                if not allowed(value,
                               coeff1_mask[mode, state, state, power - 1]):
                    continue
                lines.append(
                    f'tau{power}_{mode + 1}_{state + 1}_{state + 1} = '
                    f'{_f9_6(value)}{unit}')

    for power in range(1, order + 1):
        lines += ['', f'# Order-{power} off-diagonal one-mode coupling '
                      f'coefficients']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                for mode in range(nmodes):
                    value = model.coeff1[mode, upper, lower, power - 1]
                    if not allowed(
                            value, coeff1_mask[mode, upper, lower, power - 1]):
                        continue
                    lines.append(
                        f'tau{power}_{mode + 1}_{lower + 1}_{upper + 1} = '
                        f'{_f9_6(value)}{unit}')

    bilinear = _bilinear_count(model, coeff2_mask, selected, position,
                               threshold)
    if bilinear:
        lines += ['', '# Order-2 on-diagonal two-mode coupling coefficients']
        for state in selected:
            for second in range(nmodes - 1):
                for first in range(second + 1, nmodes):
                    value = model.coeff2[first, second, state, state]
                    if not allowed(value,
                                   coeff2_mask[first, second, state, state]):
                        continue
                    lines.append(
                        f'eta_{second + 1}_{first + 1}_{state + 1}_'
                        f'{state + 1} = {_f9_6(value)}{unit}')

        lines += ['', '# Order-2 off-diagonal two-mode coupling coefficients']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                for second in range(nmodes - 1):
                    for first in range(second + 1, nmodes):
                        value = model.coeff2[first, second, upper, lower]
                        if not allowed(
                                value,
                                coeff2_mask[first, second, upper, lower]):
                            continue
                        lines.append(
                            f'eta_{second + 1}_{first + 1}_{lower + 1}_'
                            f'{upper + 1} = {_f9_6(value)}{unit}')

    # -- operator terms -----------------------------------------------------
    lines += ['', '# Kinetic energy']
    for mode in range(nmodes):
        lines.append(f'-0.5*omega_{_i3(mode + 1)} * d2q_{_i3(mode + 1)}'
                     f' @ sum |i><i|')

    lines += ['', '# Zeroth-order potential: VEEs']
    for state in selected:
        index = position[state]
        lines.append(f'E{_i3(state + 1)} * |{index}><{index}|')

    if has_offdiagonal:
        lines += ['', '# Zeroth-order potential: off-diagonal couplings']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                if abs(model.energies_off[upper, lower]) < threshold:
                    continue
                lines.append(f'eps_{lower + 1}_{upper + 1} @ '
                             f'|{position[lower]}><{position[upper]}| + hc')

    lines += ['', '# Zeroth-order potential: Harmonic oscillators']
    for mode in range(nmodes):
        lines.append(f'0.5*omega_{_i3(mode + 1)} * q_{mode + 1}^2'
                     f' @ sum |i><i|')

    factorial = 1
    for power in range(1, order + 1):
        factorial *= power
        prefactor = _f9_6(1.0 / factorial)
        lines += ['', f'# Order-{power} on-diagonal one-mode coupling '
                      f'coefficients']
        for state in selected:
            index = position[state]
            for mode in range(nmodes):
                value = model.coeff1[mode, state, state, power - 1]
                if not allowed(value,
                               coeff1_mask[mode, state, state, power - 1]):
                    continue
                lines.append(
                    f'{prefactor}*tau{power}_{mode + 1}_{state + 1}_'
                    f'{state + 1} * q_{mode + 1}^{power} @ |{index}><{index}|')

    factorial = 1
    for power in range(1, order + 1):
        factorial *= power
        prefactor = _f9_6(1.0 / factorial)
        lines += ['', f'# Order-{power} off-diagonal one-mode coupling '
                      f'coefficients']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                for mode in range(nmodes):
                    value = model.coeff1[mode, upper, lower, power - 1]
                    if not allowed(
                            value, coeff1_mask[mode, upper, lower, power - 1]):
                        continue
                    lines.append(
                        f'{prefactor}*tau{power}_{mode + 1}_{lower + 1}_'
                        f'{upper + 1} * q_{mode + 1}^{power} @ '
                        f'|{position[lower]}><{position[upper]}| + hc')

    if bilinear:
        lines += ['', '# Order-2 on-diagonal two-mode coupling coefficients']
        for state in selected:
            index = position[state]
            for second in range(nmodes - 1):
                for first in range(second + 1, nmodes):
                    value = model.coeff2[first, second, state, state]
                    if not allowed(value,
                                   coeff2_mask[first, second, state, state]):
                        continue
                    lines.append(
                        f'eta_{second + 1}_{first + 1}_{state + 1}_'
                        f'{state + 1}  * q_{second + 1} @ q_{first + 1} @ '
                        f'|{index}><{index}|')

        lines += ['', '# Order-2 off-diagonal two-mode coupling coefficients']
        for lower in selected:
            for upper in selected:
                if position[upper] <= position[lower]:
                    continue
                for second in range(nmodes - 1):
                    for first in range(second + 1, nmodes):
                        value = model.coeff2[first, second, upper, lower]
                        if not allowed(
                                value,
                                coeff2_mask[first, second, upper, lower]):
                            continue
                        # BDD labels this term with a stale loop variable `s`
                        # left over from the on-diagonal block above
                        # (opermod.f90:1018), rather than the two states the
                        # term actually couples. The parameter it refers to is
                        # then either undefined or the wrong one. The parameter
                        # section a few hundred lines earlier gets it right, so
                        # the two disagree. Written correctly here.
                        lines.append(
                            f'eta_{second + 1}_{first + 1}_{lower + 1}_'
                            f'{upper + 1}  * q_{second + 1} @ q_{first + 1} @ '
                            f'|{position[lower]}><{position[upper]}| + hc')

    return lines


def _bilinear_count(model, mask, selected, position, threshold):
    """Number of bilinear coefficients that will be written."""
    count = 0
    nmodes = model.nmodes

    for state in selected:
        for second in range(nmodes - 1):
            for first in range(second + 1, nmodes):
                if (mask[first, second, state, state]
                        and abs(model.coeff2[first, second, state, state])
                        >= threshold):
                    count += 1

    for lower in selected:
        for upper in selected:
            if position[upper] <= position[lower]:
                continue
            for second in range(nmodes - 1):
                for first in range(second + 1, nmodes):
                    if (mask[first, second, upper, lower]
                            and abs(model.coeff2[first, second, upper, lower])
                            >= threshold):
                        count += 1

    return count
