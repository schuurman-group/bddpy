"""
Human-readable log of a fit.

Unlike the operator file, which is machine-read and reproduced byte for byte,
the log is for people. BDDpy writes its own layout rather than imitating BDD's,
and reports several things BDD does not: the detected point group and the
orientation it is expressed in, the derived mode symmetries, which modes had no
ab initio points, and any fit that fell back to a pseudo-inverse.

The numbers themselves are the same, and the regression suite checks them
against the values in BDD's log.
"""

import numpy as np

from bddpy import analysis as _analysis
from bddpy import constants, tolerances


def _rule(width=72, character='='):
    return character * width


def _section(title, width=72):
    return ['', _rule(width), f'  {title}', _rule(width)]


def render(model, data=None):
    """
    Build the log as a list of lines.

    Parameters
    ----------
    model : bddpy.model.VibronicModel
    data : bddpy.data.DiabaticData, optional
        Included so that the point distribution can be reported.

    Returns
    -------
    list of str
    """
    lines = ['BDDpy: vibronic coupling Hamiltonian from block diagonalisation '
             'diabatisation']

    lines += _section('System')
    if model.system is not None:
        lines.append('')
        lines.append(model.system.describe())

    lines += _section('Fit')
    lines.append('')
    lines.append(f'  Electronic states     : {model.nsta}')
    lines.append(f'  Normal modes          : {model.nmodes}')
    lines.append(f'  Expansion order       : {model.order}')
    active = getattr(model.system, 'constants', None) or constants.active
    lines.append(f'  Constant set          : {active.name}')
    if data is not None:
        lines.append(f'  Ab initio points      : {data.ngeom}')

    lines += _point_distribution(model, data)
    lines += _parameter_counts(model)
    lines += _rmsd_table(model)

    derived = _analysis.analyse(model)
    lines += _energy_table(model)
    lines += _effective_frequencies(model, derived)
    lines += _mode_ranking(model, derived)
    lines += _warnings(model)

    lines.append('')
    return lines


def _point_distribution(model, data):
    if data is None:
        return []

    from bddpy.fitting import indices

    one_mode, two_mode, unused, origin = indices.classify(data.qvec)
    lines = ['']
    lines.append(indices.describe(one_mode, two_mode, unused, model.nmodes,
                                  origin=origin))
    return lines


def _parameter_counts(model):
    if model.masks is None:
        return []

    counts = model.masks.counts()
    lines = ['', '  Symmetry-allowed parameters:']
    for name, value in counts.items():
        lines.append(f'      {name:8s}: {value}')

    total = model.masks.coeff1.size
    allowed = int(model.masks.coeff1.sum())
    lines.append(f'      {allowed} of {total} one-mode coefficients are '
                 f'allowed by symmetry')
    return lines


def _rmsd_table(model):
    lines = _section('Fit RMSDs (adiabatic energies, eV)')
    lines.append('')
    lines.append(f'  Total: {model.rmsd:.4E}')

    if model.rmsd_1mode:
        lines += ['', '  ' + _rule(30, '-'),
                  '   Mode |  RMSD (eV)',
                  '  ' + _rule(30, '-')]
        for mode in sorted(model.rmsd_1mode):
            lines.append(f'   {mode + 1:4d} |  {model.rmsd_1mode[mode]:.4E}')
        lines.append('  ' + _rule(30, '-'))

    if model.rmsd_2mode:
        lines += ['', '  ' + _rule(36, '-'),
                  '   Modes      |  RMSD (eV)',
                  '  ' + _rule(36, '-')]
        for (first, second) in sorted(model.rmsd_2mode):
            value = model.rmsd_2mode[(first, second)]
            lines.append(f'   {first + 1:4d},{second + 1:<5d} |  {value:.4E}')
        lines.append('  ' + _rule(36, '-'))

    return lines


def _energy_table(model):
    lines = _section('Vertical excitation energies (eV)')
    lines += ['', '  ' + _rule(28, '-'),
              '   State |  Energy',
              '  ' + _rule(28, '-')]
    for state in range(model.nsta):
        lines.append(f'   {state + 1:5d} |  {model.energies[state]:10.6f}')
    lines.append('  ' + _rule(28, '-'))
    return lines


def _effective_frequencies(model, derived):
    lines = _section('Effective frequencies (eV)')
    lines += ['', '  ' + _rule(44, '-'),
              '   Mode |  State |  Effective frequency',
              '  ' + _rule(44, '-')]

    for state in range(model.nsta):
        for mode in range(model.nmodes):
            value = derived.effective_frequencies[mode, state]
            flag = '  (imaginary)' if derived.imaginary[mode, state] else ''
            lines.append(f'   {mode + 1:4d} |  {state + 1:5d} |  '
                         f'{value:8.4f}{flag}')
        lines.append('  ' + _rule(44, '-'))

    if derived.imaginary.any():
        lines += ['',
                  '  An imaginary effective frequency means the diabatic '
                  'surface has negative',
                  '  curvature along that mode, so the reference geometry is '
                  'not a minimum on it.']
    return lines


def _mode_ranking(model, derived):
    lines = _section('Relative spectroscopic importance of the normal modes')
    lines.append('')
    lines.append('  Ranked by the largest symmetry-allowed first-order '
                 'coupling involving')
    lines.append('  each mode, divided by that mode\'s effective frequency.')

    for state in range(model.nsta):
        lines += ['', f'  State {state + 1}:',
                  '  ' + _rule(30, '-'),
                  '   Mode |  Max. value',
                  '  ' + _rule(30, '-')]
        for mode in derived.ranked_modes(state):
            value = derived.importance[mode, state]
            if value <= 0.0:
                continue
            lines.append(f'   {mode + 1:4d} |  {value:10.4f}')
        lines.append('  ' + _rule(30, '-'))

    return lines


def _warnings(model):
    lines = []
    messages = []

    violations = _analysis.symmetry_violations(model)
    if violations:
        threshold = tolerances.thresholds.symmetry_violation
        messages.append(
            f'{len(violations)} fitted coefficient(s) exceed {threshold:g} eV '
            f'despite being forbidden by symmetry. They are excluded from the '
            f'model. A large value indicates a problem with the symmetry '
            f'assignment, the ab initio data, or the diabatisation.')
        for mode, first, second, order, value in violations[:10]:
            messages.append(
                f'    mode {mode + 1}, states {first + 1}-{second + 1}, '
                f'order {order}: {value:+.6f} eV')
        if len(violations) > 10:
            messages.append(f'    ... and {len(violations) - 10} more')

    rank_deficient = getattr(model, 'rank_deficient', None)
    if rank_deficient:
        messages.append(
            f'{len(rank_deficient)} fit(s) were rank deficient and used a '
            f'pseudo-inverse. Some expansion coefficients are not determined '
            f'by the data; consider more points or a lower expansion order.')

    unused = getattr(model, 'unused_points', None)
    if unused is not None and len(unused):
        messages.append(
            f'{len(unused)} ab initio point(s) lie on no one- or two-mode cut '
            f'and took no part in the fit.')

    if model.masks is not None:
        never_fitted = [mode + 1 for mode in range(model.nmodes)
                        if not model.rmsd_1mode or mode not in model.rmsd_1mode]
        if never_fitted:
            messages.append(
                f'Mode(s) {", ".join(str(m) for m in never_fitted)} had no ab '
                f'initio points. They keep their harmonic potential; no '
                f'anharmonic or coupling terms were determined for them.')

    if messages:
        lines += _section('Warnings')
        lines.append('')
        for message in messages:
            lines.append(f'  {message}' if message.startswith('    ')
                         else f'  * {message}')

    return lines


def write(model, path, data=None):
    """Write the log file."""
    with open(path, 'w') as handle:
        handle.write('\n'.join(render(model, data=data)) + '\n')
