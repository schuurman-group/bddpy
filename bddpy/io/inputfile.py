"""
Reader for BDD's ``$keyword`` input file format.

Reproduces the tokeniser in ``iomodules/parsemod.f90`` (``rdinp``) and the
keyword handling in ``kdc/kdc.f90`` (``rdinpfile_kdc``, ``rdfilenames_setfile``
and ``rdfilenames_inpfile``), so that existing input decks run unchanged.

The result is a :class:`bddpy.config.KdcConfig`, which is also what GRaCI
constructs directly. The input file is one way of building a configuration,
not a separate code path.
"""

import os

import numpy as np

from bddpy.config import ConfigError, KdcConfig


#: Characters that form a token on their own, per ``rdinp``.
_DELIMITERS = set('=,()[]{}')


class InputFileError(ValueError):
    """Raised for a malformed input file."""


def tokenise(line, lower=False):
    """
    Split one input line into tokens.

    Delimiter characters become tokens in their own right and everything after
    a ``#`` is discarded, following BDD's ``rdinp``.

    Case is **preserved**, which is a deliberate departure. BDD calls ``rdinp``
    with its default for the input deck and for set files alike, folding every
    token to lower case -- including filenames. A data file named ``Q1R.log``
    is therefore looked up as ``q1r.log`` and not found, on any case-sensitive
    filesystem. Keywords and symmetry labels are matched case-insensitively
    here instead, which keeps existing decks working without breaking
    mixed-case paths.

    Parameters
    ----------
    line : str
    lower : bool, optional
        Fold tokens to lower case. Off by default.

    Returns
    -------
    list of str
    """
    text = line.split('#', 1)[0]

    tokens = []
    current = ''
    for character in text:
        if character in _DELIMITERS:
            if current:
                tokens.append(current)
                current = ''
            tokens.append(character)
        elif character.isspace():
            if current:
                tokens.append(current)
                current = ''
        else:
            current += character
    if current:
        tokens.append(current)

    return [token.lower() for token in tokens] if lower else tokens


def _lines(path, lower=False):
    """Tokenised, non-empty, non-comment lines of a file."""
    with open(path, 'r') as handle:
        raw = handle.read().splitlines()

    result = []
    for line in raw:
        tokens = tokenise(line, lower=lower)
        if tokens:
            result.append(tokens)
    return result


def _section(lines, index, name):
    """
    Collect the lines of a ``$section ... $end`` block.

    Returns
    -------
    body : list of list of str
    index : int
        Index of the line after ``$end``.
    """
    body = []
    index += 1
    while index < len(lines):
        if lines[index][0].lower() == '$end':
            return body, index + 1
        body.append(lines[index])
        index += 1
    raise InputFileError(
        f'End of file reached whilst reading the {name} section')


def _parse_blocks(tokens):
    """
    Parse a ``$blockdiag = {1,2}, {3,4,5}`` argument.

    Returns
    -------
    list of list of int
    """
    blocks = []
    current = None
    for token in tokens:
        if token == '{':
            if current is not None:
                raise InputFileError('nested { in the $blockdiag argument')
            current = []
        elif token == '}':
            if current is None:
                raise InputFileError('unmatched } in the $blockdiag argument')
            blocks.append(current)
            current = None
        elif token == ',':
            continue
        elif current is not None:
            try:
                current.append(int(token))
            except ValueError:
                raise InputFileError(
                    f'expected a state index in the $blockdiag argument, '
                    f'got {token!r}') from None
        else:
            raise InputFileError(
                f'unexpected token {token!r} outside a block in the '
                f'$blockdiag argument')

    if current is not None:
        raise InputFileError('unmatched { in the $blockdiag argument')
    if not blocks:
        raise InputFileError(
            'Error parsing the $blockdiag argument: expected '
            '{i1,...,im} {j1,...,jn} ...')
    return blocks


def read_set_file(path):
    """
    Read a set file listing the output files to be fitted.

    Each line gives a filename, optionally followed by ``rm`` and a list of
    ab initio point indices to exclude from the fit::

        mode1.out rm 5 10 15
        mode2.out
        mode3.out rm 2

    Point indices are one-based and count only displaced geometries: the
    reference geometry, which carries no diabatic potential, is not numbered.

    Returns
    -------
    files : list of str
    removed : dict
        Mapping from position in ``files`` to the list of excluded indices.
        Only files with exclusions appear.
    """
    files = []
    removed = {}

    for index, tokens in enumerate(_lines(path)):
        files.append(tokens[0])
        if len(tokens) > 1 and tokens[1].lower() == 'rm':
            try:
                removed[index] = [int(value) for value in tokens[2:]]
            except ValueError:
                raise InputFileError(
                    f'non-integer point index in the rm list for '
                    f'{tokens[0]} in {path}') from None

    return files, removed


def read(path):
    """
    Read a ``kdc`` input file.

    Parameters
    ----------
    path : str
        Input file. A ``.inp`` extension is appended if the path as given does
        not exist, matching ``kdc.x``.

    Returns
    -------
    bddpy.config.KdcConfig
    """
    if not os.path.exists(path) and os.path.exists(path + '.inp'):
        path = path + '.inp'

    lines = _lines(path)
    directory = os.path.dirname(os.path.abspath(path))

    # The number of states comes from the $q0_ener section, which BDD reads in
    # a separate pass before anything else (get_nsta_kdc).
    energies = _read_q0_energies(lines)
    nsta = len(energies)

    config = KdcConfig(q0_energies=energies, source=path)

    inline_files = []
    set_file = ''

    index = 0
    while index < len(lines):
        tokens = lines[index]
        keyword = tokens[0].lower()

        def argument(offset=1):
            """The value following ``keyword =``."""
            if len(tokens) <= offset + 1 or tokens[offset] != '=':
                raise InputFileError(
                    f'No argument given with the keyword {keyword}')
            return tokens[offset + 1]

        if keyword == '$freqfile':
            config.freqfile = argument()
            index += 1

        elif keyword == '$q0_ener':
            _, index = _section(lines, index, '$q0_ener')

        elif keyword == '$bdfiles':
            if len(tokens) > 1 and tokens[1] == '=':
                set_file = argument()
                index += 1
            else:
                body, index = _section(lines, index, '$bdfiles')
                inline_files = [line[0] for line in body]

        elif keyword == '$shifts':
            body, index = _section(lines, index, '$shifts')
            shifts = np.zeros((nsta, nsta))
            for line in body:
                value, row, column = _value_and_indices(line, 2, '$shifts')
                shifts[row - 1, column - 1] = value
                shifts[column - 1, row - 1] = value
            config.shifts = shifts

        elif keyword == '$transformation':
            body, index = _section(lines, index, '$transformation')
            # Initialised to the identity: only elements that differ from it
            # need be given. Deliberately not symmetrised, unlike $shifts,
            # because U is a general orthogonal matrix.
            matrix = np.eye(nsta)
            for line in body:
                value, row, column = _value_and_indices(
                    line, 2, '$transformation')
                matrix[row - 1, column - 1] = value
            config.transformation = matrix

        elif keyword == '$state_sym':
            body, index = _section(lines, index, '$state_sym')
            labels = [''] * nsta
            for line in body:
                if len(line) < 2:
                    raise InputFileError(
                        '$state_sym lines need a label and a state index')
                labels[int(line[1]) - 1] = line[0]
            config.state_labels = labels

        elif keyword == '$dip_sym':
            body, index = _section(lines, index, '$dip_sym')
            labels = ['', '', '']
            for line in body:
                component = line[1].lower() if len(line) > 1 else ''
                if component not in ('x', 'y', 'z'):
                    raise InputFileError(
                        f'Unknown dipole component: '
                        f'{component}')
                labels['xyz'.index(component)] = line[0]
            config.dipole_labels = labels

        elif keyword == '$q0_dipole':
            body, index = _section(lines, index, '$q0_dipole')
            dipole = np.zeros((nsta, nsta, 3))
            for line in body:
                if len(line) < 5:
                    raise InputFileError(
                        '$q0_dipole lines need x, y, z and two state indices')
                row, column = int(line[3]) - 1, int(line[4]) - 1
                values = [float(value) for value in line[0:3]]
                dipole[row, column, :] = values
                dipole[column, row, :] = values
            config.q0_dipole = dipole

        elif keyword == '$reexpand':
            # The state index is optional and defaults to 1.
            if len(tokens) > 2 and tokens[1] == '=':
                config.reexpand = int(tokens[2])
            else:
                config.reexpand = 1
            index += 1

        elif keyword == '$point_group':
            config.point_group = argument().lower()
            index += 1

        elif keyword == '$weight':
            # Enables weighting; the factor defaults to 1.0.
            config.weight = float(tokens[2]) if (
                len(tokens) > 2 and tokens[1] == '=') else 1.0
            index += 1

        elif keyword == '$label':
            config.label_stem = argument()
            index += 1

        elif keyword == '$blockdiag':
            if len(tokens) < 2 or tokens[1] != '=':
                raise InputFileError(
                    'No argument given with the keyword $blockdiag')
            config.blocks = _parse_blocks(tokens[2:])
            index += 1

        elif keyword == '$blockdiag_algorithm':
            config.blockdiag_algorithm = argument().lower()
            index += 1

        elif keyword == '$cartgrad':
            config.cartgrad = True
            index += 1

        elif keyword == '$order':
            config.order = int(argument())
            index += 1

        elif keyword == '$opfile':
            config.operator_format = argument().lower()
            index += 1

        elif keyword == '$opstates':
            if len(tokens) < 2 or tokens[1] != '=':
                raise InputFileError(
                    'No argument given with the keyword $opstates')
            config.operator_states = [int(token) for token in tokens[2:]
                                      if token != ',']
            index += 1

        else:
            raise InputFileError(f'Unknown keyword: {keyword}')

    # Every path in the deck is resolved relative to the deck itself, so that a
    # calculation can be run from any directory. BDD resolves nothing and must
    # be run from the directory holding the data.
    if config.freqfile:
        config.freqfile = _resolve(config.freqfile, directory)

    if set_file:
        files, removed = read_set_file(_resolve(set_file, directory))
        config.bdfiles = [_resolve(name, directory) for name in files]
        config.removed_points = removed
    else:
        config.bdfiles = [_resolve(name, directory) for name in inline_files]

    return config


def _resolve(name, directory):
    """Interpret a filename relative to the input file's directory."""
    if os.path.isabs(name) or os.path.exists(name):
        return name
    candidate = os.path.join(directory, name)
    return candidate if os.path.exists(candidate) else name


def _read_q0_energies(lines):
    """
    Read the ``$q0_ener`` section.

    BDD determines the number of electronic states this way, in a pass before
    any other keyword is looked at (``get_nsta_kdc``).
    """
    for index, tokens in enumerate(lines):
        if tokens[0].lower() == '$q0_ener':
            body, _ = _section(lines, index, '$q0_ener')
            energies = np.zeros(len(body))
            for line in body:
                if len(line) < 2:
                    raise InputFileError(
                        '$q0_ener lines need an energy and a state index')
                state = int(line[1])
                if not 1 <= state <= len(body):
                    raise InputFileError(
                        f'$q0_ener state index {state} is out of range for '
                        f'{len(body)} states')
                energies[state - 1] = float(line[0])
            return energies

    raise InputFileError('The $q0_ener section could not be found')


def _value_and_indices(line, count, section):
    """Parse a ``<value> <index> <index>`` line."""
    if len(line) < count + 1:
        raise InputFileError(
            f'{section} lines need a value followed by {count} indices')
    return float(line[0]), int(line[1]), int(line[2])
