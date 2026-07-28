"""
Tests of the ``$keyword`` input file reader.

Existing decks must run unchanged, so the tokeniser's quirks are reproduced
rather than corrected, and the tests pin them down deliberately.
"""

import os

import numpy as np
import pytest

from bddpy.config import ConfigError
from bddpy.io import inputfile
from bddpy.io.inputfile import InputFileError, tokenise


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------


def test_delimiters_become_their_own_tokens():
    assert tokenise('$order = 4') == ['$order', '=', '4']
    assert tokenise('$opstates = 1 , 2 , 3') == [
        '$opstates', '=', '1', ',', '2', ',', '3']


def test_braces_are_tokens():
    assert tokenise('$blockdiag = {1,2}, {3,4}') == [
        '$blockdiag', '=', '{', '1', ',', '2', '}', ',',
        '{', '3', ',', '4', '}']


def test_delimiters_split_adjacent_text():
    """No whitespace is needed around a delimiter."""
    assert tokenise('$order=4') == ['$order', '=', '4']


def test_comments_are_stripped():
    assert tokenise('$order = 4  # sixth order is the default') == [
        '$order', '=', '4']
    assert tokenise('# entirely a comment') == []


def test_case_is_preserved():
    """
    A deliberate departure from BDD, which folds every token to lower case
    using the same tokeniser for decks and set files alike. That silently
    mangles filenames: a data file named Q1R.log is looked up as q1r.log and
    not found on any case-sensitive filesystem.
    """
    assert tokenise('$freqfile = Freq.OUT') == ['$freqfile', '=', 'Freq.OUT']
    assert tokenise('$state_sym B1 2') == ['$state_sym', 'B1', '2']


def test_lowercasing_can_still_be_requested():
    assert tokenise('$freqfile = Freq.OUT', lower=True) == [
        '$freqfile', '=', 'freq.out']


def test_keywords_are_matched_case_insensitively(tmp_path):
    text = BASE.replace('$point_group', '$POINT_GROUP')
    assert inputfile.read(_write(tmp_path, text)).point_group == 'c2v'


def test_mixed_case_filenames_survive(tmp_path):
    """The bug that motivated preserving case."""
    (tmp_path / 'Files.SET').write_text('Q1R.log\nQ1L.log\n')
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$bdfiles = Files.SET\n'))
    assert [os.path.basename(name) for name in config.bdfiles] == [
        'Q1R.log', 'Q1L.log']


def test_tabs_and_runs_of_spaces_separate_tokens():
    assert tokenise('  a\t\tb   c ') == ['a', 'b', 'c']


# ---------------------------------------------------------------------------
# Sections and keywords
# ---------------------------------------------------------------------------


def _write(tmp_path, text, name='kdc.inp'):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


BASE = """
$q0_ener
 -78.267243 1
 -77.999755 2
 -77.966886 3
$end

$point_group = c2v

$state_sym
 A1 1
 B1 2
 A1 3
$end
"""


def test_number_of_states_comes_from_q0_ener(tmp_path):
    config = inputfile.read(_write(tmp_path, BASE))
    assert config.nsta == 3
    np.testing.assert_allclose(
        config.q0_energies, [-78.267243, -77.999755, -77.966886])


def test_q0_energies_are_placed_by_state_index(tmp_path):
    """The index on each line places the energy; order is not assumed."""
    text = """
$q0_ener
 -77.9 2
 -78.2 1
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    np.testing.assert_allclose(config.q0_energies, [-78.2, -77.9])


def test_missing_q0_ener_is_an_error(tmp_path):
    with pytest.raises(InputFileError, match=r'\$q0_ener section could not'):
        inputfile.read(_write(tmp_path, '$point_group = c1\n'))


def test_unterminated_section_is_an_error(tmp_path):
    with pytest.raises(InputFileError, match='End of file reached'):
        inputfile.read(_write(tmp_path, '$q0_ener\n -78.0 1\n'))


def test_unknown_keyword_is_an_error(tmp_path):
    """
    $algorithm is the specific case that matters: existing decks carry it, but
    current kdc.x rejects it, and so must BDDpy.
    """
    with pytest.raises(InputFileError, match='Unknown keyword'):
        inputfile.read(_write(tmp_path, BASE + '\n$algorithm = normal\n'))


def test_keyword_without_argument_is_an_error(tmp_path):
    with pytest.raises(InputFileError, match='No argument given'):
        inputfile.read(_write(tmp_path, BASE + '\n$order\n'))


def test_defaults(tmp_path):
    config = inputfile.read(_write(tmp_path, BASE))
    assert config.order == 6
    assert config.operator_format == 'mctdh'
    assert config.blockdiag_algorithm == 'svd'
    assert config.weight is None
    assert config.reexpand is None
    assert config.blocks is None
    assert config.cartgrad is False
    assert config.operator_states is None


def test_blockdiag_defaults_to_svd(tmp_path):
    """
    BDD's code defaults to invsqrt while its documentation claims svd. BDDpy
    follows the documentation, because the two forms are equivalent only in
    exact arithmetic and the inverse-square-root one fails wherever a diagonal
    block of the eigenvector matrix is singular.
    """
    assert inputfile.read(_write(tmp_path, BASE)).blockdiag_algorithm == 'svd'


def test_shifts_are_symmetrised(tmp_path):
    text = BASE + """
$shifts
 0.1  1 2
 -0.05 2 3
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    assert config.shifts[0, 1] == config.shifts[1, 0] == pytest.approx(0.1)
    assert config.shifts[1, 2] == config.shifts[2, 1] == pytest.approx(-0.05)


def test_transformation_is_not_symmetrised(tmp_path):
    """
    Unlike $shifts, U is a general orthogonal matrix, so each element stands
    alone. It starts from the identity, so only differences need be given.
    """
    root = np.sqrt(0.5)
    text = BASE + f"""
$transformation
 {root}  2 2
 -{root} 2 3
 {root}  3 2
 {root}  3 3
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    assert config.transformation[0, 0] == pytest.approx(1.0)
    assert config.transformation[1, 2] == pytest.approx(-root)
    assert config.transformation[2, 1] == pytest.approx(root)


def test_non_orthogonal_transformation_is_rejected(tmp_path):
    text = BASE + """
$transformation
 2.0  2 2
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    with pytest.raises(ConfigError, match='not orthogonal'):
        config.validate()


def test_blockdiag_blocks(tmp_path):
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$blockdiag = {1, 2}, {3}\n'))
    assert config.blocks == [[1, 2], [3]]


def test_blockdiag_without_braces_is_an_error(tmp_path):
    with pytest.raises(InputFileError, match=r'\$blockdiag'):
        inputfile.read(_write(tmp_path, BASE + '\n$blockdiag = 1, 2\n'))


def test_overlapping_blocks_are_rejected(tmp_path):
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$blockdiag = {1, 2}, {2, 3}\n'))
    with pytest.raises(ConfigError, match='share one or more states'):
        config.validate()


def test_weight_defaults_to_one(tmp_path):
    assert inputfile.read(_write(tmp_path, BASE + '\n$weight\n')).weight == 1.0
    assert inputfile.read(
        _write(tmp_path, BASE + '\n$weight = 0.5\n')).weight == 0.5


def test_reexpand_defaults_to_state_one(tmp_path):
    assert inputfile.read(_write(tmp_path, BASE + '\n$reexpand\n')).reexpand == 1
    assert inputfile.read(
        _write(tmp_path, BASE + '\n$reexpand = 2\n')).reexpand == 2


def test_reexpand_state_out_of_range_is_rejected(tmp_path):
    config = inputfile.read(_write(tmp_path, BASE + '\n$reexpand = 9\n'))
    with pytest.raises(ConfigError, match='Invalid state index'):
        config.validate()


def test_reexpand_conflicts_are_rejected(tmp_path):
    text = BASE + """
$reexpand

$dip_sym
 B1 x
 B1 y
 A1 z
$end

$q0_dipole
 0.0 0.0 0.5 1 1
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    with pytest.raises(ConfigError, match='not currently compatible'):
        config.validate()


def test_dipole_sections(tmp_path):
    text = BASE + """
$dip_sym
 B1 x
 B2 y
 A1 z
$end

$q0_dipole
 0.1 0.2 0.3 1 2
$end
"""
    config = inputfile.read(_write(tmp_path, text))
    assert config.dipole_labels == ['B1', 'B2', 'A1']
    assert config.fit_dipoles
    np.testing.assert_allclose(config.q0_dipole[0, 1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(config.q0_dipole[1, 0], [0.1, 0.2, 0.3])


def test_unknown_dipole_component_is_an_error(tmp_path):
    text = BASE + '\n$dip_sym\n B1 w\n$end\n'
    with pytest.raises(InputFileError, match='Unknown dipole component'):
        inputfile.read(_write(tmp_path, text))


def test_opstates(tmp_path):
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$opfile = multiqd\n$opstates = 1 , 3\n'))
    assert config.operator_states == [1, 3]


def test_reduced_opstates_rejected_for_mctdh(tmp_path):
    config = inputfile.read(_write(tmp_path, BASE + '\n$opstates = 1 , 2\n'))
    with pytest.raises(ConfigError, match='reduced number of states'):
        config.validate()


def test_unknown_operator_format_is_rejected(tmp_path):
    config = inputfile.read(_write(tmp_path, BASE + '\n$opfile = nonsense\n'))
    with pytest.raises(ConfigError, match='unrecognised operator file type'):
        config.validate()


def test_inline_bdfiles(tmp_path):
    text = BASE + '\n$bdfiles\n one.log\n two.log\n$end\n'
    config = inputfile.read(_write(tmp_path, text))
    assert [os.path.basename(name) for name in config.bdfiles] == [
        'one.log', 'two.log']


# ---------------------------------------------------------------------------
# Set files
# ---------------------------------------------------------------------------


def test_set_file_with_removed_points(tmp_path):
    (tmp_path / 'files.set').write_text(
        'mode1.log rm 5 10 15\nmode2.log\nmode3.log rm 2\n')
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$bdfiles = files.set\n'))

    assert [os.path.basename(name) for name in config.bdfiles] == [
        'mode1.log', 'mode2.log', 'mode3.log']
    assert config.removed_points == {0: [5, 10, 15], 2: [2]}


def test_set_file_without_removals(tmp_path):
    (tmp_path / 'files.set').write_text('a.log\nb.log\n')
    config = inputfile.read(
        _write(tmp_path, BASE + '\n$bdfiles = files.set\n'))
    assert config.removed_points == {}


def test_set_file_comments_are_ignored(tmp_path):
    (tmp_path / 'files.set').write_text('# header\na.log\n\nb.log\n')
    files, removed = inputfile.read_set_file(str(tmp_path / 'files.set'))
    assert files == ['a.log', 'b.log']


# ---------------------------------------------------------------------------
# The real deck
# ---------------------------------------------------------------------------


def test_reads_the_ch3_deck():
    config = inputfile.read(os.path.join(CH3, 'kdc.inp'))

    assert config.nsta == 7
    assert config.order == 6
    assert config.point_group == 'c1'
    assert config.state_labels == ['A'] * 7
    # Paths are resolved relative to the deck, so the deck can be run
    # from any directory.
    assert os.path.basename(config.freqfile) == 'aoforce.out'
    assert os.path.exists(config.freqfile)
    assert len(config.bdfiles) == 12
    assert config.removed_points == {}
    config.validate(standalone=True)


def test_inp_extension_is_appended():
    stem = os.path.join(CH3, 'kdc')
    assert not os.path.exists(stem)
    assert inputfile.read(stem).nsta == 7
