"""
Phase 4 regression: the MCTDH operator file.

The operator file is machine-read by MCTDH, so it is reproduced byte for byte.
That is the sharpest check available on the whole pipeline: any coefficient
that is wrong, mislabelled, wrongly ordered, or wrongly suppressed by the print
threshold shows up as a diff.
"""

import os

import numpy as np
import pytest

from bddpy import analysis, constants, fit, fitting
from bddpy.io import graci_output, inputfile, logfile, store
from bddpy.operators import mctdh
from bddpy.system import System
from tests import legacy_constants


DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
CH3 = os.path.join(DATA, 'ch3')


def _build(deck, freqfile, symmetry):
    config = inputfile.read(os.path.join(CH3, deck))
    with legacy_constants.legacy():
        system = System.from_hessian(os.path.join(CH3, freqfile),
                                     symmetry=symmetry)
        data = graci_output.read_many(config.bdfiles, system, config.nsta,
                                      removed=config.removed_points)
        model = fit(system, config, data, method='normal_equations')
    return config, system, data, model


@pytest.fixture(scope='module')
def c1():
    return _build('kdc.inp', 'aoforce.out', symmetry=False)


@pytest.fixture(scope='module')
def c2v():
    return _build('kdc_c2v.inp', 'aoforce_c2v.out', symmetry=True)


@pytest.mark.parametrize('deck,reference', [
    ('c1', 'kdc.op.bddpy.ref'),
    ('c2v', 'kdc_c2v.op.bddpy.ref'),
])
def test_operator_file_is_byte_identical(deck, reference, request, tmp_path):
    _, _, _, model = request.getfixturevalue(deck)

    written = tmp_path / 'test.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(written))

    expected = open(os.path.join(CH3, reference)).read()
    assert written.read_text() == expected


def test_operator_file_respects_the_print_threshold(c2v, tmp_path):
    """
    Parameters below the threshold are omitted. Raising it must strictly
    shrink the file, or the threshold is not being consulted.
    """
    _, _, _, model = c2v

    default = tmp_path / 'default.op'
    coarse = tmp_path / 'coarse.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(default))
        mctdh.write(model, str(coarse), threshold=1.0)

    assert len(coarse.read_text()) < len(default.read_text())


def test_symmetry_forbidden_parameters_are_not_written(c2v, tmp_path):
    """
    A forbidden coefficient may be non-zero in the raw fit but must never
    reach the operator file.
    """
    _, _, _, model = c2v

    written = tmp_path / 'test.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(written))
    text = written.read_text()

    forbidden = np.nonzero(~model.masks.coeff1)
    checked = 0
    for mode, first, second, index in zip(*forbidden):
        if second < first:
            continue
        if abs(model.coeff1_fitted[mode, first, second, index]) < 5e-4:
            continue
        label = f'tau{index + 1}_{mode + 1}_{first + 1}_{second + 1} '
        assert label not in text, label
        checked += 1

    assert checked > 0, 'no forbidden-but-significant coefficient to check'


def test_every_allowed_significant_parameter_is_written(c2v, tmp_path):
    """
    The converse: nothing above the threshold may be silently dropped.
    """
    _, _, _, model = c2v

    written = tmp_path / 'test.op'
    with legacy_constants.legacy():
        mctdh.write(model, str(written))
    text = written.read_text()

    expected = 0
    for power in range(1, model.order + 1):
        for state in range(model.nsta):
            for mode in range(model.nmodes):
                value = model.coeff1[mode, state, state, power - 1]
                if not model.masks.coeff1[mode, state, state, power - 1]:
                    continue
                if abs(value) < 5e-4:
                    continue
                label = f'tau{power}_{mode + 1}_{state + 1}_{state + 1} ='
                assert label in text, label
                expected += 1

    assert expected > 0


# ---------------------------------------------------------------------------
# Derived diagnostics
# ---------------------------------------------------------------------------


def _fortran_effective_frequencies(path):
    """Read the effective frequency table out of a Fortran log."""
    values, inside = {}, False
    with open(path) as handle:
        for line in handle:
            if 'Mode' in line and 'Effective Frequency' in line:
                inside = True
                continue
            if inside:
                if line.startswith('++'):
                    break
                fields = [field.strip() for field in line.split('|')]
                if len(fields) == 3 and fields[0].isdigit():
                    values[(int(fields[0]) - 1, int(fields[1]) - 1)] = (
                        float(fields[2].split()[0]),
                        'Imaginary' in fields[2])
    return values


def test_effective_frequencies_match_the_baseline(c2v):
    """
    Effective frequencies come from the fitted second-order coefficients, so
    they moved with the constant term and are pinned against BDDpy's own
    baseline rather than the Fortran log.
    """
    from tests import bddpy_baseline

    _, _, _, model = c2v
    derived = analysis.analyse(model)
    reference = bddpy_baseline.load('kdc_c2v')

    np.testing.assert_allclose(derived.effective_frequencies,
                               reference['effective_frequencies'],
                               rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(derived.imaginary),
                                  reference['imaginary'])


def test_imaginary_frequencies_are_detected(c2v):
    """The ch3 excited states are unbound along some modes, so some are."""
    _, _, _, model = c2v
    derived = analysis.analyse(model)
    assert derived.imaginary.any()


def test_symmetry_violations_are_reported(c2v):
    _, _, _, model = c2v
    violations = analysis.symmetry_violations(model)

    assert violations
    magnitudes = [abs(entry[-1]) for entry in violations]
    assert magnitudes == sorted(magnitudes, reverse=True)


# ---------------------------------------------------------------------------
# Log and store
# ---------------------------------------------------------------------------


def test_log_reports_the_constant_set_it_was_built_with(c2v, tmp_path):
    """
    The model was built under BDD's constants while the default is modern, so
    reading the global at write time would misreport it -- and would convert
    the frequencies with the wrong factor.
    """
    _, _, data, model = c2v

    written = tmp_path / 'test.log'
    logfile.write(model, str(written), data=data)
    text = written.read_text()

    assert 'Constant set          : legacy' in text
    assert '537.1200' in text


def test_log_reports_the_symmetry_frame(c2v, tmp_path):
    _, _, data, model = c2v
    written = tmp_path / 'test.log'
    logfile.write(model, str(written), data=data)
    text = written.read_text()

    assert 'C2v' in text
    assert 'Symmetry frame axes' in text
    assert 'Normal mode symmetries' in text


def test_log_warns_about_forbidden_coefficients(c2v, tmp_path):
    _, _, data, model = c2v
    written = tmp_path / 'test.log'
    logfile.write(model, str(written), data=data)
    assert 'forbidden by symmetry' in written.read_text()


def test_store_round_trip(c2v, tmp_path):
    _, system, data, model = c2v

    path = tmp_path / 'test.h5'
    store.save(str(path), model, data=data)
    back = store.load(str(path))

    np.testing.assert_array_equal(back['model']['coeff1'], model.coeff1)
    np.testing.assert_array_equal(back['model']['coeff2'], model.coeff2)
    np.testing.assert_array_equal(back['data']['diabpot'], data.diabpot)
    np.testing.assert_array_equal(back['system']['coonm'], system.coonm)


def test_store_records_provenance(c2v, tmp_path):
    """
    The binary .dat carried none of this, so a file could not be interpreted
    without knowing how it was produced.
    """
    _, _, data, model = c2v

    path = tmp_path / 'test.h5'
    with legacy_constants.legacy():
        store.save(str(path), model, data=data)
    back = store.load(str(path))

    assert back['attrs']['format'] == 'bddpy'
    assert back['attrs']['constants'] == 'legacy'
    assert back['system']['attrs']['point_group'] == 'C2v'
    assert 'mode_irreps' in back['system']
    assert 'masks' in back['model']


def test_store_rejects_a_foreign_file(tmp_path):
    import h5py

    path = tmp_path / 'other.h5'
    with h5py.File(path, 'w') as handle:
        handle.create_dataset('x', data=[1.0])

    with pytest.raises(ValueError, match='not a BDDpy parameter file'):
        store.load(str(path))


# ---------------------------------------------------------------------------
# MultiQD
# ---------------------------------------------------------------------------


def test_multiqd_file_is_byte_identical(c2v, tmp_path):
    from bddpy.operators import multiqd

    _, _, _, model = c2v
    written = tmp_path / 'test.sop'
    with legacy_constants.legacy():
        multiqd.write(model, str(written))

    expected = open(os.path.join(CH3, 'kdc_c2v.sop.bddpy.ref')).read()
    assert written.read_text() == expected


def test_multiqd_reduced_state_set_is_byte_identical(c2v, tmp_path):
    """
    ``$opstates`` selects a subset. The parameter labels keep the original
    state indices while the operator terms renumber contiguously, so getting
    either wrong produces a file that refers to undefined parameters.
    """
    from bddpy.operators import multiqd

    _, _, _, model = c2v
    written = tmp_path / 'test.sop'
    with legacy_constants.legacy():
        multiqd.write(model, str(written), states=[1, 2, 4])

    expected = open(os.path.join(CH3, 'kdc_c2v_opstates.sop.bddpy.ref')).read()
    assert written.read_text() == expected


def test_multiqd_renumbers_operator_terms_but_not_labels(c2v, tmp_path):
    """The convention, pinned explicitly rather than only via byte identity."""
    from bddpy.operators import multiqd

    _, _, _, model = c2v
    written = tmp_path / 'test.sop'
    with legacy_constants.legacy():
        multiqd.write(model, str(written), states=[1, 2, 4])
    text = written.read_text()

    # State 4 keeps its index in the parameter label...
    assert 'E4   = ' in text
    # ...but is the third state in the operator terms.
    assert 'E4   * |3><3|' in text
    # and no term may refer to a fourth state, since only three are present.
    assert '|4><4|' not in text


def test_mctdh_rejects_a_reduced_state_set(c2v, tmp_path):
    from bddpy import operators

    _, _, _, model = c2v
    with pytest.raises(ValueError, match='requires every electronic state'):
        operators.write(model, str(tmp_path / 'x.op'), fmt='mctdh',
                        states=[1, 2])


def test_unknown_operator_format_is_rejected(c2v, tmp_path):
    from bddpy import operators

    _, _, _, model = c2v
    with pytest.raises(ValueError, match='unknown operator file format'):
        operators.write(model, str(tmp_path / 'x'), fmt='nonsense')
