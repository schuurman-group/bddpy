"""
Tests of the operator writers on constructed models.

The reference decks use one-dimensional cuts, so no bilinear term ever reaches
an operator file in the regression suite. Those paths are covered here, where a
model with known bilinear coefficients can be built directly.
"""

import re

import numpy as np
import pytest

from bddpy import operators
from bddpy.fitting import masks
from bddpy.model import VibronicModel
from bddpy.operators import mctdh, multiqd
from bddpy.symmetry import irreps as ir


@pytest.fixture
def model():
    """
    Three states and three modes, with an off-diagonal bilinear coupling.

    C1 symmetry, so nothing is masked out and every term must appear.
    """
    nsta, nmodes, order = 3, 3, 2

    built = VibronicModel(
        energies=np.array([0.0, 1.5, 2.5]),
        frequencies=np.array([0.10, 0.20, 0.30]),
        coeff1=np.zeros((nmodes, nsta, nsta, order)),
        coeff2=np.zeros((nmodes, nmodes, nsta, nsta)),
    )
    built.coeff1[0, 0, 0, 0] = 0.25
    built.coeff1[1, 0, 1, 0] = built.coeff1[1, 1, 0, 0] = 0.12
    built.coeff1[2, 2, 2, 1] = 0.05          # an order-2 term, for the 1/2!

    # An on-diagonal and an off-diagonal bilinear term.
    built.coeff2[0, 1, 1, 1] = built.coeff2[1, 0, 1, 1] = 0.031
    built.coeff2[0, 2, 0, 2] = built.coeff2[2, 0, 0, 2] = 0.047
    built.coeff2[0, 2, 2, 0] = built.coeff2[2, 0, 2, 0] = 0.047

    built.masks = masks.build(np.zeros(nsta, dtype=int),
                              np.zeros(nmodes, dtype=int), order)
    return built


def _defined_parameters(text):
    """Names on the left-hand side of a ``name = value`` line."""
    found = set()
    for line in text.splitlines():
        match = re.match(r'^([A-Za-z][\w]*)\s*=', line.strip())
        if match:
            found.add(match.group(1))
    return found


def _referenced_parameters(text):
    """Parameter names appearing in operator terms rather than definitions."""
    found = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if re.match(r'^([A-Za-z][\w]*)\s*=', stripped):
            continue
        for name in re.findall(r'\b((?:tau|eta|eps)\w*)', stripped):
            found.add(name)
    return found


class TestParameterConsistency:
    """
    Every parameter an operator term uses must be defined in the same file.

    This is the check that exposes BDD's stale-loop-variable bug: its MultiQD
    off-diagonal bilinear operator term is labelled with a leftover ``s``
    rather than the two states it couples (opermod.f90:1018), so it names a
    parameter that either does not exist or belongs to a different term. The
    parameter section itself gets the label right, so the two disagree.
    """

    @pytest.mark.parametrize('fmt,writer', [('mctdh', mctdh), ('multiqd', multiqd)])
    def test_every_referenced_parameter_is_defined(self, model, fmt, writer,
                                                   tmp_path):
        path = tmp_path / f'test.{fmt}'
        writer.write(model, str(path))
        text = path.read_text()

        defined = _defined_parameters(text)
        referenced = _referenced_parameters(text)

        assert referenced, 'no operator terms found; the test proves nothing'
        assert referenced <= defined, sorted(referenced - defined)

    @pytest.mark.parametrize('fmt,writer', [('mctdh', mctdh), ('multiqd', multiqd)])
    def test_offdiagonal_bilinear_term_names_the_states_it_couples(
            self, model, fmt, writer, tmp_path):
        """
        The coupling is between states 1 and 3, so the parameter must be
        eta_..._1_3 and not eta_..._2_2 or any other leftover.
        """
        path = tmp_path / f'test.{fmt}'
        writer.write(model, str(path))
        text = path.read_text()

        assert 'eta_1_3_1_3' in text
        referenced = _referenced_parameters(text)
        assert 'eta_1_3_1_3' in referenced


class TestMctdh:

    def test_contains_the_required_sections(self, model, tmp_path):
        path = tmp_path / 'test.op'
        mctdh.write(model, str(path))
        text = path.read_text()

        for marker in ('op_define-section', 'parameter-section',
                       'end-parameter-section', 'hamiltonian-section',
                       'end-hamiltonian-section', 'end-operator'):
            assert marker in text

    def test_electronic_degree_of_freedom_follows_the_modes(self, model,
                                                            tmp_path):
        path = tmp_path / 'test.op'
        mctdh.write(model, str(path))
        text = path.read_text()

        assert 'modes| Q1  | Q2  | Q3  | el' in text
        # The electronic DOF is index nmodes + 1, written into a
        # three-character field, so the label carries its trailing spaces.
        assert 'E1    |4    S1&1' in text

    def test_excitation_sections_for_every_excited_state(self, model,
                                                         tmp_path):
        path = tmp_path / 'test.op'
        mctdh.write(model, str(path))
        text = path.read_text()

        assert 'hamiltonian-section_excite2' in text
        assert 'hamiltonian-section_excite3' in text
        assert 'hamiltonian-section_excite4' not in text

    def test_mode_columns_align_past_nine_modes(self, tmp_path):
        """
        Single-digit mode numbers get an extra space so that the columns line
        up once the numbering reaches two digits.
        """
        nsta, nmodes, order = 1, 12, 1
        built = VibronicModel(
            energies=np.zeros(nsta),
            frequencies=np.full(nmodes, 0.1),
            coeff1=np.zeros((nmodes, nsta, nsta, order)),
            coeff2=np.zeros((nmodes, nmodes, nsta, nsta)),
        )
        path = tmp_path / 'test.op'
        mctdh.write(built, str(path))

        lines = [line for line in path.read_text().splitlines()
                 if line.startswith('modes|')]
        assert lines
        # Twelve modes plus the electronic DOF wrap after ten entries.
        assert len(lines) >= 2
        assert ' Q9  |' in lines[0]
        assert ' Q10 |' in lines[1] or ' Q10 |' in lines[0]


class TestMultiqd:

    def test_uses_bra_ket_notation_and_hermitian_shorthand(self, model,
                                                           tmp_path):
        path = tmp_path / 'test.sop'
        multiqd.write(model, str(path))
        text = path.read_text()

        assert '@ sum |i><i|' in text
        assert '+ hc' in text
        # Off-diagonal terms are written once, not for both index orders.
        assert text.count('@ |1><2| + hc') > 0
        assert '@ |2><1|' not in text

    def test_has_no_section_structure(self, model, tmp_path):
        """MultiQD files are flat; the MCTDH section markers must not appear."""
        path = tmp_path / 'test.sop'
        multiqd.write(model, str(path))
        text = path.read_text()

        assert 'parameter-section' not in text
        assert 'hamiltonian-section' not in text

    def test_state_selection_reduces_the_file(self, model, tmp_path):
        full = tmp_path / 'full.sop'
        reduced = tmp_path / 'reduced.sop'
        multiqd.write(model, str(full))
        multiqd.write(model, str(reduced), states=[1, 2])

        assert len(reduced.read_text()) < len(full.read_text())
        assert '|3><3|' not in reduced.read_text()

    def test_prefactors_are_reciprocal_factorials(self, model, tmp_path):
        path = tmp_path / 'test.sop'
        multiqd.write(model, str(path))
        text = path.read_text()

        assert ' 1.000000*tau1_' in text          # 1/1!
        assert ' 0.500000*tau2_' in text          # 1/2!


class TestDispatch:

    def test_write_dispatches_on_format(self, model, tmp_path):
        op = tmp_path / 'a.op'
        sop = tmp_path / 'a.sop'
        operators.write(model, str(op), fmt='mctdh')
        operators.write(model, str(sop), fmt='multiqd')

        assert 'op_define-section' in op.read_text()
        assert 'op_define-section' not in sop.read_text()

    def test_threshold_is_honoured_by_both(self, model, tmp_path):
        for fmt, suffix in (('mctdh', 'op'), ('multiqd', 'sop')):
            fine = tmp_path / f'fine.{suffix}'
            coarse = tmp_path / f'coarse.{suffix}'
            operators.write(model, str(fine), fmt=fmt)
            operators.write(model, str(coarse), fmt=fmt, threshold=1.0)
            assert len(coarse.read_text()) < len(fine.read_text()), fmt


class TestSymmetryFiltering:

    def test_forbidden_terms_are_omitted(self, tmp_path):
        """A term symmetry forbids must not appear, whatever its fitted value."""
        states = ir.irrep_ids('C2v', ['A1', 'B1'])
        modes = ir.irrep_ids('C2v', ['A1', 'B1'])
        order = 1

        built = VibronicModel(
            energies=np.array([0.0, 2.0]),
            frequencies=np.array([0.1, 0.2]),
            coeff1=np.full((2, 2, 2, order), 0.5),
            coeff2=np.zeros((2, 2, 2, 2)),
        )
        built.masks = masks.build(states, modes, order)

        path = tmp_path / 'test.op'
        mctdh.write(built, str(path))
        text = path.read_text()

        # The a1 mode cannot couple an a1 and a b1 state at first order.
        assert 'tau1_1_1_2 ' not in text
        # The b1 mode can.
        assert 'tau1_2_1_2 ' in text
