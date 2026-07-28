"""Shared test geometries."""

import numpy as np
import pytest


def _molecule(coords, numbers):
    return np.array(coords, dtype=float), np.array(numbers, dtype=int)


#: Reference geometries, in Angstrom, each with its expected abelian point
#: group. Chosen to cover every supported group plus the reductions from
#: non-abelian and linear cases.
GEOMETRIES = {
    'water': (
        _molecule([[0.0,  0.000,  0.117],
                   [0.0,  0.757, -0.469],
                   [0.0, -0.757, -0.469]], [8, 1, 1]),
        'C2v',
    ),
    'hypofluorous': (
        # Same frame as water but with one hydrogen replaced, breaking the C2.
        _molecule([[0.0,  0.000,  0.117],
                   [0.0,  0.757, -0.469],
                   [0.0, -0.757, -0.469]], [8, 1, 9]),
        'Cs',
    ),
    'ethylene': (
        _molecule([[0.0,  0.0000,  0.6695],
                   [0.0,  0.0000, -0.6695],
                   [0.0,  0.9289,  1.2321],
                   [0.0, -0.9289,  1.2321],
                   [0.0,  0.9289, -1.2321],
                   [0.0, -0.9289, -1.2321]], [6, 6, 1, 1, 1, 1]),
        'D2h',
    ),
    'ammonia': (
        _molecule([[0.0000,  0.0000,  0.1173],
                   [0.0000,  0.9377, -0.2737],
                   [0.8121, -0.4689, -0.2737],
                   [-0.8121, -0.4689, -0.2737]], [7, 1, 1, 1]),
        'Cs',
    ),
    'acetylene': (
        _molecule([[0.0, 0.0,  0.60],
                   [0.0, 0.0, -0.60],
                   [0.0, 0.0,  1.66],
                   [0.0, 0.0, -1.66]], [6, 6, 1, 1]),
        'D2h',
    ),
    'asymmetric': (
        _molecule([[0.0,  0.0,  0.0],
                   [1.0,  0.1,  0.2],
                   [-0.5, 1.1,  0.3],
                   [-0.4, -0.9, 0.8],
                   [0.2,  0.3, -1.4]], [6, 1, 7, 8, 16]),
        'C1',
    ),
}


def _benzene():
    angles = np.arange(6) * np.pi / 3.0
    carbons = np.array([[1.39 * np.cos(a), 1.39 * np.sin(a), 0.0]
                        for a in angles])
    hydrogens = np.array([[2.46 * np.cos(a), 2.46 * np.sin(a), 0.0]
                          for a in angles])
    coords = np.vstack((carbons, hydrogens))
    numbers = np.array([6] * 6 + [1] * 6)
    return coords, numbers


GEOMETRIES['benzene'] = (_benzene(), 'D2h')


@pytest.fixture(params=sorted(GEOMETRIES))
def molecule(request):
    """Each reference geometry in turn, as (name, coords, numbers, group)."""
    name = request.param
    (coords, numbers), group = GEOMETRIES[name]
    return name, coords, numbers, group


@pytest.fixture
def water():
    (coords, numbers), group = GEOMETRIES['water']
    return coords, numbers, group


@pytest.fixture
def rotation():
    """A fixed proper rotation, for checking orientation independence."""
    matrix = np.linalg.qr(np.random.RandomState(0).randn(3, 3))[0]
    if np.linalg.det(matrix) < 0:
        matrix[:, [0, 1]] = matrix[:, [1, 0]]
    return matrix
