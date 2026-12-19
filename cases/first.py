# Regression tests for the rotlib/misorientation issues in #85.
#
# rotlibunittest.py exercises the conversions on a large random set, but pytest
# never collects it (the file name doesn't start with test_), and it only prints
# the errors. It also puts the identity in row 0, which is the one place the
# qu2ro bug doesn't show up. These tests are small, deterministic and assert.

import numpy as np
import pytest

from pyebsdindex import rotlib


def _random_quats(n, seed=0):
    rng = np.random.default_rng(seed)
    qu = rng.normal(size=(n, 4))
    qu /= np.linalg.norm(qu, axis=1, keepdims=True)
    qu[qu[:, 0] < 0] *= -1
    return qu


def _bunge_matrix(eu):
    """Passive Bunge Euler angles to rotation matrix, written out longhand."""
    eu = np.atleast_2d(eu)
    c1, c, c2 = np.cos(eu).T
    s1, s, s2 = np.sin(eu).T
    return np.stack([
        np.stack([c1 * c2 - s1 * c * s2, s1 * c2 + c1 * c * s2, s * s2], -1),
        np.stack([-c1 * s2 - s1 * c * c2, -s1 * s2 + c1 * c * c2, s * c2], -1),
        np.stack([s1 * s, -c1 * s, c * np.ones_like(c1)], -1),
    ], -2)


# --- qu2ro -------------------------------------------------------------------

@pytest.mark.parametrize("n, pos", [(10, 0), (10, 1), (10, 5), (10, 9), (1000, 500)])
def test_qu2ro_identity_in_batch(n, pos):
    # Converting a batch should give the same answer as converting row by row,
    # wherever the identity sits. Non-indexed points are often stored as the
    # identity, so this happens in real maps.
    qu = _random_quats(n)
    qu[pos] = [1.0, 0.0, 0.0, 0.0]
    batch = np.atleast_2d(rotlib.qu2ro(qu))
    for i in range(n):
        if i == pos:
            continue
        single = np.atleast_2d(rotlib.qu2ro(qu[i:i + 1]))[0]
        np.testing.assert_allclose(batch[i], single, rtol=1e-12, atol=1e-12,
                                   err_msg=f"row {i} changed (identity at row {pos})")


def test_qu2ro_near_identity_from_ang_file():
    # EDAX .ang files write non-indexed points as Euler angles of 4*pi, rounded
    # to 12.56637. That lands just inside the identity branch.
    rng = np.random.default_rng(1)
    eu = rng.uniform([0, 0, 0], [2 * np.pi, np.pi, 2 * np.pi], (6, 3))
    eu[4] = 12.56637
    qu = np.atleast_2d(rotlib.eu2qu(eu))
    batch = np.atleast_2d(rotlib.qu2ro(qu))
    for i in (0, 1, 2, 3, 5):
        single = np.atleast_2d(rotlib.qu2ro(qu[i:i + 1]))[0]
        np.testing.assert_allclose(batch[i], single, rtol=1e-12, atol=1e-12)


# --- om2eu at the Phi = 0 and Phi = 180 degree special cases ------------------

@pytest.mark.parametrize("Phi", [0.0, np.pi])
def test_om2eu_round_trip_at_special_Phi(Phi):
    # At Phi = 0 or 180 only one combination of phi1 and phi2 is defined, so
    # compare rotations (matrices), not angles.
    rng = np.random.default_rng(2)
    eu = np.column_stack([rng.uniform(0, 2 * np.pi, 50),
                          np.full(50, Phi),
                          rng.uniform(0, 2 * np.pi, 50)])
    om = _bunge_matrix(eu)
    back = _bunge_matrix(np.atleast_2d(rotlib.om2eu(om)))
    np.testing.assert_allclose(back, om, atol=1e-10)


def test_om2eu_worked_example_Phi_180():
    # (30, 180, 50) degrees is the same rotation as (340, 180, 0).
    om = _bunge_matrix(np.radians([30.0, 180.0, 50.0]))
    eu = np.degrees(rotlib.om2eu(om))
    np.testing.assert_allclose(eu, [340.0, 180.0, 0.0], atol=1e-8)


# --- misorientation ----------------------------------------------------------

def test_misorientation_imports():
    import pyebsdindex.misorientation  # noqa: F401


def test_misorientcubic_quick_keeps_float64():
    from pyebsdindex import misorientation
    q1 = _random_quats(20, seed=3)
    q2 = _random_quats(20, seed=4)
    out = misorientation.misorientcubic_quick(q1, q2)
    assert out.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-12)
