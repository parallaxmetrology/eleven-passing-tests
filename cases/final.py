"""Regression tests for PyEBSDIndex issue #85."""

import numpy as np
import pytest

from pyebsdindex import rotlib


def _matrix(eu):
    """Compose passive Bunge rotations independently of rotlib."""
    a, b, c = np.asarray(eu, dtype=float).reshape(3)
    co, si = np.cos(b), np.sin(b)
    x = np.array([[1, 0, 0], [0, co, si], [0, -si, co]])

    def z(t):
        co, si = np.cos(t), np.sin(t)
        return np.array([[co, si, 0], [-si, co, 0], [0, 0, 1]])

    return z(c) @ x @ z(a)


@pytest.mark.parametrize("p", [1, -1])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_qu2ro_identity_in_batch(p, dtype):
    """An identity must leave the other four rotations intact."""
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
    qu = np.column_stack([np.ones(4), axes]) / np.sqrt(2)
    expected = np.column_stack([axes, np.ones(4)])
    tol = 2e-6 if dtype == np.float32 else 1e-12
    for pos in (0, 1, 4):
        batch = np.insert(qu, pos, [1, 0, 0, 0], axis=0).astype(dtype)
        ro = rotlib.qu2ro(batch, p=p)
        np.testing.assert_allclose(
            np.delete(ro, pos, axis=0), expected, atol=tol, rtol=0
        )
        # Zero magnitude represents identity regardless of the choice of axis.
        assert np.isfinite(ro[pos]).all()
        np.testing.assert_allclose(ro[pos, 3], 0, atol=tol, rtol=0)


def test_qu2ro_rounded_four_pi():
    """Rounded 4*pi Euler triplets in .ang data can be near identity."""
    near = rotlib.eu2qu(np.full(3, 12.56637))
    assert 0 < np.dot(near[1:], near[1:]) < 1e-12
    qu = np.tile([0.5, 0.5, 0.5, 0.5], (5, 1))
    qu[-1] = near
    ro = rotlib.qu2ro(qu)
    expected = np.tile([1 / np.sqrt(3)] * 3 + [np.sqrt(3)], (4, 1))
    np.testing.assert_allclose(ro[:4], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("phi", [0, 180])
@pytest.mark.parametrize("dtype, tol", [(np.float64, 1e-10), (np.float32, 1e-4)])
def test_om2eu_at_poles(phi, dtype, tol):
    """At each pole the rotation is unique even though the angles are not."""
    for first, last in [(30, 50), (110, 35), (75, 220)]:
        om = _matrix(np.radians([first, phi, last]))
        eu = rotlib.om2eu(om.astype(dtype))
        np.testing.assert_allclose(_matrix(eu), om, rtol=0, atol=tol)


def test_misorientation_imports():
    import pyebsdindex.misorientation  # noqa: F401


def test_misorientcubic_quick_precision():
    """A quarter turn around z is a cubic symmetry. A 30-degree turn is not."""
    from pyebsdindex import misorientation

    eu = np.radians([[90.0, 0, 0], [30.0, 0, 0]])
    # The defect compared dtype objects with `is`. Arrays coming back from cached
    # Numba code can carry an equal but distinct float64 dtype object, so force one.
    dtype = np.dtype(np.float64).newbyteorder("=")
    q1 = rotlib.eu2qu(eu).view(dtype)
    q2 = rotlib.eu2qu(np.zeros_like(eu)).view(dtype)
    out = misorientation.misorientcubic_quick(q1, q2)
    assert out.dtype == np.float64
    np.testing.assert_allclose(
        out[:, 0], [1, np.cos(np.pi / 12)], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-12, rtol=0)
