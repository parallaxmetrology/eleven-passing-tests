"""Numerical examples for the article. Use python replay.py --examples."""

import sys
from pathlib import Path

if sys.argv[1:] != ["--worker"]:
    raise SystemExit("Use python replay.py --examples")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
from pyebsdindex import rotlib
from scipy.spatial.transform import Rotation

# These are five rotations. The last does nothing. All other rows have
# axis (1,1,1)/sqrt(3), angle 120 degrees, and tan(60 degrees) = sqrt(3).
q = np.tile([0.5] * 4, (5, 1))
q[-1] = [1, 0, 0, 0]
answer = [1 / np.sqrt(3)] * 3 + [np.sqrt(3)]
ro = rotlib.qu2ro(q)
wrong = ~np.isclose(ro[:4], answer, rtol=0, atol=1e-12).all(axis=1)
print("Changed non-identity rows", np.flatnonzero(wrong).tolist())

# The inverse of SciPy's intrinsic active ZXZ rotation gives a passive matrix.
eu = np.array([[30., 0., 50.], [30., 180., 50.]])
g = Rotation.from_euler("ZXZ", eu, degrees=True).inv()
out = rotlib.om2eu(g.as_matrix())
back = Rotation.from_euler("ZXZ", out).inv()
print("Returned Euler angles (degrees)", np.degrees(out).round(6).tolist())
print("Rotation errors (degrees)", np.degrees((back * g.inv()).magnitude()).round(6).tolist())

try:
    from pyebsdindex import misorientation
except ModuleNotFoundError as exc:
    if exc.name != "rotlib":
        raise
    print("Import blocked both misorientation cases")
    sys.exit(0)

# Analytic quaternions for a quarter-turn and the identity. The first is a
# symmetry of the cube. Its reduced disorientation has scalar magnitude 1.
dtype = np.dtype("float64").newbyteorder("=")
turn = (np.array([1., 0., 0., -1.]) / np.sqrt(2)).view(dtype)
identity = np.array([1., 0., 0., 0.]).view(dtype)
if dtype is np.dtype("float64") or dtype != np.float64:
    raise RuntimeError("This NumPy build does not create a distinct, equal dtype")
result = misorientation.misorientcubic_quick(turn, identity)
print("Result dtype", result.dtype, "scalar", repr(float(result[0])))
norm = np.linalg.norm(result)
print("Absolute norm error", f"{abs(norm - 1):.3g}")
for rel in (1e-7, 0):
    print(f"Within atol=1e-12, rtol={rel:g}?", bool(np.isclose(norm, 1, atol=1e-12, rtol=rel)))
