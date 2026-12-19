"""Measure errors in individual matrix entries at both Euler poles."""

import sys
from pathlib import Path


def measure():
    sys.path.insert(0, str(Path.cwd()))
    import numpy as np
    from pyebsdindex import rotlib
    from scipy.spatial.transform import Rotation

    pairs = np.vstack(([[30., 50.], [110., 35.], [75., 220.]],
                       np.random.default_rng(85).uniform(0, 360, (100_000, 2))))
    for pole, sign in [(0, 1), (180, -1)]:
        t = np.radians(pairs[:, 0] + sign * pairs[:, 1])
        g = np.zeros((len(t), 3, 3))
        g[:, 0, 0], g[:, 0, 1] = np.cos(t), np.sin(t)
        g[:, 1, 0], g[:, 1, 1] = -sign * np.sin(t), sign * np.cos(t)
        g[:, 2, 2] = sign
        for dtype in [np.float32, np.float64]:
            for p in [1, -1]:
                angles = rotlib.om2eu(g.astype(dtype), p=p)
                back = Rotation.from_euler("ZXZ", angles.astype(float)).inv().as_matrix()
                errors = np.max(np.abs(back - g), axis=(1, 2))
                print(f"{pole:3}° {dtype.__name__} p={p:+}  fixed min {min(errors[:3]):.6g}"
                      f"  fixed max {max(errors[:3]):.6g}  random max {max(errors[3:]):.6g}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        measure()
    else:
        from replay import run
        from variants import images

        for name, pair in images():
            if name in ("develop", "corrected"):
                print(name, flush=True)
                run(name, pair, "poles.py")
