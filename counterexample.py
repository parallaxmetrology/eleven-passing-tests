"""Show a 90° blind spot in two frozen suites, then test the missing case."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def measure():
    # The child runs with -I and a temporary package first on its import path.
    sys.path[:0] = [str(Path.cwd()), str(ROOT)]
    import numpy as np
    from scipy.spatial.transform import Rotation
    import replay

    replay.worker()  # Runs the two archived suites and writes outcomes.json.
    from pyebsdindex import misorientation

    if Path(misorientation.__file__).resolve().parent != Path.cwd() / "pyebsdindex":
        raise RuntimeError("Unexpected implementation")

    # Independently check the geometry. Rotating 120° about [111] cycles the
    # coordinate axes. A cube with identical faces is unchanged by this turn.
    turn = np.full(4, 0.5)
    zero = np.array([1., 0., 0., 0.])
    matrix = Rotation.from_quat(turn, scalar_first=True).as_matrix()
    np.testing.assert_allclose(matrix, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-14, rtol=0)
    q = misorientation.misorientcubic_quick(turn, zero)
    np.testing.assert_allclose(np.linalg.norm(q), 1, atol=1e-12, rtol=0)
    # Both q and -q describe the same orientation. atan2 is stable near zero.
    angle = np.degrees(2 * np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))
    Path("angle.json").write_text(json.dumps(float(angle), allow_nan=False))


def check(label, pair, target, baseline):
    from variants import build
    import math

    with tempfile.TemporaryDirectory(prefix="cube-") as tmp:
        d = Path(tmp).resolve()
        build(d, pair)
        (d / "pytest.ini").touch()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("NUMBA_", "PYTEST_", "COVERAGE_"))}
        env.update(HOME=str(d), USERPROFILE=str(d), NUMBA_CACHE_DIR=str(d / "cache"),
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", NUMBA_NUM_THREADS="2")
        subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker"],
                       cwd=d, env=env, check=True)
        rows = json.loads((d / "outcomes.json").read_text())
        if rows != baseline or any(x != "pass" for cases in rows.values() for x in cases.values()):
            raise RuntimeError((d / "pytest.log").read_text())
        angle = json.loads((d / "angle.json").read_text())
        if not math.isclose(angle, target, abs_tol=1e-9, rel_tol=0):
            raise RuntimeError(f"{label} returned {angle} degrees, expected {target} for this replay")
        verdict = "PASS" if abs(angle) <= 1e-9 else "FAIL"
        print(f"{label}: first 11/11, revised 11/11, returned {angle:.6f}°, "
              f"extra zero-angle check {verdict}", flush=True)


def main():
    from variants import images, once

    pair = dict(images())["corrected"]
    # Synthetic fault only. Skip the comparison with the third candidate.
    altered = once(pair[1], "    if (qAB_t2[0] > qAB[0]):", "    if False:")
    baseline = json.loads((ROOT / "results.json").read_text())["corrected"]
    print("120° about [111] versus identity, expected cubic misorientation 0°", flush=True)
    check("Corrected", pair, 0., baseline)
    check("Candidate disabled (synthetic)", (pair[0], altered), 90., baseline)
    print("Reproduced the blind spot. The extra check is separate from both suites.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        measure()
    else:
        main()
