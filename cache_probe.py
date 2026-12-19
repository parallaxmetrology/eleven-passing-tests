"""Observe the old dtype comparison in two processes sharing a new Numba cache."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def observe():
    sys.path.insert(0, str(Path.cwd()))
    import numpy as np
    from pyebsdindex import misorientation as m, rotlib as r

    eu = np.radians([[90., 0., 0.], [30., 0., 0.]])
    a, b = r.eu2qu(eu), r.eu2qu(np.zeros_like(eu))
    stats = r.eu2quL.stats
    print("eu2quL cache hits", sum(stats.cache_hits.values()),
          "misses", sum(stats.cache_misses.values()))
    dt = np.dtype(np.float64)
    for label, x, y in [("as returned", a, b),
                        ("as views", a.view(dt.newbyteorder("=")), b.view(dt.newbyteorder("=")))]:
        print(label, "equal", x.dtype == dt and y.dtype == dt,
              "identical", x.dtype is dt and y.dtype is dt,
              "result", m.misorientcubic_quick(x, y).dtype)


def main():
    from variants import build, images

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        build(d, dict(images())["old_dtype"])
        env = {k: v for k, v in os.environ.items() if not k.startswith("NUMBA_")}
        env.update(HOME=str(d), USERPROFILE=str(d), NUMBA_CACHE_DIR=str(d / "cache"))
        for i in (1, 2):
            print("Process", i, flush=True)
            subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--observe"],
                           cwd=d, env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--observe"]:
        observe()
    else:
        main()
