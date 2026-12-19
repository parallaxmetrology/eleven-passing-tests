"""Observe the old two-input dtype decision after an in-memory pickle round trip."""

from pathlib import Path
import sys


def observe():
    import pickle
    import numpy as np
    sys.path.insert(0, str(Path.cwd()))
    from pyebsdindex import misorientation

    original = np.array([[1., 0., 0., 0.], [.5, .5, .5, .5]])
    restored = pickle.loads(pickle.dumps(original))
    np.testing.assert_array_equal(restored, original, strict=True)
    arrays = {"original": original, "restored": restored}
    dt = np.dtype("float64")
    for name, a in arrays.items():
        print(f"{name}: == float64 {a.dtype == dt}, is float64 {a.dtype is dt}")
    for left, a in arrays.items():
        for right, b in arrays.items():
            result = misorientation.misorientcubic_quick(a, b)
            expected = np.float64 if (a.dtype is dt or b.dtype is dt) else np.float32
            if result.dtype != expected:
                raise RuntimeError("Result does not follow the restored dtype branch")
            print(f"{left} + {right} -> {result.dtype}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        observe()
    else:
        from replay import run
        from variants import images
        run("old_dtype", dict(images())["old_dtype"], "pickle_probe.py")
