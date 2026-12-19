"""Run the two archived suites in isolation and check every individual outcome."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
SUITES = ("first", "final")


class Capture:
    def __init__(self):
        self.errors = []
        self.rows = {s: {} for s in SUITES}

    def pytest_runtest_makereport(self, item, call):
        if call.when != "call" and call.excinfo is not None:
            self.errors.append(item.name)
        if call.when != "call":
            return
        result = "pass" if call.excinfo is None else call.excinfo.typename
        if result == "ModuleNotFoundError":
            result += ":" + str(call.excinfo.value.name)
        self.rows[item.path.stem][item.name] = result


def worker():
    # -I ignores PYTHONPATH and user site packages. Add just this variant.
    sys.path.insert(0, str(Path.cwd()))
    import pytest
    from pyebsdindex import rotlib
    if Path(rotlib.__file__).resolve().parent != Path.cwd() / "pyebsdindex":
        raise RuntimeError("Loaded the wrong package")
    import numpy as np
    dtype = np.dtype("float64").newbyteorder("=")
    probe = np.zeros(2).view(dtype)
    if probe.dtype is np.dtype("float64") or probe.dtype != np.float64:
        raise RuntimeError("The equal-but-distinct dtype control is unavailable")
    cap = Capture()
    files = [str(ROOT / "cases" / (s + ".py")) for s in SUITES]
    args = ["-q", "-p", "no:cacheprovider", "-c", "pytest.ini", *files]
    with contextlib.redirect_stdout(io.StringIO()) as log:
        status = pytest.main(args, plugins=[cap])
    results = [x for suite in cap.rows.values() for x in suite.values()]
    if (cap.errors or status not in (0, 1) or any(len(d) != 11 for d in cap.rows.values())
            or bool(status) != any(x != "pass" for x in results)
            or any(x not in ("pass", "AssertionError", "ModuleNotFoundError:rotlib")
                   for x in results)):
        raise RuntimeError(log.getvalue())
    Path("outcomes.json").write_text(json.dumps(cap.rows))
    Path("pytest.log").write_text(log.getvalue())


def run(name, pair, job):
    from variants import build
    with tempfile.TemporaryDirectory(prefix=f"eleven-{name}-") as tmp:
        d = Path(tmp).resolve()
        build(d, pair)
        (d / "pytest.ini").write_text("[pytest]\n")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("NUMBA_", "PYTEST_", "COVERAGE_"))}
        env.update(HOME=str(d), USERPROFILE=str(d), NUMBA_CACHE_DIR=str(d / "cache"),
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", NUMBA_NUM_THREADS="2")
        subprocess.run([sys.executable, "-I", "-B", str(ROOT / job), "--worker"],
                       cwd=d, env=env, check=True)
        if job == "replay.py":
            return json.loads((d / "outcomes.json").read_text()), (d / "pytest.log").read_text()


def main():
    from variants import images
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="save observed outcomes to a NEW file")
    parser.add_argument("--examples", action="store_true", help="print the numerical examples")
    args = parser.parse_args()
    if args.examples:
        for name, pair in images():
            if name in ("release", "develop", "corrected", "old_dtype", "old_sqrt", "other_angles"):
                print(f"\n{name}", flush=True)
                run(name, pair, "examples.py")
        return

    expected = json.loads((ROOT / "results.json").read_text()) if not args.save else {}
    observed = {}
    print(f"{'Variant':21} {'First':>6} {'Final':>6}  (passed out of 11)")
    for name, pair in images():
        rows, log = run(name, pair, "replay.py")
        observed[name] = rows
        a, b = [sum(x == "pass" for x in rows[s].values()) for s in SUITES]
        print(f"{name:21} {a:6} {b:6}", flush=True)
        if not args.save and rows != expected.get(name):
            print(log)
            raise SystemExit(f"Unexpected outcomes on {name}. See results.json for the baseline.")
    if args.save:
        with args.save.open("x") as stream:
            json.dump(observed, stream, indent=2)
            stream.write("\n")
        print("Recorded observations only. No comparison performed.")
    elif observed != expected:
        raise SystemExit("Unexpected set of variants")
    else:
        print("Matched every recorded test outcome.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        main()
