# When eleven passing tests still miss the bug

**[Read the article](ARTICLE.md)** · [Offline reading copy](ARTICLE.html) · [First suite](cases/first.py) · [Revised suite](cases/final.py) · [Recorded outcomes](results.json)

Local companion draft • Parallax Metrology • 19 December 2026

Two regression suites each pass 11/11 while a deliberately altered calculation returns **90° instead of 0°**. [Run the counterexample](counterexample.py) to see what both missed. The separate [historical replay](replay.py) shows why the first suite also accepted two real precision errors and rejected a valid rotation.

The 90° fault is synthetic. It was introduced during review, after both suites were written. It exists only in a temporary copy made by the demonstration.

## Run it

Start in this directory with CPython 3.12 and [uv](https://docs.astral.sh/uv/). These commands use a fresh virtual environment. Dependency installation needs either a populated cache or access to the package index. Everything after installation runs offline.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python counterexample.py
```

With standard Python tools, use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt` instead of the first two commands. On Windows the interpreter path is `.venv\Scripts\python.exe`. The recorded runs used macOS arm64, CPython 3.12.12, NumPy 2.5.5, Numba 0.68.1 and pytest 9.2.0. Other platforms have not been validated.

## The 90° counterexample

The script runs both unchanged suites on the locally corrected modules and again with one comparison disabled. Expect the following [recorded output](evidence/counterexample.txt).

```text
120° about [111] versus identity, expected cubic misorientation 0°
Corrected: first 11/11, revised 11/11, returned 0.000000°, extra zero-angle check PASS
Candidate disabled (synthetic): first 11/11, revised 11/11, returned 90.000000°, extra zero-angle check FAIL
Reproduced the blind spot. The extra check is separate from both suites.
```

The final FAIL is the expected detection of the synthetic fault. The script exits successfully only when it reproduces the two angles within 10⁻⁹ degrees, both complete sets of passing test names and the independent geometry check. Unexpected results raise an error.

A 120° rotation about the cube’s [111] body diagonal has scalar-first unit quaternion (½, ½, ½, ½). SciPy verifies that its matrix cycles the coordinate axes, so it is a symmetry and the minimum angle to identity is zero. The synthetic edit in `misorientcubic_quicknb` replaces `if (qAB_t2[0] > qAB[0]):` with `if False:` exactly once. That prevents the third candidate from winning. For this input the best remaining scalar magnitude is 1/√2, which gives 90°. The script checks the unit norm and measures the returned rotation with `2 atan2(norm(vector), abs(scalar))`, accepting either quaternion sign. It applies no second symmetry reduction, which would hide the fault.

The archived precision test checks a quarter turn and a 30° turn about a face axis. The new check is outside both suites. No historical outcomes were added or rewritten.

## Replay the original twelve variants

```sh
.venv/bin/python replay.py
```

Allow several minutes for compilation. The first line of results appears after the first variant finishes. Each row gives the number of passing cases **out of 11 in each suite**. An expected failure on defective code is part of the experiment. A successful replay exits with status zero only when all 264 individual outcomes match [results.json](results.json).

| Variant | First | Revised | Meaning |
|---|---:|---:|---|
| `release` | 2 | 2 | 0.3.10.1. Two tests stop at the same import failure |
| `develop` | 8 | 7 | Fork snapshot. Wrong signs at both Euler poles |
| `corrected` | 11 | 11 | Both leading minus signs removed locally |
| `old_dtype` | 11 | 10 | Restore object identity comparison |
| `old_sqrt` | 11 | 10 | Round √2 to float32 |
| `both_precision` | 11 | 10 | Restore both precision faults, keep import repaired |
| `row_overwrite` | 6 | 6 | Restore just the batch indexing defect |
| `wrong_zero_sign` | 10 | 9 | Negate only the Φ = 0° branch |
| `wrong_pi_sign` | 9 | 9 | Negate only the Φ = 180° branch |
| `bad_identity` | 11 | 7 | Synthetic invalid output with nonzero magnitude |
| `other_axis` | 11 | 11 | Reverse the arbitrary axis at zero magnitude |
| `other_angles` | 10 | 11 | Return a physically equivalent Euler triple |

The last nine are controlled edits relative to `corrected`. The article’s five single-error comparisons are `old_dtype`, `old_sqrt`, `row_overwrite`, `wrong_zero_sign` and `wrong_pi_sign`. The import remains repaired for each. The π-only row was added for this companion to isolate the release sign error. The two suites group their assertions differently. The counts measure neither independent defects nor scientific impact.

## Inspect the evidence

```sh
.venv/bin/python replay.py --examples
.venv/bin/python cache_probe.py
.venv/bin/python pickle_probe.py
.venv/bin/python poles.py
.venv/bin/python evidence/totals.py
```

- [Numerical examples](examples.py) use direct quaternion values and SciPy’s inverse intrinsic ZXZ rotations as a separate check on the passive matrix convention. [See the recorded output](evidence/examples.txt). Small last-digit differences are possible.
- [Cache probe](cache_probe.py) runs the old dtype check in two fresh processes sharing one temporary cache. The raw outcome can depend on NumPy and Numba. [Our observation](evidence/cache.txt) is separate from the deterministic checks. The revised test forces an equal but distinct dtype for both inputs.
- [Pickle probe](pickle_probe.py) serializes and restores an array in memory, checks its values and dtype, and exercises all four pairings with the old comparison restored. [Recorded output](evidence/pickle.txt) shows why one unmodified input can mask the error. Object identity can vary by environment. The probe checks the branch actually selected. These demonstrations do not establish the exact cause of the cache observation.
- [Pole sweep](poles.py) tests three fixed pairs and 100,000 seeded pairs at each pole. [Recorded entrywise errors](evidence/poles.txt) explain the absolute tolerances for the matrix checks.
- [Map totals](evidence/totals.py) sum [four counts per readable map](evidence/maps.csv) from a separate retrospective analysis. The rows are sorted by size and omit file names. Near identity meant a quaternion vector norm below 10⁻⁶. Among the remaining rows the checker compared axis and tangent components to a NumPy reference with relative tolerance 10⁻⁶ and absolute tolerance 10⁻⁹. It allowed a nonfinite tangent when the reference exceeded 10¹². The aggregate counts depend on batch boundaries and the locations of near-identity rows. In the serial build, a trigger at zero-based index 1 can damage row 0 even if no later trigger occurs. The comparison excludes near-identity rows from scoring but retains them in the input.
- [Angle summaries](evidence/map-angles.csv) cover the same 52 maps on the release. The checker converted input angles with `eu2om` and then `om2eu`. It composed passive matrices from the input and output angles independently and computed rotation distance as `2 asin(min(1, ||A − B||_F / √8))` in radians. It counted distances over 0.01° and recorded the maximum ignoring NaNs. These aggregate fields cannot establish that every result was finite. The 0.0001-radian window describes the input sample. The code uses a different branch condition.

Both CSVs are anonymized summaries from the original local analysis. They support arithmetic checks only. One unreadable file was excluded. The raw maps are omitted because redistribution rights were not established. The first checker used the wrong identity threshold and mishandled a limiting tangent. Its initial output was not retained. The original [issue report](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85) is the source of the separate 500-pair precision observation. That historical maximum is not a benchmark reproduced by these scripts. To check both summaries without installing any dependencies, run `python3.12 evidence/totals.py`.

## How the replay works

[variants.py](variants.py) reads the installed wheel without importing or changing it. It verifies SHA-256 hashes for `rotlib.py` and `misorientation.py` against the audited [release](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/tree/548654f73392092868c5adb949a6d2ef5af38a04), reconstructs the edits from [a9445335](https://github.com/drowenhorst-nrl/PyEBSDIndex/commit/a94453354ed52c491bd917373809356066fbdf5c), and verifies both files against [58030a23](https://github.com/drowenhorst-nrl/PyEBSDIndex/tree/58030a23226eb68757582ef1a17ac7a288dbc8f5). The corrected pair is also pinned. This avoids relying on the current state of either branch. The two snapshots reported the same package version.

[replay.py](replay.py) writes only these modules and the package initialization and version files to each temporary package. Each variant gets a new Python process, home directory and Numba cache. Within that process pytest runs both files explicitly, first then revised. The runner checks case names and pass or exception class, including the missing import name. An assertion error alone cannot identify its root cause. Inspect the example values and the source edits alongside the table. To retain a separate observation without comparing against the baseline, use `replay.py --save my-run.json` with a new filename.

Both test files are unchanged from their respective reviews. Claude drafted the first suite. Codex revised it and adopted Claude’s final tolerance and comment edits. A later Claude review proposed the synthetic counterexample. Codex reproduced it and prepared these scripts. The opening comments in `first.py` overstate what happens at row zero. The [article](ARTICLE.md) explains the correction. The companion exercises the targeted cases only. The earlier package-wide check on the locally patched fork had 21 passes and three optional skips for Ray and PyOpenCL.

For the original report and subsequent offer of regression tests, see [issue #85](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85) and [the follow-up](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85#issuecomment-7866695189). These tests were prepared locally. This companion records historical snapshots. It makes no claim about later releases or upstream acceptance. [Source credits and notices](THIRD_PARTY.md).
