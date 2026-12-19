# When eleven passing tests still miss the bug

*Parallax Metrology · Technical field note · 19 December 2026*

We put two mistakes back into a working copy of a scientific calculation. One could make the routine use single precision on double-precision inputs. The other rounded a constant before the calculation started.

**All eleven regression tests passed.**

Then we gave the software a different way to write a perfectly good answer. One test failed.

We were preparing tests for PyEBSDIndex, an open-source package that helps materials scientists map the orientation of crystals in a sample. We had [reported four problems](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85) in version 0.3.10.1. Before offering tests to the maintainer, we wanted to know which mistakes the tests would catch if someone made them again.

Claude wrote the [first suite](cases/first.py). Codex reviewed it and wrote the [revised suite](cases/final.py), which Claude checked and adjusted. We kept both versions. Here’s what happened when we ran them against the same code.

| Code under test | First suite | Revised suite |
|---|---:|---:|
| Release 0.3.10.1 | 2/11 | 2/11 |
| Unreleased development snapshot | 8/11 | 7/11 |
| Locally corrected copy | 11/11 | 11/11 |
| Both precision errors restored | 11/11 | 10/11 |
| Equivalent angles substituted | 10/11 | 11/11 |

*Cells count passing cases. The last two rows are separate edits to the corrected copy. We wanted the tests to fail on the first edit and pass on the second.*

## Two failures, one broken import

Of the nine failures in the first suite on the release, two looked especially convincing. The test for loading a Python module failed. So did the test for the precision of the calculation inside it. Both passed on the development snapshot.

The precision test had stopped at the import statement. It had never reached the calculation.

That mattered for users, too. In a normal installation of 0.3.10.1, the broken import blocked this route to the precision errors. To measure them we first had to get the module to load. The [original report](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85) recorded a maximum angular difference of about 0.00006° over 500 random pairs. We have no evidence of a change in a materials decision.

To find out why all eleven tests passed once we restored the two precision errors, we put the faulty lines back one at a time.

## Same numbers, different arithmetic

Electron backscatter diffraction (EBSD) gives scientists a way to compare neighbouring crystals. How far would you have to turn one to line it up with the other? For a cubic crystal, symmetry matters. Give an unmarked cube a quarter turn about an axis through the centres of two opposite faces. It looks exactly as it did before.

PyEBSDIndex’s `misorientcubic_quick` accounts for that symmetry. Before doing any arithmetic, the old code chose a number format. It used double precision if either input passed this check, shown for the first input.

```python
q1.dtype is np.dtype("float64")
```

A NumPy array’s `dtype` describes how it stores numbers. Two descriptions can be equal without being the same object. Python’s `is` asks whether they are the same object. [NumPy recommends equality](https://numpy.org/doc/stable/reference/arrays.dtypes.html) for this comparison.

Our test generated random rotations. Their format descriptions happened to be the very objects the old code expected.

Try saving an array to bytes with Python’s `pickle` and reading it back. On our machine, every number survived. The float64 description came back as a different object. With the old comparison restored, we got these [results](evidence/pickle.txt).

| First input | Second input | Result |
|---|---|---|
| Original | Original | float64 |
| Original | Restored | float64 |
| Restored | Original | float64 |
| Restored | Restored | **float32** |

*Both inputs were float64 in every row. One original input was enough to hide the mistake.*

The package’s own conversion routine gave us another way to see it. Numba compiles numerical code and can save it for reuse. In a fresh process that compiled the conversion, the subsequent calculation returned float64. In a second process that loaded the compiled code from cache, the same input angles led to float32.

The [cache probe](cache_probe.py) and [pickle example](pickle_probe.py) demonstrate the same bad assumption. We don’t know the cache state during the original report. The revised test deliberately gives both inputs a format description equal to the usual float64 description but distinct from it.

## The trillionth that wasn’t

Even when the routine chose double precision, it rounded √2 to single precision. Our first test seemed to allow an error of just one trillionth.

```python
np.testing.assert_allclose(
    np.linalg.norm(out, axis=-1),
    1.0, atol=1e-12
)
```

Each output is a quaternion, four numbers representing a rotation. For a unit quaternion the square root of the sum of their squares should equal one. We set the absolute tolerance, `atol`. We left the relative tolerance, `rtol`, at its default of 10⁻⁷. At an expected value of one, the allowances add up to 10⁻¹² + 10⁻⁷, about **100,000 times** what we intended.

![The measured length error of 1.71 times ten to the minus eight lies between the intended and actual limits.](figures/tolerance.svg)

*Each interval represents a tenfold increase in error. The dot shows the result with only the rounded √2 restored.*

For the cube’s quarter turn, symmetry leaves zero rotation. With the rounded constant, the [length error](evidence/examples.txt) was about 1.71 × 10⁻⁸. The original assertion let it through. The revised one sets `rtol=0`.

A quaternion can be slightly too long and still describe the right rotation after normalization. So the revised test also checks the first component, which encodes half the angle. A 30° turn about the same axis should give cos 15° for that component. A routine that always reported zero rotation would get the quarter turn right and this one wrong. The new test can still miss a wrong axis. It also assumes a positive first component, even though reversing all four signs preserves the rotation.

## The correct answer we rejected

Another reported problem involved converting a rotation matrix into three Euler angles. Think of the angles as instructions for three successive turns. At two values of the middle angle, Φ, the instructions become redundant. In the [passive Bunge convention](https://doi.org/10.1088/0965-0393/23/8/083501), the outer angles combine into a sum at 0° and a difference at 180°.

The maintainer responded within a week and expected fixes in 0.3.11. Our first search missed [work on his development fork](https://github.com/drowenhorst-nrl/PyEBSDIndex/commit/a94453354ed52c491bd917373809356066fbdf5c). The [unreleased snapshot](https://github.com/drowenhorst-nrl/PyEBSDIndex/tree/58030a23226eb68757582ef1a17ac7a288dbc8f5) passed our import, precision and batch checks. The angle conversion, `om2eu`, still needed attention.

| Input in degrees | Release | Fork 58030a23 | Local correction |
|---|---|---|---|
| (30, 0, 50) | (80, 0, 0) | (280, 0, 0) | (80, 0, 0) |
| (30, 180, 50) | (20, 180, 0) | (20, 180, 0) | (340, 180, 0) |

The release negated the combined angle at 180°. The development edit added a minus sign at 0° and left the existing one at 180°. On those inputs the development rotations were off by 160° and 40°. Removing both signs locally brought both errors to zero at six decimal places. We [reported the examples and offered tests](https://github.com/USNavalResearchLaboratory/PyEBSDIndex/issues/85#issuecomment-7866695189).

Our own error sat a few lines below a comment explaining the ambiguity. One test compared rotations. The next demanded exactly (340°, 180°, 0°).

Try putting zero in the first position instead.

- (340°, 180°, 0°) gives **340° − 0° = 340°**.
- (0°, 180°, 20°) gives **0° − 20° = −20°**.

The answers differ by a full turn. The first suite rejected the second answer. We had silently added a requirement about how to write it. The revised test builds matrices independently and compares the rotations.

## What changed on real maps?

On 52 readable EBSD maps, the release’s [matrix round trip](evidence/map-angles.csv) recorded no angular error over 0.01°. Only four of 51,457,657 rows had Φ within 0.0001 radians of 180°. We didn’t run the development snapshot on those maps.

A separate conversion, `qu2ro`, showed why the way you call a function can matter. Imagine converting five rotations in one call. The first four are identical. Each answer needs four numbers, three for the axis and one for the tangent of half the angle. The fifth is the identity, a turn of zero degrees. Appending it should leave the first four answers alone.

![The release writes the four identity values across four entire rows. The repair writes four cells in the fifth row.](figures/batch.svg)

*Rows start at zero. The highlighted cells show the writes made while processing the fifth rotation.*

Each call had its own first four rows at risk. In this serial loop, later iterations could overwrite earlier damage. We had initially said that putting the identity first hid the bug entirely. It spared the other rows. The identity row itself differed from the repaired output, and our first test skipped it. Put the identity second and the first answer stays damaged.

We called the release directly on the same maps, keeping every input in order. Half contained at least one near-identity rotation. Among the 23,994,254 rows outside that category, a separate calculation found [34 mismatches](evidence/maps.csv) with one call per map and **3,340** with calls of up to 10,000 rows. Both batch boundaries and the positions of the triggering inputs mattered.

Our first checker used too narrow a threshold for identity and mistook two ways of representing a 180° turn for different rotations. We corrected both errors. We also withdrew a suggestion that thread scheduling explained the differences. We found no call to `qu2ro` in the indexing path we inspected. The supplied summaries let readers check the arithmetic. The raw maps are omitted because we haven’t established permission to redistribute them.

## Eleven passes, one more time

Putting mistakes into code to check whether tests detect them is called [mutation testing](https://doi.org/10.1109/TSE.2010.62). We isolated five errors from the historical code. The first suite caught the batch overwrite and both sign errors. The revised suite caught all five, including both precision errors. We knew those examples when we wrote the revision.

During review, Claude proposed a different experiment. Take the locally corrected routine and disable one comparison it uses to choose the smallest rotation allowed by cubic symmetry. **We introduced this fault ourselves.**

Now stand a cube on one corner. Imagine a line passing through that corner and the diagonally opposite one. Turn the cube 120° about that line. The three faces meeting at the corner trade places. The cube lines up with itself again.

| Implementation | First suite | Revised suite | Remaining turn |
|---|---:|---:|---:|
| Locally corrected | 11/11 | 11/11 | 0° |
| One comparison disabled | 11/11 | 11/11 | **90°** |

The revised precision test checked turns about a face axis. It never asked about a body diagonal. The [separate experiment](counterexample.py) runs both archived suites unchanged, then asks that one extra question. You can [reproduce the result](README.md) without the maps.

Before offering another regression test, we’ll ask three questions.

1. **Where did it fail?** Did it reach the calculation?
2. **What could slip through?** Can it catch the specific mistake with everything else working?
3. **What else should pass?** Would it accept a different way to express the same answer?

The cube lined up with itself. Eleven tests passed. The answer was a quarter turn wrong.

---

*Reporting note.* “We” refers to the Parallax Metrology investigation. Claude generated the first suite and analysed the maps. Codex identified weaknesses in the tests and wrote the revision. Claude cross-checked it and adjusted a tolerance and a comment. Codex adopted that file, built the replay and drafted this article. Claude reviewed the draft and proposed the synthetic counterexample, which Codex reproduced. The systems shared work during review. This was a retrospective investigation of specific snapshots. We have no independent human replication.

[Browse the companion on GitHub](https://github.com/parallaxmetrology/eleven-passing-tests).
