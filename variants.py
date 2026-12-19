"""Reconstruct two files from a pinned wheel. All edits happen in memory."""

from hashlib import sha256
from importlib.metadata import distribution

FILES = ("rotlib.py", "misorientation.py")
# From the release wheel and the archived fork tree, respectively.
RELEASE = (
    "30eea5e2575a90d83d53ef9aa826550493654eabe85c67240d212625f44d0083",
    "a6bcc97b6157cb057352bd37567132a8b9930a34a834ed5503b30ea7db277737",
)
DEVELOP = (
    "c720dcefc174cbc772287c77dea57f4faf1cedf6f9549e1c8cc550f137dbb0a8",
    "6f59dcad6e081272cf10b3c1709f396a299e4323a4c311c8a239df7e0f3da2af",
)
CORRECTED = (
    "cac7049ada4f32e9aaada73d63edd567a6efefd39f0d4ad17f2c4931d06034d8",
    DEVELOP[1],
)


def checked(pair, expected):
    if tuple(sha256(s.encode()).hexdigest() for s in pair) != expected:
        raise ValueError("Source hash mismatch. Check the release and edits.")
    return pair


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Ambiguous or missing edit: {old!r}")
    return text.replace(old, new)


def images():
    dist = distribution("pyebsdindex")
    if dist.version != "0.3.10.1":
        raise ValueError(f"Expected PyEBSDIndex 0.3.10.1, got {dist.version}")
    package = dist.locate_file("pyebsdindex")
    release = tuple((package / name).read_bytes().decode() for name in FILES)
    r, m = checked(release, RELEASE)
    yield "release", release

    # Apply the release-to-fork differences in these modules (58030a23).
    angle = "np.arctan2(om[i,0,1],om[i,0,0])"
    first = "eu[i,0] = " + angle
    minus = "eu[i,0] = -" + angle
    old_rows = "\n".join(f"        ro[{j}] = {v}" for j, v in enumerate(
        ("0.0", "0.0", "-pf", "0.0")))
    fixed_rows = old_rows.replace("ro[", "ro[i,")
    dtype_is = "if (q1.dtype is np.dtype('float64')) or (q2.dtype is np.dtype('float64')):"
    dtype_eq = "if (q1.dtype == np.float64) or (q2.dtype == np.float64):"
    low = "np.float32(np.sqrt(2))#.astype(q1In.dtype)"
    high = "q1In.dtype.type(np.sqrt(2.0))"
    dev = once(once(r, old_rows, fixed_rows), first, minus)
    imported = once(m, "\nimport rotlib\n", "\nfrom pyebsdindex import rotlib\n")
    precise = once(once(imported, dtype_is, dtype_eq), low, high)
    yield "develop", checked((dev, precise), DEVELOP)

    fixed = dev.replace(minus, first)
    yield "corrected", checked((fixed, precise), CORRECTED)

    # One change at a time, except the explicit combination.
    yield "old_dtype", (fixed, once(precise, dtype_eq, dtype_is))
    yield "old_sqrt", (fixed, once(precise, high, low))
    yield "both_precision", (fixed, imported)
    yield "row_overwrite", (once(fixed, fixed_rows, old_rows), precise)
    yield "wrong_zero_sign", (once(fixed, first + "\n        eu[i,1] = 0.0",
                                  minus + "\n        eu[i,1] = 0.0"), precise)
    yield "wrong_pi_sign", (once(r, old_rows, fixed_rows), precise)

    # Synthetic invalid result for the identity, never attributed to the release.
    bad = fixed_rows.replace("-pf", "0.0").replace("ro[i,3] = 0.0", "ro[i,3] = 1.0")
    yield "bad_identity", (once(fixed, fixed_rows, bad), precise)

    # Valid alternatives under a physical-rotation contract.
    yield "other_axis", (once(fixed, fixed_rows, fixed_rows.replace("-pf", "pf")), precise)
    alt = fixed
    for phi, sign in [("0.0", ""), ("PI", "-")]:
        middle = f"\n        eu[i,1] = {phi}\n        eu[i,2] = "
        alt = once(alt, first + middle + "0.0", "eu[i,0] = 0.0" + middle + sign + angle)
    yield "other_angles", (alt, precise)


def build(folder, pair):
    """Write a private, minimal package. Leave the installed distribution alone."""
    src = distribution("pyebsdindex").locate_file("pyebsdindex")
    dest = folder / "pyebsdindex"
    dest.mkdir(parents=True)
    for name in ("__init__.py", "__version.py"):
        (dest / name).write_bytes((src / name).read_bytes())
    for name, content in zip(FILES, pair, strict=True):
        (dest / name).write_bytes(content.encode())
