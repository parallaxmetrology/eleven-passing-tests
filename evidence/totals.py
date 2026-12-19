"""Check the arithmetic on the supplied per-map summaries. No raw EBSD data needed."""

import csv
from pathlib import Path


def read(name):
    with Path(__file__).with_name(name).open(newline="") as stream:
        return list(csv.DictReader(stream))


maps = read("maps.csv")
angles = read("map-angles.csv")
rows = [int(row["rows"]) for row in maps]
near = [int(row["near_identity"]) for row in maps]
if rows != [int(row["points"]) for row in angles]:
    raise ValueError("The two summaries must cover the same map sizes in order")
eligible = sum(rows) - sum(near)
print("Readable maps", len(maps), "with near-identity inputs", sum(n > 0 for n in near))
print("Rows", sum(rows), "near identity", sum(near), "eligible", eligible)

for column in ("whole_mismatches", "chunked_mismatches"):
    counts = [int(row[column]) for row in maps]
    for size, excluded, count in zip(rows, near, counts, strict=True):
        if not (0 <= excluded <= size and 0 <= count <= size - excluded):
            raise ValueError("Invalid map counts")
    total = sum(counts)
    affected = sum(n > 0 for n in counts)
    print(f"{column} {total} on {affected} maps among {eligible} eligible rows")

print("Rows within 0.0001 rad of 180°", sum(int(r["rows_Phi_within_1e-4_rad_of_180"]) for r in angles))
print("Round trips over 0.01°", sum(int(r["om2eu_rows_over_0.01_deg"]) for r in angles))
print("Largest reported angular error (degrees)", max(float(r["om2eu_roundtrip_max_error_deg"]) for r in angles))
