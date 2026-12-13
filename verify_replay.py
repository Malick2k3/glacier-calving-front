"""Compare a fresh benchmark replay with the published numerical tables."""

import argparse
import csv
import json
import math
from pathlib import Path

from dataset import SEEDS

TABLES = {
    "classical-validation.csv": ("scene", "method", "low", "high"),
    "classical-test.csv": ("scene", "method", "filter", "stage"),
    "preprocessing-test.csv": ("scene", "filter"),
    "preprocessing-summary.csv": ("filter",),
    "summary.csv": ("method", "filter", "stage", "seed"),
    **{f"summary-by-{group}.csv": ("method", "filter", "stage", "seed", group)
       for group in ("glacier", "sensor", "quality")},
    "paired-ablations.csv": ("method", "held_fixed", "condition", "control"),
    "intensity-test.csv": ("scene", "method", "condition"),
    "intensity-summary.csv": ("method", "condition"),
    "intensity-paired.csv": ("method", "condition", "control"),
    "matched-scenes.csv": ("comparison_seed", "method"),
    "full-coverage-comparison.csv": ("comparison_seed", "method"),
    "unet-zone-summary.csv": ("seed", "zone"),
    "zone-case-diagnostics.csv": ("scene", "seed"),
    **{f"unet-{seed}-test.csv": ("scene",) for seed in SEEDS},
}


def index_table(path, columns):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    indexed = {tuple(row[column] for column in columns): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate keys in {path}")
    return indexed


def equivalent(left, right):
    if left == right:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-10)
    except ValueError:
        return False


def compare(reference, replay):
    counts = {}
    for name, columns in TABLES.items():
        expected = index_table(reference / name, columns)
        actual = index_table(replay / name, columns)
        if expected.keys() != actual.keys():
            raise ValueError(f"Scene or configuration keys differ in {name}")
        for key, row in expected.items():
            other = actual[key]
            if row.keys() != other.keys():
                raise ValueError(f"Columns differ in {name}")
            for column, original in row.items():
                if not equivalent(original, other[column]):
                    raise ValueError(f"{name} {key} {column}: published {original}, replay {other[column]}")
        counts[name] = len(expected)
    for name in ("selected.json", "unet-summary.json"):
        left = json.loads((reference / name).read_text(encoding="utf-8"))
        right = json.loads((replay / name).read_text(encoding="utf-8"))
        if left.keys() != right.keys():
            raise ValueError(f"Keys differ in {name}")
        for key, values in left.items():
            if values.keys() != right[key].keys():
                raise ValueError(f"Fields differ in {name} for {key}")
            for field, original in values.items():
                if not equivalent(str(original), str(right[key][field])):
                    raise ValueError(f"{name} {key} {field} does not match")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results"))
    parser.add_argument("--replay", type=Path, default=Path("runs/full"))
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.replay), indent=2))


if __name__ == "__main__":
    main()
