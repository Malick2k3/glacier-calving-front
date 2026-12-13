"""Measure additional preprocessing controls and compare methods on matched scenes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from dataset import Caffe, SEEDS
from experiment import MIN_LENGTH_M, THRESHOLDS, crop_roi, save_csv, score_row
from filters import normalize
from fronts import FrontReference, classical_edges, clean, phase_congruency
from summarize import aggregate, read_csv


def sensitivity(caffe, scenes, selected, output):
    rows = []
    for index, scene in enumerate(scenes, 1):
        info = caffe.scenes[scene]
        intensity = caffe.image(scene)
        full_roi = caffe.roi(scene, intensity.shape)
        region = crop_roi(full_roi)
        roi = full_roi[region]
        origin = tuple(axis.start for axis in region)
        scorer = FrontReference(caffe.reference(scene), info["meters"])
        raw = intensity[region]
        valid = raw > 0
        interior = ndi.binary_erosion(valid, iterations=2)
        minimum = int(np.ceil(MIN_LENGTH_M / info["meters"]))
        inputs = {
            "native": raw,
            "scale-only": normalize(raw, intensity, clip=False),
            "scale-and-clip": normalize(raw, intensity),
        }
        for mode, image in inputs.items():
            phase = phase_congruency(image)
            for method in THRESHOLDS:
                edges, _ = classical_edges(image, valid, method, selected[method]["threshold"], phase)
                settings = [(mode, minimum)]
                if mode == "scale-and-clip":
                    settings.append(("no-length-cutoff", 1))
                for condition, limit in settings:
                    front = clean(edges & interior, roi, limit)
                    rows.append(score_row(front, scorer, info, origin, scene=scene, method=method,
                                          condition=condition))
        print(f"Preprocessing sensitivity {index}/{len(scenes)} {scene}", flush=True)
    save_csv(output, rows)


def compare_preprocessing(rows, output):
    summary = aggregate(rows, ("method", "condition"))
    save_csv(output / "intensity-summary.csv", summary)
    indexed = {(row["method"], row["condition"], row["scene"]): row for row in rows}
    contrasts = (("scale-only", "native"), ("scale-and-clip", "scale-only"),
                 ("no-length-cutoff", "scale-and-clip"))
    pairs = []
    for method in THRESHOLDS:
        for condition, control in contrasts:
            data = [(row, indexed[method, control, row["scene"]]) for row in rows
                    if row["method"] == method and row["condition"] == condition]
            distances = [float(a["mde_m"]) - float(b["mde_m"]) for a, b in data
                         if a["missing"] == b["missing"] == "0"]
            pairs.append(dict(method=method, condition=condition, control=control,
                              scenes=len(data), matched_fronts=len(distances),
                              paired_mde_change_m=float(np.mean(distances)) if distances else None,
                              missing_change=sum(int(a["missing"]) - int(b["missing"]) for a, b in data)))
    save_csv(output / "intensity-paired.csv", pairs)


def compare_methods(source, output):
    classical = read_csv(source / "classical-test.csv")
    references = {method: {row["scene"]: row for row in classical if row["method"] == method
                          and row["filter"] == "raw" and row["stage"] == "edges"} for method in THRESHOLDS}
    matched, coverage = [], []
    for seed in SEEDS:
        neural = {row["scene"]: row for row in read_csv(source / f"unet-{seed}-test.csv")}
        if any(set(rows) != set(neural) for rows in references.values()):
            raise ValueError(f"Inconsistent test coverage for seed {seed}")
        methods = {**references, "unet": neural}
        scenes = [scene for scene in sorted(neural) if all(rows[scene]["missing"] == "0"
                                                         for rows in methods.values())]
        for method, by_scene in methods.items():
            rows = [dict(row, comparison_seed=seed) for row in by_scene.values()]
            result = aggregate(rows, ("comparison_seed", "method"))[0]
            coverage.append(dict(result, coverage=len(by_scene) - result["missing_fronts"],
                                 mean_scene_error_with_miss_penalty_m=np.mean(
                                     [float(row["selection_m"]) for row in rows])))
            if scenes:
                matched.extend(aggregate([dict(by_scene[scene], comparison_seed=seed)
                                          for scene in scenes], ("comparison_seed", "method")))
    save_csv(output / "matched-scenes.csv", matched)
    save_csv(output / "full-coverage-comparison.csv", coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("evaluate", "summarize"))
    parser.add_argument("--archive", type=Path, default=Path("data/data_raw.zip"))
    parser.add_argument("--split", type=Path, default=Path("split.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    parser.add_argument("--shard", type=int, default=0, help="Zero-based evaluation shard")
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards")
    files = [args.output / f"intensity-part-{index}.csv" for index in range(args.shards)]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if args.shards > len(split["test"]):
        parser.error("Expected at most one shard per test scene")
    if args.step == "evaluate":
        torch.set_num_threads(2)
        selected = json.loads((args.output / "selected.json").read_text(encoding="utf-8"))
        with Caffe(args.archive) as caffe:
            sensitivity(caffe, split["test"][args.shard::args.shards], selected, files[args.shard])
        return
    rows = [row for path in files for row in read_csv(path)]
    keys = {(row["method"], row["condition"], row["scene"]) for row in rows}
    if len(keys) != len(rows) or len(rows) != 8 * len(split["test"]):
        raise ValueError("Expected eight distinct method and condition rows for each test scene")
    save_csv(args.output / "intensity-test.csv", sorted(rows, key=lambda row: (
        row["scene"], row["method"], row["condition"])))
    compare_preprocessing(rows, args.output)
    compare_methods(args.output, args.output)


if __name__ == "__main__":
    main()
