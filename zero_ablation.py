"""Test how zeros in filter neighborhoods affect CaFFe front localization."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from dataset import Caffe
from experiment import MIN_LENGTH_M, THRESHOLDS, crop_roi, save_csv, score_row
from filters import FILTERS, despeckle, normalize
from fronts import FrontReference, classical_edges, clean, phase_congruency
from summarize import aggregate, read_csv
from verify_replay import equivalent

POLICIES = ("exclude", "include")
ADAPTIVE_FILTERS = FILTERS[1:]


def evaluate(caffe, scenes, selected, output, destination):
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
        for filter_name in ADAPTIVE_FILTERS:
            control_image = normalize(despeckle(raw, filter_name), intensity)
            alternate_image = normalize(despeckle(raw, filter_name, exclude_zeros=False), intensity)
            image_changed = control_image != alternate_image
            changed_pixels = int(np.count_nonzero(image_changed & valid & roi))
            changed = image_changed.any()
            alternate_phase = phase_congruency(alternate_image) if changed else None
            for method in THRESHOLDS:
                path = output / "predictions" / f"{method}-{filter_name}-edges" / f"{scene}.png"
                with Image.open(path) as saved:
                    control = np.asarray(saved.crop((region[1].start, region[0].start,
                                                     region[1].stop, region[0].stop)), dtype=bool)
                alternate = control
                if changed:
                    edges, _ = classical_edges(alternate_image, valid, method,
                                               selected[method]["threshold"], alternate_phase)
                    alternate = clean(edges & interior, roi, minimum)
                changed_front = int(not np.array_equal(control, alternate))
                for policy, prediction in zip(POLICIES, (control, alternate), strict=True):
                    rows.append(score_row(prediction, scorer, info, origin, scene=scene, method=method,
                                          filter=filter_name, zeros=policy, changed_pixels=changed_pixels,
                                          changed_front=changed_front))
        print(f"Zero-pixel ablation {index}/{len(scenes)} {scene}", flush=True)
    save_csv(destination, rows)


def summarize(rows, published, scenes, output):
    keys = {(r["scene"], r["method"], r["filter"], r["zeros"]) for r in rows}
    expected = {(scene, method, name, policy) for scene in scenes for method in THRESHOLDS
                for name in ADAPTIVE_FILTERS for policy in POLICIES}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("Expected one row per scene, method, filter, and zero-pixel policy")
    control = {(r["scene"], r["method"], r["filter"]): r for r in published
               if r["stage"] == "edges" and r["filter"] in ADAPTIVE_FILTERS}
    for row in rows:
        if row["zeros"] == "exclude":
            original = control[row["scene"], row["method"], row["filter"]]
            for metric in ("missing", "mde_m", "hausdorff_m", "dice", "iou", "distance_sum_m", "distance_count"):
                if not equivalent(original[metric], row[metric]):
                    raise ValueError(f"Control replay differs from the benchmark for {row['scene']}, "
                                     f"{row['method']}, {row['filter']}, {metric}")
    rows.sort(key=lambda r: (r["scene"], r["method"], r["filter"], r["zeros"]))
    totals = aggregate(rows, ("method", "filter", "zeros"))
    by_group = {(r["method"], r["filter"], r["zeros"]): r for r in totals}
    contrasts = []
    for method in THRESHOLDS:
        for name in ADAPTIVE_FILTERS:
            paired = [r for r in rows if r["method"] == method and r["filter"] == name and r["zeros"] == "include"]
            matched = [(r, control[r["scene"], method, name]) for r in paired
                       if r["missing"] == control[r["scene"], method, name]["missing"] == "0"]
            exclusions = by_group[method, name, "exclude"]
            inclusions = by_group[method, name, "include"]
            contrasts.append(dict(
                method=method, filter=name, scenes=len(paired), matched_fronts=len(matched),
                changed_image_scenes=sum(int(r["changed_pixels"]) > 0 for r in paired),
                changed_front_scenes=sum(int(r["changed_front"]) for r in paired),
                paired_mde_change_m=float(np.mean([float(a["mde_m"]) - float(b["mde_m"])
                                                   for a, b in matched])) if matched else None,
                pooled_mde_exclude_m=exclusions["mde_m"], pooled_mde_include_m=inclusions["mde_m"],
                missing_change=inclusions["missing_fronts"] - exclusions["missing_fronts"],
            ))
    save_csv(output / "zero-ablation-test.csv", rows)
    save_csv(output / "zero-ablation-summary.csv", contrasts)
    print(f"Verified {len(rows) // 2} control scores against the published benchmark.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("evaluate", "summarize"))
    parser.add_argument("--archive", type=Path, default=Path("data/data_raw.zip"))
    parser.add_argument("--split", type=Path, default=Path("split.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    scenes = json.loads(args.split.read_text(encoding="utf-8"))["test"]
    if not 0 <= args.shard < args.shards <= len(scenes):
        parser.error("Expected 0 <= shard < shards <= number of test scenes")
    paths = [args.output / f"zero-part-{i}.csv" for i in range(args.shards)]
    if args.step == "evaluate":
        torch.set_num_threads(2)
        selected = json.loads((args.output / "selected.json").read_text(encoding="utf-8"))
        with Caffe(args.archive) as caffe:
            evaluate(caffe, scenes[args.shard::args.shards], selected, args.output, paths[args.shard])
    else:
        rows = [row for path in paths for row in read_csv(path)]
        summarize(rows, read_csv(args.output / "classical-test.csv"), scenes, args.output)


if __name__ == "__main__":
    main()
