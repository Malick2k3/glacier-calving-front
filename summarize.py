"""Generate aggregate tables and figures from completed test runs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from dataset import Caffe, SEEDS
from experiment import crop_roi, save_csv
from filters import FILTERS, despeckle, normalize


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def numeric(rows, field):
    return np.array([float(row[field]) for row in rows if row[field] != ""])


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def aggregate(rows, group):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key, "") for key in group)].append(row)
    summary = []
    for keys, cases in sorted(groups.items()):
        distances = numeric(cases, "distance_count").sum()
        total = numeric(cases, "distance_sum_m").sum()
        summary.append(dict(zip(group, keys), scenes=len(cases),
                            missing_fronts=int(numeric(cases, "missing").sum()),
                            dice=mean_or_none(numeric(cases, "dice")),
                            iou=mean_or_none(numeric(cases, "iou")),
                            mde_m=float(total / distances) if distances else None,
                            hausdorff_m=mean_or_none(numeric(cases, "hausdorff_m"))))
    return summary


def paired_ablations(rows):
    predictions = {(r["method"], r["filter"], r["stage"], r["scene"]): r for r in rows}
    comparisons = defaultdict(list)
    for row in rows:
        method, filtr, stage, scene = (row[k] for k in ("method", "filter", "stage", "scene"))
        if filtr != "raw":
            comparisons[(method, stage, filtr, "raw")].append(
                (row, predictions[(method, "raw", stage, scene)])
            )
        if stage != "edges":
            previous = {"closing": "edges", "contour": "closing"}[stage]
            comparisons[(method, filtr, stage, previous)].append(
                (row, predictions[(method, filtr, previous, scene)])
            )
    output = []
    for (method, held_fixed, condition, control), pairs in sorted(comparisons.items()):
        distances = [float(a["mde_m"]) - float(b["mde_m"]) for a, b in pairs if a["mde_m"] and b["mde_m"]]
        output.append(dict(method=method, held_fixed=held_fixed, condition=condition, control=control,
                           total_scenes=len(pairs), pairs_with_both_fronts=len(distances),
                           mde_change_m=mean_or_none(distances),
                           missing_change=sum(int(a["missing"]) - int(b["missing"]) for a, b in pairs)))
    return output


def render_case(caffe, output, scene, columns, filename):
    image = caffe.image(scene)
    truth = caffe.reference(scene)
    region = crop_roi(caffe.roi(scene, image.shape), margin=24)
    image_display = normalize(image)[region]
    reference = ndi.binary_dilation(truth[region], iterations=1)
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4),
                             constrained_layout=True)
    for axis, (title, subdir) in zip(axes, columns, strict=True):
        axis.imshow(image_display, cmap="gray", vmin=0, vmax=1)
        overlay = np.zeros((*reference.shape, 4), dtype=np.float32)
        overlay[reference] = [0.15, 0.86, 1.0, 1]
        if subdir:
            with Image.open(output / "predictions" / subdir / f"{scene}.png") as mask:
                prediction = ndi.binary_dilation(np.asarray(mask, dtype=bool)[region], iterations=1)
            overlay[prediction] = [1.0, 0.65, 0.1, 1]
            overlay[prediction & reference] = [0.93, 0.92, 0.89, 1]
        axis.imshow(overlay)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{scene}  |  Reference (cyan), prediction (amber), overlap (white)")
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)


def filter_figure(caffe, output, scene):
    image = caffe.image(scene)
    region = crop_roi(caffe.roi(scene, image.shape))
    source = image[region]
    display = crop_roi(caffe.reference(scene)[region], margin=32)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for axis, name in zip(axes, FILTERS, strict=True):
        axis.imshow(normalize(despeckle(source, name), image)[display], cmap="gray", vmin=0, vmax=1)
        axis.set_title({"raw": "Unfiltered", "lee": "Lee", "frost": "Frost", "gamma_map": "Gamma-MAP"}[name])
        axis.axis("off")
    fig.suptitle(f"Speckle filtering around the reference front | {scene}")
    fig.savefig(output / "filter-comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/data_raw.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    args = parser.parse_args()
    output = args.output
    classical = read_csv(output / "classical-test.csv")
    deep = [row for seed in SEEDS for row in read_csv(output / f"unet-{seed}-test.csv")]
    rows = classical + deep
    groups = ("method", "filter", "stage", "seed")
    table = aggregate(rows, groups)
    save_csv(output / "summary.csv", table)
    save_csv(output / "summary-by-glacier.csv", aggregate(rows, (*groups, "glacier")))
    save_csv(output / "summary-by-sensor.csv", aggregate(rows, (*groups, "sensor")))
    save_csv(output / "summary-by-quality.csv", aggregate(rows, (*groups, "quality")))
    save_csv(output / "paired-ablations.csv", paired_ablations(classical))
    deep_summary = {}
    for metric in ("mde_m", "dice", "iou", "hausdorff_m", "missing_fronts"):
        values = [record[metric] for record in table if record["method"] == "unet"]
        measured = [value for value in values if value is not None]
        deep_summary[metric] = dict(mean=mean_or_none(measured),
                                    sd=float(np.std(measured, ddof=1)) if len(measured) > 1 else None,
                                    seeds_with_metric=len(measured))
    zones = []
    for seed in SEEDS:
        matrices = json.loads((output / f"unet-{seed}-zones.json").read_text(encoding="utf-8"))
        matrix = np.array(list(matrices.values())).sum(axis=0)
        for i, name in enumerate(("no-information", "rock", "glacier", "ocean")):
            hit = matrix[i, i]
            size = matrix[i, :].sum() + matrix[:, i].sum()
            zones.append(dict(seed=seed, zone=name, dice=float(2 * hit / size) if size else None,
                              iou=float(hit / (size - hit)) if size else None))
    save_csv(output / "unet-zone-summary.csv", zones)
    (output / "unet-summary.json").write_text(json.dumps(deep_summary, indent=2), encoding="utf-8")
    pre = read_csv(output / "preprocessing-test.csv")
    metrics = ("ocean_cv_raw", "ocean_cv_filtered", "front_gradient_raw", "front_gradient_filtered")
    pre_summary = [dict(filter=name, **{field: mean_or_none(numeric(
        [row for row in pre if row["filter"] == name], field)) for field in metrics}) for name in FILTERS]
    save_csv(output / "preprocessing-summary.csv", pre_summary)
    with Caffe(args.archive) as caffe:
        for index, glacier in enumerate(sorted({row["glacier"] for row in deep})):
            cohort = [row for row in deep if row["glacier"] == glacier and int(row["seed"]) == SEEDS[0]]
            ranked = sorted(cohort, key=lambda row: (float(row["selection_m"]), row["scene"]))
            detected = [row for row in ranked if not int(row["missing"])]
            examples = [("median", ranked[len(ranked) // 2]), ("worst", ranked[-1])]
            if detected:
                examples.append(("median-detected", detected[len(detected) // 2]))
            for label, row in examples:
                render_case(caffe, output, row["scene"], [
                    ("Reference", None), ("Canny", "canny-raw-edges"),
                    ("Phase congruency", "phase-raw-edges"), (f"U-Net (seed {SEEDS[0]})", f"unet-{SEEDS[0]}"),
                ], f"{glacier}-{label}.png")
            if index == 0:
                filter_figure(caffe, output, ranked[len(ranked) // 2]["scene"])


if __name__ == "__main__":
    main()
