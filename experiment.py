"""Run the CaFFe comparison with validation-only classical model selection."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel

from dataset import Caffe, SEEDS, save_split
from filters import FILTERS, despeckle, normalize
from fronts import FrontReference, classical_edges, clean, phase_congruency, refine, zone_front

THRESHOLDS = {
    "canny": [(0.04, 0.09), (0.08, 0.16), (0.12, 0.24)],
    "phase": [(0.04, 0.09), (0.08, 0.16), (0.12, 0.24)],
}
STAGES = ("edges", "closing", "contour")
MIN_LENGTH_M = 750


def crop_roi(mask, margin=32):
    y, x = np.where(mask)
    if not len(y):
        raise ValueError("The released front search region is empty")
    return (slice(max(0, y.min() - margin), min(mask.shape[0], y.max() + margin + 1)),
            slice(max(0, x.min() - margin), min(mask.shape[1], x.max() + margin + 1)))


def score_row(prediction, reference, info, origin=(0, 0), **details):
    result = reference.score(prediction, origin)
    miss_cost = float(np.hypot(*reference.mask.shape) * info["meters"])
    result["selection_m"] = miss_cost if result["missing"] else result["mde_m"]
    return dict(**details, **result, **{k: info[k] for k in ("glacier", "date", "sensor", "meters", "quality")})


def processing_measurements(raw, filtered, diagnostic, edge_band):
    cv_raw = np.std(raw[diagnostic]) / np.mean(raw[diagnostic]) if diagnostic.any() else None
    cv_filtered = np.std(filtered[diagnostic]) / np.mean(filtered[diagnostic]) if diagnostic.any() else None
    edge_raw = float(sobel(raw)[edge_band].mean()) if edge_band.any() else None
    edge_filtered = float(sobel(filtered)[edge_band].mean()) if edge_band.any() else None
    return dict(ocean_cv_raw=cv_raw, ocean_cv_filtered=cv_filtered,
                front_gradient_raw=edge_raw, front_gradient_filtered=edge_filtered)


def classical(caffe, scenes, output, selected=None, *, predictions=None):
    tuning = selected is None
    predictions = output / "predictions" if predictions is None else predictions
    rows = []
    diagnostics = []
    for index, scene in enumerate(scenes):
        info = caffe.scenes[scene]
        intensity = caffe.image(scene)
        full_roi = caffe.roi(scene, intensity.shape)
        region = crop_roi(full_roi)
        roi = full_roi[region]
        full_reference = caffe.reference(scene)
        reference = full_reference[region]
        origin = tuple(axis.start for axis in region)
        scorer = FrontReference(full_reference, info["meters"])
        raw = intensity[region]
        minimum = int(np.ceil(MIN_LENGTH_M / info["meters"]))
        image0 = normalize(raw, intensity)
        valid = raw > 0
        interior = ndi.binary_erosion(valid, iterations=2)
        # Annotations are used for evaluation and image-quality diagnostics only.
        if not tuning:
            ocean = ndi.binary_erosion(caffe.zones(scene)[region] == 3, iterations=10) & roi & valid
            diagnostic = ocean & (ndi.distance_transform_edt(~reference) > 10)
            edge_band = ndi.binary_dilation(reference, iterations=2) & valid
        for filter_name in (("raw",) if tuning else FILTERS):
            image = normalize(despeckle(raw, filter_name), intensity)
            phase = phase_congruency(image)
            if not tuning:
                diagnostics.append(dict(scene=scene, glacier=info["glacier"], filter=filter_name,
                                        **processing_measurements(image0, image, diagnostic, edge_band)))
            for method, stage in product(THRESHOLDS, STAGES[:1] if tuning else STAGES):
                if stage == "edges":
                    settings = THRESHOLDS[method] if tuning else [selected[method]["threshold"]]
                    maps = {tuple(setting): classical_edges(image, valid, method, setting, phase)
                            for setting in settings}
                for setting, (edges, strength) in maps.items():
                    edges = edges & interior
                    prediction = clean(edges, roi, minimum, close=stage != "edges")
                    if stage == "contour":
                        prediction = refine(prediction, strength, roi, minimum)
                    rows.append(score_row(prediction, scorer, info, origin, scene=scene, method=method,
                                          filter=filter_name, stage=stage, low=setting[0], high=setting[1]))
                    if not tuning:
                        full_prediction = np.zeros(intensity.shape, dtype=bool)
                        full_prediction[region] = prediction
                        save_mask(predictions / f"{method}-{filter_name}-{stage}" / f"{scene}.png",
                                  full_prediction)
        print(f"classical scene {index + 1}/{len(scenes)} {scene}", flush=True)
    save_csv(output / ("classical-validation.csv" if tuning else "classical-test.csv"), rows)
    if tuning:
        keys = defaultdict(list)
        for row in rows:
            keys[(row["method"], row["low"], row["high"])].append(row["selection_m"])
        tuned = {}
        for method in THRESHOLDS:
            candidates = [(float(np.mean(errors)), lo, hi) for (name, lo, hi), errors in keys.items()
                          if name == method]
            score, low, high = min(candidates)
            tuned[method] = dict(threshold=[low, high], validation_selection_m=score)
        save_json(output / "selected.json", tuned)
    else:
        save_csv(output / "preprocessing-test.csv", diagnostics)


def classical_worker(archive, scenes, output, selected, predictions):
    import torch

    torch.set_num_threads(2)
    with Caffe(archive) as caffe:
        classical(caffe, scenes, output, selected, predictions=predictions)


def parallel_classical(archive, scenes, output, selected, workers):
    parts = [output / f"classical-part-{index}" for index in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(classical_worker, archive, scenes[index::workers], part, selected,
                               output / "predictions") for index, part in enumerate(parts)]
        for future in futures:
            future.result()
    for filename, per_scene in (("classical-test.csv", len(FILTERS) * len(THRESHOLDS) * len(STAGES)),
                                ("preprocessing-test.csv", len(FILTERS))):
        rows = []
        for part in parts:
            with (part / filename).open(newline="", encoding="utf-8") as file:
                rows.extend(csv.DictReader(file))
        if len(rows) != len(scenes) * per_scene or {row["scene"] for row in rows} != set(scenes):
            raise ValueError(f"Incomplete parallel output for {filename}")
        save_csv(output / filename, rows)


def deep(caffe, scenes, output):
    import os
    import torch
    from unet import UNet, confusion, device_for_run, predict

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = device_for_run()
    for seed in SEEDS:
        checkpoint = torch.load(output / f"unet-{seed}.pt", map_location=device, weights_only=True)
        model = UNet().to(device)
        model.load_state_dict(checkpoint["model"])
        rows, matrices = [], {}
        for index, scene in enumerate(scenes):
            info = caffe.scenes[scene]
            image = caffe.image(scene)
            roi = caffe.roi(scene, image.shape)
            reference = caffe.reference(scene)
            zones = predict(model, image, device, checkpoint["patch_size"])
            limit = int(np.ceil(MIN_LENGTH_M / info["meters"]))
            prediction = zone_front(zones, roi, limit)
            scorer = FrontReference(reference, info["meters"])
            rows.append(score_row(prediction, scorer, info, scene=scene, method="unet",
                                  filter="raw", stage="zones", seed=seed))
            matrices[scene] = confusion(zones, caffe.zones(scene)).tolist()
            save_mask(output / "predictions" / f"unet-{seed}" / f"{scene}.png", prediction)
            print(f"unet seed={seed} scene {index + 1}/{len(scenes)} {scene}", flush=True)
        save_csv(output / f"unet-{seed}-test.csv", rows)
        save_json(output / f"unet-{seed}-zones.json", matrices)


def save_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path, optimize=False)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["split", "tune", "classical", "train", "deep"])
    parser.add_argument("--archive", type=Path, default=Path("data/data_raw.zip"))
    parser.add_argument("--split", type=Path, default=Path("split.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--workers", type=int, default=1, help="Processes for classical evaluation")
    args = parser.parse_args()
    if args.epochs < 1 or args.size < 16 or args.size % 8:
        parser.error("Use at least one epoch and a patch size divisible by eight")
    if args.workers < 1:
        parser.error("Use at least one worker")
    with Caffe(args.archive) as caffe:
        split = save_split(caffe, args.split)
        print({name: len(scenes) for name, scenes in split.items()}, flush=True)
        if args.step == "tune":
            classical(caffe, split["val"], args.output)
        elif args.step == "classical":
            selected = json.loads((args.output / "selected.json").read_text(encoding="utf-8"))
            if args.workers == 1:
                classical(caffe, split["test"], args.output, selected)
            elif args.workers <= len(split["test"]):
                parallel_classical(args.archive, split["test"], args.output, selected, args.workers)
            else:
                parser.error("Use at most one worker per test scene")
        elif args.step == "train":
            from unet import prepare_crops, train
            train_bank = prepare_crops(caffe, split["train"], args.size, 12)
            val_bank = prepare_crops(caffe, split["val"], args.size, 4)
            for seed in SEEDS if args.seed is None else [args.seed]:
                train(train_bank, val_bank, args.output / f"unet-{seed}.pt", seed, args.epochs, args.size)
        elif args.step == "deep":
            deep(caffe, split["test"], args.output)


if __name__ == "__main__":
    main()
