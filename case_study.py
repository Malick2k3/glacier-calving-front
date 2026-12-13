"""Reproduce the paired zone failure figure for the first U-Net seed."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage as ndi
import torch

from dataset import Caffe, SEEDS
from experiment import crop_roi, save_csv
from filters import normalize
from summarize import read_csv
from unet import UNet, device_for_run, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/data_raw.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    parser.add_argument("--figure", type=Path, default=Path("figures/zone-failures.png"))
    args = parser.parse_args()
    seed = SEEDS[0]
    rows = read_csv(args.output / f"unet-{seed}-test.csv")
    device = device_for_run()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.output / f"unet-{seed}.pt", map_location=device, weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(checkpoint["model"])
    colors = ["#26343a", "#bb8358", "#e6eef0", "#087c92"]
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.7))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.12, wspace=0.035, hspace=0.25)
    diagnostics = []
    with Caffe(args.archive) as caffe:
        for index, (glacier, axes_row) in enumerate(zip(("COL", "Mapple"), axes, strict=True)):
            cohort = [row for row in rows if row["glacier"] == glacier]
            worst = max(cohort, key=lambda row: (float(row["selection_m"]), row["scene"]))
            scene = worst["scene"]
            image = caffe.image(scene)
            truth = caffe.zones(scene)
            output = predict(model, image, device, checkpoint["patch_size"])
            reference = caffe.reference(scene)
            roi = caffe.roi(scene, image.shape)
            region = crop_roi(reference, 36)
            components, _ = ndi.label(output == 3, structure=np.ones((3, 3)))
            area = np.bincount(components.ravel())
            area[0] = 0
            largest = (components == area.argmax()) if area.max() else np.zeros_like(roi)
            adjacency = roi & largest & ndi.binary_dilation(output == 2)
            diagnostics.append(dict(scene=scene, seed=seed, missing=worst["missing"],
                                    roi_pixels=int(roi.sum()), reference_ocean=int((truth[roi] == 3).sum()),
                                    predicted_ocean=int((output[roi] == 3).sum()),
                                    candidate_boundary_pixels=int(adjacency.sum())))
            for axis, label, layer in zip(
                axes_row, ("SAR with reference front", "Reference zones", "U-Net zones"),
                (normalize(image), truth, output), strict=True,
            ):
                if label.startswith("SAR"):
                    axis.imshow(layer[region], cmap="gray", vmin=0, vmax=1)
                    y, x = np.where(reference[region])
                    axis.scatter(x, y, s=1, c="#63e8ff", linewidths=0)
                else:
                    axis.imshow(layer[region], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
                axis.set_title(label if index == 0 else "", loc="left", fontsize=11, weight="bold")
                axis.axis("off")
            axes_row[0].text(0, -0.12, scene, transform=axes_row[0].transAxes, fontsize=9)
    fig.suptitle("U-Net zone errors on the two most difficult scenes", x=0.055, y=0.96,
                 ha="left", fontsize=17, weight="bold")
    fig.legend([Patch(facecolor=color) for color in colors],
               ["No-information", "Rock", "Glacier", "Ocean"], loc="lower center", ncol=4, frameon=False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)
    save_csv(args.output / "zone-case-diagnostics.csv", diagnostics)


if __name__ == "__main__":
    main()
