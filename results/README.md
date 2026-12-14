# Held-out CaFFe results

I evaluate 122 test scenes from Columbia and Mapple. Neither glacier contributes training or validation scenes. The fixed assignment for all 681 scenes is in [split.json](../split.json).

| File | Contents |
|---|---|
| [summary.csv](summary.csv) | Pooled MDE, mean Hausdorff, scene-mean Dice and IoU, and the number of missing fronts for all 24 classical configurations and three U-Net seeds. |
| [summary-by-glacier.csv](summary-by-glacier.csv), [summary-by-sensor.csv](summary-by-sensor.csv), [summary-by-quality.csv](summary-by-quality.csv) | Front metrics by subgroup. |
| [paired-ablations.csv](paired-ablations.csv) | Per-scene MDE changes for filters, closing, and active contours. These means give a scene the same weight regardless of how many front pixels it contains. |
| [intensity-test.csv](intensity-test.csv), [intensity-summary.csv](intensity-summary.csv), [intensity-paired.csv](intensity-paired.csv) | Tests of percentile scaling, clipping, and minimum component length on the two unfiltered classical detectors. |
| [zero-ablation-test.csv](zero-ablation-test.csv), [zero-ablation-summary.csv](zero-ablation-summary.csv) | Zero-value neighborhood ablation for all three filters and both classical detectors. Positive paired changes mean higher scene MDE when zeros are included. Changed-front counts compare predicted masks on the same scenes. |
| [matched-scenes.csv](matched-scenes.csv), [full-coverage-comparison.csv](full-coverage-comparison.csv) | Same-scene comparisons for each U-Net seed, and coverage and distance summaries across all 122 scenes. |
| [preprocessing-summary.csv](preprocessing-summary.csv) | Ocean-area intensity variation and gradient strength near the reference front for unfiltered and filtered imagery. |
| [classical-validation.csv](classical-validation.csv), [selected.json](selected.json) | Threshold results from the 57 validation scenes and the locked settings. |
| [classical-test.csv](classical-test.csv), [preprocessing-test.csv](preprocessing-test.csv) | All classical front and image-quality results at scene level. |
| [unet-16-test.csv](unet-16-test.csv), [unet-42-test.csv](unet-42-test.csv), [unet-73-test.csv](unet-73-test.csv) | Full front evaluation for each independently trained seed. |
| [unet-summary.json](unet-summary.json), [unet-zone-summary.csv](unet-zone-summary.csv), [unet-train.log](unet-train.log) | Across-seed statistics, zone overlap, and training and validation traces. |
| [zone-case-diagnostics.csv](zone-case-diagnostics.csv) | Pixel counts for the ocean-labeling failure analysis on the two hardest scenes for seed 16. |

In the CSVs, Dice and IoU are fractions from zero to one. Distances use meters. If a method returns no front, I record zero overlap and leave the distance values blank. I use `selection_m` to rank candidates with a penalty for missed fronts. It equals the scene diagonal on a miss and the scene-level MDE otherwise. I do not use that penalty in the reported pooled MDE.

I ran the benchmark with Python 3.11.9, NumPy 2.4.4, SciPy 1.17.1, scikit-image 0.26.0, Pillow 12.2.0 and PyTorch 2.10.0 with CUDA 12.8 on an NVIDIA GeForce RTX 3050 Laptop GPU.

I repeated the split check, threshold selection, classical evaluation, training and evaluation for all three U-Net seeds, preprocessing sensitivity evaluation, and reporting from a clean Git export of the experiment code at commit `ba58a17`. The replay wrote its own run outputs. I reused the original CaFFe archive and the installed Python and CUDA dependencies after checking the pinned versions. All 19 CSV tables and both JSON summaries checked by [verify_replay.py](../verify_replay.py) matched the published results within the numerical tolerances in the verifier.

See the [paper](../paper.md), [Columbia overlay](../figures/columbia-front-overlay.png), [Mapple overlay](../figures/mapple-front-overlay.png), and [zone error figure](../figures/zone-failures.png) for interpretation.
