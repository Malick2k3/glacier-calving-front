# Project #16 requirements check

I use the requirements on pages 1, 5, 7, and 8 of the course project brief to check the work.

| Requirement | Implementation or evidence | Completion check |
|---|---|---|
| Specific question and cited prior-work gap | `proposal.md` | Read the proposal for a testable comparison and links to the dataset and methods. |
| Three justified image processing techniques | `proposal.md`, `filters.py` | Compare the unfiltered image with Lee, Frost and Gamma-MAP using identical normalization and filter size. |
| Before-and-after images and quantitative effects | `figures/preprocessing-training-example.png`, `results/preprocessing-summary.csv` | The filter comparison uses a real CaFFe scene. Measurements cover all 122 test scenes. |
| Two classical methods, one deep method | `fronts.py`, `unet.py`, `results/matched-scenes.csv` | I compare Canny, phase congruency, and zone U-Net on shared detected scenes for each seed and show full-test coverage separately. |
| Active-contour use and ablation | `results/paired-ablations.csv`, `results/intensity-paired.csv`, and `results/zero-ablation-summary.csv` | All 24 detector, filter, and refinement settings use the same 122 scenes. Additional controls isolate scaling, clipping, the component cutoff, and the treatment of zeros in filter neighborhoods. |
| Dice, IoU, Hausdorff, mean distance error | `FrontReference`, `results/summary.csv` | I verified overlap identities, native-grid scores, distance units and the handling of missing fronts. |
| Honest error analysis | `figures/columbia-front-overlay.png`, `figures/zone-failures.png`, subgroup tables | I examine false classical candidates and use the zone maps to explain two U-Net misses. |
| Fixed split and at least three seeds | `split.json`, `results/unet-train.log` | I verified 502 training, 57 validation, and 122 test scenes, with independent seeds 16, 42 and 73. |
| Public GitHub and reproducible commands | `README.md`, `requirements.txt`, `verify_replay.py`, and `results/README.md` | I reran the benchmark from a clean Git export using the verified pinned Windows and CUDA environment. The replay matched the published numerical tables. |
| Dataset card if masks are released | `dataset-card.md` | Record provenance, label semantics, and how prediction masks were produced. |
| Paper and presentation | `paper.md` and the final PDF and PowerPoint | I report exact results, before-and-after images, ablations, missing-front counts and limitations. |
