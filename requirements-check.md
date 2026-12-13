# Project #16 requirements check

I use the requirements on pages 1, 5, 7, and 8 of the course project brief to check the work.

| Requirement | Implementation or evidence | Completion check |
|---|---|---|
| Specific question and cited prior-work gap | `proposal.md` | Read the proposal for a testable comparison and links to the dataset and methods. |
| Three justified image processing techniques | `proposal.md`, `filters.py` | Compare the unfiltered image with Lee, Frost and Gamma-MAP using identical normalization and filter size. |
| Before-and-after images and quantitative effects | `summarize.py`, `preprocessing-test.csv` | Verify the rendered filter comparison and the variation and edge-gradient measurements from real scenes. |
| Two classical methods, one deep method | `fronts.py`, `unet.py` | Check Canny, phase congruency and zone U-Net outputs against the same front reference. |
| Active-contour use and ablation | `classical-test.csv` | Compare each filter to the unfiltered condition and each refinement stage to the preceding stage. |
| Dice, IoU, Hausdorff, mean distance error | `score_front()`, `summary.csv` | Check values and units against known test masks and account for missing fronts. |
| Honest error analysis | Median and worst overlays, grouped tables | Review cases on both glaciers and compare method failures with filter and contour effects. |
| Fixed split and at least three seeds | `split.json`, `unet-{16,42,73}.pt` | Verify the held-out glacier assignment and check all three independent runs. |
| Public GitHub and reproducible commands | `README.md` | Verify repository visibility and rerun the documented commands in order. |
| Dataset card if masks are released | `dataset-card.md` | Record provenance, label semantics, and how prediction masks were produced. |
| Paper and presentation | Final results, figures, and documented limitations | Check all reported values against the output tables and inspect all exported pages and slides. |
