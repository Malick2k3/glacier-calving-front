# Glacier calving-front segmentation in SAR

I compare three speckle filters, two classical edge pipelines, and a four-zone U-Net on CaFFe. The filters reduced ocean-area intensity variation by 14–22%. Under fixed detector settings, the lowest pooled front distance came from unfiltered phase congruency, at 2,347 m. My [paper](paper.md) interprets the results alongside detection coverage and includes error cases. The [proposal](proposal.md) connects the study to the course lectures and research literature.

I published the [held-out results and per-scene data](results/README.md), the [exact scene split](split.json), and the [dataset card](dataset-card.md).

## Reproduce the experiment

Use Python 3.11. I use PyTorch with CUDA where available. For a GPU install, use the CUDA build compatible with the host driver and then install the remaining project dependencies.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data
curl.exe --fail --location --output data/data_raw.zip https://download.pangaea.de/dataset/940950/files/data_raw.zip
python experiment.py split
python experiment.py tune
python experiment.py classical
python experiment.py train
python experiment.py deep
python summarize.py
python case_study.py
```

The ZIP can stay compressed. The split command creates `split.json` from its released scene inventory. Mapple and Columbia retain their official test assignment. I use a deterministic hash of acquisition date to hold out about 10% of training dates within each glacier. All scenes on a given date for that glacier stay together. Re-running the split checks that the existing manifest matches the archive.

The default training command uses seeds 16, 42 and 73 and twelve epochs per seed. I prepare twelve fixed 128 × 128 crops per training scene, sample four per epoch, and evaluate validation zone IoU on four fixed crops per validation scene. I use full native-resolution test scenes with overlapping tiles. CUDA is selected automatically for U-Net and phase congruency when it is available. Use `--seed` to restart one seed independently.

## Outputs and interpretation

| Output under `runs/full/` | What I use it for |
|---|---|
| `classical-validation.csv`, `selected.json` | Compare thresholds on raw validation scenes and record the winning pair for each detector. The selection score is mean scene MDE with the scene diagonal charged for a missing prediction. |
| `classical-test.csv`, `unet-*-test.csv` | Compare front localization on the same reference masks. The classical table contains all filter, detector, and refinement settings. |
| `preprocessing-test.csv`, `preprocessing-summary.csv`, `filter-comparison.png` | Inspect the preprocessing ablation. I use one normalization scale from each unfiltered scene for its before-and-after images. |
| `summary.csv`, `summary-by-*.csv`, `unet-summary.json` | Inspect aggregate results and separate effects by glacier, sensor and annotation quality. |
| `paired-ablations.csv` | Compare filter and refinement settings scene by scene. The distance change uses pairs with two valid fronts and the missing change uses all scenes. |
| `unet-zone-summary.csv`, `*-median.png`, `*-worst.png`, `*-median-detected.png` | Inspect zone segmentation and front overlays. The figure choices follow the first U-Net seed's scene ranking within each glacier. I also show a median case among scenes with a detected U-Net front when available. |
| `zone-case-diagnostics.csv` and `figures/zone-failures.png` | Check the predicted surface zones and remaining candidate front pixels in the first seed's hardest case on each test glacier. |

I score line predictions at native resolution. Mean distance error pools both directions of nearest-neighbor distances over all successful scenes. Hausdorff distance takes the largest such distance per successful scene and I report its scene mean. I count missing predictions separately and give them zero Dice and IoU. The distance metrics are undefined for those cases. The separately recorded selection cost lets missing predictions affect validation model selection. I compute scene-mean overlap on one-pixel reference masks, showing dilation only in the visualization for legibility.

The archived annotation codes are no-information 0, rock 64, glacier 127 and ocean 254. Front pixels use value 255. I use the released bounding polygon as a common front search region. Clause-by-clause alignment is in [the requirements checklist](requirements-check.md).

## Data citation

Gourmelon, N., Seehaus, T., Braun, M. H., Maier, A., & Christlein, V. (2022). *CaFFe (CAlving Fronts and where to Find thEm: a benchmark dataset and methodology for automatic glacier calving front extraction from sar imagery)* [Dataset]. PANGAEA. [Dataset DOI](https://doi.org/10.1594/PANGAEA.940950) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

Gourmelon, N., Seehaus, T., Braun, M., Maier, A., & Christlein, V. (2022). Calving fronts and where to find them: a benchmark dataset and methodology for automatic glacier calving front extraction from synthetic aperture radar imagery. *Earth System Science Data*, 14, 4287–4313. [Paper DOI](https://doi.org/10.5194/essd-14-4287-2022)
