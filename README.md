# Glacier calving-front segmentation in SAR

Computer Vision · Project 16 · El Hadji Malick Niang

This study compares Lee, Frost, and Gamma-MAP speckle filters with Canny and phase congruency, alongside a four-zone U-Net baseline. The filters reduced ocean-area intensity variation by 14–22%. Unfiltered phase congruency had the lowest pooled mean distance error among the classical configurations, at 2,347 m.

| What to open | Contents |
|---|---|
| [Research paper](paper.md) and [proposal](proposal.md) | Research question, methods, results, figures, and references |
| [Results index](results/README.md) and [zero-pixel ablation](results/zero-ablation-summary.csv) | Benchmark tables, per-scene measurements, and ablation results |
| [Dataset card](dataset-card.md) and [split manifest](split.json) | CaFFe provenance and exact training, validation, and test splits |

## Reproduce the experiment

I used Python 3.11.9 on Windows, with the dependency versions in `requirements.txt`. For the reported GPU runs I installed the CUDA 12.8 build of PyTorch 2.10.0. Run the first PyTorch command below for that build. For CPU execution, use the second command instead. CUDA is considerably faster for the full benchmark.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
# CPU alternative to the preceding command:
# & $python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python -m pip check
New-Item -ItemType Directory -Force data
curl.exe --fail --location --output data/data_raw.zip https://download.pangaea.de/dataset/940950/files/data_raw.zip
& $python experiment.py split
& $python experiment.py tune
& $python experiment.py classical --workers 3
& $python experiment.py train
& $python experiment.py deep
& $python summarize.py
& $python case_study.py
& $python sensitivity.py evaluate
& $python sensitivity.py summarize
& $python verify_replay.py
& $python zero_ablation.py evaluate
& $python zero_ablation.py summarize
```

Use `--workers 1` for classical evaluation on a machine with less memory. If the archive is already downloaded, pass `--archive path/to/data_raw.zip` to each command that reads the archive. Its SHA-256 is in the dataset card.

The ZIP can stay compressed. The split command creates `split.json` from its released scene inventory. Mapple and Columbia retain their official test assignment. I use a deterministic hash of acquisition date to hold out about 10% of training dates within each glacier. All scenes on a given date for that glacier stay together. Re-running the split checks that the existing manifest matches the archive.

## Dataset preprocessing

I start from CaFFe's released, calibrated, multilooked, and geocoded SAR images. I decode intensities to floating-point values in the stored numeric range, treat zero intensity as unavailable for local speckle statistics, and apply each speckle filter independently before intensity rescaling. I divide by the 99.5th percentile of positive values in the original scene and clip to `[0,1]`. I apply the same scale to all filter variants of that scene. For U-Net I use the unfiltered input, decode the four zone classes, and keep the original pixel spacing when making training crops and assembling test predictions. I leave the reference fronts on their original grids.

The default training command uses seeds 16, 42 and 73 and twelve epochs per seed. I prepare twelve fixed 128 × 128 crops per training scene, sample four per epoch, and evaluate validation zone IoU on four fixed crops per validation scene. I use full native-resolution test scenes with overlapping tiles. CUDA is selected automatically for U-Net and phase congruency when it is available. Use `--seed` to restart one seed independently.

## Outputs and interpretation

| Output under `runs/full/` | What I use it for |
|---|---|
| `classical-validation.csv`, `selected.json` | Compare thresholds on raw validation scenes and record the winning pair for each detector. The selection score is mean scene MDE with the scene diagonal charged for a missing prediction. |
| `classical-test.csv`, `unet-*-test.csv` | Compare front localization on the same reference masks. The classical table contains all filter, detector, and refinement settings. |
| `preprocessing-test.csv`, `preprocessing-summary.csv`, `filter-comparison.png` | Inspect the preprocessing ablation. I use one normalization scale from each unfiltered scene for its before-and-after images. |
| `summary.csv`, `summary-by-*.csv`, `unet-summary.json` | Inspect aggregate results and separate effects by glacier, sensor and annotation quality. |
| `paired-ablations.csv` | Compare filter and refinement settings scene by scene. The distance change uses pairs with two valid fronts and the missing change uses all scenes. |
| `intensity-test.csv`, `intensity-summary.csv`, `intensity-paired.csv` | Isolate percentile scaling, clipping, and the minimum component length for the two unfiltered classical detectors at fixed thresholds. |
| `zero-ablation-test.csv`, `zero-ablation-summary.csv` | Compare excluding and including zero values in the filter neighborhoods on all 122 test scenes. The test rescores the control masks from the classical run and checks them against its original scores. |
| `matched-scenes.csv`, `full-coverage-comparison.csv` | Compare all methods on the exact same detected scenes for each U-Net seed, and report detection coverage on all 122 scenes. |
| `unet-zone-summary.csv`, `*-median.png`, `*-worst.png`, `*-median-detected.png` | Inspect zone segmentation and front overlays. The figure choices follow the first U-Net seed's scene ranking within each glacier. I also show a median case among scenes with a detected U-Net front when available. |
| `zone-case-diagnostics.csv` and `figures/zone-failures.png` | Check the predicted surface zones and remaining candidate front pixels in the first seed's hardest case on each test glacier. |

I score line predictions at native resolution. Mean distance error pools both directions of nearest-neighbor distances over all successful scenes. Hausdorff distance takes the largest such distance per successful scene and I report its scene mean. I count missing predictions separately and give them zero Dice and IoU. The distance metrics are undefined for those cases. The separately recorded selection cost lets missing predictions affect validation model selection. I compute scene-mean overlap on one-pixel reference masks, showing dilation only in the visualization for legibility.

The archived annotation codes are no-information 0, rock 64, glacier 127 and ocean 254. Front pixels use value 255. All methods use the released bounding polygon as the front search region.

## Data citation

Gourmelon, N., Seehaus, T., Braun, M. H., Maier, A., & Christlein, V. (2022). *CaFFe (CAlving Fronts and where to Find thEm: a benchmark dataset and methodology for automatic glacier calving front extraction from sar imagery)* [Dataset]. PANGAEA. [Dataset DOI](https://doi.org/10.1594/PANGAEA.940950) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

Gourmelon, N., Seehaus, T., Braun, M., Maier, A., & Christlein, V. (2022). Calving fronts and where to find them: a benchmark dataset and methodology for automatic glacier calving front extraction from synthetic aperture radar imagery. *Earth System Science Data*, 14, 4287–4313. [Paper DOI](https://doi.org/10.5194/essd-14-4287-2022)
