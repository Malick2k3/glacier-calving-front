# Speckle Filtering for Glacier Calving-Front Segmentation in SAR

**El Hadji Malick Niang**

Computer Vision · Project #16

**GitHub repository** [github.com/Malick2k3/glacier-calving-front](https://github.com/Malick2k3/glacier-calving-front)

## Abstract

This study examines how speckle filtering affects the detection of marine-terminating glacier fronts in synthetic aperture radar imagery. The experiment evaluates Lee, Frost and Gamma-MAP with Canny and phase congruency on 122 held-out CaFFe scenes and compares both classical methods with a compact four-zone U-Net. The filters reduce ocean-area intensity variation by 14–22% and reference-front gradient strength by 33–46%. Filtering raises pooled mean distance error (MDE) for both classical detectors at the edge-only stage. Unfiltered phase congruency gives the lowest pooled MDE among all classical configurations at 2,347 m. The U-Net has a pooled MDE of 2,404 ± 291 m across three seeds when it detects a front and misses 70.8% of scenes on average. Scene-paired results show that the direction of the filter effect depends on the detector and glacier.

## 1. Introduction

Tracing the boundary between glacier ice and water allows changes in a marine-terminating glacier to be tracked through time. Synthetic aperture radar (SAR) makes repeated monitoring possible through cloud and polar night. It also brings speckle, a granular variation that can produce spurious edges. Ice mélange can have radar returns similar to glacier ice, and a real front can contain several branches. These conditions make edge preservation and front selection distinct problems. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022)

I ask how much changing the speckle filter affects the front obtained by a fixed edge detector, and how the resulting classical pipelines compare with a model that learns surface zones. The original CaFFe paper compares two U-Net-based approaches. Dreier et al. (2025) extend calving-front segmentation to sequences of SAR images. A controlled single-scene comparison isolates the effects of three traditional filters, two edge detectors, and two stages of refinement. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022) · [Dreier et al., 2025](https://arxiv.org/abs/2512.11560)

## 2. Data

The dataset consists of the 681 SAR scenes released with CaFFe. The benchmark provides a rasterized calving-front line, a four-class zone mask, pixel spacing, a date, a satellite identifier, an annotation-quality factor, and a polygon delimiting the dynamic front search area. The four classes are no-information, rock outcrop, glacier, and ocean including ice mélange. CaFFe supplies calibrated, multilooked, and geocoded imagery. During preprocessing, grayscale values are divided by 255 or 65,535 according to the stored bit depth. Zero-intensity pixels are excluded from local filter statistics, and the reference fronts stay on their native grids. [Dataset and metadata](https://doi.pangaea.de/10.1594/PANGAEA.940950) · [Data generation](https://essd.copernicus.org/articles/14/4287/2022/#section3)

The split uses 502 scenes for training and 57 for validation. Within each development glacier, all images from a given acquisition date stay in the same partition. The 122 original test scenes consist of 65 from Columbia and 57 from Mapple. All model seeds and test comparisons use the same scene list, available in `split.json`.

## 3. Methods

### 3.1 Adaptive speckle filters

Lee, Frost, and Gamma-MAP all use 5 × 5 neighborhoods. To keep the intensity scale comparable within each scene, the pipeline divides each output by the 99.5th percentile of the original positive SAR pixels and clips to the unit interval. The unfiltered image serves as the control.

The sensitivity analysis compares both classical detectors on three versions of the unfiltered input: decoded intensities, percentile-scaled intensities, and scaled intensities clipped to the unit interval. A fourth condition disables the minimum component length on the scaled and clipped input. All four conditions use the same 122 scenes, original validation thresholds, released search polygons, and edge stage.

A second ablation includes zeros in the local mean and variance of each filter and in Frost's weighted average. Thresholds, normalization, the valid-pixel mask, the search region, and the minimum component length stay fixed. Both conditions are scored at the edge-only stage on the same 122 scenes.

![Before-and-after speckle filtering on a Crane Glacier training scene](figures/preprocessing-training-example.png)

*Figure 1. Crane Glacier on 9 November 2002. All panels share a brightness scale. Lee and Frost visibly suppress grain, and Gamma-MAP retains more bright variations. SAR image and cyan reference front from [CaFFe, Gourmelon et al. (2022)](https://doi.org/10.1594/PANGAEA.940950), CC BY 4.0.*

**Lee.** With local mean `μ`, observed variance `σ²`, and a squared speckle coefficient of variation `C² = 1/L`, the filter estimates signal variance as the nonnegative part of `(σ² − μ²C²)/(1 + C²)`. The resulting gain is the ratio of estimated signal variance to the observed variance. The gain determines how much the output favors the observed central intensity over the local mean. Homogeneous windows favor the mean and heterogeneous windows preserve more of the observation. [Lee, 1980](https://doi.org/10.1109/TPAMI.1980.4766994)

**Frost.** Frost computes a normalized distance-weighted local average. The weight of a sample a distance `d` away is proportional to `exp(−D · CV² · d)`, with `CV²` measured at the central window and damping `D = 2`. In a window with higher variation the weights decay faster, so nearby samples dominate. [Frost et al., 1982](https://doi.org/10.1109/TPAMI.1982.4767223)

**Gamma-MAP.** Gamma-MAP returns the local mean in homogeneous windows and keeps the original sample in highly variable windows. Between these cases, it uses a maximum a posteriori estimate. The thresholds on the squared coefficient of variation are `1/L` and `2/L`. Lee and Gamma-MAP both use `L = 4` as a fixed effective number of looks. The value defines the comparison and represents an approximation for the multi-mission release. [Lopes et al., 1990](https://doi.org/10.1109/IGARSS.1990.689026) · [SNAP speckle filter definitions](https://step.esa.int/main/wp-content/help/versions/10.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html)

### 3.2 Classical detection and contour refinement

Canny uses a Gaussian scale of 1.2 pixels, nonmaximum suppression, and hysteresis. The phase-congruency detector reflect-pads the search crop to dimensions suited to the FFT and computes oriented log-Gabor responses at four scales and six orientations. It subtracts a Rayleigh-based noise estimate, keeps responses that agree across scales, then applies directional thinning and hysteresis. I select one threshold pair per detector on unfiltered validation images by minimizing mean scene distance with the scene diagonal charged for a missing prediction. This yields (0.12, 0.24) for Canny and (0.04, 0.09) for phase congruency. Each pair stays fixed across filter conditions. [Canny, 1986](https://doi.org/10.1109/TPAMI.1986.4767851) · [Kovesi, 2000](https://doi.org/10.1007/s004260000024)

The comparison covers three stages. The first keeps eligible edges inside the released front search polygon. The second links nearby fragments through binary closing and skeletonization. The third fits a morphological geodesic active contour, initialized from those fragments and confined to a narrow corridor. If refinement produces no corresponding contour, the pipeline keeps the initial component. It converts the CaFFe paper's 750-meter minimum component length to a pixel count using each scene's pixel spacing. [Morphological active contours](https://doi.org/10.1109/TPAMI.2013.106) · [CaFFe post-processing](https://essd.copernicus.org/articles/14/4287/2022/#section4)

### 3.3 Learned zone segmentation

The U-Net uses three encoder and decoder levels, group normalization, skip connections, and a four-class output. Each training scene supplies twelve native-resolution 128 × 128 crops, including six centered on zone boundaries where available. Each epoch draws four crops per scene, applies random right-angle rotations, and optimizes weighted multiclass cross-entropy with AdamW. Training runs for twelve epochs per seed (16, 42, and 73). Zone IoU on four fixed crops per validation scene determines the checkpoint. At test time, the pipeline blends tiles at 25% nominal overlap on the original grid. It traces the ocean-side border where the largest predicted ocean component meets predicted glacier, then applies the common search polygon and component threshold. [Ronneberger, Fischer and Brox, 2015](https://arxiv.org/abs/1505.04597) · [CaFFe zone segmentation](https://doi.org/10.5194/essd-14-4287-2022)

### 3.4 Evaluation

For every detected front, the distance calculation matches each predicted pixel to its nearest reference pixel and each reference pixel to its nearest prediction. Multiplying by pixel spacing gives the distances in meters. Pooled symmetric mean distance error (MDE) is the sum of those distances divided by the number of directed matches across eligible scenes. Symmetric Hausdorff distance is the largest such distance for a scene, and the results report its mean across detected scenes. Mean Dice and IoU include all scenes, while a separate count records missing fronts. A one-pixel shift can erase exact overlap even when the lines follow nearly the same path, so distance and overlap describe different aspects of the prediction. [CaFFe evaluation protocol](https://essd.copernicus.org/articles/14/4287/2022/#section5)

For each U-Net seed, the matched comparison scores all three methods on the scenes where all three returned a front. It uses the unfiltered classical edge baselines and gives context for the distance scores alongside detection coverage on the full test set.

Two measures describe the effect of filtering on the images: the coefficient of variation over eligible ocean pixels away from the annotated front and the Sobel gradient near the hand-traced front. They indicate smoothing and edge strength, respectively. The ocean variation can also reflect waves or sea ice, and the gradient measures local contrast as well as the desired boundary.

## 4. Results and discussion

### Front detection on the held-out scenes

| Method | Pooled MDE (m) | Mean Hausdorff (m) | Front Dice | Front IoU | Missing of 122 |
|---|---:|---:|---:|---:|---:|
| Unfiltered Canny | 2,372 | 4,449 | 1.42% | 0.72% | 0 |
| Unfiltered phase congruency | 2,347 | 4,431 | 2.42% | 1.26% | 0 |
| Zone U-Net, mean of 3 seeds | 2,404 | 6,366 | 0.00087% | 0.00044% | 86.3 |

Both unfiltered classical methods return candidate fronts in all scenes. Their exact overlap remains low. The overlays show why coverage and accuracy need separate interpretation. On the Columbia example in Figure 2, both classical methods produce many edges on textured terrain and ice away from the cyan reference. The U-Net produces a smaller set of lines displaced from the annotated branches. The same glacier's unfiltered classical MDE is 2,439 m for Canny and 2,447 m for phase congruency. On Mapple, the respective values are 754 m and 776 m.

| U-Net seed | Matched scenes of 122 | Canny MDE (m) | Phase MDE (m) | U-Net MDE (m) |
|---|---:|---:|---:|---:|
| 16 | 48 | 2,439 | 2,369 | 2,238 |
| 42 | 34 | 2,423 | 2,401 | 2,234 |
| 73 | 25 | 2,150 | 2,152 | 2,740 |

On the same detected scenes, U-Net has a lower pooled MDE than both classical baselines for seeds 16 and 42 and a higher pooled MDE for seed 73. It also has higher mean Hausdorff distance and lower exact overlap than both classical baselines on all three matched subsets. Because both classical baselines produce candidates on all 122 scenes, the matched counts show the test coverage of each U-Net seed. On the full set, the mean scene distance with a scene-diagonal penalty for misses is 1.49 km for Canny, 1.53 km for phase congruency, and 13.90–17.86 km across the U-Net seeds. That penalty score uses a separate aggregation from pooled MDE and makes the effect of missed scenes explicit.

![Multiple false front candidates on Columbia Glacier](figures/columbia-front-overlay.png)

*Figure 2. Columbia Glacier on 10 February 2014, the median-distance detection for U-Net seed 16. Cyan marks the reference, amber shows predictions, and white shows overlap. Lines are widened for display. SAR image and reference front from [CaFFe, Gourmelon et al. (2022)](https://doi.org/10.1594/PANGAEA.940950), CC BY 4.0.*

### Filter and refinement ablation

| Filter | Ocean intensity CV | Front gradient | Canny change (m) | Phase change (m) |
|---|---:|---:|---:|---:|
| Unfiltered | 1.141 | 0.164 | 0.0 | 0.0 |
| Lee | 0.889 | 0.088 | +35.2 | −24.8 |
| Frost | 0.892 | 0.090 | +31.3 | −22.7 |
| Gamma-MAP | 0.978 | 0.109 | +20.9 | −10.3 |

The table averages the intensity and gradient measurements over scenes. The paired comparison subtracts the unfiltered MDE from the filtered MDE before closing for each of the 122 scenes, then averages those differences. Negative values indicate closer fronts under this scene-weighted metric. Each filter raises Canny's mean paired error and lowers phase congruency's mean paired error. For Lee, the mean Canny change is +94.4 m on Columbia and −32.3 m on Mapple. The corresponding phase changes are −71.0 m and +27.8 m.

All three filters raise the pooled MDE of both raw-edge detectors. The unfiltered Canny pooled MDE is 2,372 m, and the filtered values range from 2,503 to 2,522 m. The phase-congruency values rise from 2,347 m to between 2,383 and 2,408 m. The paired mean gives each scene equal weight. The pooled MDE weights scenes by the number of directed point distances. Filtering changes the number of predicted front pixels and can therefore change a scene's weight in the pooled score.

Closing raises mean paired distance by 17.2 m on unfiltered Canny and by 12.1 m on unfiltered phase congruency. After closing, active contours lower mean paired distance by 5.7–17.6 m for filtered Canny on scenes with detections in both stages. The filtered Canny variants each miss one scene after closing and remain at one miss after the contour stage. Adding active contours raises mean paired distance for every phase-congruency condition, including a 7.7 m increase on unfiltered input. At the contour stage, Frost and Gamma-MAP give lower pooled MDE than unfiltered Canny, and all three filters give lower pooled MDE than unfiltered phase congruency at that same stage. The [full results table](https://github.com/Malick2k3/glacier-calving-front/blob/main/results/summary.csv) covers all 24 classical configurations.

### Input scaling, clipping, and component length

| Change | Paired Canny Δ MDE (m) | Paired phase Δ MDE (m) | Change in misses |
|---|---:|---:|---:|
| Add percentile scaling | 0.0 | 0.0 | 0 for both |
| Add clipping to scaled input | 0.0 | 0.0 | 0 for both |
| Remove the 750 m component rule | +70.3 | +35.3 | 0 for both |

Detection scores are identical for decoded, scaled, and scaled-and-clipped input in the unfiltered edge configuration. The 99.5th percentile of positive pixels equals 1.0 after decoding on all 122 test scenes, so percentile scaling and clipping leave those unfiltered inputs numerically identical. Removing the component rule increases mean paired distance for both detectors while both still produce candidates for all 122 scenes. This comparison measures sensitivity at the frozen operating point for the two unfiltered classical detectors.

### Zero-valued pixels in filter neighborhoods

| Filter | Paired Canny Δ MDE (m) | Paired phase Δ MDE (m) | Canny fronts changed | Phase fronts changed |
|---|---:|---:|---:|---:|
| Lee | −0.3 | +0.9 | 110 | 122 |
| Frost | −1.2 | +19.9 | 114 | 122 |
| Gamma-MAP | −0.1 | −2.3 | 111 | 122 |

Changes compare including zeros with excluding them. Every configuration returned a candidate on all 122 scenes in both conditions. Including zeros changed at least one predicted pixel on most Canny scenes and every phase-congruency scene, with small mean paired distance changes in five of the six comparisons. The largest change was for Frost with phase congruency, where mean paired MDE rose by 19.9 m and pooled MDE rose from 2,407.9 m to 2,416.7 m. The 732 rescored control masks matched their original benchmark scores. [Zero-pixel ablation results](https://github.com/Malick2k3/glacier-calving-front/blob/main/results/zero-ablation-summary.csv)

### U-Net training seeds

| Seed | MDE (m) | Mean Hausdorff (m) | Front Dice | Front IoU | Missing of 122 |
|---|---:|---:|---:|---:|---:|
| 16 | 2,238 | 6,114 | 0.0026% | 0.0013% | 74 |
| 42 | 2,234 | 5,750 | 0% | 0% | 88 |
| 73 | 2,740 | 7,235 | 0% | 0% | 97 |
| Mean ± sample SD | 2,404 ± 291 | 6,366 ± 774 | 0.00087% ± 0.00151% | 0.00044% ± 0.00076% | 86.3 ± 11.6 |

The distance metrics are conditional on finding a front. Across the three seeds, the model misses an average of 70.8% of scenes. Ocean zone IoU ranges from 1.76% to 3.41% across runs, and no-information IoU ranges from 87.8% to 93.5%. These scores distinguish recognition of missing or masked image areas from the ocean labeling needed to extract a front. The detection scores describe this compact baseline under the stated training conditions.

### Zone errors in two absent predictions

For a closer look at missed fronts, I selected the scene with the highest penalized distance on each glacier for seed 16. The reference labels mark 27.6% of the Columbia search region and 74.9% of the Mapple search region as ocean. The U-Net labels only 2.1% and 1.2% as ocean, respectively. In both scenes the largest predicted ocean region has no glacier-adjacent pixels inside the search polygon, so the extraction step returns no line even before removing short segments. The zone overlays show the difference directly.

![Observed ocean underprediction and missing fronts on Columbia and Mapple](figures/zone-failures.png)

*Figure 3. Columbia on 11 February 2016 and Mapple on 2 August 2013. From left, SAR inputs with cyan reference fronts, reference zones, and U-Net seed 16 predictions. SAR images and reference annotations from [CaFFe, Gourmelon et al. (2022)](https://doi.org/10.1594/PANGAEA.940950), CC BY 4.0.*

## 5. Conclusion and limitations

Reducing grain did not reliably improve front localization. The three filters reduce intensity variation and weaken the gradient near the reference front. Under a fixed detector threshold they also change which edges survive. The different responses at Columbia and Mapple, and the reversal between pooled and scene-weighted phase results, make the choice of detector and metric part of the answer.

The experiment uses the supplied search polygons, a common pixel window across resolutions, and one fixed setting per filter. I kept the edge thresholds fixed to measure the effect of changing the filter at the same detector settings. Filter-specific thresholds or a window defined in meters could change the results. CaFFe supplies two test glaciers, and annotation uncertainty varies across scenes. The compact U-Net uses unfiltered input and selects checkpoints on validation crops. The filter comparison therefore applies to the classical methods, and the U-Net results reflect this training setup.

## References

1. Gourmelon, N., Seehaus, T., Braun, M., Maier, A., and Christlein, V. (2022). Calving fronts and where to find them: a benchmark dataset and methodology for automatic glacier calving front extraction from synthetic aperture radar imagery. *Earth System Science Data*, 14, 4287–4313. [DOI](https://doi.org/10.5194/essd-14-4287-2022)
2. Gourmelon, N., Seehaus, T., Braun, M. H., Maier, A., and Christlein, V. (2022). *CaFFe (CAlving Fronts and where to Find thEm: a benchmark dataset and methodology for automatic glacier calving front extraction from sar imagery)* [Dataset]. PANGAEA. [DOI](https://doi.org/10.1594/PANGAEA.940950)
3. Lee, J.-S. (1980). Digital image enhancement and noise filtering by use of local statistics. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-2(2), 165–168. [DOI](https://doi.org/10.1109/TPAMI.1980.4766994)
4. Frost, V. S., Stiles, J. A., Shanmugan, K. S., and Holtzman, J. C. (1982). A model for radar images and its application to adaptive digital filtering of multiplicative noise. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-4(2), 157–166. [DOI](https://doi.org/10.1109/TPAMI.1982.4767223)
5. Lopes, A., Nezry, E., Touzi, R., and Laur, H. (1990). Maximum a posteriori speckle filtering and first order texture models in SAR images. *IGARSS*, 2409–2412. [DOI](https://doi.org/10.1109/IGARSS.1990.689026)
6. Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679–698. [DOI](https://doi.org/10.1109/TPAMI.1986.4767851)
7. Kovesi, P. (2000). Phase congruency: a low-level image invariant. *Psychological Research*, 64, 136–148. [DOI](https://doi.org/10.1007/s004260000024)
8. Márquez-Neila, P., Baumela, L., and Álvarez, L. (2014). A morphological approach to curvature-based evolution of curves and surfaces. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 36(1), 2–17. [DOI](https://doi.org/10.1109/TPAMI.2013.106)
9. Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, 234–241. [Paper](https://arxiv.org/abs/1505.04597)
10. Dreier, M., Gourmelon, N., Pyles, D., Wu, F., Braun, M., Seehaus, T., Maier, A., and Christlein, V. (2025). Multi-temporal calving front segmentation. *arXiv*, 2512.11560. [Preprint](https://doi.org/10.48550/arXiv.2512.11560)
11. European Space Agency. (n.d.). Speckle Filter Operator. *SNAP 10.0 documentation*. [Operator documentation](https://step.esa.int/main/wp-content/help/versions/10.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html)
