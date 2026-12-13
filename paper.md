# Speckle Filtering for Glacier Calving-Front Segmentation in SAR

**El Hadji Malick Niang**

Computer Vision · Project #16

## Abstract

I investigate how three adaptive speckle filters affect the localization of marine-terminating glacier fronts in synthetic aperture radar imagery. I evaluate Lee, Frost and Gamma-MAP with Canny and phase congruency on 122 held-out CaFFe scenes and compare both classical methods with a compact four-zone U-Net. The filters reduce ocean-area intensity variation by 14–22% and reference-front gradient strength by 33–46%. Neither classical detector improves its pooled mean distance error (MDE) after filtering. Unfiltered phase congruency gives the lowest pooled MDE among the classical configurations at 2,347 m. The U-Net has a pooled MDE of 2,404 ± 291 m across three seeds when it detects a front and misses 70.8% of scenes on average. Scene-paired results show that the direction of the filter effect depends on the detector and glacier.

## 1. Introduction

Tracing the boundary between glacier ice and water allows changes in a marine-terminating glacier to be tracked through time. Synthetic aperture radar (SAR) makes repeated monitoring possible through cloud and polar night. It also brings speckle, a granular variation that can produce spurious edges. Ice mélange can have radar returns similar to glacier ice, and a real front can contain several branches. These conditions make edge preservation and front selection distinct problems. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022)

I ask how much changing the speckle filter affects the front obtained by a fixed edge detector, and how the resulting classical pipelines compare with a model that learns surface zones. The original CaFFe paper compares two U-Net-based approaches. Subsequent studies use richer architectures and temporal sequences. I use a controlled single-scene comparison to isolate the effects of three traditional filters, two edge detectors, and two stages of refinement. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022) · [Multi-temporal calving front segmentation](https://arxiv.org/abs/2512.11560)

## 2. Data

I use the 681 SAR scenes released with CaFFe. The benchmark provides a rasterized calving-front line, a four-class zone mask, pixel spacing, a date, a satellite identifier, an annotation-quality factor, and a polygon delimiting the dynamic front search area. The four classes are no-information, rock outcrop, glacier, and ocean including ice mélange. I start from CaFFe's calibrated, multilooked, and geocoded imagery. I decode grayscale pixels to floating point by dividing by 255 or 65,535 according to the stored bit depth. I exclude zero-intensity pixels from local filter statistics and leave the reference fronts on their native grids. [Dataset and metadata](https://doi.pangaea.de/10.1594/PANGAEA.940950) · [Data generation](https://essd.copernicus.org/articles/14/4287/2022/#section3)

I assign 502 scenes to training and 57 to validation. I group images by acquisition date within each development glacier before assigning the dates to a partition. I preserve the 122 original test scenes, including 65 from Columbia and 57 from Mapple. The same scene list applies to all model seeds and test comparisons. I distribute it in `split.json`.

## 3. Methods

### 3.1 Adaptive speckle filters

I use identical 5 × 5 neighborhoods to compare Lee, Frost and Gamma-MAP filtering. I preserve the scene's scale across filter conditions by dividing the outputs by the 99.5th percentile of the original positive SAR pixels and clipping to the unit interval. I use the unfiltered image as the control.

To isolate the contributions of percentile scaling and clipping, I apply both classical detectors to the decoded unfiltered intensities, to the percentile-scaled intensities with clipping disabled, and to the original scaled and clipped control. I also disable the minimum component length for the scaled and clipped input. I freeze the original validation thresholds, released search polygons, and edge stage in these comparisons. I compare the conditions on the same 122 scenes. This sensitivity analysis covers the classical detector inputs and component rule.

![Before-and-after speckle filtering on a Crane Glacier training scene](figures/preprocessing-training-example.png)

*Figure 1. CaFFe training scene from 9 November 2002. The cyan line shows the reference front. All four panels use the same brightness scale. Lee and Frost visibly suppress grain in this crop, while Gamma-MAP retains more bright variations. I use the held-out scenes to measure whether these visual differences improve localization.*

**Lee.** With local mean `μ`, observed variance `σ²`, and a squared speckle coefficient of variation `C² = 1/L`, I estimate signal variance as the nonnegative part of `(σ² − μ²C²)/(1 + C²)`. The resulting gain is the ratio of estimated signal variance to the observed variance. I interpolate between the local mean and observed central intensity using that gain. Homogeneous windows favor the mean and heterogeneous windows preserve more of the observation. [Lee, 1980](https://doi.org/10.1109/TPAMI.1980.4766994)

**Frost.** I compute a normalized distance-weighted local average. The weight of a sample a distance `d` away is proportional to `exp(−D · CV² · d)`, with `CV²` measured at the central window and damping `D = 2`. In a window with higher variation the weights decay faster, so nearby samples dominate. [Frost et al., 1982](https://doi.org/10.1109/TPAMI.1982.4767223)

**Gamma-MAP.** I use the local mean in homogeneous windows, the original sample in very heterogeneous windows, and a maximum-a-posteriori estimate between those cases. I use variation thresholds `1/L` and `2/L` on the squared coefficient of variation. Lee and Gamma-MAP both use `L = 4` as a fixed effective number of looks. The value defines the comparison and represents an approximation for the multi-mission release. [Lopes et al., 1990](https://doi.org/10.1109/IGARSS.1990.689026) · [SNAP speckle filter definitions](https://step.esa.int/main/wp-content/help/versions/10.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html)

### 3.2 Classical detection and contour refinement

I use Canny with a Gaussian scale of 1.2 pixels, nonmaximum suppression, and hysteresis. In the phase-congruency detector, I reflect-pad the search crop to FFT-friendly dimensions and compute oriented log-Gabor responses at four scales and six orientations. I subtract a Rayleigh-based noise estimate and retain responses with agreement across scales. I thin the directional response and apply hysteresis. I select one threshold pair per detector on unfiltered validation images by minimizing mean scene distance with the scene diagonal charged for a missing prediction. This yields (0.12, 0.24) for Canny and (0.04, 0.09) for phase congruency. I hold these thresholds fixed across filter conditions. [Canny, 1986](https://doi.org/10.1109/TPAMI.1986.4767851) · [Kovesi, 2000](https://doi.org/10.1007/s004260000024)

I compare three stages. First I keep eligible edges inside the released front search polygon. Second I apply binary closing and skeletonization to link nearby fragments. Third I use a morphological geodesic active contour, initialized from those fragments and constrained to a narrow corridor. I retain the initial component if refinement leaves no corresponding contour. I discard components shorter than the CaFFe paper's 750-meter threshold, implemented as a minimum pixel count using the per-scene spacing. [Morphological active contours](https://doi.org/10.1109/TPAMI.2013.106) · [CaFFe post-processing](https://essd.copernicus.org/articles/14/4287/2022/#section4)

### 3.3 Learned zone segmentation

I use a U-Net with three encoder and decoder levels, group normalization, skip connections and a four-class output. I prepare twelve native-resolution 128 × 128 crops per training scene, including six samples centered on available zone boundaries. I draw four per scene per epoch, apply random right-angle rotation, and optimize weighted multiclass cross-entropy with AdamW. I use twelve epochs per seed and select checkpoints by zone IoU on four fixed crops per validation scene. The training seeds are 16, 42, and 73. I blend test tiles at 25% nominal overlap on the original grid. I extract the ocean-side border adjacent to glacier from the largest predicted ocean component and apply the common search polygon and component threshold. [Ronneberger, Fischer and Brox, 2015](https://arxiv.org/abs/1505.04597) · [CaFFe zone segmentation](https://doi.org/10.5194/essd-14-4287-2022)

### 3.4 Evaluation

For every scene with a detected front, I find the nearest reference pixel to each predicted pixel and the nearest predicted pixel to each reference pixel. I multiply by the pixel spacing in meters. Pooled symmetric mean distance error (MDE) is the sum of those distances divided by the number of directed matches across eligible scenes. Symmetric Hausdorff distance is the largest such distance for a scene, and I report its scene mean. I count absent predictions separately and use all scenes for mean Dice and IoU. Exact overlap gives zero credit to an otherwise near-parallel front shifted by one pixel, so I interpret both overlap and distance. [CaFFe evaluation protocol](https://essd.copernicus.org/articles/14/4287/2022/#section5)

To compare localization with equal scene coverage, I also evaluate all three methods on the intersection of scenes where all returned a front, separately for each U-Net seed. I use the unfiltered classical edge baselines and report full-set detection coverage separately from the matched-scene MDE. The matched comparison describes the scenes that U-Net could detect.

I measure image processing effects using a coefficient of variation over eligible ocean pixels away from the annotated front and a Sobel gradient near the hand-traced front. These metrics serve as proxies for smoothing and edge strength. The ocean variation can also reflect waves or sea ice, and the gradient measures local contrast as well as the desired boundary.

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

*Figure 2. Columbia Glacier on 10 February 2014, selected as the median-distance case among detected fronts for U-Net seed 16. Cyan marks the reference, amber shows predictions, and white shows overlap. Line dilation is for display.*

### Filter and refinement ablation

| Filter | Ocean intensity CV | Front gradient | Canny change (m) | Phase change (m) |
|---|---:|---:|---:|---:|
| Unfiltered | 1.141 | 0.164 | 0.0 | 0.0 |
| Lee | 0.889 | 0.088 | +35.2 | −24.8 |
| Frost | 0.892 | 0.090 | +31.3 | −22.7 |
| Gamma-MAP | 0.978 | 0.109 | +20.9 | −10.3 |

I average the intensity and gradient measurements over scenes. Each distance change is the mean of filtered minus unfiltered scene MDE before closing, pairing the same 122 scenes. Negative values indicate closer fronts under this scene-weighted metric. Each filter raises Canny's mean paired error and lowers phase congruency's mean paired error. For Lee, the mean Canny change is +94.4 m on Columbia and −32.3 m on Mapple. The corresponding phase changes are −71.0 m and +27.8 m.

All three filters raise the pooled MDE of both raw-edge detectors. The unfiltered Canny pooled MDE is 2,372 m, and the filtered values range from 2,503 to 2,522 m. The phase-congruency values rise from 2,347 m to between 2,383 and 2,408 m. The pooled metric weights scenes by the number of directed point distances, including predicted front pixels. Filtering changes the amount of predicted line and therefore changes these weights. I report both aggregations because they answer different questions.

Closing raises mean paired distance by 17.2 m on unfiltered Canny and by 12.1 m on unfiltered phase congruency. After closing, active contours lower mean paired distance by 5.7–17.6 m for filtered Canny on scenes with detections in both stages. The filtered Canny variants each miss one scene after closing and remain at one miss after the contour stage. Adding active contours raises mean paired distance for every phase-congruency condition, including a 7.7 m increase on unfiltered input. The full table covers all 24 classical configurations.

### Input scaling, clipping, and component length

| Change | Paired Canny Δ MDE (m) | Paired phase Δ MDE (m) | Change in misses |
|---|---:|---:|---:|
| Add percentile scaling | 0.0 | 0.0 | 0 for both |
| Add clipping to scaled input | 0.0 | 0.0 | 0 for both |
| Remove the 750 m component rule | +70.3 | +35.3 | 0 for both |

I observe identical detection scores for decoded, scaled, and scaled-and-clipped input in the unfiltered edge configuration. The 99.5th percentile of positive pixels equals 1.0 after decoding on all 122 test scenes, so percentile scaling and clipping leave those unfiltered inputs numerically identical. Removing the component rule increases mean paired distance for both detectors while both still produce candidates for all 122 scenes. This comparison measures sensitivity at the frozen operating point for the two unfiltered classical detectors.

### U-Net training seeds

| Seed | MDE (m) | Mean Hausdorff (m) | Front Dice | Front IoU | Missing of 122 |
|---|---:|---:|---:|---:|---:|
| 16 | 2,238 | 6,114 | 0.0026% | 0.0013% | 74 |
| 42 | 2,234 | 5,750 | 0% | 0% | 88 |
| 73 | 2,740 | 7,235 | 0% | 0% | 97 |
| Mean ± sample SD | 2,404 ± 291 | 6,366 ± 774 | 0.00087% ± 0.00151% | 0.00044% ± 0.00076% | 86.3 ± 11.6 |

The distance metrics are conditional on finding a front. Across the three seeds, the model misses an average of 70.8% of scenes. Ocean zone IoU ranges from 1.76% to 3.41% across runs, and no-information IoU ranges from 87.8% to 93.5%. These scores distinguish recognition of missing or masked image areas from the ocean labeling needed to extract a front. I interpret results from this compact model and training regime as evidence about my baseline.

### Zone errors in two absent predictions

I inspect the highest penalized-distance scene within each glacier for seed 16. The reference labels mark 27.6% of the Columbia search region and 74.9% of the Mapple search region as ocean. The U-Net labels only 2.1% and 1.2% as ocean, respectively. In both scenes the largest predicted ocean region has no glacier-adjacent pixels inside the search polygon, so my extraction rule produces an empty front before removing short segments. The zone overlays show the difference directly.

![Observed ocean underprediction and missing fronts on Columbia and Mapple](figures/zone-failures.png)

*Figure 3. Columbia on 11 February 2016 and Mapple on 2 August 2013. Cyan traces the reference front on the SAR inputs. The middle panels show the CaFFe zone labels and the right panels show predictions from U-Net seed 16.*

## 5. Conclusion and limitations

I find that grain reduction alone provides a weak guide to front localization. The three filters reduce intensity variation and weaken the gradient near the reference front. Under a fixed detector threshold they also change which edges survive. The different responses at Columbia and Mapple, and the reversal between pooled and scene-weighted phase results, make the choice of detector and metric part of the answer.

I use the supplied front search polygons, a common pixel window across resolutions, and one fixed filter setting per method. I hold the edge thresholds fixed to measure the effect of the filters at a common operating point. Results may change if I tune thresholds separately by filter or express the filter window in physical units. CaFFe supplies two test glaciers and its front annotations have varying uncertainty. My compact U-Net uses unfiltered input and validation crops for checkpoint selection, so I evaluate filter effects on the classical methods and interpret the neural results in the context of this training regime.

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
