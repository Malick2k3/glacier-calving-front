# Speckle Filtering for Glacier Calving-Front Segmentation in SAR

**El Hadji Malick Niang**

Computer Vision · Project #16 · Methods draft

## Abstract

I investigate how three adaptive speckle filters affect the localization of marine-terminating glacier fronts in synthetic aperture radar imagery. I compare Lee, Frost and Gamma-MAP filtering with unfiltered input for Canny and phase-congruency detectors. A compact four-zone U-Net provides a learned comparison. I use CaFFe's held-out Mapple and Columbia glaciers and a fixed development split from the remaining five glaciers. I evaluate localization using symmetric mean distance error and Hausdorff distance, and report overlap and missing detections. Results and conclusions are pending the benchmark runs.

## 1. Introduction

Tracing the boundary between glacier ice and water allows changes in a marine-terminating glacier to be tracked through time. Synthetic aperture radar (SAR) makes repeated monitoring possible through cloud and polar night. It also brings speckle, a granular variation that can produce spurious edges. Ice mélange can have radar returns similar to glacier ice, and a real front can contain several branches. These conditions make edge preservation and front selection distinct problems. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022)

I ask how much changing the speckle filter affects the front obtained by a fixed edge detector, and how the resulting classical pipelines compare with a model that learns surface zones. The original CaFFe paper compares two U-Net-based approaches. Subsequent studies use richer architectures and temporal sequences. I use a controlled single-scene comparison to isolate the effects of three traditional filters, two edge detectors, and two stages of refinement. [CaFFe benchmark](https://doi.org/10.5194/essd-14-4287-2022) · [Multi-temporal calving front segmentation](https://arxiv.org/abs/2512.11560)

## 2. Data

I use the 681 SAR scenes released with CaFFe. The benchmark provides a rasterized calving-front line, a four-class zone mask, pixel spacing, a date, a satellite identifier, an annotation-quality factor, and a polygon delimiting the dynamic front search area. The four classes are no-information, rock outcrop, glacier, and ocean including ice mélange. CaFFe already applies calibration, multilooking and geocoding before distributing the imagery. I apply my filters to the distributed positive grayscale intensities and treat zero intensity as unavailable for local filter statistics. [Dataset and metadata](https://doi.pangaea.de/10.1594/PANGAEA.940950) · [Data generation](https://essd.copernicus.org/articles/14/4287/2022/#section3)

I assign 502 scenes to training and 57 to validation. I group images by acquisition date within each development glacier before assigning the dates to a partition. I reserve the 122 original test scenes from Columbia and Mapple for evaluation. The same scene list applies to all model seeds and test comparisons. I distribute it in `split.json`.

## 3. Methods

### 3.1 Adaptive speckle filters

I use identical 5 × 5 neighborhoods to compare Lee, Frost and Gamma-MAP filtering. I preserve the scene's scale across filter conditions by dividing the outputs by the 99.5th percentile of the original positive SAR pixels and clipping to the unit interval. I use the unfiltered image as the control.

![Before-and-after speckle filtering on a Crane Glacier training scene](figures/preprocessing-training-example.png)

*Figure 1. CaFFe training scene from 9 November 2002. The cyan line shows the reference front. All four panels use the same brightness scale. Lee and Frost visibly suppress grain in this crop, while Gamma-MAP retains more bright variations. I use the held-out scenes to measure whether these visual differences improve localization.*

**Lee.** With local mean `μ`, observed variance `σ²`, and a squared speckle coefficient of variation `C² = 1/L`, I estimate signal variance as the nonnegative part of `(σ² − μ²C²)/(1 + C²)`. The resulting gain is the ratio of estimated signal variance to the observed variance. I interpolate between the local mean and observed central intensity using that gain. Homogeneous windows favor the mean and heterogeneous windows preserve more of the observation. [Lee, 1980](https://doi.org/10.1109/TPAMI.1980.4766994)

**Frost.** I compute a normalized distance-weighted local average. The weight of a sample a distance `d` away is proportional to `exp(−D · CV² · d)`, with `CV²` measured at the central window and damping `D = 2`. In a window with higher variation the weights decay faster, so nearby samples dominate. [Frost et al., 1982](https://doi.org/10.1109/TPAMI.1982.4767223)

**Gamma-MAP.** I use the local mean in homogeneous windows, the original sample in very heterogeneous windows, and a maximum-a-posteriori estimate between those cases. I use variation thresholds `1/L` and `2/L` on the squared coefficient of variation. Lee and Gamma-MAP both use `L = 4` as a fixed effective number of looks. The value defines the comparison and represents an approximation for the multi-mission release. [Lopes et al., 1990](https://doi.org/10.1109/IGARSS.1990.689026) · [SNAP speckle filter definitions](https://step.esa.int/main/wp-content/help/versions/10.0.0/snap-toolboxes/eu.esa.microwavetbx.sar.op.sar.processing.ui/operators/SpeckleFilterOp.html)

### 3.2 Classical detection and contour refinement

I use Canny with a Gaussian scale of 1.2 pixels, nonmaximum suppression, and hysteresis. In the phase-congruency detector, I compute oriented log-Gabor responses at four scales and six orientations, subtract a Rayleigh-based noise estimate, and retain responses with agreement across scales. I thin the directional response and apply hysteresis. For each detector I choose one threshold pair on raw validation images by minimizing mean scene distance with the scene diagonal charged for a missing prediction. I hold these thresholds fixed when changing filters. [Canny, 1986](https://doi.org/10.1109/TPAMI.1986.4767851) · [Kovesi, 2000](https://doi.org/10.1007/s004260000024)

I compare three stages. First I keep eligible edges inside the released front search polygon. Second I apply binary closing and skeletonization to link nearby fragments. Third I use a morphological geodesic active contour, initialized from those fragments and constrained to a narrow corridor. I retain the initial component if refinement leaves no corresponding contour. I discard components shorter than the CaFFe paper's 750-meter threshold, implemented as a minimum pixel count using the per-scene spacing. [Morphological active contours](https://doi.org/10.1109/TPAMI.2013.106) · [CaFFe post-processing](https://essd.copernicus.org/articles/14/4287/2022/#section4)

### 3.3 Learned zone segmentation

I use a U-Net with three encoder and decoder levels, group normalization, skip connections and a four-class output. I train on native-resolution 128 × 128 patches, drawing four per scene per epoch, including samples centered on zone boundaries. I apply random right-angle rotation and optimize weighted multiclass cross-entropy with AdamW. I use twelve epochs per seed and select checkpoints by validation zone IoU for seeds 16, 42, and 73. I blend overlapping tile probabilities on the original grid. I extract the ocean-side border adjacent to glacier from the largest predicted ocean component and apply the common search polygon and component threshold. [Ronneberger, Fischer and Brox, 2015](https://arxiv.org/abs/1505.04597) · [CaFFe zone segmentation](https://doi.org/10.5194/essd-14-4287-2022)

### 3.4 Evaluation

For every scene with a detected front, I find the nearest reference pixel to each predicted pixel and the nearest predicted pixel to each reference pixel. I multiply by the pixel spacing in meters. Pooled symmetric mean distance error (MDE) is the sum of those distances divided by the number of directed matches across eligible scenes. Symmetric Hausdorff distance is the largest such distance for a scene, and I report its scene mean. I count absent predictions separately and use all scenes for mean Dice and IoU. Exact overlap gives zero credit to an otherwise near-parallel front shifted by one pixel, so I interpret both overlap and distance. [CaFFe evaluation protocol](https://essd.copernicus.org/articles/14/4287/2022/#section5)

I measure image processing effects using a coefficient of variation over eligible ocean pixels away from the annotated front and a Sobel gradient near the hand-traced front. These metrics serve as proxies for smoothing and edge strength. The ocean variation can also reflect waves or sea ice, and the gradient measures local contrast as well as the desired boundary.

## 4. Results and discussion

I will report the full preprocessing and contour ablation, the U-Net mean and sample standard deviation for three seeds, and breakdowns for Columbia and Mapple. The first seed's median and worst scene by distance with missing predictions penalized will determine the case-study overlays. I will inspect whether the methods miss individual front branches, follow shorelines, or mistake mélange for glacier ice.

I will interpret differences in light of the supplied search polygons, the sensor and resolution mix, the uncertainty of the annotations, and the small number of test glaciers. The compact U-Net uses unfiltered input as a learned reference point, so the filter ablation estimates effects on the two classical pipelines.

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
