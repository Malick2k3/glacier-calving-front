"""Classical front detection, zone boundary extraction and shared scoring."""

import numpy as np
from scipy import fft, ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import canny
from skimage.filters import apply_hysteresis_threshold, sobel
from skimage.morphology import skeletonize
from skimage.segmentation import morphological_geodesic_active_contour


def phase_congruency(image, scales=4, orientations=6):
    """Oriented log-Gabor phase agreement with a Rayleigh noise correction."""
    pad = 16
    padded = np.pad(image, pad, mode="reflect")
    spectrum = fft.fft2(padded)
    fy = fft.fftfreq(padded.shape[0])[:, None]
    fx = fft.fftfreq(padded.shape[1])[None, :]
    radius = np.hypot(fx, fy)
    angle = np.arctan2(fy, fx)
    radius[0, 0] = 1
    radial = []
    for scale in range(scales):
        center = 1.0 / (3.0 * 2.1**scale)
        kernel = np.exp(-np.log(radius / center)**2 / (2 * np.log(0.55)**2))
        kernel *= 1 / (1 + (radius / 0.45)**30)
        kernel[0, 0] = 0
        radial.append(kernel.astype(np.float32))

    strongest = np.zeros(padded.shape, np.float32)
    direction = np.zeros(padded.shape, np.float32)
    for theta in np.linspace(0, np.pi, orientations, endpoint=False):
        offset = np.angle(np.exp(1j * (angle - theta)))
        angular = (0.5 + 0.5 * np.cos(np.minimum(np.abs(offset) * orientations / 2, np.pi)))
        responses = [fft.ifft2(spectrum * kernel * angular.astype(np.float32)) for kernel in radial]
        amplitude = np.abs(responses)
        total = np.sum(amplitude, axis=0)
        mean_phase = np.angle(sum(responses))
        projected = np.stack(responses) * np.exp(-1j * mean_phase)
        energy = (projected.real - np.abs(projected.imag)).sum(axis=0)
        tau = np.median(amplitude[0]) / np.sqrt(np.log(4))
        tau *= sum(2.1**-scale for scale in range(scales))
        noise = tau * (np.sqrt(np.pi / 2) + 2 * np.sqrt((4 - np.pi) / 2))
        width = (total / np.maximum(amplitude.max(axis=0), 1e-8) - 1) / (scales - 1)
        spread = 1 / (1 + np.exp(10 * (0.5 - width)))
        score = np.maximum(energy - noise, 0) * spread / np.maximum(total, 1e-8)
        direction[score > strongest] = theta
        np.maximum(strongest, score, out=strongest)
    return strongest[pad:-pad, pad:-pad], direction[pad:-pad, pad:-pad]


def phase_edges(score, direction, low, high):
    rows, cols = np.indices(score.shape, dtype=np.float32)
    dy, dx = np.sin(direction), np.cos(direction)
    plus = ndi.map_coordinates(score, (rows + dy, cols + dx), order=1)
    minus = ndi.map_coordinates(score, (rows - dy, cols - dx), order=1)
    maxima = np.where((score >= plus) & (score >= minus), score, 0)
    return apply_hysteresis_threshold(maxima, low, high)


def clean(edges, roi, minimum_pixels, close=False):
    edges = edges & roi
    if close:
        edges = skeletonize(ndi.binary_closing(edges, iterations=1) & roi)
    labels, _ = ndi.label(edges, structure=np.ones((3, 3)))
    keep = np.bincount(labels.ravel()) >= minimum_pixels
    keep[0] = False
    return keep[labels]


def classical_edges(image, valid, method, setting, phase=None):
    if method == "canny":
        low, high = setting
        gradient = sobel(ndi.gaussian_filter(image, 1.2))
        return canny(image, sigma=1.2, low_threshold=low, high_threshold=high, mask=valid), gradient
    score, direction = phase if phase is not None else phase_congruency(image)
    return phase_edges(score, direction, *setting), score


def refine(edge, strength, roi, minimum_pixels):
    if not edge.any():
        return edge
    corridor = ndi.binary_dilation(edge, iterations=5) & roi
    initial = ndi.binary_dilation(edge, iterations=2) & corridor
    scale = max(float(np.percentile(strength[roi], 95)), 1e-6)
    stopping = 1 / (1 + 8 * strength / scale)
    stopping[~corridor] = 0
    region = morphological_geodesic_active_contour(
        stopping, 10, initial, smoothing=1, threshold=0.2, balloon=-1
    ) & corridor
    # Preserve the original component if no refined contour survives.
    border = region ^ ndi.binary_erosion(region)
    proposal = clean(skeletonize(border), roi, minimum_pixels)
    labels, count = ndi.label(edge, structure=np.ones((3, 3)))
    for label in range(1, count + 1):
        component = labels == label
        if not np.any(proposal & ndi.binary_dilation(component, iterations=5)):
            proposal |= component
    return proposal


def zone_front(zones, roi, minimum_pixels):
    ocean, _ = ndi.label(zones == 3, structure=np.ones((3, 3)))
    counts = np.bincount(ocean.ravel())
    counts[0] = 0
    largest = (ocean == np.argmax(counts)) if counts.max() else np.zeros_like(roi)
    border = largest & ndi.binary_dilation(zones == 2)
    return clean(skeletonize(border), roi, minimum_pixels)


def score_front(prediction, reference, meters):
    overlap = np.count_nonzero(prediction & reference)
    count = int(prediction.sum() + reference.sum())
    if not reference.any():
        raise ValueError("CaFFe scene is missing a reference front")
    row = dict(dice=2 * overlap / count, iou=overlap / (count - overlap),
               missing=int(not prediction.any()), distance_sum_m=0.0,
               distance_count=0, mde_m=None, hausdorff_m=None)
    if prediction.any():
        p = np.argwhere(prediction)
        r = np.argwhere(reference)
        p_to_r = cKDTree(r).query(p)[0] * meters
        r_to_p = cKDTree(p).query(r)[0] * meters
        total = float(p_to_r.sum() + r_to_p.sum())
        row.update(distance_sum_m=total, distance_count=count, mde_m=total / count,
                   hausdorff_m=float(max(p_to_r.max(), r_to_p.max())))
    return row
