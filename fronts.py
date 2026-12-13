"""Classical front detection, zone boundary extraction and shared scoring."""

import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.fft import next_fast_len
from scipy.spatial import cKDTree
from skimage.feature import canny
from skimage.filters import apply_hysteresis_threshold, sobel
from skimage.morphology import skeletonize


@torch.inference_mode()
def phase_congruency(image, scales=4, orientations=6):
    """Oriented log-Gabor phase agreement with a Rayleigh noise correction."""
    pad = 16
    height, width = image.shape
    padding = ((pad, next_fast_len(height + 2 * pad) - height - pad),
               (pad, next_fast_len(width + 2 * pad) - width - pad))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    padded = torch.from_numpy(np.pad(image, padding, mode="reflect")).to(device=device, dtype=torch.float32)
    spectrum = torch.fft.fft2(padded)
    fy = torch.fft.fftfreq(padded.shape[0], device=device)[:, None]
    fx = torch.fft.fftfreq(padded.shape[1], device=device)[None, :]
    radius = torch.hypot(fx, fy)
    angle = torch.atan2(fy, fx)
    radius[0, 0] = 1
    radial = []
    for scale in range(scales):
        center = 1.0 / (3.0 * 2.1**scale)
        kernel = torch.exp(-torch.log(radius / center)**2 / (2 * np.log(0.55)**2))
        kernel *= 1 / (1 + (radius / 0.45)**30)
        kernel[0, 0] = 0
        radial.append(kernel)

    strongest = torch.zeros_like(padded)
    direction = torch.zeros_like(padded)
    for theta in np.linspace(0, np.pi, orientations, endpoint=False):
        offset = torch.remainder(angle - theta + np.pi, 2 * np.pi) - np.pi
        angular = 0.5 + 0.5 * (offset.abs() * orientations / 2).clamp_max(np.pi).cos()
        spectrum_angle = spectrum * angular
        responses = torch.stack([torch.fft.ifft2(spectrum_angle * kernel) for kernel in radial])
        amplitude = responses.abs()
        total = amplitude.sum(dim=0)
        mean_phase = responses.sum(dim=0).angle()
        projected = responses * torch.polar(torch.ones_like(mean_phase), -mean_phase)
        energy = (projected.real - projected.imag.abs()).sum(dim=0)
        tau = amplitude[0].median() / np.sqrt(np.log(4))
        tau *= sum(2.1**-scale for scale in range(scales))
        noise = tau * (np.sqrt(np.pi / 2) + 2 * np.sqrt((4 - np.pi) / 2))
        spread_width = (total / amplitude.amax(dim=0).clamp_min(1e-8) - 1) / (scales - 1)
        spread = (10 * (spread_width - 0.5)).sigmoid()
        score = (energy - noise).clamp_min(0) * spread / total.clamp_min(1e-8)
        direction.masked_fill_(score > strongest, float(theta))
        strongest = torch.maximum(strongest, score)
    crop = (slice(pad, pad + height), slice(pad, pad + width))
    return strongest[crop].cpu().numpy(), direction[crop].cpu().numpy()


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


def neighborhood(mask):
    height, width = mask.shape
    padded = F.pad(mask, (1, 1, 1, 1), value=False)
    return [padded[y:y + height, x:x + width] for y in range(3) for x in range(3)]


def curvature(mask, erode_first):
    nw, n, ne, w, point, e, sw, s, se = neighborhood(mask)
    if erode_first:
        return ((nw & point & se) | (n & point & s) | (ne & point & sw) | (w & point & e))
    return ((nw | point | se) & (n | point | s) & (ne | point | sw) & (w | point | e))


@torch.inference_mode()
def geodesic_contour(initial, stopping, iterations):
    """Morphological geodesic active contour with a negative balloon and alternating curvature."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    level = torch.from_numpy(initial).to(device)
    image = torch.from_numpy(stopping).to(device)
    stop_y, stop_x = torch.gradient(image)
    balloon = image > 0.2
    for step in range(iterations):
        neighbors = neighborhood(level)
        shrunk = neighbors[0] & neighbors[1]
        for adjacent in neighbors[2:]:
            shrunk &= adjacent
        level = torch.where(balloon, shrunk, level)
        level_y, level_x = torch.gradient(level.float())
        force = stop_y * level_y + stop_x * level_x
        level = (level & (force >= 0)) | (force > 0)
        level = curvature(curvature(level, bool(step % 2)), not bool(step % 2))
    return level.cpu().numpy()


def refine(edge, strength, roi, minimum_pixels):
    if not edge.any():
        return edge
    corridor = ndi.binary_dilation(edge, iterations=5) & roi
    initial = ndi.binary_dilation(edge, iterations=2) & corridor
    scale = max(float(np.percentile(strength[roi], 95)), 1e-6)
    stopping = 1 / (1 + 8 * strength / scale)
    stopping[~corridor] = 0
    region = geodesic_contour(initial, stopping, 10) & corridor
    # Preserve the original component if no refined contour survives.
    border = region ^ ndi.binary_erosion(region)
    proposal = clean(skeletonize(border), roi, minimum_pixels)
    labels, count = ndi.label(edge, structure=np.ones((3, 3)))
    keep = np.ones(count + 1, dtype=bool)
    keep[0] = False
    keep[labels[ndi.binary_dilation(proposal, iterations=5)]] = False
    return proposal | keep[labels]


def zone_front(zones, roi, minimum_pixels):
    ocean, _ = ndi.label(zones == 3, structure=np.ones((3, 3)))
    counts = np.bincount(ocean.ravel())
    counts[0] = 0
    largest = (ocean == np.argmax(counts)) if counts.max() else np.zeros_like(roi)
    border = largest & ndi.binary_dilation(zones == 2)
    return clean(skeletonize(border), roi, minimum_pixels)


class FrontReference:
    def __init__(self, mask, meters):
        self.mask = mask
        self.meters = meters
        self.points = np.argwhere(mask)
        if not len(self.points):
            raise ValueError("CaFFe scene is missing a reference front")
        self.tree = cKDTree(self.points)

    def score(self, prediction, origin=(0, 0)):
        rows, cols = prediction.nonzero()
        if not len(rows):
            return dict(dice=0.0, iou=0.0, missing=1, distance_sum_m=0.0,
                        distance_count=0, mde_m=None, hausdorff_m=None)
        p = np.column_stack((rows + origin[0], cols + origin[1]))
        overlap = int(self.mask[p[:, 0], p[:, 1]].sum())
        count = len(p) + len(self.points)
        p_to_r = self.tree.query(p)[0] * self.meters
        r_to_p = cKDTree(p).query(self.points)[0] * self.meters
        total = float(p_to_r.sum() + r_to_p.sum())
        return dict(dice=2 * overlap / count, iou=overlap / (count - overlap), missing=0,
                    distance_sum_m=total, distance_count=count, mde_m=total / count,
                    hausdorff_m=float(max(p_to_r.max(), r_to_p.max())))


def score_front(prediction, reference, meters):
    return FrontReference(reference, meters).score(prediction)
