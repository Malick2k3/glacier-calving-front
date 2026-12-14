"""Adaptive speckle filters for nonnegative intensity images."""

import numpy as np
import torch
from scipy import ndimage as ndi

FILTERS = ("raw", "lee", "frost", "gamma_map")
EPS = 1e-10


def despeckle(image, method, size=5, looks=4.0, damping=2.0, *, exclude_zeros=True):
    if method == "raw":
        return image
    if method not in FILTERS or size < 3 or size % 2 == 0 or looks <= 0:
        raise ValueError("Expected a supported filter, an odd size >= 3 and positive looks")
    image = np.asarray(image, dtype=np.float32)
    valid = image > 0
    weight = np.maximum(ndi.uniform_filter(valid.astype(np.float32), size), EPS) if exclude_zeros else 1
    mean = ndi.uniform_filter(image, size) / weight
    variance = np.maximum(ndi.uniform_filter(image**2, size) / weight - mean**2, 0)
    cv2 = variance / np.maximum(mean**2, EPS)
    noise_cv2 = 1.0 / looks

    if method == "lee":
        signal_var = np.maximum((variance - mean**2 * noise_cv2) / (1 + noise_cv2), 0)
        gain = signal_var / np.maximum(variance, EPS)
        result = mean + gain * (image - mean)
    elif method == "gamma_map":
        alpha = (1 + noise_cv2) / np.maximum(cv2 - noise_cv2, EPS)
        b = (alpha - looks - 1) * mean
        root = np.sqrt(b**2 + 4 * alpha * looks * mean * image)
        estimate = (b + root) / (2 * alpha)
        result = np.where(cv2 <= noise_cv2, mean, np.where(cv2 < 2 * noise_cv2, estimate, image))
    else:
        radius = size // 2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        padded = torch.from_numpy(np.pad(image, radius, mode="symmetric")).to(device)
        variation = torch.from_numpy(cv2).to(device)
        numerator = torch.zeros_like(variation)
        denominator = torch.zeros_like(variation)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                neighbor = padded[radius + dy:radius + dy + image.shape[0],
                                  radius + dx:radius + dx + image.shape[1]]
                kernel = (-damping * variation * np.hypot(dy, dx)).exp()
                if exclude_zeros:
                    kernel *= neighbor > 0
                numerator += kernel * neighbor
                denominator += kernel
        result = (numerator / denominator.clamp_min(EPS)).cpu().numpy()
    return np.where(valid, result, 0).astype(np.float32)


def normalize(image, reference=None, *, clip=True):
    """Use the raw scene's scale for all filtered variants of that scene."""
    reference = image if reference is None else reference
    valid = reference > 0
    upper = np.percentile(reference[valid], 99.5) if valid.any() else 1
    scaled = image / max(upper, EPS)
    return (np.clip(scaled, 0, 1) if clip else scaled).astype(np.float32)
