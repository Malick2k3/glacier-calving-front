"""Compact zone U-Net with native-resolution tiles and overlapping inference."""

import os
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from filters import normalize


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = block(1, 12)
        self.encoder2 = block(12, 24)
        self.encoder3 = block(24, 48)
        self.center = block(48, 72)
        self.decoder3 = block(72 + 48, 48)
        self.decoder2 = block(48 + 24, 24)
        self.decoder1 = block(24 + 12, 12)
        self.classify = nn.Conv2d(12, 4, 1)

    def forward(self, image):
        first = self.encoder1(image)
        second = self.encoder2(F.max_pool2d(first, 2))
        third = self.encoder3(F.max_pool2d(second, 2))
        center = self.center(F.max_pool2d(third, 2))
        for decoder, skip in ((self.decoder3, third), (self.decoder2, second), (self.decoder1, first)):
            upsampled = F.interpolate(center, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            center = decoder(torch.cat((upsampled, skip), dim=1))
        return self.classify(center)


def device_for_run():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tiles(image, size, stride):
    height, width = image.shape
    image = np.pad(image, ((0, max(0, size - height)), (0, max(0, size - width))))
    height, width = image.shape
    ys = sorted(set([*range(0, height - size + 1, stride), height - size]))
    xs = sorted(set([*range(0, width - size + 1, stride), width - size]))
    for y in ys:
        for x in xs:
            region = (slice(y, y + size), slice(x, x + size))
            yield image[region], region


@torch.inference_mode()
def predict(model, image, device, size, batch_size=24):
    image = normalize(image)
    model.eval()
    shape = tuple(max(size, dim) for dim in image.shape)
    sums = np.zeros((4, *shape), dtype=np.float32)
    window = np.maximum(np.outer(np.hanning(size), np.hanning(size)), 0.05).astype(np.float32)
    current = []
    for tile in tiles(image, size, size * 3 // 4):
        current.append(tile)
        if len(current) == batch_size:
            accumulate(model, current, device, window, sums)
            current = []
    if current:
        accumulate(model, current, device, window, sums)
    return sums[:, :image.shape[0], :image.shape[1]].argmax(axis=0).astype(np.uint8)


def accumulate(model, items, device, window, sums):
    batch = torch.from_numpy(np.stack([item[0] for item in items])[:, None]).to(device)
    probabilities = model(batch).softmax(1).cpu().numpy()
    for probability, (_, region) in zip(probabilities, items, strict=True):
        sums[:, region[0], region[1]] += probability * window


def confusion(prediction, reference):
    return np.bincount((reference * 4 + prediction).ravel(), minlength=16).reshape(4, 4)


def zone_iou(matrix):
    hits = matrix.diagonal()
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - hits
    return float(np.mean(hits[union > 0] / union[union > 0]))


def prepare_crops(caffe, scenes, size, per_scene):
    """Build a reusable native-resolution patch bank without revisiting the ZIP each epoch."""
    rng = np.random.default_rng(1601)
    images = np.empty((len(scenes), per_scene, size, size), dtype=np.float32)
    labels = np.empty(images.shape, dtype=np.uint8)
    for index, scene in enumerate(scenes):
        image = normalize(caffe.image(scene))
        truth = caffe.zones(scene)
        padding = ((0, max(0, size - image.shape[0])), (0, max(0, size - image.shape[1])))
        image, truth = np.pad(image, padding), np.pad(truth, padding, constant_values=255)
        valid = (truth[1:] < 4) & (truth[:-1] < 4)
        points = np.argwhere((truth[1:] != truth[:-1]) & valid)
        ymax, xmax = image.shape[0] - size, image.shape[1] - size
        for draw in range(per_scene):
            if draw % 2 == 0 and len(points):
                y, x = points[rng.integers(len(points))]
                y = int(np.clip(y - size // 2, 0, ymax))
                x = int(np.clip(x - size // 2, 0, xmax))
            else:
                y, x = rng.integers(ymax + 1), rng.integers(xmax + 1)
            images[index, draw] = image[y:y + size, x:x + size]
            labels[index, draw] = truth[y:y + size, x:x + size]
        if (index + 1) % 50 == 0 or index + 1 == len(scenes):
            print(f"prepared {index + 1}/{len(scenes)} scenes with {per_scene} crops each", flush=True)
    return images, labels


@torch.inference_mode()
def validate(model, bank, device, batch_size):
    model.eval()
    images, labels = (array.reshape((-1, *array.shape[-2:])) for array in bank)
    matrix = np.zeros((4, 4), dtype=np.int64)
    for begin in range(0, len(images), batch_size):
        end = begin + batch_size
        batch = torch.from_numpy(images[begin:end, None]).to(device)
        pred = model(batch).argmax(dim=1).cpu().numpy().astype(np.uint8)
        target = labels[begin:end]
        valid = target < 4
        matrix += confusion(pred[valid], target[valid])
    return zone_iou(matrix)


def train(train_bank, val_bank, path, seed, epochs, size, per_scene=4, batch_size=16):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = device_for_run()
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    weights = torch.tensor([0.8, 1.5, 1.0, 1.0], device=device)
    best_score = -1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    images, labels = train_bank
    for epoch in range(epochs):
        model.train()
        batch_x, batch_y = [], []
        losses = []
        for scene in rng.permutation(len(images)):
            for crop in rng.choice(images.shape[1], per_scene, replace=False):
                rotations = int(rng.integers(4))
                batch_x.append(np.rot90(images[scene, crop], rotations))
                batch_y.append(np.rot90(labels[scene, crop], rotations))
                if len(batch_x) == batch_size:
                    losses.append(update(model, opt, weights, batch_x, batch_y, device))
                    batch_x.clear()
                    batch_y.clear()
        if batch_x:
            losses.append(update(model, opt, weights, batch_x, batch_y, device))
        score = validate(model, val_bank, device, batch_size)
        print(f"seed={seed} epoch={epoch + 1} loss={np.mean(losses):.5f} validation_zone_iou={score:.5f}",
              flush=True)
        if score > best_score:
            best_score = score
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), seed=seed, epoch=epoch + 1,
                            patch_size=size, val_zone_iou=score), temporary)
            temporary.replace(path)


def update(model, opt, weights, images, labels, device):
    images = torch.from_numpy(np.stack(images)[:, None]).to(device)
    labels = torch.from_numpy(np.stack(labels).astype(np.int64)).to(device)
    opt.zero_grad(set_to_none=True)
    # Compute weighted cross-entropy without CUDA's nondeterministic spatial NLL kernel.
    valid = labels != 255
    classes = labels.masked_fill(~valid, 0)
    log_probs = F.log_softmax(model(images), dim=1)
    log_likelihood = log_probs.gather(1, classes[:, None]).squeeze(1)
    pixel_weights = weights[classes] * valid
    loss = -(log_likelihood * pixel_weights).sum() / pixel_weights.sum().clamp_min(1e-8)
    loss.backward()
    opt.step()
    return loss.detach().item()
