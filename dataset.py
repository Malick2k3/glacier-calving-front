"""Read the original archive and produce a fixed, scene-level split."""

import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

ZONES = {0: 0, 64: 1, 127: 2, 254: 3}
SEEDS = (16, 42, 73)


class Caffe:
    def __init__(self, path, expected_count=681):
        self.archive = ZipFile(path)
        groups = defaultdict(dict)
        for entry in self.archive.namelist():
            path = PurePosixPath(entry)
            for kind in ("sar_images", "fronts", "zones", "bounding_boxes"):
                extension = ".txt" if kind == "bounding_boxes" else ".png"
                if kind in path.parts[:-1] and path.suffix.lower() == extension:
                    groups[kind][path.stem] = entry
        self.scenes = {}
        for scene, entry in sorted(groups["sar_images"].items()):
            glacier, date, sensor, resolution, quality, orbit = scene.rsplit("_", 5)
            if not int(resolution) > 0:
                raise ValueError(f"Invalid pixel spacing for {scene}")
            official = "test" if "test" in PurePosixPath(entry).parts else "train"
            self.scenes[scene] = dict(
                image=entry, glacier=glacier, date=date, sensor=sensor, meters=int(resolution),
                quality=int(quality), orbit=orbit, official=official,
            )
        for scene, info in self.scenes.items():
            for kind in ("fronts", "zones", "bounding_boxes"):
                matches = [entry for name, entry in groups[kind].items()
                           if name == scene or name.startswith(scene + "_")]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {kind} file for {scene}, found {len(matches)}")
                info[kind] = matches[0]
        if len(self.scenes) != expected_count:
            raise ValueError(f"Expected {expected_count} complete scene records, got {len(self.scenes)}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.archive.close()

    def read(self, entry):
        with Image.open(BytesIO(self.archive.read(entry))) as image:
            return np.array(image)

    def image(self, scene):
        image = self.read(self.scenes[scene]["image"])
        if image.ndim != 2 or not np.issubdtype(image.dtype, np.integer) or (image < 0).any():
            raise ValueError(f"Unexpected SAR encoding for {scene}")
        # The release includes 8-bit and higher-bit-depth grayscale PNGs.
        scale = 255 if image.dtype.itemsize == 1 else 65535
        return image.astype(np.float32) / scale

    def zones(self, scene):
        values = self.read(self.scenes[scene]["zones"])
        if not np.isin(np.unique(values), list(ZONES)).all():
            raise ValueError(f"Unknown zone label in {scene}")
        lut = np.zeros(256, dtype=np.uint8)
        for encoded, decoded in ZONES.items():
            lut[encoded] = decoded
        return lut[values]

    def reference(self, scene):
        values = self.read(self.scenes[scene]["fronts"])
        if not np.isin(np.unique(values), [0, 255]).all():
            raise ValueError(f"Unknown front label in {scene}")
        return values == 255

    def roi(self, scene, shape):
        data = self.archive.read(self.scenes[scene]["bounding_boxes"]).decode("utf-8-sig")
        coords = [tuple(round(float(v)) for v in line.split(","))
                  for line in data.splitlines()[1:5]]
        if len(coords) != 4:
            raise ValueError(f"Expected four bounding-box corners for {scene}")
        mask = Image.new("1", (shape[1], shape[0]))
        ImageDraw.Draw(mask).polygon(coords, fill=1)
        return np.asarray(mask, dtype=bool)

    def split(self):
        """Group scenes from the same glacier and date before stratifying."""
        result = {"train": [], "val": [], "test": []}
        by_glacier = defaultdict(lambda: defaultdict(list))
        for scene, info in self.scenes.items():
            if info["official"] == "test":
                result["test"].append(scene)
            else:
                by_glacier[info["glacier"]][info["date"]].append(scene)
        for days in by_glacier.values():
            order = sorted(days, key=lambda date: hashlib.sha256(f"16:{date}".encode()).hexdigest())
            count = min(len(order) - 1, max(1, round(len(order) * 0.1)))
            for idx, date in enumerate(order):
                result["val" if idx < count else "train"].extend(days[date])
        return {partition: sorted(scenes) for partition, scenes in result.items()}


def save_split(caffe, path):
    computed = caffe.split()
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != computed:
            raise ValueError(f"{path} disagrees with the benchmark manifest")
        return computed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
    return computed
