from pathlib import Path

import numpy as np
from PIL import Image

from catalog import VECTOR_DIM

RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


def photo(path: Path, rgb, **save) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), rgb).save(path, **save)
    return path


class FakeImageSession:
    """Stands in for the SigLIP image encoder: each 'embedding' is the image's mean RGB (normalised later),
    so a stored vector identifies its source image. Counts encoded images to prove what was not re-embedded."""
    def __init__(self):
        self.encoded = 0

    def run(self, output_names, feeds):
        px = feeds["pixel_values"]
        self.encoded += len(px)
        emb = np.zeros((px.shape[0], VECTOR_DIM), np.float32)
        emb[:, :3] = px.mean(axis=(2, 3)) + 1.0
        return [emb] if output_names else [None, None, None, emb]


ANN, BOB = np.eye(512, dtype=np.float32)[0], np.eye(512, dtype=np.float32)[1]
LEFT, RIGHT = [0.1, 0.1, 0.3, 0.4], [0.6, 0.1, 0.8, 0.4]


class FakeFaces:
    """Faces by the photo's colour: red = Ann, green = Ann and Bob, blue = Bob, white = nobody."""
    def __init__(self, fail_on=None):
        self.fail_on, self.calls = fail_on, 0

    def __call__(self, image):
        self.calls += 1
        rgb = image.convert("RGB").getpixel((0, 0))
        if rgb == self.fail_on:
            raise RuntimeError("detector crashed")
        who = {RED: [(LEFT, ANN)], GREEN: [(LEFT, ANN), (RIGHT, BOB)], BLUE: [(RIGHT, BOB)]}.get(rgb, [])
        found = []
        for box, v in who:
            noisy = v + np.random.default_rng([*rgb, int(box[0] * 10)]).normal(0, 0.01, 512).astype(np.float32)
            found.append((box, 0.9, noisy / np.linalg.norm(noisy), True))
        return found
