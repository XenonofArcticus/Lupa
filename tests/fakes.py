from pathlib import Path

import numpy as np
from PIL import Image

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
        emb = np.zeros((px.shape[0], 768), np.float32)
        emb[:, :3] = px.mean(axis=(2, 3)) + 1.0
        return [emb] if output_names else [None, None, None, emb]
