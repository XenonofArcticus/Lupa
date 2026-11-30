"""Indexing tests that need no model files. Run: python -m pytest tests"""
from threading import Lock

import numpy as np
import pytest
from PIL import Image

COLORS = {"a_red.png": (255, 0, 0), "c_green.png": (0, 255, 0), "e_blue.png": (0, 0, 255)}


class FakeImageSession:
    """Stands in for the SigLIP image encoder: each 'embedding' is the image's mean RGB, so it identifies its source."""
    def run(self, output_names, feeds):
        px = feeds["pixel_values"]
        emb = np.zeros((px.shape[0], 768), np.float32)
        emb[:, :3] = px.mean(axis=(2, 3)) + 1.0
        return [emb] if output_names else [None, None, None, emb]


class Settings:
    def __init__(self, batch_size): self.batch_size = batch_size
    def value(self, key, default, type=None): return self.batch_size if key == "batch_size" else default


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_failed_decode_does_not_shift_embeddings(tmp_path, monkeypatch, batch_size):
    monkeypatch.chdir(tmp_path)                          # VectorDatabase writes ./.lancedb
    photos = tmp_path / "photos"
    photos.mkdir()
    for name, rgb in COLORS.items():
        Image.new("RGB", (64, 48), rgb).save(photos / name)
    (photos / "b_corrupt.jpg").write_bytes(b"\xff\xd8\xff\xe0 not a jpeg")
    paths = sorted([*photos.iterdir(), photos / "d_deleted_after_scan.png"])   # missing file sits mid-batch

    from VectorDatabase import VectorDatabase
    from threads.ImageIndexingThread import IndexingThread
    db = VectorDatabase()
    IndexingThread(FakeImageSession(), db, paths, Lock(), Settings(batch_size)).run()

    rows = {r["path"]: np.asarray(r["vector"]) for r in db.table.search().select(["path", "vector"]).to_list()}
    assert set(rows) == {str(photos / n) for n in COLORS}, "only successful decodes may be stored"
    for name, rgb in COLORS.items():
        assert np.argmax(rows[str(photos / name)][:3]) == np.argmax(rgb), f"{name} got another image's embedding"


def _quadrants():
    img = Image.new("RGB", (80, 40), (255, 0, 0))
    img.paste((0, 255, 0), (40, 0, 80, 20))
    img.paste((0, 0, 255), (0, 20, 40, 40))
    return img


def test_exif_orientation_is_applied(tmp_path):
    from embedding import preprocess_image
    exif = Image.Exif()
    exif[0x0112] = 6                                     # display = stored image rotated 90° clockwise
    _quadrants().save(tmp_path / "tagged.png", exif=exif)
    _quadrants().transpose(Image.Transpose.ROTATE_270).save(tmp_path / "upright.png")
    _quadrants().save(tmp_path / "raw.png")
    tagged = preprocess_image(tmp_path / "tagged.png")
    assert np.allclose(tagged, preprocess_image(tmp_path / "upright.png"))
    assert not np.allclose(tagged, preprocess_image(tmp_path / "raw.png"))


def test_transparency_composites_on_white(tmp_path):
    from embedding import preprocess_image
    Image.new("RGBA", (30, 30), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    assert np.allclose(preprocess_image(tmp_path / "clear.png"), 1.0)   # white -> +1 after (x-0.5)/0.5
