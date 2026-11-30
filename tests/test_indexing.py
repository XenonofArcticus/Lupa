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
    paths = sorted(photos.iterdir())

    from VectorDatabase import VectorDatabase
    from threads.ImageIndexingThread import IndexingThread
    db = VectorDatabase()
    IndexingThread(FakeImageSession(), db, paths, Lock(), Settings(batch_size)).run()

    rows = {r["path"]: np.asarray(r["vector"]) for r in db.table.search().select(["path", "vector"]).to_list()}
    assert set(rows) == {str(photos / n) for n in COLORS}, "only successful decodes may be stored"
    for name, rgb in COLORS.items():
        assert np.argmax(rows[str(photos / name)][:3]) == np.argmax(rgb), f"{name} got another image's embedding"
