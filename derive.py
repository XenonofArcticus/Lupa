"""Derived data besides embeddings and faces: duplicate detection, recognised text, place names.

Duplicates: the same photo copied, resized, re-encoded, exported from RAW or rotated. Each asset gets a 32x32 grey
signature (zero mean, unit variance, int8). Two assets are the same photo when their signatures correlate >= SAME in
one of the four 90-degree rotations; candidates come from a cheaper 16x16 pass (>= CANDIDATE). Measured on the
test set (docs/INDEXER.md): exports, resized copies and sideways proofs >= 0.99; neighbouring burst frames lower.
SigLIP similarity cannot do this: consecutive frames of a scene score 0.97-0.99 there. Links are found incrementally
(new signatures against all) and kept privately.

Pixels cannot tell a burst of a still scene from a copy (frames of one second reach 0.993 even at 128x128), so two
files are never the same photo when both carry an EXIF capture time and the times differ, or when both names carry a
camera frame number (IMG_1001 / IMG_1002) and the numbers differ - unless their bytes are identical. Groups are the
connected components of the remaining links, with one primary member each.
"""
import logging
import re
import threading

import numpy as np
from PIL import Image

log = logging.getLogger("lupa.derive")
SIG, SMALL = 32, 16
CANDIDATE, SAME = 0.97, 0.99
OCR_RECIPE = "rapidocr-1.4.4/ppocrv4/1280-v1"
OCR_BOX, OCR_MIN_CONFIDENCE = 1280, 0.6
RAW_TYPES = "image/x-"
FRAME_NUMBER = re.compile(r"\d{3,}")


def signature(image: Image.Image) -> bytes:
    """32x32 grey signature; b'' for a flat image (nothing to compare: never grouped)."""
    grey = np.asarray(image.convert("L").resize((SIG, SIG), Image.Resampling.BOX), np.float32)
    std = grey.std()
    if std < 2.0:
        return b""
    return np.clip(np.round((grey - grey.mean()) / std * 32), -127, 127).astype(np.int8).tobytes()


def _unit(a: np.ndarray) -> np.ndarray:
    return a / max(float(np.linalg.norm(a)), 1e-6)


def _small(z: np.ndarray) -> np.ndarray:
    return _unit(z.reshape(SMALL, SIG // SMALL, SMALL, SIG // SMALL).mean(axis=(1, 3)).ravel())


class SigIndex:
    """All signatures in memory: 16x16 unit vectors for candidates (float32, 1 KB/asset), 32x32 int8 for checking.
    ponytail: brute force against every asset (~0.5 s per 1000 new photos at 100k); an ANN index past ~1M."""

    def __init__(self, ids: list[str], sigs: np.ndarray):
        n = len(ids)
        self.ids, self.pos = list(ids), {a: i for i, a in enumerate(ids)}
        cap = max(n * 2, 256)
        self.big = np.zeros((cap, SIG * SIG), np.int8)
        self.small = np.zeros((cap, SMALL * SMALL), np.float32)
        self.big[:n] = sigs
        if n:
            small = sigs.astype(np.float32).reshape(n, SMALL, SIG // SMALL, SMALL, SIG // SMALL).mean(axis=(2, 4))
            small = small.reshape(n, -1)
            self.small[:n] = small / np.maximum(np.linalg.norm(small, axis=1, keepdims=True), 1e-6)

    def add(self, asset_id: str, sig: bytes) -> list[tuple[str, float]]:
        """Store (or replace) an asset's signature; returns the assets it duplicates, with their scores."""
        i = self.pos.get(asset_id)
        if i is None:
            i = len(self.ids)
            if i == len(self.big):
                self.big = np.concatenate([self.big, np.zeros_like(self.big)])
                self.small = np.concatenate([self.small, np.zeros_like(self.small)])
            self.ids.append(asset_id)
            self.pos[asset_id] = i
        if len(sig) != SIG * SIG:
            self.big[i], self.small[i] = 0, 0
            return []
        z = np.frombuffer(sig, np.int8).astype(np.float32).reshape(SIG, SIG)
        rotations = [np.rot90(z, k) for k in range(4)]
        n = len(self.ids)
        sims = (self.small[:n] @ np.stack([_small(r) for r in rotations]).T).max(axis=1)
        sims[i] = -1
        found = []
        query = np.stack([_unit(r.ravel()) for r in rotations])
        for j in np.flatnonzero(sims >= CANDIDATE):
            score = float((query @ _unit(self.big[j].astype(np.float32))).max())
            if score >= SAME:
                found.append((self.ids[j], round(score, 4)))
        self.big[i], self.small[i] = np.frombuffer(sig, np.int8), _small(z)
        return found


def _frame(rel_path: str) -> str | None:
    match = FRAME_NUMBER.search(rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    return match.group().lstrip("0") if match else None


def distinct_shots(a: tuple, b: tuple) -> bool:
    """Metadata proving two look-alike files are different captures (see the module docstring)."""
    if a[6] and a[6] == b[6]:                                    # identical bytes: the same photo, whatever the names
        return False
    if a[0] == "exif" == b[0] and (a[5] or "")[:19] != (b[5] or "")[:19]:
        return True
    frames = _frame(a[4]), _frame(b[4])
    return None not in frames and frames[0] != frames[1]


def duplicate_groups(edges, info: dict) -> list[dict]:
    """Connected components of the links -> rows (asset_id, group, primary). info[asset_id] = (taken_at_source,
    width, height, media_type, rel_path, taken_at, content_hash). The primary is what the gallery shows: a
    camera-dated file before an undated copy, then the most pixels, then a regular image before a RAW, then the
    shortest path."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        if a in info and b in info and not distinct_shots(info[a], info[b]):
            parent[find(a)] = find(b)
    members = {}
    for a in list(parent):
        members.setdefault(find(a), []).append(a)
    rows = []
    for group in members.values():
        if len(group) < 2:
            continue
        rank = lambda a: (info[a][0] != "exif", -(info[a][1] or 0) * (info[a][2] or 0),  # noqa: E731
                          (info[a][3] or "").startswith(RAW_TYPES), len(info[a][4]), info[a][4], a)
        primary = min(group, key=rank)
        rows.extend({"asset_id": a, "group": primary, "primary": a == primary} for a in group)
    return rows


class Ocr:
    """image -> recognised text (lines of confidence >= OCR_MIN_CONFIDENCE), RapidOCR (PP-OCRv4, ONNX), CPU, one
    engine per worker thread. Optional: [index] ocr = true; the package is imported only then."""

    def __init__(self):
        import rapidocr_onnxruntime  # noqa: F401  (fail at start-up, not per file)
        self.local = threading.local()

    def __call__(self, image: Image.Image) -> str:
        if not hasattr(self.local, "engine"):
            from rapidocr_onnxruntime import RapidOCR
            self.local.engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        small = image.convert("RGB")
        small.thumbnail((OCR_BOX, OCR_BOX))
        result, _ = self.local.engine(np.ascontiguousarray(np.asarray(small)[:, :, ::-1]), use_cls=False)
        return "\n".join(text for _, text, conf in result or [] if float(conf) >= OCR_MIN_CONFIDENCE).strip()


_geocoder, _geocoder_lock = None, threading.Lock()


def places(coords: list[tuple[float, float]]) -> list[tuple[str, str, str]]:
    """(city, region, country code) of the nearest GeoNames place with >= 1000 inhabitants, offline
    (reverse_geocoder bundles the data). ('', '', '') for every position when the package is missing."""
    global _geocoder
    if not coords:
        return []
    with _geocoder_lock:
        if _geocoder is None:
            try:
                import reverse_geocoder
                _geocoder = reverse_geocoder.RGeocoder(mode=1, verbose=False)
            except ImportError:
                log.warning("reverse_geocoder is not installed: GPS positions get no place names")
                _geocoder = False
    if _geocoder is False:
        return [("", "", "")] * len(coords)
    return [(r["name"], r["admin1"], r["cc"]) for r in _geocoder.query(list(coords))]
