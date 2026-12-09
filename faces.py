"""Faces and people (docs/INDEXER.md#faces-and-people).

Detection and embedding: InsightFace buffalo_sc (SCRFD-500MF detector, MobileFaceNet ArcFace 512-d), CPU, one
session pair per worker thread. Faces are detected on the decoded, EXIF-oriented original and aligned from it.

Clustering is conservative and incremental: a new face joins the nearest existing cluster when its cosine similarity
to that cluster's centroid reaches JOIN, else it starts a new one. Cluster ids never change, so a scheduled scan only
places its new faces (no full-archive pass). Doubtful faces (small or weak detections) are stored but not grouped.

People: a person is a name given to faces in the browser (People view) or by hand-written edit files. Edits are JSON
files dropped into the edits directory; the indexer applies them at the start of a scan (People.apply) and moves them
to applied/. The browser previews its own pending edits with the same code. Named faces are 'confirmed'; faces that
later join a named cluster get its person, unconfirmed.
"""
import json
import logging
import os
import socket
import threading
import uuid
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger("lupa.faces")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"insightface\.")   # scikit-image deprecation in
                                                                                     # its face alignment
FACES_RECIPE = "buffalo_sc/scrfd640-0.5/arcface-v1"   # model + detection size/threshold: bump to re-detect
DET_SIZE, DET_THRESH = 640, 0.5
MIN_SCORE, MIN_SIDE = 0.65, 40     # grouped only when the detector is sure and the face is >= 40 px in the original
JOIN = 0.45                        # cosine similarity to a cluster centroid (measured: docs/INDEXER.md)
MIN_GROUP = 3                      # unnamed clusters with fewer photos are not offered in the People view
EDITS_VERSION = 1


class FaceModel:
    """image (oriented RGB PIL image) -> [(box, score, vector, groupable)]; box = (x1, y1, x2, y2) in 0..1."""

    def __init__(self, models_dir: Path):
        self.det_path = Path(models_dir) / "buffalo_sc" / "det_500m.onnx"
        self.rec_path = Path(models_dir) / "buffalo_sc" / "w600k_mbf.onnx"
        for path in (self.det_path, self.rec_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing face model {path}")
        self.local = threading.local()

    def _models(self):
        if not hasattr(self.local, "det"):
            import onnxruntime as ort
            from insightface.model_zoo.arcface_onnx import ArcFaceONNX
            from insightface.model_zoo.scrfd import SCRFD
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1           # the indexer's workers are the parallelism
            options.log_severity_level = 3             # the recogniser declares batch 1; batches give identical
                                                       # vectors (checked) but ONNX Runtime warns on every call
            session = lambda path: ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])  # noqa: E731
            self.local.det = SCRFD(session=session(self.det_path))
            self.local.det.prepare(0, input_size=(DET_SIZE, DET_SIZE), det_thresh=DET_THRESH)
            self.local.rec = ArcFaceONNX(str(self.rec_path), session=session(self.rec_path))
        return self.local.det, self.local.rec

    def __call__(self, image) -> list[tuple[list[float], float, np.ndarray, bool]]:
        from insightface.utils import face_align
        det, rec = self._models()
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        boxes, kps = det.detect(bgr, max_num=0)
        if not len(boxes):
            return []
        crops = [face_align.norm_crop(bgr, k) for k in kps]
        vectors = rec.get_feat(crops).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        h, w = bgr.shape[:2]
        faces = []
        for (x1, y1, x2, y2, score), vector in zip(boxes, vectors):
            box = [float(np.clip(v, 0, 1)) for v in (x1 / w, y1 / h, x2 / w, y2 / h)]
            groupable = score >= MIN_SCORE and min(x2 - x1, y2 - y1) >= MIN_SIDE
            faces.append((box, float(score), vector, bool(groupable)))
        return faces


def new_id() -> str:
    return uuid.uuid4().hex[:16]


class Clusterer:
    """Incremental leader clustering over centroids (running sums of unit vectors)."""

    def __init__(self, clusters: list[str], vectors: np.ndarray, person_of: dict[str, str] | None = None):
        self.ids = sorted(set(clusters))
        self.index = {c: i for i, c in enumerate(self.ids)}
        self.sums = np.zeros((max(len(self.ids), 64), vectors.shape[1] if len(vectors) else 512), np.float32)
        if len(self.ids):
            np.add.at(self.sums, [self.index[c] for c in clusters], vectors)
        self.person_of = person_of or {}

    def assign(self, vector: np.ndarray) -> str:
        n = len(self.ids)
        if n:
            sums = self.sums[:n]
            sims = (sums @ vector) / np.maximum(np.linalg.norm(sums, axis=1), 1e-6)
            best = int(np.argmax(sims))
            if sims[best] >= JOIN:
                self.sums[best] += vector
                return self.ids[best]
        return self.join(new_id(), vector)

    def join(self, cluster: str, vector: np.ndarray) -> str:
        """Add a face to a given (possibly new) cluster."""
        i = self.index.get(cluster)
        if i is None:
            i = len(self.ids)
            if i == len(self.sums):
                self.sums = np.concatenate([self.sums, np.zeros_like(self.sums)])
            self.ids.append(cluster)
            self.index[cluster] = i
        self.sums[i] += vector
        return cluster


@dataclass(slots=True)
class Face:
    asset_id: str
    box: tuple
    score: float
    cluster: str
    person: str
    confirmed: bool


@dataclass(frozen=True)
class Group:
    key: str             # "p:<person_id>" (named) or "c:<cluster>" (unnamed)
    name: str            # '' for unnamed
    faces: tuple         # face ids
    photos: int
    cover: str           # face id shown for the group


def rank(face: Face, info: dict | None = None) -> tuple:
    """Sort key for the faces of a person, best last: confirmed, upright, clear, newest day, surest.
    - Upright: a face box wider than tall in the photo is a face on its side (lying down, or a photo stored sideways).
    - Clear: the whole face, inside the frame; big enough for a sharp close-up from the original and a legible icon
      from the 512 px thumbnail; and a sure detection (the detector is surest of sharp, frontal, unhidden faces).
      Biggest is not best: the biggest faces are mostly blurred or distorted close-ups and selfies.
    info: asset id -> (width, height, taken_at) as displayed. Without it the box's own proportions decide upright,
    and no face counts as clear."""
    w, h, taken = (info or {}).get(face.asset_id) or (0, 0, "")
    x1, y1, x2, y2 = face.box if len(face.box) == 4 else (0, 0, 0, 0)
    upright = (x2 - x1) * (w or 1) <= (y2 - y1) * (h or 1)
    side = max((x2 - x1) * w, (y2 - y1) * h)                       # pixels in the original
    clear = (face.score >= 0.8 and side >= 160 and side * 512 / max(w, h) >= 40
             and min(x1, y1) > 0.01 and max(x2, y2) < 0.99)
    return face.confirmed, upright, clear, (taken or "")[:10], face.score


class People:
    """Who is who: faces (face id -> Face), names (person id -> name) and chosen pictures (person id -> face id)."""

    def __init__(self, faces: dict[str, Face] | None = None, names: dict[str, str] | None = None,
                 covers: dict[str, str] | None = None):
        self.faces, self.names, self.covers = faces or {}, names or {}, covers or {}
        self._by_asset = None                           # asset id -> face ids, built on first use

    @classmethod
    def from_tables(cls, faces, people) -> "People":
        """faces, people: pyarrow tables with the catalog's FACES and PEOPLE columns."""
        boxes = faces["box"].combine_chunks()
        boxes = (boxes.values.to_numpy(zero_copy_only=False).reshape(-1, 4).tolist() if not boxes.null_count
                 else [b or [0, 0, 0, 0] for b in boxes.to_pylist()])          # via numpy: 5x faster
        cols = [faces[c].to_pylist() for c in ("face_id", "asset_id", "score", "cluster", "person", "confirmed")]
        found = {f: Face(a, tuple(b), s or 0.0, c or "", p or "", bool(k))
                 for (f, a, s, c, p, k), b in zip(zip(*cols), boxes)}
        ids = people["person_id"].to_pylist()
        return cls(found, dict(zip(ids, people["name"].to_pylist())),
                   {p: c for p, c in zip(ids, people["cover"].to_pylist()) if c})

    def person_by_name(self, name: str) -> str | None:
        folded = name.strip().casefold()
        return next((pid for pid, n in self.names.items() if n.casefold() == folded), None)

    def apply(self, ops: list[dict]) -> set[str]:
        """Apply edit operations; returns the ids of faces that changed. Unknown face ids are ignored (the photo
        changed or was removed since the edit was made).
          {"op": "name", "name": N, "faces": [...], "clusters": [...]}  listed faces become N (confirmed); other
              faces of the listed clusters become N too unless confirmed as someone else
          {"op": "remove", "faces": [...]}           not this person: unnamed, each moved to a cluster of its own
          {"op": "rename", "person": id, "name": N}  renames; merges into the person already called N, if any
          {"op": "cover", "person": id, "face": F}   the face that shows this person in the People view"""
        changed, self._by_asset = set(), None
        for op in ops:
            kind = op.get("op")
            if kind == "name" and str(op.get("name", "")).strip():
                name = str(op["name"]).strip()
                pid = self.person_by_name(name)
                if pid is None:
                    pid = new_id()
                    self.names[pid] = name
                listed = {f for f in op.get("faces", []) if f in self.faces}
                clusters = set(op.get("clusters", []))
                for face_id, face in self.faces.items():
                    if face_id in listed:
                        new = (pid, True)
                    elif face.cluster and face.cluster in clusters and not (face.confirmed and face.person != pid):
                        new = (pid, face.confirmed and face.person == pid)
                    else:
                        continue
                    if (face.person, face.confirmed) != new:
                        face.person, face.confirmed = new
                        changed.add(face_id)
            elif kind == "remove":
                for face_id in op.get("faces", []):
                    if face := self.faces.get(face_id):
                        face.person, face.confirmed, face.cluster = "", False, new_id()
                        changed.add(face_id)
            elif kind == "rename" and op.get("person") in self.names and str(op.get("name", "")).strip():
                pid, name = op["person"], str(op["name"]).strip()
                other = self.person_by_name(name)
                if other is None or other == pid:
                    self.names[pid] = name
                    continue
                for face_id, face in self.faces.items():          # merge into the existing person
                    if face.person == pid:
                        face.person = other
                        changed.add(face_id)
                del self.names[pid]
            elif kind == "cover" and op.get("person") in self.names:
                if op.get("face") in self.faces:                  # else the photo is gone: keep the automatic one
                    self.covers[op["person"]] = op["face"]
            else:
                log.warning("ignoring malformed people edit %r", op)
        self.names = {pid: n for pid, n in self.names.items() if any(f.person == pid for f in self.faces.values())}
        self.covers = {pid: f for pid, f in self.covers.items() if pid in self.names}
        return changed

    def cluster_persons(self) -> dict[str, str]:
        """cluster -> person, by majority of its confirmed faces: new faces joining the cluster get that person."""
        votes = defaultdict(Counter)
        for face in self.faces.values():
            if face.cluster and face.confirmed and face.person:
                votes[face.cluster][face.person] += 1
        return {c: v.most_common(1)[0][0] for c, v in votes.items()}

    def groups(self, min_photos: int = MIN_GROUP, info: dict | None = None) -> list[Group]:
        """Named people (alphabetical), then unnamed clusters with at least min_photos photos (largest first).
        The cover is the person's chosen face, else the best by rank() (info: see there)."""
        members = defaultdict(list)
        for face_id, face in self.faces.items():
            if face.person:
                members["p:" + face.person].append(face_id)
            elif face.cluster:
                members["c:" + face.cluster].append(face_id)
        groups, faces = [], self.faces
        for key, ids in members.items():
            unnamed = key[0] == "c"
            if unnamed and len(ids) < min_photos:          # fewer faces than photos needed: most clusters
                continue
            photos = len({faces[f].asset_id for f in ids})
            if unnamed and photos < min_photos:
                continue
            chosen = None if unnamed else self.covers.get(key[2:])
            cover = chosen if chosen in ids else max(ids, key=lambda f: rank(faces[f], info))
            groups.append(Group(key, "" if unnamed else self.names.get(key[2:], ""), tuple(ids), photos, cover))
        return sorted(groups, key=lambda g: (not g.name, g.name.casefold(), -g.photos, g.key))

    def assets_of(self, key: str) -> set[str]:
        kind, value = key[:2], key[2:]
        return {f.asset_id for f in self.faces.values()
                if (f.person == value if kind == "p:" else f.cluster == value and not f.person)}

    def assets_with_all(self, keys) -> frozenset:
        sets = [self.assets_of(k) for k in keys]
        return frozenset(set.intersection(*sets)) if sets else frozenset()

    def in_photo(self, asset_id: str) -> list[tuple[str, Face]]:
        """Faces of a photo, left to right."""
        if self._by_asset is None:
            self._by_asset = defaultdict(list)
            for face_id, face in self.faces.items():
                self._by_asset[face.asset_id].append(face_id)
        return sorted(((f, self.faces[f]) for f in self._by_asset.get(asset_id, ())), key=lambda item: item[1].box[:1])

    def label(self, key: str) -> str:
        return self.names.get(key[2:], "Unnamed person") if key.startswith("p:") else "Unnamed person"


def _area(box) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0) if len(box) == 4 else 0.0


def iou(a, b) -> float:
    inter = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return inter / max(_area(a) + _area(b) - inter, 1e-9)


# ── edit files ───────────────────────────────────────────────────────────────
def write_edit(edits_dir: Path, ops: list[dict]) -> Path:
    """A new, uniquely named edit file (never rewritten; the indexer moves it to applied/ once merged)."""
    edits_dir.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{socket.gethostname()}-{uuid.uuid4().hex[:6]}.json"
    tmp = edits_dir / f".{name}.tmp"
    tmp.write_text(json.dumps({"version": EDITS_VERSION, "ops": ops}, indent=1), encoding="utf-8")
    os.replace(tmp, edits_dir / name)
    return edits_dir / name


def pending_edits(edits_dir: Path | None) -> list[tuple[Path, list[dict]]]:
    """Edit files not applied yet, oldest first. Unreadable or unknown-version files are skipped with a warning and
    left where they are."""
    if edits_dir is None or not edits_dir.is_dir():
        return []
    found = []
    for path in sorted(edits_dir.glob("*.json")):
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            if content.get("version") != EDITS_VERSION or not isinstance(content.get("ops"), list):
                raise ValueError(f"unsupported edit file version {content.get('version')!r}")
        except (OSError, ValueError, AttributeError) as e:
            log.warning("skipping people edit file %s: %s", path, e)
            continue
        found.append((path, content["ops"]))
    return found
