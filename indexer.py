"""Headless incremental indexer: configured roots -> local working catalog. No Qt, no display, no event loop.

One run: apply people edits -> enumerate every root (size + mtime_ns) -> diff against the catalog -> adopt
unambiguous moves by content hash -> read once, hash, extract metadata, decode, embed new/changed files and derive
their thumbnail, duplicate signature, faces and text (also for unchanged files missing one) -> remove catalog rows only
for roots whose enumeration completed, behind a mass-removal guard -> place names, duplicate groups. Originals are only
ever opened for reading.
"""
import fnmatch
import hashlib
import io
import json
import logging
import os
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path

import numpy as np
from PIL import Image

import client
import derive
import embedding
import faces
import metadata
from catalog import DUPLICATES, PEOPLE, Catalog, CatalogError, DerivedRow, ErrorRow, IndexRow, error_key, now_utc
from config import Config, Root

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:                  # without it, .heic/.heif files are reported under ignored extensions
    pass
try:
    import rawpy  # noqa: F401      (used by embedding.open_raw_preview)
    RAW_EXTS = embedding.RAW_EXTS
except ImportError:                  # without it, camera RAW files are reported under ignored extensions
    RAW_EXTS = frozenset()

log = logging.getLogger("lupa.index")
WANTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".heif", ".avif"}
IMAGE_EXTS = frozenset(WANTED & set(Image.registered_extensions())) | RAW_EXTS
RAW_SIBLINGS = (".jpg", ".jpeg", ".heic", ".heif")   # camera RAW+JPEG pairs: the same shot twice
THUMB_VERSION, THUMB_BOX = "t1", 512  # bump the version when size, format or transform changes (regenerates, no re-embed)
MAX_ATTEMPTS = 3                     # an unchanged failing file is retried this many runs, then skipped until it changes
MASS_REMOVAL_MIN, MASS_REMOVAL_FRACTION = 20, 0.25
FLUSH_ROWS = 256                     # checkpoint: flushed rows are complete, so a killed run resumes where it stopped


class Locked(RuntimeError):
    pass


def restore(cfg) -> dict:
    """Rebuild a lost working catalog from the newest published generation (docs/DEPLOYMENT.md#recovery). Embeddings,
    names and confirmations come back; the next scan re-reads every photo once for its thumbnail, faces (matched to
    the restored ones by position, so names stay), text and duplicate signature. Call with the indexer lock held."""
    targets = [cfg.work_dir / "catalog", cfg.work_dir / "catalog-private"]
    if present := [str(p) for p in targets if p.exists()]:
        raise CatalogError(f"refusing to overwrite {' and '.join(present)}: move it aside first")
    manifest = client.download_catalog(cfg.publish_dir, targets[0])
    log.info("restored generation %s (%d assets) into %s", manifest["generation"], manifest["counts"]["assets"],
             targets[0])
    return {"restored": manifest["generation"], "assets": manifest["counts"]["assets"]}


@contextmanager
def exclusive_lock(path: Path):
    """Non-blocking OS file lock. The OS drops it when the process dies, so a crash never leaves a stale lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise Locked(f"another indexer run holds {path}") from e
        yield
    finally:
        handle.close()


@dataclass(frozen=True)
class Found:
    root_id: str
    rel_path: str
    path: Path
    size: int
    mtime_ns: int
    sidecar: Path | None


@dataclass
class RootScan:
    status: str = "ok"                                       # ok | unavailable | partial | mass-removal-refused
    files: list[Found] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)              # rel paths that exist, including failing ones
    errors: list[tuple[str, str, str]] = field(default_factory=list)   # (rel_path, stage, message)
    ignored: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class Work:
    kind: str                                                # new | changed | recipe | derive
    found: Found
    row: IndexRow | None
    derived: DerivedRow | None = None


@dataclass
class Result:
    status: str                                              # decoded | derived | touched | failed
    work: Work
    size: int = 0
    mtime_ns: int = 0
    digest: str = ""
    meta: dict | None = None
    tensor: np.ndarray | None = None
    thumb: str = ""
    stage: str = ""
    error: str = ""
    derived: dict | None = None


@dataclass(frozen=True)
class Options:
    full: bool = False
    dry_run: bool = False
    allow_mass_removal: bool = False
    retry_errors: bool = False


def case_collisions(names) -> set[str]:
    """Names differing only by letter case: ambiguous for case-insensitive clients (Windows, SMB)."""
    groups = defaultdict(list)
    for name in names:
        groups[name.casefold()].append(name)
    return {name for group in groups.values() if len(group) > 1 for name in group}


def enumerate_root(root: Root, exclude, index_paired_raw: bool = False) -> RootScan:
    scan = RootScan()
    if not root.path.is_dir():
        scan.status = "unavailable"
        return scan
    stack = [(root.path, "")]
    while stack:
        directory, rel_dir = stack.pop()
        try:
            with os.scandir(directory) as it:
                entries = list(it)
        except OSError as e:
            scan.status = "partial"                          # subtree unknown: no removals for this root
            scan.errors.append((rel_dir or ".", "scan", str(e)))
            continue
        names = {entry.name for entry in entries}
        folded = {name.casefold() for name in names}
        collisions = case_collisions(names)
        for entry in entries:
            if any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in exclude):
                continue
            rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            try:
                rel.encode("utf-8")
            except UnicodeEncodeError:                       # Linux bytes names; cannot be stored in the catalog
                log.warning("skipping non-UTF-8 name in root %s: %r", root.id, rel)
                scan.ignored["<non-utf8 name>"] += 1
                continue
            try:
                if entry.is_symlink() or entry.is_junction():
                    scan.ignored["<link>"] += 1              # links and junctions are never followed
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append((Path(entry.path), rel))
                    continue
                # Every existing file counts as seen: losing a decoder (e.g. pillow-heif) must not look like deletion
                scan.seen.add(rel)
                ext = os.path.splitext(entry.name)[1].lower()
                if ext not in IMAGE_EXTS:
                    scan.ignored[ext or "<none>"] += 1
                    continue
                stem = entry.name[:-len(ext)]
                if (ext in RAW_EXTS and not index_paired_raw
                        and any((stem + sibling).casefold() in folded for sibling in RAW_SIBLINGS)):
                    scan.ignored["<raw with jpeg/heic sibling>"] += 1
                    continue
                if entry.name in collisions:
                    scan.errors.append((rel, "scan", "name differs from a sibling only by letter case"))
                    continue
                st = entry.stat(follow_symlinks=False)
            except OSError as e:
                scan.seen.add(rel)
                scan.errors.append((rel, "stat", str(e)))
                continue
            sidecar = metadata.takeout_sidecar(entry.name, names)
            scan.files.append(Found(root.id, rel, Path(entry.path), st.st_size, st.st_mtime_ns,
                                    Path(directory) / sidecar if sidecar else None))
    return scan


def _read(path: Path) -> tuple[bytes, int, int]:
    """Read a whole file once; fail if it changed while being read. Returns (data, size, mtime_ns)."""
    before = os.stat(path)
    data = path.read_bytes()
    after = os.stat(path)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(data) != after.st_size:
        raise OSError("file changed while being read")
    return data, after.st_size, after.st_mtime_ns


def _digest(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=20).hexdigest()


def _hash_file(work: Work) -> str | None:
    try:
        return _digest(_read(work.found.path)[0])
    except OSError:
        return None


def _sidecar(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("ignoring unreadable Takeout sidecar %s", path)
        return None
    return value if isinstance(value, dict) else None


def thumb_key(digest: str) -> str:
    """Content-addressed: duplicates share one thumbnail, moves keep theirs, a THUMB_VERSION bump makes new keys."""
    return f"{digest[:2]}/{digest}-{THUMB_VERSION}.webp"


def _thumbnail(image: Image.Image, thumbs_dir: Path, digest: str) -> str:
    """Write the thumbnail unless it exists (shrinks `image` in place; never upscales). '' on failure: a missing
    thumbnail must not cost the asset its embedding."""
    key = thumb_key(digest)
    path = thumbs_dir / key
    try:
        if not path.exists():
            image.thumbnail((THUMB_BOX, THUMB_BOX), Image.Resampling.LANCZOS, reducing_gap=3.0)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
            image.save(tmp, "WEBP", quality=80, method=4)
            try:
                os.replace(tmp, path)
            except OSError:          # Windows: an identical file (same content) written by another worker just now
                tmp.unlink(missing_ok=True)
                if not path.exists():
                    raise
    except Exception as e:
        log.warning("thumbnail failed for %s: %s", digest, e)
        return ""
    return key


def _derive(image, digest: str, previous: DerivedRow | None, face_model, ocr_engine, retry: bool,
            catalog_hash: str | None = None) -> dict:
    """Derived data from the decoded, oriented image (before the thumbnail shrinks it). Absent keys keep what is
    stored. A failing part never costs the file its embedding: it is recorded as done with an error (recipe + '!'),
    logged, and retried only with --retry-errors or a new recipe. 'fresh': the content differs from what the stored
    faces were found in (without a derived record, e.g. after `restore`, the catalog's hash says)."""
    fresh = (previous.content_hash if previous else catalog_hash) != digest
    out = {"sig": derive.signature(image), "fresh": fresh}
    for key, model, recipe, done in (("faces", face_model, faces.FACES_RECIPE, previous and previous.faces),
                                     ("text", ocr_engine, derive.OCR_RECIPE, previous and previous.ocr)):
        done = "" if fresh else done
        if model is None or done == recipe or (done == recipe + "!" and not retry):
            continue
        try:
            out[key], out[key + "_recipe"] = model(image), recipe
        except Exception as e:
            log.warning("%s failed: %s: %s", "face detection" if key == "faces" else "text recognition",
                        type(e).__name__, e)
            out[key], out[key + "_recipe"] = ([] if key == "faces" else ""), recipe + "!"
    return out


def _stale(previous: DerivedRow | None, digest: str, wants: dict, retry: bool) -> bool:
    if previous is None or previous.content_hash != digest:
        return True
    return any(recipe and done != recipe and (done != recipe + "!" or retry)
               for done, recipe in ((previous.faces, wants.get("faces")), (previous.ocr, wants.get("ocr"))))


def _prepare(work: Work, full: bool, thumbs_dir: Path, face_model=None, ocr_engine=None, retry=False) -> Result:
    """Worker thread: read once, hash, then (unless only the timestamp changed) extract metadata, decode, embed-ready
    tensor, derived data and thumbnail, all from the same bytes. 'derive' work skips metadata and embedding."""
    stage = "read"
    try:
        data, size, mtime_ns = _read(work.found.path)
        digest = _digest(data)
        row = work.row
        if work.kind == "changed" and not full and row.content_hash == digest and row.vector_recipe == embedding.RECIPE_ID:
            return Result("touched", work, size, mtime_ns, digest)
        stage = "decode"
        ext = os.path.splitext(work.found.rel_path)[1].lower()
        raw = embedding.is_raw(ext, data)
        if work.kind == "derive":
            image = embedding.load_image(io.BytesIO(data), raw=raw)
            derived = _derive(image, digest, work.derived, face_model, ocr_engine, retry, row and row.content_hash)
            return Result("derived", work, size, mtime_ns, digest, thumb=_thumbnail(image, thumbs_dir, digest),
                          derived=derived)
        sidecar = _sidecar(work.found.sidecar)
        if raw:
            preview = embedding.open_raw_preview(io.BytesIO(data))
            meta = metadata.extract_raw(data, ext, preview.image, preview.size, preview.orientation, preview.taken_at,
                                        mtime_ns, sidecar)
            image = embedding.oriented_rgb(preview.image, preview.orientation)
        else:
            with Image.open(io.BytesIO(data)) as img:
                meta = metadata.extract(img, mtime_ns, sidecar)
                image = embedding.oriented_rgb(img)
        tensor = embedding.to_tensor(image)
        derived = _derive(image, digest, work.derived, face_model, ocr_engine, retry, row and row.content_hash)
        return Result("decoded", work, size, mtime_ns, digest, meta, tensor, _thumbnail(image, thumbs_dir, digest),
                      derived=derived)
    except Exception as e:  # one bad file must never stop the run
        return Result("failed", work, stage=stage, error=f"{type(e).__name__}: {e}")


def _location(found: Found, size: int, mtime_ns: int, asset_id: str) -> dict:
    return {"asset_id": asset_id, "root_id": found.root_id, "rel_path": found.rel_path,
            "filename": found.rel_path.rsplit("/", 1)[-1], "size": size, "mtime_ns": mtime_ns}


def _error_row(root_id, rel_path, size, mtime_ns, stage, message, previous: ErrorRow | None, now) -> dict:
    repeat = previous is not None and (previous.size, previous.mtime_ns) == (size, mtime_ns)
    return {"key": error_key(root_id, rel_path), "root_id": root_id, "rel_path": rel_path, "size": size,
            "mtime_ns": mtime_ns, "stage": stage, "error": message[:2000],
            "attempts": previous.attempts + 1 if repeat else 1,
            "first_seen": previous.first_seen if previous else now, "last_seen": now}


def plan(scans: dict[str, RootScan], existing: dict, prev_errors: dict, opts: Options, derived: dict | None = None,
         wants: dict | None = None):
    """Diff enumeration against the catalog: (work items, missing rows of completely scanned roots, counts).
    derived: asset_id -> DerivedRow; wants: recipes of the derived data this run produces ({"faces": ..., "ocr": ...})."""
    work, counts, derived, wants = [], Counter(), derived or {}, wants or {}
    for rs in scans.values():
        for f in rs.files:
            row = existing.get((f.root_id, f.rel_path))
            prev = prev_errors.get(error_key(f.root_id, f.rel_path))
            if (prev and not opts.retry_errors and prev.attempts >= MAX_ATTEMPTS
                    and (prev.size, prev.mtime_ns) == (f.size, f.mtime_ns)):
                counts["skipped_failing"] += 1
            elif row is None:
                work.append(Work("new", f, None))
            elif opts.full or (row.size, row.mtime_ns) != (f.size, f.mtime_ns):
                work.append(Work("changed", f, row, derived.get(row.asset_id)))
            elif row.vector_recipe != embedding.RECIPE_ID:
                work.append(Work("recipe", f, row, derived.get(row.asset_id)))
            elif (row.thumb != thumb_key(row.content_hash)
                  or _stale(derived.get(row.asset_id), row.content_hash, wants, opts.retry_errors)):
                work.append(Work("derive", f, row, derived.get(row.asset_id)))
            else:
                counts["unchanged"] += 1
    missing = {key: row for key, row in existing.items()
               if key[0] in scans and scans[key[0]].status == "ok" and key[1] not in scans[key[0]].seen}
    return work, missing, counts


def mass_removal(n_remove: int, n_root: int) -> bool:
    return n_remove >= MASS_REMOVAL_MIN and n_remove > MASS_REMOVAL_FRACTION * n_root


def apply_people_edits(edits_dir: Path, catalog: Catalog) -> tuple[faces.People, int]:
    """Merge the browser's people edit files into the catalog, then move them to applied/."""
    people = faces.People.from_tables(catalog.face_state(), catalog.people_table())
    edits = faces.pending_edits(edits_dir)
    if edits:
        changed = set()
        for _, ops in edits:
            changed |= people.apply(ops)
        catalog.update_faces([{"face_id": f, "cluster": people.faces[f].cluster, "person": people.faces[f].person,
                               "confirmed": people.faces[f].confirmed} for f in sorted(changed)])
        catalog.replace_table(catalog.people, PEOPLE, [{"person_id": p, "name": n, "cover": people.covers.get(p, "")}
                                                       for p, n in people.names.items()])
        (edits_dir / "applied").mkdir(exist_ok=True)
        for path, _ in edits:
            os.replace(path, edits_dir / "applied" / path.name)
        log.info("applied %d people edit file(s): %d face(s) changed", len(edits), len(changed))
    return people, len(edits)


def _write_derived(catalog: Catalog, items, clusterer, sigs: derive.SigIndex, old_faces: dict, counts: Counter):
    """Faces (clustered now), text, duplicate links and the derived record of one flush. items: (asset_id, Result)."""
    rows, face_rows, vectors, texts, edges = [], [], [], [], []
    replaced = {"faces": [], "ocr": [], "sig": []}
    for asset_id, r in items:
        d, prev = r.derived, r.work.derived
        if d["fresh"] or "faces" in d:
            replaced["faces"].append(asset_id)
        if d["fresh"] or "text" in d:
            replaced["ocr"].append(asset_id)
        replaced["sig"].append(asset_id)
        before = [] if d["fresh"] else old_faces.get(asset_id, [])   # same photo, new face recipe: keep who is who
        for box, score, vector, groupable in d.get("faces", []):
            match = max(before, key=lambda f: faces.iou(f.box, box), default=None)
            if match is not None and (match.cluster or match.person) and faces.iou(match.box, box) >= 0.5:
                cluster, person, confirmed = match.cluster, match.person, match.confirmed
                if clusterer and cluster:
                    clusterer.join(cluster, vector)
            else:
                cluster = clusterer.assign(vector) if groupable and clusterer else ""
                person, confirmed = (clusterer.person_of.get(cluster, "") if clusterer else ""), False
            # ponytail: a chosen cover on a re-detected photo falls back to automatic (new face id); carry it by
            # position like the person if re-detection ever becomes common
            face_id = faces.new_id()
            face_rows.append({"face_id": face_id, "asset_id": asset_id, "box": box, "score": score,
                              "cluster": cluster, "person": person, "confirmed": confirmed})
            vectors.append({"face_id": face_id, "asset_id": asset_id, "vector": vector.tolist()})
        counts["faces_found"] += len(d.get("faces", []))
        counts["faces_failed"] += d.get("faces_recipe", "").endswith("!")
        counts["text_failed"] += d.get("text_recipe", "").endswith("!")
        if d.get("text"):
            texts.append({"asset_id": asset_id, "text": d["text"]})
            counts["texts_found"] += 1
        edges.extend({"a": asset_id, "b": other, "score": score} for other, score in sigs.add(asset_id, d["sig"]))
        rows.append({"asset_id": asset_id, "content_hash": r.digest, "sig": d["sig"],
                     "faces": d.get("faces_recipe", "" if d["fresh"] or not prev else prev.faces),
                     "ocr": d.get("text_recipe", "" if d["fresh"] or not prev else prev.ocr)})
    catalog.put_derived(rows, face_rows, vectors, texts, edges, replaced)


def _with_places(rows: list[dict]):
    located = [row for row in rows if row.get("gps_lat") is not None and row.get("gps_lon") is not None]
    for row in rows:
        row.update(place_city="", place_region="", place_cc="")
    for row, (city, region, cc) in zip(located, derive.places([(r["gps_lat"], r["gps_lon"]) for r in located])):
        row.update(place_city=city, place_region=region, place_cc=cc)


def backfill_places(catalog: Catalog) -> int:
    t = (catalog.assets.search().where("gps_lat IS NOT NULL AND gps_lon IS NOT NULL AND place_cc = ''")
         .select(["asset_id", "gps_lat", "gps_lon"]).limit(max(catalog.assets.count_rows(), 1)).to_arrow())
    rows = [{"asset_id": a, "gps_lat": la, "gps_lon": lo}
            for a, la, lo in zip(t["asset_id"].to_pylist(), t["gps_lat"].to_pylist(), t["gps_lon"].to_pylist())]
    _with_places(rows)
    rows = [{k: r[k] for k in ("asset_id", "place_city", "place_region", "place_cc")} for r in rows if r["place_cc"]]
    catalog.update_assets(rows)
    return len(rows)


def rebuild_duplicates(catalog: Catalog) -> int:
    """Duplicate groups from the links; rewrites the (small) published table only when it changed."""
    t = catalog.asset_columns(["asset_id", "taken_at_source", "width", "height", "media_type", "rel_path", "taken_at",
                               "content_hash"])
    info = {row[0]: row[1:] for row in zip(*(t[c].to_pylist() for c in t.column_names))}
    rows = derive.duplicate_groups(catalog.edges(), info)
    catalog.replace_table(catalog.duplicates, DUPLICATES, rows)
    return sum(r["primary"] for r in rows)


def scan(cfg: Config, catalog: Catalog | None, image_session, opts: Options = Options(), face_model=None,
         ocr_engine=None) -> dict:
    """One indexing run. `catalog` may be None only for a dry run against a catalog that does not exist yet.
    face_model / ocr_engine: faces.FaceModel / derive.Ocr (or stand-ins); None leaves that derived data alone."""
    started, t0 = now_utc(), time.monotonic()
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    people, n_edits = (apply_people_edits(cfg.edits_dir, catalog) if catalog is not None and not opts.dry_run
                       else (None, 0))
    scans = {root.id: enumerate_root(root, cfg.exclude, cfg.index_paired_raw) for root in cfg.roots}
    for root in cfg.roots:
        rs = scans[root.id]
        (log.info if rs.status == "ok" else log.warning)(
            "root %s: %s, %d image files, %d enumeration errors", root.id, rs.status, len(rs.files), len(rs.errors))
    t_enum = time.monotonic()

    existing = catalog.index_rows() if catalog else {}
    prev_errors = catalog.error_rows() if catalog else {}
    wants = {"faces": faces.FACES_RECIPE if face_model else "", "ocr": derive.OCR_RECIPE if ocr_engine else ""}
    work, missing, counts = plan(scans, existing, prev_errors, opts, catalog.derived_rows() if catalog else {}, wants)
    counts["people_edits"] = n_edits
    root_sizes = Counter(root_id for root_id, _ in existing)
    configured = {root.id for root in cfg.roots}
    orphaned = Counter(root_id for root_id, _ in existing if root_id not in configured)

    if opts.dry_run:
        counts.update(Counter(f"would_{w.kind}" for w in work))
        for root_id, n in Counter(root_id for root_id, _ in missing).items():
            counts["would_remove_or_move"] += n
            if not opts.allow_mass_removal and mass_removal(n, root_sizes[root_id]):
                scans[root_id].status = "mass-removal-refused"
        return _summary(run_id, started, t0, t_enum, time.monotonic(), cfg, opts, scans, counts, orphaned)

    now, thumbs_dir = now_utc(), cfg.work_dir / "thumbnails"
    pending = {"assets": [], "updates": [], "thumbs": [], "errors": [], "resolved": [], "derived": []}
    clusterer = (faces.Clusterer(*catalog.cluster_vectors(), people.cluster_persons()) if face_model and work
                 else None)
    sigs = derive.SigIndex(*catalog.signatures()) if work else None
    old_faces = defaultdict(list)
    for face in (people.faces.values() if people and work else ()):
        old_faces[face.asset_id].append(face)

    def flush():
        _with_places(pending["assets"])
        catalog.upsert_assets(pending["assets"])
        catalog.update_assets(pending["updates"])           # location columns (moves, touched files)
        catalog.update_assets(pending["thumbs"])            # thumbnail backfill
        _write_derived(catalog, pending["derived"], clusterer, sigs, old_faces, counts)
        catalog.put_errors(pending["errors"])
        catalog.delete_errors(pending["resolved"])
        for rows in pending.values():
            rows.clear()

    for root_id, rs in scans.items():
        for rel, stage, message in rs.errors:
            pending["errors"].append(_error_row(root_id, rel, 0, 0, stage, message,
                                                prev_errors.get(error_key(root_id, rel)), now))

    with ThreadPoolExecutor(cfg.workers) as pool:
        if missing:  # adopt moves: hash only new files whose size matches a missing asset; 1:1 matches only
            sizes = {row.size for row in missing.values()}
            candidates = [w for w in work if w.kind == "new" and w.found.size in sizes]
            new_by_hash, old_by_hash = defaultdict(list), defaultdict(list)
            for w, digest in zip(candidates, pool.map(_hash_file, candidates)):
                if digest:
                    new_by_hash[digest].append(w)
            for key, row in missing.items():
                old_by_hash[row.content_hash].append(key)
            adopted = set()
            for digest, news in new_by_hash.items():
                olds = old_by_hash.get(digest, [])
                if len(news) == 1 and len(olds) == 1:
                    w, row = news[0], missing.pop(olds[0])
                    pending["updates"].append(_location(w.found, w.found.size, w.found.mtime_ns, row.asset_id))
                    adopted.add(w)
            work = [w for w in work if w not in adopted]
            counts["moved"] = len(adopted)

        for done, chunk in enumerate(batched(work, cfg.batch_size), 1):
            results = list(pool.map(lambda w: _prepare(w, opts.full, thumbs_dir, face_model, ocr_engine,
                                                       opts.retry_errors), chunk))
            decoded = [r for r in results if r.status == "decoded"]
            if decoded:
                vectors = embedding.encode_images(image_session, np.stack([r.tensor for r in decoded]))
                if len(vectors) != len(decoded):
                    raise RuntimeError(f"encoder returned {len(vectors)} vectors for {len(decoded)} images")
                for r, vector in zip(decoded, vectors):         # explicit pairing: result carries its own asset
                    f = r.work.found
                    asset_id = r.work.row.asset_id if r.work.row else uuid.uuid4().hex
                    pending["assets"].append({**_location(f, r.size, r.mtime_ns, asset_id), "content_hash": r.digest,
                                              **r.meta, "vector": vector.tolist(),
                                              "vector_recipe": embedding.RECIPE_ID, "indexed_at": now, "thumb": r.thumb})
                    pending["derived"].append((asset_id, r))
                    counts[r.work.kind] += 1
            for r in results:
                f, key = r.work.found, error_key(r.work.found.root_id, r.work.found.rel_path)
                if r.status == "failed":
                    log.warning("%s %s/%s: %s", r.stage, f.root_id, f.rel_path, r.error)
                    pending["errors"].append(_error_row(f.root_id, f.rel_path, f.size, f.mtime_ns, r.stage, r.error,
                                                        prev_errors.get(key), now))
                    counts["failed"] += 1
                    continue
                if key in prev_errors:
                    pending["resolved"].append(key)
                if r.status == "touched":
                    pending["updates"].append(_location(f, r.size, r.mtime_ns, r.work.row.asset_id))
                    counts["touched"] += 1
                elif r.status == "derived":
                    if r.thumb and r.thumb != r.work.row.thumb:
                        pending["thumbs"].append({"asset_id": r.work.row.asset_id, "thumb": r.thumb})
                        counts["thumbnails"] += 1
                    pending["derived"].append((r.work.row.asset_id, r))
                    counts["derived"] += 1
            if sum(map(len, pending.values())) >= FLUSH_ROWS:
                flush()
                log.info("processed %d/%d files", min(done * cfg.batch_size, len(work)), len(work))
        flush()
    t_proc = time.monotonic()

    by_root = defaultdict(list)
    for (root_id, _), row in missing.items():
        by_root[root_id].append(row.asset_id)
    for root_id, asset_ids in by_root.items():
        if not opts.allow_mass_removal and mass_removal(len(asset_ids), root_sizes[root_id]):
            scans[root_id].status = "mass-removal-refused"
            log.error("root %s: refusing to remove %d of %d assets (re-run with --allow-mass-removal if intended)",
                      root_id, len(asset_ids), root_sizes[root_id])
            continue
        catalog.delete_assets(asset_ids)
        counts["removed"] += len(asset_ids)
    stale = [key for key in prev_errors
             if (parts := key.split(":", 1))[0] in scans and scans[parts[0]].status == "ok"
             and parts[1] not in scans[parts[0]].seen]
    catalog.delete_errors(stale)
    counts["places_named"] = backfill_places(catalog)
    counts["duplicate_groups"] = rebuild_duplicates(catalog)

    catalog.write_manifest(last_run=run_id)
    if work or missing or counts["moved"] or stale:
        catalog.optimize()
    return _summary(run_id, started, t0, t_enum, t_proc, cfg, opts, scans, counts, orphaned)


def _summary(run_id, started, t0, t_enum, t_proc, cfg, opts, scans, counts, orphaned) -> dict:
    ignored = sum((rs.ignored for rs in scans.values()), Counter())
    end = time.monotonic()
    return {
        "run_id": run_id, "started_at": started, "finished_at": now_utc(), "dry_run": opts.dry_run,
        "full": opts.full, "recipe_id": embedding.RECIPE_ID,
        "roots": {root.id: {"status": scans[root.id].status, "path": str(root.path),
                            "image_files": len(scans[root.id].files), "enumeration_errors": len(scans[root.id].errors)}
                  for root in cfg.roots},
        "counts": {k: v for k, v in counts.items() if v}, "ignored_extensions": dict(ignored.most_common()),
        "orphaned_roots": dict(orphaned),
        "seconds": {"enumerate": round(t_enum - t0, 2), "process": round(t_proc - t_enum, 2),
                    "reconcile": round(end - t_proc, 2), "total": round(end - t0, 2)},
    }
