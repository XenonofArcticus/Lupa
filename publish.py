"""Publish the local working catalog to the share as an immutable, validated generation. CURRENT.json flips last.

publish_dir/
  CURRENT.json                      {format, generation, manifest_sha256, published_at}: replaced last, atomically
  generations/<id>/MANIFEST.json    schema, recipe, model fingerprints, counts, root paths, thumbnail format, checksums
  generations/<id>/catalog/         LanceDB snapshot (latest version only)
  thumbnails/ab/<hash>-t1.webp      shared, immutable, content-addressed
  models/<sha256>/<file>            encoders + tokenizer, content-addressed; clients cache them by hash
Any failure before the CURRENT.json replace leaves the previous generation current; leftovers are collected later.
"""
import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import embedding
import indexer
from catalog import GENERATION_ID, PUBLISH_FORMAT, SCHEMA_VERSION, VECTOR_DIM, Catalog, now_utc, sha256_file
from config import Config

log = logging.getLogger("lupa.publish")
MIN_CLIENT = 1                        # oldest client protocol able to read what this build publishes
KEEP_GENERATIONS, GRACE = 3, timedelta(hours=24)
MODEL_FILES = (embedding.TEXT_ENCODER, embedding.IMAGE_ENCODER, embedding.TOKENIZER)


class PublishError(RuntimeError):
    pass


def _copy(src: Path, dst: Path):
    """Copy under a temporary name in the destination directory, then rename: no partial file is ever visible."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def replace_with_retry(tmp: Path, dst: Path, attempts: int = 20):
    """os.replace, retried: on Windows/SMB a reader holding dst open makes the rename fail with a sharing violation."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


def share_thumbnails(thumbs_root: Path) -> set[str]:
    """Keys present on the share: one directory listing per prefix instead of one stat per thumbnail."""
    if not thumbs_root.is_dir():
        return set()
    return {f"{d.name}/{f.name}" for d in os.scandir(thumbs_root) if d.is_dir()
            for f in os.scandir(d.path) if f.is_file() and not f.name.startswith(".")}


def validate_generation(directory: Path, manifest: dict, thumbs_root: Path):
    """Check what actually landed on the share: every file's size and SHA-256, then the catalog itself."""
    for rel, (size, digest) in manifest["files"].items():
        path = directory / rel
        if path.stat().st_size != size or sha256_file(path) != digest:
            raise PublishError(f"checksum mismatch after upload: {rel}")
    catalog = Catalog(directory / "catalog", readonly=True)
    counts = {"assets": catalog.assets.count_rows(), "scan_errors": catalog.errors.count_rows()}
    if counts != manifest["counts"]:
        raise PublishError(f"uploaded catalog counts {counts} != {manifest['counts']}")
    if catalog.assets.schema.field("vector").type.list_size != manifest["vector_dim"]:
        raise PublishError("uploaded catalog has the wrong vector dimension")
    if missing := catalog.thumbs() - share_thumbnails(thumbs_root):
        raise PublishError(f"{len(missing)} referenced thumbnails missing on the share, e.g. {sorted(missing)[0]}")


def publish(cfg: Config, catalog: Catalog, keep: int = KEEP_GENERATIONS, grace: timedelta = GRACE) -> dict:
    """Call with the indexer lock held: nothing else may write the working catalog meanwhile."""
    if cfg.publish_dir is None:
        raise PublishError("[catalog] publish_dir is not configured")
    t0, pub = time.monotonic(), cfg.publish_dir
    gen_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    generations = pub / "generations"

    catalog.optimize(drop_history=True)               # one version left: the directory is a self-contained snapshot
    files = {p.relative_to(catalog.path).as_posix(): p for p in sorted(catalog.path.rglob("*")) if p.is_file()}

    models = {}
    for name in MODEL_FILES:
        src = cfg.models_dir / name
        if not src.is_file():
            raise PublishError(f"missing model file {src}")
        models[name] = digest = sha256_file(src)
        dst = pub / "models" / digest / name
        if not dst.exists():
            _copy(src, dst)
            if sha256_file(dst) != digest:
                raise PublishError(f"model upload corrupted: {dst}")

    thumbs_root, local_thumbs = pub / "thumbnails", cfg.work_dir / "thumbnails"
    wanted = catalog.thumbs() - share_thumbnails(thumbs_root)
    if missing := sorted(k for k in wanted if not (local_thumbs / k).is_file()):
        raise PublishError(f"{len(missing)} thumbnails missing locally, e.g. {missing[0]} (run scan --full)")
    for key in wanted:
        _copy(local_thumbs / key, thumbs_root / key)

    manifest = {
        "format": PUBLISH_FORMAT, "min_client": MIN_CLIENT, "generation": gen_id, "created_at": now_utc(),
        "schema_version": SCHEMA_VERSION, "recipe_id": embedding.RECIPE_ID, "vector_dim": VECTOR_DIM, "models": models,
        "counts": {"assets": catalog.assets.count_rows(), "scan_errors": catalog.errors.count_rows()},
        "roots": {root.id: root.client_path for root in cfg.roots},
        "thumbnails": {"dir": "thumbnails", "version": indexer.THUMB_VERSION, "format": "webp",
                       "box": indexer.THUMB_BOX},
        "files": {f"catalog/{rel}": [p.stat().st_size, sha256_file(p)] for rel, p in files.items()},
    }
    staging = generations / f".staging-{gen_id}"
    for rel, path in files.items():
        (staging / "catalog" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, staging / "catalog" / rel)
    manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
    (staging / "MANIFEST.json").write_bytes(manifest_bytes)
    validate_generation(staging, manifest, thumbs_root)
    os.replace(staging, generations / gen_id)

    pointer = {"format": PUBLISH_FORMAT, "generation": gen_id, "published_at": manifest["created_at"],
               "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    tmp = pub / f".CURRENT.json.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(pointer, indent=1), encoding="utf-8")
    replace_with_retry(tmp, pub / "CURRENT.json")
    log.info("published generation %s (%d assets, %d new thumbnails)", gen_id, manifest["counts"]["assets"], len(wanted))

    removed = collect_garbage(pub, gen_id, keep, grace)
    return {"generation": gen_id, "assets": manifest["counts"]["assets"], "new_thumbnails": len(wanted),
            "catalog_bytes": sum(size for size, _ in manifest["files"].values()), "removed_generations": removed,
            "seconds": round(time.monotonic() - t0, 2)}


def collect_garbage(pub: Path, current: str, keep: int = KEEP_GENERATIONS, grace: timedelta = GRACE) -> list[str]:
    """Delete generations (and abandoned staging dirs) beyond the newest `keep`, never CURRENT, never younger than
    `grace`: clients copy a generation once and then work from their local cache, so only an in-progress copy
    needs it. ponytail: shared thumbnails are never collected yet; they only grow by changed or deleted photos."""
    now, removed = datetime.now(timezone.utc), []
    entries = [d for d in (pub / "generations").iterdir() if d.is_dir()]
    published = sorted((d.name for d in entries if GENERATION_ID.fullmatch(d.name)), reverse=True)
    protected = set(published[:keep]) | {current}
    for d in entries:
        gen_id = d.name.removeprefix(".staging-")
        if d.name in protected or not GENERATION_ID.fullmatch(gen_id):
            continue
        created = datetime.strptime(gen_id[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        if now - created < grace:
            continue
        try:
            shutil.rmtree(d)
            removed.append(d.name)
        except OSError as e:                          # e.g. a client is still copying it: retry on the next publish
            log.warning("could not remove %s yet: %s", d, e)
    return removed
