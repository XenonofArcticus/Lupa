"""Publish the local working catalog to the share as an immutable, validated generation.

Everything lives under one publish_dir (back it up or exclude it as a unit; nothing is written next to photos):
  generations/<id>.json  one generation: schema, recipe, counts, root paths, catalog files (path -> size, SHA-256),
                         model files, thumbnail packs. The newest id is the current generation.
  blobs/<sha256>         immutable, content-addressed: LanceDB catalog files, thumbnail packs, client model files
The publisher only ever adds files, never replaces one: over SMB, renaming onto a file that clients keep opening was
measured to fail indefinitely, and backups only ever see new files. Catalog files are LanceDB fragments of at most catalog.FRAGMENT_ROWS rows, so unchanged fragments
keep their bytes and their blob. Thumbnails go into packs of up to PACK_BYTES, each carrying its own table of
contents (client.read_toc), so additions never touch existing packs. Unreferenced blobs are collected after GRACE.
Any failure before the generation file appears (an atomic rename to a new name) leaves the previous one current.
Rolling back = deleting the newest generation file(s).
"""
import hashlib
import json
import logging
import os
import shutil
import struct
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import client
import embedding
import indexer
from catalog import GENERATION_ID, PUBLISH_FORMAT, SCHEMA_VERSION, VECTOR_DIM, Catalog, now_utc, sha256_file
from config import Config

log = logging.getLogger("lupa.publish")
MIN_CLIENT = 2                        # oldest client protocol able to read what this build publishes
KEEP_GENERATIONS, GRACE = 3, timedelta(hours=24)
MODEL_FILES = (embedding.TEXT_ENCODER, embedding.TOKENIZER)     # what clients need to embed a text query
PACK_BYTES = 64 << 20                 # thumbnail pack cap (~2000 thumbnails)
SMALL_PACKS = 8                       # merge packs under PACK_BYTES/4 once this many have piled up
MAX_DEAD = 0.5                        # rewrite a pack's live thumbnails once more than half of it is deleted ones


class PublishError(RuntimeError):
    pass


def _commit(tmp: Path, digest: str) -> int:
    """Verify what actually landed on the share, then give it its content address. Returns bytes added."""
    dst = tmp.parent / digest
    try:
        if sha256_file(tmp) != digest:
            raise PublishError(f"upload corrupted: {dst}")
        if dst.is_file():                             # same content already there (and maybe open by a client)
            return 0
        size = tmp.stat().st_size
        os.replace(tmp, dst)
        return size
    finally:
        tmp.unlink(missing_ok=True)


def _upload(blobs: Path, src: Path, digest: str) -> int:
    if (blobs / digest).is_file():                    # ponytail: existing blobs are trusted by name (size checked)
        return 0
    tmp = blobs / f".{digest[:16]}.{uuid.uuid4().hex[:8]}.tmp"
    shutil.copyfile(src, tmp)
    return _commit(tmp, digest)


def _write_pack(blobs: Path, local: Path, keys: list[str]) -> tuple[str, int]:
    """Pack layout: thumbnail bytes..., TOC JSON {key: [offset, length]}, TOC length (u64 LE), client.PACK_MAGIC."""
    tmp, h, toc, offset = blobs / f".pack.{uuid.uuid4().hex[:8]}.tmp", hashlib.sha256(), {}, 0
    with open(tmp, "wb") as out:
        for key in keys:
            data = (local / key).read_bytes()
            toc[key] = [offset, len(data)]
            offset += len(data)
            out.write(data)
            h.update(data)
        tail = json.dumps(toc, separators=(",", ":")).encode()
        tail += struct.pack("<Q", len(tail)) + client.PACK_MAGIC
        out.write(tail)
        h.update(tail)
    digest = h.hexdigest()
    return digest, _commit(tmp, digest)


def publish_thumbnails(blobs: Path, local: Path, wanted: set[str], previous: dict[str, int]):
    """Returns ({pack digest: size} for the new generation, thumbnails written, bytes added). Packs are immutable:
    new thumbnails go into new packs; a pack is retired (its live thumbnails rewritten) only when mostly dead, or
    when small packs from many incremental publishes pile up, so backup churn stays bounded."""
    tocs = {}
    for digest in previous:
        try:
            tocs[digest] = client.read_toc(blobs / digest)
        except (OSError, ValueError, client.ClientError) as e:
            log.warning("thumbnail pack %s unreadable, its thumbnails are rewritten: %s", digest, e)
    data = {d: sum(n for _, n in toc.values()) for d, toc in tocs.items()}
    live = {d: sum(n for key, (_, n) in toc.items() if key in wanted) for d, toc in tocs.items()}
    retired = {d for d in tocs if live[d] < (1 - MAX_DEAD) * data[d]}
    small = [d for d in tocs if d not in retired and data[d] < PACK_BYTES // 4]
    if len(small) >= SMALL_PACKS:
        retired.update(small)
    packs = {d: previous[d] for d in tocs if d not in retired}
    todo = sorted(wanted - {key for d in packs for key in tocs[d]})
    if missing := [k for k in todo if not (local / k).is_file()]:
        raise PublishError(f"{len(missing)} thumbnails missing locally, e.g. {missing[0]} (run scan --full)")
    chunks, size = [[]], 0
    for key in todo:
        n = (local / key).stat().st_size
        if chunks[-1] and size + n > PACK_BYTES:
            chunks.append([])
            size = 0
        chunks[-1].append(key)
        size += n
    added = 0
    for chunk in filter(None, chunks):
        digest, n = _write_pack(blobs, local, chunk)
        packs[digest] = (blobs / digest).stat().st_size
        added += n
    return packs, len(todo), added


def _previous_packs(pub: Path) -> dict[str, int]:
    try:
        current = client.newest_generation(pub)
        return dict(json.loads((pub / "generations" / f"{current}.json").read_bytes())["thumbnails"]["packs"])
    except client.NoGeneration:
        return {}                                     # first publication
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("current generation unreadable, rewriting all thumbnails: %s", e)
        return {}


def referenced_blobs(manifest: dict) -> dict[str, int]:
    """digest -> size of every blob a generation needs."""
    return {**{d: n for n, d in manifest["files"].values()}, **{d: n for n, d in manifest["models"].values()},
            **manifest["thumbnails"]["packs"]}


def validate_generation(pub: Path, manifest: dict):
    """Every blob the generation references is on the share with the right size (new ones were hash-verified)."""
    for digest, size in referenced_blobs(manifest).items():
        path = pub / "blobs" / digest
        if not path.is_file() or path.stat().st_size != size:
            raise PublishError(f"blob missing or wrong size on the share: {digest}")


def publish(cfg: Config, catalog: Catalog, keep: int = KEEP_GENERATIONS, grace: timedelta = GRACE) -> dict:
    """Call with the indexer lock held: nothing else may write the working catalog meanwhile."""
    if cfg.publish_dir is None:
        raise PublishError("[catalog] publish_dir is not configured")
    t0, pub = time.monotonic(), cfg.publish_dir
    blobs, generations = pub / "blobs", pub / "generations"
    blobs.mkdir(parents=True, exist_ok=True)
    generations.mkdir(exist_ok=True)
    gen_id = _next_generation_id(pub)

    catalog.optimize(drop_history=True)               # one version left: the directory is a self-contained snapshot
    files, added = {}, 0
    for path in sorted(p for p in catalog.path.rglob("*") if p.is_file()):
        digest = sha256_file(path)
        files[f"catalog/{path.relative_to(catalog.path).as_posix()}"] = [path.stat().st_size, digest]
        added += _upload(blobs, path, digest)
    models = {}
    for name in MODEL_FILES:
        src = cfg.models_dir / name
        if not src.is_file():
            raise PublishError(f"missing model file {src}")
        models[name] = [src.stat().st_size, sha256_file(src)]
        added += _upload(blobs, src, models[name][1])
    image_encoder = cfg.models_dir / embedding.IMAGE_ENCODER
    packs, new_thumbs, n = publish_thumbnails(blobs, cfg.work_dir / "thumbnails", catalog.thumbs(),
                                              _previous_packs(pub))
    added += n

    manifest = {
        "format": PUBLISH_FORMAT, "min_client": MIN_CLIENT, "generation": gen_id, "created_at": now_utc(),
        "schema_version": SCHEMA_VERSION, "recipe_id": embedding.RECIPE_ID, "vector_dim": VECTOR_DIM,
        "image_encoder_sha256": sha256_file(image_encoder) if image_encoder.is_file() else None,  # provenance only
        "counts": {name: table.count_rows() for name, table in
                   (("assets", catalog.assets), ("scan_errors", catalog.errors), ("faces", catalog.faces),
                    ("people", catalog.people), ("duplicates", catalog.duplicates), ("ocr", catalog.ocr))},
        "roots": {root.id: root.client_path for root in cfg.roots},
        "files": files, "models": models,
        "thumbnails": {"version": indexer.THUMB_VERSION, "format": "webp", "box": indexer.THUMB_BOX, "packs": packs},
    }
    validate_generation(pub, manifest)
    manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
    tmp = generations / f".{gen_id}.json.tmp"
    tmp.write_bytes(manifest_bytes)
    os.replace(tmp, generations / f"{gen_id}.json")   # a new name: this is the moment the generation goes live
    log.info("published generation %s (%d assets, %d thumbnails packed, %.1f MB new on the share)",
             gen_id, manifest["counts"]["assets"], new_thumbs, added / 1e6)

    removed = collect_garbage(pub, gen_id, keep, grace)
    return {"generation": gen_id, "assets": manifest["counts"]["assets"], "new_thumbnails": new_thumbs,
            "thumbnail_packs": len(packs), "catalog_files": len(files),
            "catalog_bytes": sum(size for size, _ in files.values()), "bytes_added": added,
            "removed_generations": removed, "seconds": round(time.monotonic() - t0, 2)}


def _next_generation_id(pub: Path) -> str:
    """Time-ordered ids, strictly after the newest on the share (same-second publishes, a clock set back)."""
    stamp = datetime.now(timezone.utc).replace(microsecond=0)
    try:
        newest = datetime.strptime(client.newest_generation(pub)[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        stamp = max(stamp, newest + timedelta(seconds=1))
    except client.NoGeneration:
        pass
    return f"{stamp:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


def _age(now: datetime, path: Path) -> timedelta:
    return now - datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)


def collect_garbage(pub: Path, current: str, keep: int = KEEP_GENERATIONS, grace: timedelta = GRACE) -> list[str]:
    """Delete generation files beyond the newest `keep` (never `current`, never younger than `grace`), then blobs
    and temporary files no remaining generation references, once older than `grace` (which covers the uploads of
    an aborted publish and generations clients may still be copying). Failures are retried on the next publish."""
    now, removed = datetime.now(timezone.utc), []
    generations = pub / "generations"
    names = sorted((p.stem for p in generations.glob("*.json") if GENERATION_ID.fullmatch(p.stem)), reverse=True)
    protected = set(names[:keep]) | {current}
    for name in names:
        path = generations / f"{name}.json"
        try:
            if name not in protected and _age(now, path) >= grace:
                path.unlink()
                removed.append(name)
        except OSError as e:
            log.warning("could not remove generation %s yet: %s", name, e)
    referenced = set()
    for name in set(names) - set(removed):
        try:
            referenced.update(referenced_blobs(json.loads((generations / f"{name}.json").read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("generation %s unreadable, keeping all blobs this time: %s", name, e)
            return removed
    for path in [*(pub / "blobs").iterdir(), *generations.glob(".*.tmp")]:
        try:
            if path.name not in referenced and path.is_file() and _age(now, path) >= grace:
                path.unlink()
        except OSError as e:                          # e.g. a client still has a thumbnail pack open
            log.warning("could not remove %s yet: %s", path.name, e)
    return removed
