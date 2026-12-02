"""Read-only catalog client (no Qt). Never writes to the share.

Locating the catalog: explicit publish dir, else the per-user browser.toml, else by walking up from the running
program (an app launched from the share finds the share). The current generation is the newest generations/<id>.json
(the publisher never replaces a file, so readers can never block it). Its catalog files are
assembled into a per-user local cache from the share's content-addressed blobs (files an earlier cached generation
already has are copied locally), every byte checksum-verified, together with the query model files; the last verified
generation keeps working when the share is unreachable or what it publishes is invalid or incompatible. Thumbnails are
read on demand from the share's packs.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import sys
import threading
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import embedding
from catalog import GENERATION_ID, PUBLISH_FORMAT, SCHEMA_VERSION, VECTOR_DIM, Catalog

log = logging.getLogger("lupa.client")
PROTOCOL = 2                      # compared with a manifest's min_client
PACK_MAGIC = b"LUPAPAK1"          # last 8 bytes of a thumbnail pack (publish._write_pack)
SHA256 = re.compile(r"[0-9a-f]{64}")
KEEP_CACHED = 2
SETTINGS_KEYS = {"version", "publish_dir", "cache_dir", "roots", "people_edits"}


class ClientError(RuntimeError):
    pass


class IntegrityError(ClientError):
    pass


class IncompatibleCatalog(ClientError):
    pass


class NoGeneration(ClientError):
    pass


def default_cache_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Lupa" / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "Lupa"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lupa"


def user_settings_path() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Lupa" / "browser.toml"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Lupa" / "browser.toml"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "lupa" / "browser.toml"


@dataclass(frozen=True)
class Settings:
    publish_dir: Path | None = None
    cache_dir: Path | None = None
    roots: dict | None = None      # root id -> path on this machine, overriding the published share paths
    people_edits: Path | None = None   # where naming people saves its edits for the indexer (None: naming off)


def load_settings(path: Path | None = None) -> Settings:
    """browser.toml (all keys optional): version = 1, publish_dir, cache_dir, people_edits, [roots] id = 'path'."""
    path = path or user_settings_path()
    if not path.is_file():
        return Settings()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ClientError(f"{path}: {e}") from e
    if unknown := set(raw) - SETTINGS_KEYS:
        raise ClientError(f"{path}: unknown key(s) {', '.join(sorted(unknown))}")
    if raw.get("version", 1) != 1:
        raise ClientError(f"{path}: version must be 1")
    return Settings(Path(raw["publish_dir"]) if "publish_dir" in raw else None,
                    Path(raw["cache_dir"]) if "cache_dir" in raw else None, dict(raw.get("roots", {})),
                    Path(raw["people_edits"]) if "people_edits" in raw else None)


def find_publish_dir(start: Path, levels: int = 5) -> Path | None:
    """The share root above a program launched from it (e.g. <share>/app/win-x64/lupa-browser.exe)."""
    for directory in [start, *start.parents][:levels]:
        if (directory / "generations").is_dir() and (directory / "blobs").is_dir():
            return directory
    return None


def safe_relpath(rel: str) -> PurePosixPath:
    """Catalog and manifest paths are data from the share: never let them escape their base directory."""
    path = PurePosixPath(rel)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in rel or ":" in rel:
        raise IntegrityError(f"unsafe path from catalog: {rel!r}")
    return path


@dataclass
class Generation:
    id: str
    path: Path                     # verified local copy
    manifest: dict
    catalog: Catalog               # read-only; pinned to this generation for as long as the object is used
    cached_only: bool              # True: the share was unreachable or invalid; serving the last good copy
    problem: str
    models: dict                   # model file name -> verified local path
    roots: dict                    # root id -> base path on this machine
    publish_dir: Path | None
    packs: dict = field(default_factory=dict)                 # thumbnail pack digest -> size
    _toc: dict | None = field(default=None, repr=False)
    _handles: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def resolve(self, root_id: str, rel_path: str) -> Path:
        """Where the original photo is on this machine (read-only use)."""
        if not self.roots.get(root_id):
            raise ClientError(f"no path known for root {root_id!r} (add it under [roots] in browser.toml)")
        return Path(self.roots[root_id]).joinpath(*safe_relpath(rel_path).parts)

    def thumbnail(self, key: str) -> bytes | None:
        """The thumbnail's WebP bytes, read from its pack on the share; None when unknown or unreadable."""
        if not key or self.publish_dir is None:
            return None
        blobs = self.publish_dir / "blobs"
        with self._lock:                  # ponytail: one lock for all reads; per-pack handles+locks if a GUI needs it
            if self._toc is None:         # ponytail: TOCs are re-read per session; cache them by digest if slow
                self._toc = {}
                for digest in self.packs:
                    try:
                        self._toc.update({k: (digest, o, n) for k, (o, n) in read_toc(blobs / digest).items()})
                    except (OSError, ValueError, TypeError, AttributeError, ClientError) as e:   # damaged pack: skip
                        log.warning("thumbnail pack %s unreadable: %s", digest, e)
            if key not in self._toc:
                return None
            digest, offset, length = self._toc[key]
            try:
                if digest not in self._handles:
                    self._handles[digest] = open(blobs / digest, "rb")
                f = self._handles[digest]
                f.seek(offset)
                data = f.read(length)
            except (OSError, ValueError, TypeError) as e:
                log.warning("thumbnail %s unreadable: %s", key, e)
                return None
        return data if len(data) == length else None

    def close(self):
        """Release the open thumbnail packs (they block the publisher's cleanup of retired packs on Windows/SMB)."""
        with self._lock:
            for f in self._handles.values():
                f.close()
            self._handles.clear()


def read_toc(path: Path) -> dict:
    """A pack's table of contents {key: [offset, length]} from its tail: TOC JSON, its length (u64 LE), PACK_MAGIC."""
    with open(path, "rb") as f:
        f.seek(-16, os.SEEK_END)
        n, magic = struct.unpack("<Q8s", f.read(16))
        if magic != PACK_MAGIC:
            raise IntegrityError(f"not a thumbnail pack: {path.name}")
        f.seek(-16 - n, os.SEEK_END)
        return json.loads(f.read(n))


def check_compatible(manifest: dict):
    problems = []
    if manifest.get("format", 0) > PUBLISH_FORMAT or manifest.get("min_client", 0) > PROTOCOL:
        problems.append("published by a newer Lupa; update this client")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"catalog schema {manifest.get('schema_version')}, this client reads {SCHEMA_VERSION}")
    if manifest.get("recipe_id") != embedding.RECIPE_ID or manifest.get("vector_dim") != VECTOR_DIM:
        problems.append(f"embedding recipe {manifest.get('recipe_id')!r}, this client uses {embedding.RECIPE_ID!r}")
    if problems:
        raise IncompatibleCatalog("; ".join(problems))


def _fetch(src: Path, dst: Path, size: int, digest: str):
    """Copy while hashing (one read over SMB); reject anything that does not match the manifest."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, h, n = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp"), hashlib.sha256(), 0
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while block := fin.read(1 << 20):
                h.update(block)
                fout.write(block)
                n += len(block)
        if (size is not None and n != size) or h.hexdigest() != digest:
            raise IntegrityError(f"checksum mismatch: {src}")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def newest_generation(publish_dir: Path) -> str:
    names = [p.stem for p in (publish_dir / "generations").glob("*.json") if GENERATION_ID.fullmatch(p.stem)]
    if not names:
        raise NoGeneration(f"no published generation found in {publish_dir} (share unreachable?)")
    return max(names)


def _check_digests(manifest: dict):
    """Blob names come from the share: only well-formed SHA-256 digests may become paths."""
    digests = [d for _, d in [*manifest["files"].values(), *manifest["models"].values()]]
    if not all(isinstance(d, str) and SHA256.fullmatch(d) for d in [*digests, *manifest["thumbnails"]["packs"]]):
        raise IntegrityError("malformed blob digest in manifest")


def _cached_files(cache: Path) -> dict[str, Path]:
    """digest -> verified local copy, from complete cached generations: unchanged catalog files are not re-fetched."""
    found = {}
    for gen in (cache / "generations").glob("*/.complete"):
        try:
            files = json.loads((gen.parent / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
            found.update({digest: gen.parent.joinpath(*safe_relpath(rel).parts) for rel, (_, digest) in files.items()})
        except (OSError, ValueError, KeyError, TypeError, ClientError):
            continue
    return found


def _sync(publish_dir: Path, cache: Path) -> str:
    gen_id = newest_generation(publish_dir)
    blobs, local = publish_dir / "blobs", cache / "generations" / gen_id
    if (local / ".complete").is_file():
        manifest = json.loads((local / "MANIFEST.json").read_text(encoding="utf-8"))
    else:
        manifest_bytes = (publish_dir / "generations" / f"{gen_id}.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get("generation") != gen_id:
            raise IntegrityError(f"generations/{gen_id}.json describes generation {manifest.get('generation')!r}")
        check_compatible(manifest)
        _check_digests(manifest)
        have = _cached_files(cache)
        staging = cache / "staging" / f"{gen_id}-{uuid.uuid4().hex[:8]}"
        try:
            for rel, (size, digest) in manifest["files"].items():
                dst = staging.joinpath(*safe_relpath(rel).parts)
                if digest in have and have[digest].is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(have[digest], dst)
                else:
                    _fetch(blobs / digest, dst, size, digest)
            (staging / "MANIFEST.json").write_bytes(manifest_bytes)
            (staging / ".complete").write_text(manifest["created_at"], encoding="utf-8")
            shutil.rmtree(local, ignore_errors=True)  # an earlier interrupted, never-activated copy
            local.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, local)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    check_compatible(manifest)
    for name, (size, digest) in manifest["models"].items():
        dst = cache / "models" / digest / safe_relpath(name).name
        if not dst.is_file():
            _fetch(blobs / digest, dst, size, digest)
    (cache / "LAST_GOOD").write_text(gen_id, encoding="utf-8")
    _prune(cache, gen_id)
    return gen_id


def download_catalog(publish_dir: Path, dest: Path) -> dict:
    """The newest generation's catalog, checksum-verified, as the LanceDB directory `dest` (the indexer's
    `restore`; no model files). Returns the generation's manifest."""
    gen_id = newest_generation(publish_dir)
    manifest = json.loads((publish_dir / "generations" / f"{gen_id}.json").read_bytes())
    check_compatible(manifest)
    _check_digests(manifest)
    staging = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        for rel, (size, digest) in manifest["files"].items():
            _fetch(publish_dir / "blobs" / digest, staging.joinpath(*safe_relpath(rel).parts), size, digest)
        os.replace(staging / "catalog", dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return manifest


def _prune(cache: Path, current: str):
    """Keep the newest KEEP_CACHED generations (always the current one); a generation another process still has
    open may refuse deletion on Windows, which is fine: it goes next time."""
    entries = sorted((d.name for d in (cache / "generations").iterdir() if GENERATION_ID.fullmatch(d.name)), reverse=True)
    for name in entries[KEEP_CACHED:]:
        if name != current:
            shutil.rmtree(cache / "generations" / name, ignore_errors=True)


def open_catalog(publish_dir: Path | None, cache_dir: Path | None = None, roots: dict | None = None) -> Generation:
    """Open the current published generation (refreshing the local cache), or the last good cached one."""
    cache = cache_dir or default_cache_dir()
    problem = ""
    try:
        if publish_dir is None:
            raise ClientError("no publish directory configured or found")
        gen_id = _sync(publish_dir, cache)
    except (OSError, ValueError, KeyError, TypeError, ClientError) as e:
        problem = f"{type(e).__name__}: {e}"
        last = cache / "LAST_GOOD"
        gen_id = last.read_text(encoding="utf-8").strip() if last.is_file() else ""
        if not (GENERATION_ID.fullmatch(gen_id) and (cache / "generations" / gen_id / ".complete").is_file()):
            raise ClientError(f"catalog unavailable ({problem}) and nothing cached locally") from e
        log.warning("share unavailable or invalid, using cached generation %s: %s", gen_id, problem)
    local = cache / "generations" / gen_id
    manifest = json.loads((local / "MANIFEST.json").read_text(encoding="utf-8"))
    check_compatible(manifest)
    models = {name: cache / "models" / digest / name for name, (_, digest) in manifest["models"].items()}
    return Generation(gen_id, local, manifest, Catalog(local / "catalog", readonly=True), bool(problem), problem,
                      models, {**manifest["roots"], **(roots or {})}, publish_dir, dict(manifest["thumbnails"]["packs"]))
