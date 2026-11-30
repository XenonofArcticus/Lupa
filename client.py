"""Read-only catalog client (no Qt). Never writes to the share.

Locating the catalog: explicit publish dir, else the per-user browser.toml, else by walking up from the running
program (an app launched from the share finds the share's CURRENT.json). The current generation is copied into a
per-user local cache with every byte checksum-verified, together with the model files it was built with; the last
verified generation keeps working when the share is unreachable or what it publishes is invalid or incompatible.
"""
import hashlib
import json
import logging
import os
import shutil
import sys
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import embedding
from catalog import GENERATION_ID, PUBLISH_FORMAT, SCHEMA_VERSION, VECTOR_DIM, Catalog

log = logging.getLogger("lupa.client")
PROTOCOL = 1                      # compared with a manifest's min_client
KEEP_CACHED = 2
SETTINGS_KEYS = {"version", "publish_dir", "cache_dir", "roots"}


class ClientError(RuntimeError):
    pass


class IntegrityError(ClientError):
    pass


class IncompatibleCatalog(ClientError):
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


def load_settings(path: Path | None = None) -> Settings:
    """browser.toml (all keys optional): version = 1, publish_dir, cache_dir, [roots] id = 'path'."""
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
                    Path(raw["cache_dir"]) if "cache_dir" in raw else None, dict(raw.get("roots", {})))


def find_publish_dir(start: Path, levels: int = 5) -> Path | None:
    """The share root above a program launched from it (e.g. <share>/app/win-x64/lupa-browser.exe)."""
    for directory in [start, *start.parents][:levels]:
        if (directory / "CURRENT.json").is_file():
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

    def resolve(self, root_id: str, rel_path: str) -> Path:
        """Where the original photo is on this machine (read-only use)."""
        if not self.roots.get(root_id):
            raise ClientError(f"no path known for root {root_id!r} (add it under [roots] in browser.toml)")
        return Path(self.roots[root_id]).joinpath(*safe_relpath(rel_path).parts)

    def thumbnail(self, key: str) -> Path | None:
        if not key or self.publish_dir is None:
            return None
        return self.publish_dir.joinpath(self.manifest["thumbnails"]["dir"], *safe_relpath(key).parts)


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


def _sync(publish_dir: Path, cache: Path) -> str:
    pointer = json.loads((publish_dir / "CURRENT.json").read_text(encoding="utf-8"))
    if pointer.get("format", 0) > PUBLISH_FORMAT:
        raise IncompatibleCatalog("CURRENT.json written by a newer Lupa; update this client")
    gen_id = pointer["generation"]
    if not isinstance(gen_id, str) or not GENERATION_ID.fullmatch(gen_id):
        raise IntegrityError(f"malformed generation id {gen_id!r}")
    local = cache / "generations" / gen_id
    if (local / ".complete").is_file():
        manifest = json.loads((local / "MANIFEST.json").read_text(encoding="utf-8"))
    else:
        remote = publish_dir / "generations" / gen_id
        manifest_bytes = (remote / "MANIFEST.json").read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != pointer["manifest_sha256"]:
            raise IntegrityError("MANIFEST.json does not match CURRENT.json")
        manifest = json.loads(manifest_bytes)
        check_compatible(manifest)
        staging = cache / "staging" / f"{gen_id}-{uuid.uuid4().hex[:8]}"
        try:
            for rel, (size, digest) in manifest["files"].items():
                parts = safe_relpath(rel).parts
                _fetch(remote.joinpath(*parts), staging.joinpath(*parts), size, digest)
            (staging / "MANIFEST.json").write_bytes(manifest_bytes)
            (staging / ".complete").write_text(pointer["published_at"], encoding="utf-8")
            shutil.rmtree(local, ignore_errors=True)  # an earlier interrupted, never-activated copy
            local.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, local)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    check_compatible(manifest)
    for name, digest in manifest["models"].items():
        dst = cache / "models" / digest / safe_relpath(name).name
        if not dst.is_file():
            _fetch(publish_dir / "models" / digest / dst.name, dst, None, digest)
    (cache / "LAST_GOOD").write_text(gen_id, encoding="utf-8")
    _prune(cache, gen_id)
    return gen_id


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
    models = {name: cache / "models" / digest / name for name, digest in manifest["models"].items()}
    return Generation(gen_id, local, manifest, Catalog(local / "catalog", readonly=True), bool(problem), problem,
                      models, {**manifest["roots"], **(roots or {})}, publish_dir)
