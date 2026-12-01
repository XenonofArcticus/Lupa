"""Indexer configuration: versioned TOML, strict keys (see indexer.example.toml, docs/INDEXER.md).
Relative paths resolve against the config file's directory."""
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePath

CONFIG_VERSION = 1
ROOT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
# NAS/OS housekeeping that must never be indexed (Synology @eaDir holds thumbnails of every photo)
DEFAULT_EXCLUDES = (".*", "@eaDir", "#recycle", "#snapshot", "$RECYCLE.BIN", "System Volume Information")
KEYS = {"": {"version", "catalog", "models", "index", "roots"}, "catalog": {"work_dir", "publish_dir", "people_edits"},
        "models": {"dir", "providers"},
        "index": {"batch_size", "workers", "exclude", "index_paired_raw", "faces", "ocr"},
        "roots": {"id", "path", "share_path"}}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Root:
    id: str
    path: Path
    share_path: str = ""          # how clients reach this root (published as a hint); default: str(path)

    @property
    def client_path(self) -> str:
        return self.share_path or str(self.path)


@dataclass(frozen=True)
class Config:
    work_dir: Path
    models_dir: Path
    roots: tuple[Root, ...]
    publish_dir: Path | None = None
    providers: tuple[str, ...] = ()
    batch_size: int = 16
    workers: int = 4
    exclude: tuple[str, ...] = DEFAULT_EXCLUDES
    index_paired_raw: bool = False   # False: skip a RAW whose same-named JPEG/HEIC sibling is indexed (one photo)
    faces: bool = True               # detect, embed and group faces (needs models/buffalo_sc)
    ocr: bool = False                # recognise text in photos (needs rapidocr_onnxruntime; ~0.5 s per photo, CPU)
    people_edits: Path | None = None # where the browser drops people edit files; default work_dir/people-edits

    @property
    def edits_dir(self) -> Path:
        return self.people_edits or self.work_dir / "people-edits"


def _check(table, section):
    if not isinstance(table, dict):
        raise ConfigError(f"[{section}] must be a table")
    if unknown := set(table) - KEYS[section]:
        raise ConfigError(f"unknown key(s) in [{section or 'top level'}]: {', '.join(sorted(unknown))}")
    return table


def _lexical(path: Path) -> PurePath:
    """Normalised for overlap comparison without touching the filesystem (roots may be offline)."""
    return PurePath(os.path.normcase(os.path.abspath(path)))


def overlapping(roots) -> list[tuple[str, str]]:
    found = []
    for i, a in enumerate(roots):
        for b in roots[i + 1:]:
            pa, pb = _lexical(a.path), _lexical(b.path)
            if pa == pb or pa in pb.parents or pb in pa.parents:
                found.append((a.id, b.id))
    return found


def load(path) -> Config:
    path = Path(path)
    try:
        raw = _check(tomllib.loads(path.read_text(encoding="utf-8")), "")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from e
    if raw.get("version") != CONFIG_VERSION:
        raise ConfigError(f"{path}: version must be {CONFIG_VERSION}")
    base = path.resolve().parent
    resolve = lambda value: base / Path(value).expanduser()  # noqa: E731 - absolute values win over base

    catalog = _check(raw.get("catalog", {}), "catalog")
    models = _check(raw.get("models", {}), "models")
    index = _check(raw.get("index", {}), "index")
    if "work_dir" not in catalog:
        raise ConfigError("[catalog] work_dir is required")

    roots = []
    for entry in raw.get("roots", []):
        _check(entry, "roots")
        root_id, root_path = entry.get("id", ""), entry.get("path", "")
        if not ROOT_ID.fullmatch(root_id):
            raise ConfigError(f"root id {root_id!r}: use 1-64 of a-z 0-9 . _ - (it is stored in the catalog)")
        if not root_path:
            raise ConfigError(f"root {root_id!r} has no path")
        if any(r.id == root_id for r in roots):
            raise ConfigError(f"duplicate root id {root_id!r}")
        roots.append(Root(root_id, resolve(root_path), str(entry.get("share_path", ""))))
    if not roots:
        raise ConfigError("at least one [[roots]] entry is required")
    # The catalog stays in its own directories: never inside a photo root (or it would index itself, and the
    # source tree would fill with index files), never containing one.
    dirs = [Root(f"[catalog] {key}", resolve(catalog[key])) for key in ("work_dir", "publish_dir", "people_edits")
            if key in catalog]
    if pairs := overlapping(roots + dirs):
        raise ConfigError("overlapping roots/catalog directories: " + ", ".join(f"{a} / {b}" for a, b in pairs))

    for key in ("faces", "ocr", "index_paired_raw"):
        if key in index and not isinstance(index[key], bool):
            raise ConfigError(f"[index] {key} must be true or false")
    for key in ("batch_size", "workers"):
        if key in index and not (isinstance(index[key], int) and index[key] > 0):
            raise ConfigError(f"[index] {key} must be a positive integer")
    return Config(
        work_dir=resolve(catalog["work_dir"]),
        publish_dir=resolve(catalog["publish_dir"]) if "publish_dir" in catalog else None,
        models_dir=resolve(models.get("dir", Path(__file__).resolve().parent / "models")),
        providers=tuple(models.get("providers", ())),
        batch_size=index.get("batch_size", 16),
        workers=index.get("workers", 4),
        exclude=DEFAULT_EXCLUDES + tuple(index.get("exclude", ())),
        index_paired_raw=index.get("index_paired_raw", False),
        faces=index.get("faces", True),
        ocr=index.get("ocr", False),
        people_edits=resolve(catalog["people_edits"]) if "people_edits" in catalog else None,
        roots=tuple(roots),
    )
