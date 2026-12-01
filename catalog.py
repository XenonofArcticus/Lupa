"""Catalog schema v1: an embedded LanceDB directory plus catalog.json. Shared by the indexer and read-only clients.

assets       one row per successfully indexed file. Identity is a random asset_id (never the path or hash);
             location is root_id + rel_path ('/'-separated, original spelling). Vector and recipe live in the same
             row so date/folder/recipe prefilters apply directly to vector search (LanceDB has no joins).
scan_errors  one row per failing path, keyed "root_id:rel_path", with attempt count for the retry policy.

Schema history: v1 initial; v2 adds assets.thumb (content-addressed thumbnail key, "" when none). Writable opens
migrate older catalogs in place; read-only opens (clients) require the exact version.
"""
import hashlib
import json
import os
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

import embedding

SCHEMA_VERSION = 2
VECTOR_DIM = 768
MANIFEST = "catalog.json"
ASSETS = pa.schema([
    ("asset_id", pa.string()), ("root_id", pa.string()), ("rel_path", pa.string()), ("filename", pa.string()),
    ("size", pa.int64()), ("mtime_ns", pa.int64()), ("content_hash", pa.string()),
    ("media_type", pa.string()), ("width", pa.int32()), ("height", pa.int32()), ("orientation", pa.int32()),
    ("taken_at", pa.string()), ("taken_at_source", pa.string()),
    ("gps_lat", pa.float64()), ("gps_lon", pa.float64()), ("gps_source", pa.string()),
    ("camera_make", pa.string()), ("camera_model", pa.string()), ("meta_json", pa.string()),
    ("vector", pa.list_(pa.float32(), VECTOR_DIM)), ("vector_recipe", pa.string()), ("indexed_at", pa.string()),
    pa.field("thumb", pa.string(), nullable=False),          # v2; last, so migrated and new tables match
])
MIGRATIONS = {1: lambda catalog: catalog.assets.add_columns({"thumb": "''"})}   # from version -> next version
ERRORS = pa.schema([
    ("key", pa.string()), ("root_id", pa.string()), ("rel_path", pa.string()), ("size", pa.int64()),
    ("mtime_ns", pa.int64()), ("stage", pa.string()), ("error", pa.string()), ("attempts", pa.int32()),
    ("first_seen", pa.string()), ("last_seen", pa.string()),
])
RESULT_COLUMNS = ["asset_id", "root_id", "rel_path", "taken_at", "taken_at_source", "width", "height", "thumb"]


class CatalogError(RuntimeError):
    pass


@dataclass(frozen=True)
class Filters:
    """Exact filters, applied inside the query (a prefilter for vector search)."""
    date_from: str = ""                       # YYYY-MM-DD, inclusive (compared with taken_at's local date)
    date_to: str = ""                         # YYYY-MM-DD, inclusive
    root_id: str = ""
    folder: str = ""                          # folder within root_id ('a/b'); '' = the whole root
    camera: tuple[str, str] | None = None     # (camera_make, camera_model); ('', '') = unknown camera

    def where(self) -> str:
        clauses = []
        if self.date_from:
            clauses.append(f"taken_at >= {sql_str(self.date_from)}")
        if self.date_to:
            next_day = datetime.strptime(self.date_to, "%Y-%m-%d") + timedelta(days=1)
            clauses.append(f"taken_at < {sql_str(f'{next_day:%Y-%m-%d}')}")
        if self.root_id:
            clauses.append(f"root_id = {sql_str(self.root_id)}")
            if self.folder:
                clauses.append(f"starts_with(rel_path, {sql_str(self.folder.strip('/') + '/')})")
        if self.camera is not None:
            clauses.append(f"camera_make = {sql_str(self.camera[0])} AND camera_model = {sql_str(self.camera[1])}")
        return " AND ".join(clauses)


@dataclass(frozen=True)
class IndexRow:
    asset_id: str
    size: int
    mtime_ns: int
    content_hash: str
    vector_recipe: str
    thumb: str


@dataclass(frozen=True)
class ErrorRow:
    size: int
    mtime_ns: int
    attempts: int
    first_seen: str


PUBLISH_FORMAT = 2                                  # layout of the share (publish.py docstring)
FRAGMENT_ROWS = 4096                                # LanceDB data files of ~13 MB: additions leave full ones untouched
GENERATION_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def error_key(root_id: str, rel_path: str) -> str:
    return f"{root_id}:{rel_path}"          # root ids cannot contain ':'


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _all(table, columns) -> pa.Table:
    return table.search().select(columns).limit(max(table.count_rows(), 1)).to_arrow()


def _delete_in(table, column, values, chunk=500):
    values = list(values)
    for i in range(0, len(values), chunk):
        table.delete(f"{column} IN ({','.join(map(sql_str, values[i:i + chunk]))})")


class Catalog:
    def __init__(self, path, create: bool = False, readonly: bool = False):
        self.path = Path(path)
        manifest = self.path / MANIFEST
        if manifest.exists():
            self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
            version = self.manifest.get("schema_version")
            if version != SCHEMA_VERSION and (readonly or version not in MIGRATIONS):
                raise CatalogError(f"{self.path}: catalog schema {version}, this build "
                                   f"{'reads' if readonly else 'migrates'} {SCHEMA_VERSION}")
        elif create and not readonly:
            self.manifest = {"schema_version": SCHEMA_VERSION, "created_at": now_utc()}
        else:
            raise CatalogError(f"no catalog at {self.path} (run a scan first)")
        self.db = lancedb.connect(str(self.path))
        if readonly:                  # never create, migrate or touch anything
            self.assets, self.errors = self.db.open_table("assets"), self.db.open_table("scan_errors")
            return
        self.assets, self.errors = self._table("assets", ASSETS), self._table("scan_errors", ERRORS)
        for version in range(self.manifest["schema_version"], SCHEMA_VERSION):
            MIGRATIONS[version](self)
        self.write_manifest()

    def _table(self, name, schema):
        return self.db.open_table(name) if self.db.table_exists([name]) else self.db.create_table(name, schema=schema)

    def write_manifest(self, **extra):
        self.manifest.update(extra, schema_version=SCHEMA_VERSION, updated_at=now_utc(), recipe_id=embedding.RECIPE_ID,
                             vector_dim=VECTOR_DIM, assets=self.assets.count_rows(), scan_errors=self.errors.count_rows())
        tmp = self.path / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=1), encoding="utf-8")
        os.replace(tmp, self.path / MANIFEST)

    # ── indexer bookkeeping ──────────────────────────────────────────────────
    def index_rows(self) -> dict[tuple[str, str], IndexRow]:
        # ponytail: whole index in memory (~100 B/asset); stream by root if archives pass a few million files
        t = _all(self.assets, ["root_id", "rel_path", "asset_id", "size", "mtime_ns", "content_hash", "vector_recipe",
                               "thumb"])
        cols = [t[c].to_pylist() for c in t.column_names]
        return {(r, p): IndexRow(*rest) for r, p, *rest in zip(*cols)}

    def error_rows(self) -> dict[str, ErrorRow]:
        t = _all(self.errors, ["key", "size", "mtime_ns", "attempts", "first_seen"])
        cols = [t[c].to_pylist() for c in t.column_names]
        return {k: ErrorRow(*rest) for k, *rest in zip(*cols)}

    def upsert_assets(self, rows: list[dict]):
        if rows:
            self.assets.merge_insert("asset_id").when_matched_update_all().when_not_matched_insert_all() \
                .execute(pa.Table.from_pylist(rows, schema=ASSETS))

    def update_assets(self, rows: list[dict]):
        """Partial update (moves, touched files): only the columns present in the rows change."""
        if rows:
            schema = pa.schema([ASSETS.field(name) for name in rows[0]])
            self.assets.merge_insert("asset_id").when_matched_update_all().execute(pa.Table.from_pylist(rows, schema=schema))

    def delete_assets(self, asset_ids):
        _delete_in(self.assets, "asset_id", asset_ids)

    def put_errors(self, rows: list[dict]):
        if rows:
            self.errors.merge_insert("key").when_matched_update_all().when_not_matched_insert_all() \
                .execute(pa.Table.from_pylist(rows, schema=ERRORS))

    def delete_errors(self, keys):
        _delete_in(self.errors, "key", keys)

    def optimize(self, drop_history: bool = False):
        """Compact small fragments into ones of up to FRAGMENT_ROWS rows; full fragments keep their files (and their
        published blobs). drop_history (publish, under the indexer lock) keeps only the latest version, so the
        directory is a self-contained snapshot that can be copied file by file."""
        kwargs = {"cleanup_older_than": timedelta(0), "delete_unverified": True} if drop_history else {}
        kwargs["compaction_options"] = {"target_rows_per_fragment": FRAGMENT_ROWS}
        with warnings.catch_warnings():   # LanceDB warns about concurrent users; the indexer lock excludes them
            warnings.filterwarnings("ignore", message=r"optimize\(cleanup_older_than=0\)")
            self.assets.optimize(**kwargs)
            self.errors.optimize(**kwargs)

    def thumbs(self) -> set[str]:
        return {t for t in _all(self.assets, ["thumb"])["thumb"].to_pylist() if t}

    # ── queries ──────────────────────────────────────────────────────────────
    def search(self, vector: np.ndarray, limit: int = 20, filters: "Filters | None" = None) -> list[dict]:
        """Exact dot-product search over current-recipe vectors, filters applied first (never top-K-then-filter);
        score = cosine similarity. Ordered by score, ties by asset_id, so a larger limit extends the same list."""
        where = " AND ".join(filter(None, [f"vector_recipe = {sql_str(embedding.RECIPE_ID)}",
                                           (filters or Filters()).where()]))
        rows = (self.assets.search(np.asarray(vector, np.float32)).metric("dot").where(where, prefilter=True)
                .select(RESULT_COLUMNS + ["_distance"]).limit(limit).to_list())
        for row in rows:
            row["score"] = 1.0 - row.pop("_distance")
        return sorted(rows, key=lambda r: (-r["score"], r["asset_id"]))

    def browse(self, filters: "Filters | None" = None) -> pa.Table:
        """The gallery: every matching asset, newest first, ties by asset_id.
        ponytail: loads the browse columns of all matches (~150 B/asset); page through LanceDB past ~1M assets."""
        query = self.assets.search().select(RESULT_COLUMNS)
        if where := (filters or Filters()).where():
            query = query.where(where)
        table = query.limit(max(self.assets.count_rows(), 1)).to_arrow()
        return table.sort_by([("taken_at", "descending"), ("asset_id", "ascending")])

    def asset(self, asset_id: str, vector: bool = False) -> dict | None:
        columns = [f.name for f in ASSETS if vector or f.name != "vector"]
        rows = self.assets.search().where(f"asset_id = {sql_str(asset_id)}").select(columns).limit(1).to_list()
        return rows[0] if rows else None

    def facets(self) -> dict:
        """Filter choices with counts: cameras (make, model), folders (root_id, folder incl. ancestors), date range."""
        t = _all(self.assets, ["root_id", "rel_path", "camera_make", "camera_model", "taken_at"])
        folders = Counter()
        for root_id, rel_path in zip(t["root_id"].to_pylist(), t["rel_path"].to_pylist()):
            parts = rel_path.split("/")[:-1]
            folders.update((root_id, "/".join(parts[:i])) for i in range(len(parts) + 1))
        dates = [d for d in t["taken_at"].to_pylist() if d]
        return {"cameras": Counter(zip(t["camera_make"].to_pylist(), t["camera_model"].to_pylist())),
                "folders": folders, "dates": (min(dates)[:10], max(dates)[:10]) if dates else ("", "")}

    def verify(self, configured_roots) -> tuple[list[str], dict]:
        problems = []
        t = _all(self.assets, ["asset_id", "root_id", "rel_path", "vector_recipe"])
        ids, roots, paths, recipes = (t[c].to_pylist() for c in t.column_names)
        if len(set(ids)) != len(ids):
            problems.append(f"{len(ids) - len(set(ids))} duplicate asset_id(s)")
        if len(set(zip(roots, paths))) != len(ids):
            problems.append(f"{len(ids) - len(set(zip(roots, paths)))} duplicate root_id/rel_path(s)")
        if stale := sum(r != embedding.RECIPE_ID for r in recipes):
            problems.append(f"{stale} asset(s) embedded with another recipe than {embedding.RECIPE_ID} (run a scan)")
        if unknown := sorted(set(roots) - set(configured_roots)):
            problems.append(f"assets under root id(s) no longer configured: {', '.join(unknown)} (kept, not deleted)")
        if bad := [p for p in paths if p.startswith("/") or "\\" in p or ".." in p.split("/")]:
            problems.append(f"{len(bad)} malformed rel_path(s), e.g. {bad[0]!r}")
        if self.assets.schema.field("vector").type.list_size != VECTOR_DIM:
            problems.append(f"vector column is not {VECTOR_DIM}-d")
        sample = self.assets.search().select(["vector"]).limit(1000).to_arrow()["vector"].to_numpy(zero_copy_only=False)
        if len(sample) and not np.allclose(np.linalg.norm(np.stack(sample), axis=1), 1.0, atol=1e-3):
            problems.append("vectors are not L2-normalised")
        stats = {"assets": len(ids), "scan_errors": self.errors.count_rows(), "roots": dict(Counter(roots)),
                 "schema_version": SCHEMA_VERSION, "recipe_id": embedding.RECIPE_ID}
        return problems, stats
