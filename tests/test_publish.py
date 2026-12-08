"""Publication and read-only client tests (handoff §8, §13). Local directories stand in for the NAS share;
real SMB behaviour (rename atomicity, sharing violations) still needs the acceptance run on the target NAS."""
import hashlib
import json
import os
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

import catalog as catalog_module
import client
import embedding
import indexer
import lupa_browser
import lupa_index
import publish
from catalog import VECTOR_DIM, Catalog, CatalogError
from config import Config, Root
from tests.fakes import BLUE, GREEN, RED, WHITE, FakeImageSession, photo

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("LUPA_MODELS_DIR", ROOT / "models"))


def setup(tmp_path) -> Config:
    src = tmp_path / "photos"
    for name, rgb in [("0.png", RED), ("1.png", GREEN), ("2.png", BLUE)]:
        photo(src / name, rgb)
    models = tmp_path / "models"
    models.mkdir()
    for name in publish.MODEL_FILES:                 # stand-ins: publishing only hashes and copies them
        (models / name).write_bytes(name.encode())
    return Config(work_dir=tmp_path / "work", models_dir=models, publish_dir=tmp_path / "nas", batch_size=4,
                  workers=2, roots=(Root("family", src),))


def index(cfg) -> Catalog:
    catalog = Catalog(cfg.work_dir / "catalog", create=True)
    indexer.scan(cfg, catalog, FakeImageSession())
    return catalog


def current(cfg) -> str:
    return client.newest_generation(cfg.publish_dir)


def generations(cfg) -> set[str]:
    return {p.stem for p in (cfg.publish_dir / "generations").glob("*.json")}


def blobs_of(cfg, gen_id) -> dict:
    return publish.referenced_blobs(json.loads((cfg.publish_dir / "generations" / f"{gen_id}.json").read_text()))


def assert_only_referenced_blobs(cfg):
    referenced = set().union(*(blobs_of(cfg, gen) for gen in generations(cfg)))
    assert {p.name for p in (cfg.publish_dir / "blobs").iterdir()} == referenced


def share_files(cfg) -> dict:
    return {p.relative_to(cfg.publish_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in cfg.publish_dir.rglob("*") if p.is_file()}


def test_published_catalog_works_with_the_indexer_gone(tmp_path):
    cfg = setup(tmp_path)
    result = publish.publish(cfg, index(cfg))
    assert result["assets"] == 3 and result["new_thumbnails"] == 3
    shutil.rmtree(cfg.work_dir)                      # indexing workstation switched off

    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    assert gen.id == result["generation"] and not gen.cached_only
    rows = gen.catalog.assets.to_arrow().to_pylist()
    assert len(rows) == 3
    for row in rows:
        assert gen.resolve(row["root_id"], row["rel_path"]).is_file()
        assert gen.thumbnail(row["thumb"])[8:12] == b"WEBP"
    assert all(path.is_file() for path in gen.models.values())
    assert gen.catalog.search(np.eye(VECTOR_DIM, dtype=np.float32)[0])[0]["rel_path"] == "0.png"   # fake vectors: dim 0 = red

    elsewhere = shutil.copytree(cfg.roots[0].path, tmp_path / "mounted-elsewhere")   # another laptop's mapping
    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache", roots={"family": str(elsewhere)})
    assert gen.resolve("family", "0.png") == elsewhere / "0.png"


def test_share_offline_serves_the_last_good_generation(tmp_path):
    cfg = setup(tmp_path)
    publish.publish(cfg, index(cfg))
    first = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    os.replace(cfg.publish_dir, tmp_path / "nas-offline")
    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    assert gen.cached_only and gen.id == first.id and gen.catalog.assets.count_rows() == 3
    with pytest.raises(client.ClientError, match="nothing cached"):
        client.open_catalog(cfg.publish_dir, tmp_path / "empty-cache")


def test_generation_ids_stay_ordered_and_rollback_is_deleting_the_newest(tmp_path):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    ids = [publish.publish(cfg, catalog)["generation"] for _ in range(3)]    # same second: still strictly ordered
    assert ids == sorted(ids) and len(set(ids)) == 3 and current(cfg) == ids[-1]
    (cfg.publish_dir / "generations" / f"{ids[-1]}.json").unlink()
    assert client.open_catalog(cfg.publish_dir, tmp_path / "cache").id == ids[-2]


def test_corrupt_generation_falls_back_to_the_previous_one(tmp_path):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    first = publish.publish(cfg, catalog)["generation"]
    client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    photo(cfg.roots[0].path / "3.png", WHITE)
    indexer.scan(cfg, catalog, FakeImageSession())
    second = publish.publish(cfg, catalog)["generation"]
    old, new = (set(blobs_of(cfg, gen)) for gen in (first, second))
    with open(cfg.publish_dir / "blobs" / sorted(new - old)[0], "ab") as f:   # bit rot or tampering on the share
        f.write(b"x")
    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    assert gen.cached_only and gen.id == first and "checksum" in gen.problem


def test_failed_publish_keeps_the_previous_generation(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    first = publish.publish(cfg, catalog)["generation"]

    def fail(*args):
        raise publish.PublishError("simulated failure after upload")
    monkeypatch.setattr(publish, "validate_generation", fail)
    with pytest.raises(publish.PublishError):
        publish.publish(cfg, catalog)
    assert current(cfg) == first
    assert client.open_catalog(cfg.publish_dir, tmp_path / "cache").id == first
    monkeypatch.undo()
    publish.publish(cfg, catalog, keep=1, grace=timedelta(0))
    assert_only_referenced_blobs(cfg)


def test_old_generations_are_collected_after_the_grace_period(tmp_path):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    kept = [publish.publish(cfg, catalog)["generation"] for _ in range(2)]
    assert generations(cfg) == set(kept), "inside grace: all kept"
    last = [publish.publish(cfg, catalog, keep=2, grace=timedelta(0))["generation"] for _ in range(3)][-1]
    left = generations(cfg)
    assert left == {last, *sorted(left)[-2:]} and len(left) == 2     # the newest 2


def test_share_is_append_only_and_thumbnail_packs_are_compacted(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    publish.publish(cfg, catalog)
    before = share_files(cfg)
    photo(cfg.roots[0].path / "3.png", WHITE)
    indexer.scan(cfg, catalog, FakeImageSession())
    result = publish.publish(cfg, catalog)
    after = share_files(cfg)
    assert not {k for k in before if after.get(k) != before[k]}, "backup-friendly: no existing file rewritten"
    assert result["new_thumbnails"] == 1 and result["thumbnail_packs"] == 2

    monkeypatch.setattr(publish, "SMALL_PACKS", 2)   # two small packs on the share: merged with the new one
    photo(cfg.roots[0].path / "4.png", (10, 200, 30))
    indexer.scan(cfg, catalog, FakeImageSession())
    result = publish.publish(cfg, catalog)
    assert result["thumbnail_packs"] == 1 and result["new_thumbnails"] == 5

    for name in ["0.png", "1.png", "2.png"]:         # 3 of 5 thumbnails dead: the pack is rewritten
        (cfg.roots[0].path / name).unlink()
    indexer.scan(cfg, catalog, FakeImageSession())
    result = publish.publish(cfg, catalog, keep=1, grace=timedelta(0))
    assert result["thumbnail_packs"] == 1 and result["new_thumbnails"] == 2
    assert_only_referenced_blobs(cfg)
    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    assert all(gen.thumbnail(row["thumb"])[8:12] == b"WEBP" for row in gen.catalog.assets.to_arrow().to_pylist())


def test_reader_stays_pinned_while_a_new_generation_is_published(tmp_path):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    publish.publish(cfg, catalog)
    reader = client.open_catalog(cfg.publish_dir, tmp_path / "cache-a")
    photo(cfg.roots[0].path / "3.png", WHITE)
    indexer.scan(cfg, catalog, FakeImageSession())
    publish.publish(cfg, catalog)
    assert reader.catalog.assets.count_rows() == 3
    assert client.open_catalog(cfg.publish_dir, tmp_path / "cache-b").catalog.assets.count_rows() == 4


def test_incompatible_catalog_is_refused(tmp_path, monkeypatch):
    cfg = setup(tmp_path)
    publish.publish(cfg, index(cfg))
    monkeypatch.setattr(embedding, "RECIPE_ID", "another-recipe")
    with pytest.raises(client.ClientError, match="recipe"):
        client.open_catalog(cfg.publish_dir, tmp_path / "cache")


def test_unsafe_paths_from_the_share_are_rejected(tmp_path):
    for bad in ["../x.jpg", "/etc/passwd", "C:/Windows/x", "a\\..\\b", ""]:
        with pytest.raises(client.IntegrityError):
            client.safe_relpath(bad)
    gen_id = "20260101T000000Z-abcdef"
    manifest = {"format": catalog_module.PUBLISH_FORMAT, "min_client": publish.MIN_CLIENT, "generation": gen_id,
                "schema_version": catalog_module.SCHEMA_VERSION, "recipe_id": embedding.RECIPE_ID,
                "vector_dim": catalog_module.VECTOR_DIM, "files": {"catalog/x": [1, "../../../etc/passwd"]},
                "models": {}, "thumbnails": {"packs": {}}}
    (tmp_path / "nas" / "generations").mkdir(parents=True)
    (tmp_path / "nas" / "generations" / f"{gen_id}.json").write_text(json.dumps(manifest))
    with pytest.raises(client.ClientError, match="malformed blob digest"):
        client.open_catalog(tmp_path / "nas", tmp_path / "cache")


def test_schema_v1_catalog_is_migrated_and_thumbnails_backfilled(tmp_path):
    cfg = setup(tmp_path)
    catalog = index(cfg)
    catalog.assets.drop_columns(["thumb", "place_city", "place_region", "place_cc"])   # a schema v1 catalog
    catalog.people.drop_columns(["cover"])
    catalog.manifest["schema_version"] = 1
    (catalog.path / "catalog.json").write_text(json.dumps(catalog.manifest))
    with pytest.raises(CatalogError):
        Catalog(catalog.path, readonly=True)          # clients never migrate
    migrated = Catalog(catalog.path)
    assert migrated.manifest["schema_version"] == catalog_module.SCHEMA_VERSION
    session = FakeImageSession()
    assert indexer.scan(cfg, migrated, session)["counts"] == {"thumbnails": 3, "derived": 3} and session.encoded == 0


def test_browser_settings_file(tmp_path):
    settings = tmp_path / "browser.toml"
    settings.write_text("version = 1\npublish_dir = 'X:/PhotoSearch'\n[roots]\nfamily = '/mnt/photos'\n")
    assert client.load_settings(settings) == client.Settings(Path("X:/PhotoSearch"), None, {"family": "/mnt/photos"})
    settings.write_text("publishdir = 'typo'\n")
    with pytest.raises(client.ClientError, match="unknown key"):
        client.load_settings(settings)


@pytest.mark.skipif(not (MODELS / embedding.TEXT_ENCODER).exists(), reason=f"no models in {MODELS}")
def test_end_to_end_scan_publish_then_search_from_the_share(tmp_path, capsys, monkeypatch):
    photos = ROOT / "tests/fixtures/reference"
    cfg = tmp_path / "indexer.toml"
    cfg.write_text(f"version = 1\n[catalog]\nwork_dir = 'work'\npublish_dir = 'nas'\n[models]\ndir = '{MODELS}'\n"
                   f"[[roots]]\nid = 'fixtures'\npath = '{photos}'\n")
    assert lupa_index.main(["scan", "--config", str(cfg), "--publish"]) == lupa_index.EXIT_OK
    shutil.rmtree(tmp_path / "work")                 # the indexer is gone; only the share remains
    capsys.readouterr()
    args = ["--publish-dir", str(tmp_path / "nas"), "--cache-dir", str(tmp_path / "cache")]
    assert lupa_browser.main(["search", *args, "a cat", "-n", "3"]) == lupa_browser.EXIT_OK
    assert capsys.readouterr().out.splitlines()[0].endswith("chelsea.jpg")
    assert lupa_browser.main(["status", *args]) == lupa_browser.EXIT_OK

    opened, queries = [], iter(["a cat", "a rocket launch", ""])               # interactive mode + contact sheet
    monkeypatch.setattr(lupa_browser.webbrowser, "open", opened.append)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(queries))
    capsys.readouterr()
    assert lupa_browser.main(["search", *args, "-n", "2", "--html", str(tmp_path / "r.html")]) == lupa_browser.EXIT_OK
    assert len(capsys.readouterr().out.splitlines()) == 4 and len(opened) == 2
    assert (tmp_path / "r.html").read_text(encoding="utf-8").count("data:image/webp;base64,") == 2
