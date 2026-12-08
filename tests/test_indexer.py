"""Headless indexer tests (handoff §13). Fake encoder unless noted; temporary roots only."""
import dataclasses
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
import embedding
import indexer
import lupa_index
from catalog import Catalog
from config import Config, Root
from tests.fakes import BLUE, GREEN, RED, WHITE, FakeImageSession, photo

MODELS = Path(os.environ.get("LUPA_MODELS_DIR", Path(__file__).resolve().parents[1] / "models"))
RAW_SAMPLES = os.environ.get("LUPA_RAW_SAMPLES", "")


def make_cfg(tmp_path, roots: dict, batch_size=2) -> Config:
    return Config(work_dir=tmp_path / "work", models_dir=MODELS, batch_size=batch_size, workers=2,
                  roots=tuple(Root(k, Path(v)) for k, v in roots.items()))


def run(cfg, **opts):
    session = FakeImageSession()
    catalog = Catalog(cfg.work_dir / "catalog", create=True)
    return indexer.scan(cfg, catalog, session, indexer.Options(**opts)), catalog, session


def assets(catalog) -> dict:
    return {row["rel_path"]: row for row in catalog.assets.to_arrow().to_pylist()}


def color(row) -> int:
    return int(np.argmax(row["vector"][:3]))                 # 0 red, 1 green, 2 blue


def test_fresh_scan_then_rerun_reuses_everything(tmp_path):
    src = tmp_path / "photos"
    photo(src / "a.png", RED), photo(src / "sub/b.png", GREEN), photo(src / "sub/c.jpg", BLUE)
    (src / "sub/broken.jpg").write_bytes(b"not a jpeg")
    (src / "clip.mp4").write_bytes(b"video")
    photo(src / "@eaDir/SYNOPHOTO_THUMB_XL.jpg", WHITE)      # NAS housekeeping: excluded
    cfg = make_cfg(tmp_path, {"family": src})

    summary, catalog, _ = run(cfg)
    assert summary["counts"] == {"new": 3, "failed": 1}
    assert summary["ignored_extensions"] == {".mp4": 1}
    rows = assets(catalog)
    assert [color(rows[p]) for p in ("a.png", "sub/b.png", "sub/c.jpg")] == [0, 1, 2]
    assert catalog.errors.to_arrow().to_pylist()[0]["rel_path"] == "sub/broken.jpg"
    assert Image.open(cfg.work_dir / "thumbnails" / rows["a.png"]["thumb"]).size == (64, 48), "never upscaled"
    ids = {p: r["asset_id"] for p, r in rows.items()}

    summary, catalog, session = run(cfg)
    assert session.encoded == 0, "unchanged files must not be re-embedded"
    assert summary["counts"] == {"unchanged": 3, "failed": 1}
    assert {p: r["asset_id"] for p, r in assets(catalog).items()} == ids

    run(cfg)                                                  # third failed attempt
    summary, _, _ = run(cfg)
    assert summary["counts"] == {"unchanged": 3, "skipped_failing": 1}


def test_changes_moves_deletions_and_duplicates(tmp_path):
    src = tmp_path / "photos"
    for name, rgb in [("keep.png", RED), ("edit.png", GREEN), ("move.png", BLUE), ("gone.png", WHITE)]:
        photo(src / name, rgb)
    cfg = make_cfg(tmp_path, {"family": src})
    _, catalog, _ = run(cfg)
    before = {p: r["asset_id"] for p, r in assets(catalog).items()}

    photo(src / "edit.png", BLUE)
    st = os.stat(src / "edit.png")
    os.utime(src / "edit.png", ns=(st.st_atime_ns, st.st_mtime_ns + 10**10))
    (src / "album").mkdir()
    os.replace(src / "move.png", src / "album/moved.png")
    (src / "gone.png").unlink()
    shutil.copy2(src / "keep.png", src / "keep copy.png")   # identical content at a new path
    summary, catalog, session = run(cfg)

    rows = assets(catalog)
    assert set(rows) == {"keep.png", "edit.png", "album/moved.png", "keep copy.png"}
    assert rows["edit.png"]["asset_id"] == before["edit.png"] and color(rows["edit.png"]) == 2
    assert rows["album/moved.png"]["asset_id"] == before["move.png"]
    assert rows["keep copy.png"]["asset_id"] != before["keep.png"]
    assert rows["keep copy.png"]["content_hash"] == rows["keep.png"]["content_hash"]
    assert session.encoded == 2, "only the edited file and the new copy are embedded; the move reuses its vector"
    assert summary["counts"] == {"unchanged": 1, "changed": 1, "new": 1, "moved": 1, "removed": 1}


def test_touched_file_is_not_re_embedded(tmp_path):
    src = tmp_path / "photos"
    path = photo(src / "a.png", RED)
    cfg = make_cfg(tmp_path, {"family": src})
    run(cfg)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**10))
    summary, catalog, session = run(cfg)
    assert summary["counts"] == {"touched": 1} and session.encoded == 0
    assert assets(catalog)["a.png"]["mtime_ns"] == st.st_mtime_ns + 10**10


def test_recipe_change_re_embeds_but_keeps_identity(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    photo(src / "a.png", RED), photo(src / "b.png", GREEN)
    cfg = make_cfg(tmp_path, {"family": src})
    _, catalog, _ = run(cfg)
    ids = {p: r["asset_id"] for p, r in assets(catalog).items()}
    monkeypatch.setattr(embedding, "RECIPE_ID", "test-recipe-v2")
    summary, catalog, session = run(cfg)
    assert summary["counts"] == {"recipe": 2} and session.encoded == 2
    assert {p: (r["asset_id"], r["vector_recipe"]) for p, r in assets(catalog).items()} == \
        {p: (i, "test-recipe-v2") for p, i in ids.items()}


def test_unavailable_root_removes_nothing(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    photo(a / "1.png", RED), photo(b / "2.png", GREEN)
    cfg = make_cfg(tmp_path, {"a": a, "b": b})
    run(cfg)
    os.replace(b, tmp_path / "b-offline")
    summary, catalog, _ = run(cfg)
    assert summary["roots"]["b"]["status"] == "unavailable"
    assert set(assets(catalog)) == {"1.png", "2.png"}


def test_losing_a_decoder_does_not_remove_assets(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    photo(src / "a.webp", RED), photo(src / "b.png", GREEN)
    cfg = make_cfg(tmp_path, {"family": src})
    run(cfg)
    monkeypatch.setattr(indexer, "IMAGE_EXTS", indexer.IMAGE_EXTS - {".webp"})   # e.g. a plugin went missing
    summary, catalog, _ = run(cfg)
    assert set(assets(catalog)) == {"a.webp", "b.png"} and summary["ignored_extensions"] == {".webp": 1}


def test_partial_scan_removes_nothing(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    photo(src / "1.png", RED), photo(src / "locked/2.png", GREEN)
    cfg = make_cfg(tmp_path, {"family": src})
    run(cfg)
    (src / "1.png").unlink()
    real_scandir = os.scandir

    def scandir(path):
        if Path(path).name == "locked":
            raise PermissionError("access denied")
        return real_scandir(path)
    monkeypatch.setattr(os, "scandir", scandir)
    summary, catalog, _ = run(cfg)
    assert summary["roots"]["family"]["status"] == "partial"
    assert set(assets(catalog)) == {"1.png", "locked/2.png"}, "a partial scan must not reconcile removals"


def test_mass_removal_is_refused_unless_allowed(tmp_path):
    src = tmp_path / "photos"
    for i in range(30):
        photo(src / f"{i:02}.png", RED)                       # identical content: 30 distinct assets
    cfg = make_cfg(tmp_path, {"family": src}, batch_size=16)
    run(cfg)
    for i in range(25):
        (src / f"{i:02}.png").unlink()
    summary, catalog, _ = run(cfg)
    assert summary["roots"]["family"]["status"] == "mass-removal-refused" and catalog.assets.count_rows() == 30
    summary, catalog, _ = run(cfg, allow_mass_removal=True)
    assert summary["roots"]["family"]["status"] == "ok" and catalog.assets.count_rows() == 5


def test_metadata_provenance(tmp_path):
    src = tmp_path / "photos"
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "Canon", "EOS R5", 6
    exif.get_ifd(0x8769).update({0x9003: "2018:06:01 14:03:22", 0x9011: "+02:00"})
    exif.get_ifd(0x8825).update({1: "N", 2: (40.0, 26.0, 46.0), 3: "W", 4: (79.0, 58.0, 56.0)})
    photo(src / "camera.jpg", RED, exif=exif)
    bad = Image.Exif()
    bad.get_ifd(0x8769)[0x9003] = "0000:00:00 00:00:00"
    photo(src / "bad_date.jpg", RED, exif=bad)
    photo(src / "takeout.png", GREEN)
    (src / "takeout.png.json").write_text(json.dumps({
        "title": "takeout.png", "photoTakenTime": {"timestamp": "1528000000"},
        "geoData": {"latitude": 48.8584, "longitude": 2.2945}}))
    photo(src / "ambiguous.png", BLUE)
    (src / "ambiguous.png.json").write_text("{}")
    (src / "ambiguous.png.supplemental-metadata.json").write_text("{}")
    _, catalog, _ = run(make_cfg(tmp_path, {"family": src}))

    rows = assets(catalog)
    cam = rows["camera.jpg"]
    assert (cam["taken_at"], cam["taken_at_source"]) == ("2018-06-01T14:03:22+02:00", "exif")
    assert (cam["width"], cam["height"], cam["orientation"]) == (48, 64, 6)
    assert Image.open(tmp_path / "work/thumbnails" / cam["thumb"]).size == (48, 64), "thumbnail displayed upright"
    assert (cam["camera_make"], cam["camera_model"]) == ("Canon", "EOS R5")
    assert (cam["gps_lat"], cam["gps_lon"]) == (pytest.approx(40.446111), pytest.approx(-79.982222))
    assert rows["bad_date.jpg"]["taken_at_source"] == "mtime" and rows["bad_date.jpg"]["taken_at"].endswith("Z")
    takeout = rows["takeout.png"]
    assert (takeout["taken_at"], takeout["taken_at_source"]) == ("2018-06-03T04:26:40Z", "takeout")
    assert (takeout["gps_lat"], takeout["gps_source"]) == (pytest.approx(48.8584), "takeout")
    assert rows["ambiguous.png"]["taken_at_source"] == "mtime", "two candidate sidecars: attach neither"


@pytest.mark.skipif(not indexer.RAW_EXTS, reason="rawpy not installed")
def test_raw_jpeg_pair_is_one_photo(tmp_path):
    src = tmp_path / "photos"
    photo(src / "IMG_1.JPG", RED)
    (src / "IMG_1.CR2").write_bytes(b"stand-in raw")
    summary, catalog, _ = run(make_cfg(tmp_path, {"family": src}))
    assert set(assets(catalog)) == {"IMG_1.JPG"}
    assert summary["ignored_extensions"] == {"<raw with jpeg/heic sibling>": 1}
    summary, _, _ = run(dataclasses.replace(make_cfg(tmp_path, {"family": src}), index_paired_raw=True))
    assert summary["counts"] == {"unchanged": 1, "failed": 1}, "now attempted (and the stand-in is no real RAW)"


@pytest.mark.skipif(not indexer.RAW_EXTS, reason="rawpy not installed")
def test_misnamed_and_truncated_photos_index(tmp_path):
    """Real archives hold JPEGs under RAW names (phone .DNG) and JPEGs cut short by a few bytes: both index."""
    src = tmp_path / "photos"
    data = photo(src / "a.jpg", RED).read_bytes()
    (src / "phone.DNG").write_bytes(data)
    (src / "cut.jpg").write_bytes(data[:-20])
    summary, catalog, _ = run(make_cfg(tmp_path, {"family": src}))
    assert "failed" not in summary["counts"] and set(assets(catalog)) == {"a.jpg", "phone.DNG", "cut.jpg"}


@pytest.mark.skipif(not (RAW_SAMPLES and indexer.RAW_EXTS), reason="set LUPA_RAW_SAMPLES to a folder of camera RAWs")
def test_raw_samples(tmp_path):
    """Real RAWs (e.g. CC0 samples from raw.pixls.us): every file indexes with EXIF time, camera and an upright
    thumbnail from its embedded preview."""
    cfg = make_cfg(tmp_path, {"raw": RAW_SAMPLES}, batch_size=4)
    summary, catalog, _ = run(cfg)
    rows = assets(catalog)
    assert rows and "failed" not in summary["counts"]
    for name, row in rows.items():
        assert (row["taken_at_source"], bool(row["camera_model"]), bool(row["thumb"])) == ("exif", True, True), name
        thumb = Image.open(cfg.work_dir / "thumbnails" / row["thumb"])
        assert (thumb.width >= thumb.height) == (row["width"] >= row["height"]), f"{name} thumbnail orientation"


def test_dry_run_changes_nothing(tmp_path):
    photo(tmp_path / "photos/a.png", RED)
    cfg = make_cfg(tmp_path, {"family": tmp_path / "photos"})
    summary = indexer.scan(cfg, None, None, indexer.Options(dry_run=True))
    assert summary["counts"] == {"would_new": 1} and not cfg.work_dir.exists()


def test_case_collisions():
    assert indexer.case_collisions(["IMG.jpg", "img.JPG", "other.jpg"]) == {"IMG.jpg", "img.JPG"}


def test_lock_is_exclusive_and_released(tmp_path):
    lock = tmp_path / "indexer.lock"
    with indexer.exclusive_lock(lock):
        with pytest.raises(indexer.Locked):
            with indexer.exclusive_lock(lock):
                pass
    with indexer.exclusive_lock(lock):
        pass


def write(tmp_path, text) -> Path:
    path = tmp_path / "indexer.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_validation(tmp_path):
    ok = 'version = 1\n[catalog]\nwork_dir = "work"\n[[roots]]\nid = "a"\npath = "photos"\n'
    cfg = config.load(write(tmp_path, ok))
    assert cfg.work_dir == (tmp_path / "work").resolve() and cfg.roots[0].path == (tmp_path / "photos").resolve()
    for text, message in [
        (ok + '[[roots]]\nid = "b"\npath = "photos/2019"\n', "overlapping"),
        (ok.replace('work_dir = "work"', 'work_dir = "photos/.lupa"'), "overlapping"),
        (ok.replace('work_dir = "work"', 'work_dir = "work"\npublish_dir = "photos/index"'), "overlapping"),
        (ok + '[[roots]]\nid = "a"\npath = "other"\n', "duplicate"),
        (ok.replace('id = "a"', 'id = "A B"'), "root id"),
        (ok + '[index]\nbatchsize = 4\n', "unknown key"),
        (ok.replace("version = 1", "version = 2"), "version"),
    ]:
        with pytest.raises(config.ConfigError, match=message):
            config.load(write(tmp_path, text))
    assert lupa_index.main(["verify", "--config", str(tmp_path / "missing.toml")]) == lupa_index.EXIT_USAGE
    example = config.load(Path(__file__).resolve().parents[1] / "indexer.example.toml")
    assert [r.id for r in example.roots] == ["family", "google-exports"]


@pytest.mark.skipif(not (MODELS / embedding.IMAGE_ENCODER).exists(), reason=f"no models in {MODELS}")
def test_cli_end_to_end_with_real_models(tmp_path, capsys):
    photos = Path(__file__).resolve().parent / "fixtures/reference"
    cfg = write(tmp_path, f"version = 1\n[catalog]\nwork_dir = 'work'\n[models]\ndir = '{MODELS}'\n"
                          f"[[roots]]\nid = 'fixtures'\npath = '{photos}'\n")
    assert lupa_index.main(["scan", "--config", str(cfg)]) == lupa_index.EXIT_OK
    assert json.loads(capsys.readouterr().out)["counts"] == {"new": 8, "faces_found": 2}   # astronaut, camera
    assert lupa_index.main(["verify", "--config", str(cfg)]) == lupa_index.EXIT_OK
    capsys.readouterr()
    assert lupa_index.main(["search", "--config", str(cfg), "a cat", "-n", "3"]) == lupa_index.EXIT_OK
    assert capsys.readouterr().out.splitlines()[0].endswith("chelsea.jpg")
    assert list((tmp_path / "work/logs").glob("scan-*.json")), "scan summary log written"
