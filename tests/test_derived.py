"""Step 5 derived data (handoff §11, §13): duplicate groups, faces and people edits, recognised text, place names.
Stand-in face and text models; the real face model is exercised by test_indexer's CLI test."""
import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import client
import faces
import indexer
import publish
from catalog import Catalog, Filters
from config import Config, Root
from tests.fakes import BLUE, GREEN, RED, WHITE, FakeFaces, FakeImageSession, photo

MODELS = Path(__file__).resolve().parents[1] / "models"


def cfg_for(tmp_path, src) -> Config:
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    for name in publish.MODEL_FILES:
        (models / name).write_bytes(name.encode())
    return Config(work_dir=tmp_path / "work", models_dir=models, publish_dir=tmp_path / "nas", batch_size=2,
                  workers=2, roots=(Root("fam", src),))


def scan(cfg, catalog=None, **kwargs):
    catalog = catalog or Catalog(cfg.work_dir / "catalog", create=True)
    opts = indexer.Options(retry_errors=kwargs.pop("retry_errors", False))
    return indexer.scan(cfg, catalog, FakeImageSession(), opts, **kwargs), catalog


def names_by_id(catalog) -> dict:
    t = catalog.asset_columns(["asset_id", "rel_path"])
    return dict(zip(t["asset_id"].to_pylist(), t["rel_path"].to_pylist()))


def pattern(seed: int, size=(160, 120)) -> Image.Image:
    blocks = np.random.default_rng(seed).integers(0, 255, (6, 8, 3)).astype(np.uint8)
    return Image.fromarray(blocks).resize(size, Image.Resampling.BILINEAR)


def save(image: Image.Image, path: Path, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, **kw)
    return path


def test_copies_resizes_and_rotated_proofs_are_one_photo(tmp_path):
    src = tmp_path / "photos"
    base = pattern(1)
    save(base, src / "a/orig.png")
    save(base.resize((80, 60), Image.Resampling.LANCZOS), src / "b/small.jpg", quality=90)
    save(base.rotate(90, expand=True), src / "c/sideways.png")            # a proof stored sideways in its pixels
    save(pattern(2), src / "other.png")
    save(pattern(1).transpose(Image.Transpose.FLIP_LEFT_RIGHT), src / "mirrored.png")   # not a copy
    photo(src / "white.png", WHITE), photo(src / "white2.png", WHITE)    # flat: nothing to compare, never grouped
    cfg = cfg_for(tmp_path, src)
    summary, catalog = scan(cfg)
    assert summary["counts"]["duplicate_groups"] == 1
    names = names_by_id(catalog)
    rows = {names[r["asset_id"]]: r for r in catalog.duplicate_rows().to_pylist()}
    assert set(rows) == {"a/orig.png", "b/small.jpg", "c/sideways.png"}
    assert len({r["group"] for r in rows.values()}) == 1 and rows["a/orig.png"]["primary"]

    (src / "d").mkdir()
    shutil.copy(src / "a/orig.png", src / "d/copy.png")
    (src / "a/orig.png").unlink()                                          # the primary goes away
    summary, catalog = scan(cfg, catalog)
    rows = {names_by_id(catalog)[r["asset_id"]]: r for r in catalog.duplicate_rows().to_pylist()}
    assert set(rows) == {"b/small.jpg", "c/sideways.png", "d/copy.png"} and summary["counts"]["duplicate_groups"] == 1
    assert [name for name, r in rows.items() if r["primary"]] in (["c/sideways.png"], ["d/copy.png"])  # most pixels
    assert scan(cfg, catalog)[0]["counts"] == {"unchanged": 7, "duplicate_groups": 1}         # nothing redone

    # A burst of a still scene looks identical but is several shots: frame numbers (or EXIF times) tell them apart
    burst = pattern(5)
    frame2 = burst.copy()
    frame2.putpixel((0, 0), (0, 0, 0))                                    # the next frame: not the same bytes
    save(burst, src / "burst/IMG_1001.png"), save(frame2, src / "burst/IMG_1002.png")
    save(burst.resize((80, 60)), src / "burst/web/IMG_1001-small.jpg", quality=90)
    summary, catalog = scan(cfg, catalog)
    names = names_by_id(catalog)
    groups = {}
    for r in catalog.duplicate_rows().to_pylist():
        groups.setdefault(r["group"], set()).add(names[r["asset_id"]])
    assert {"burst/IMG_1001.png", "burst/web/IMG_1001-small.jpg"} in groups.values()
    assert not any("burst/IMG_1002.png" in g for g in groups.values())


def people_of(catalog) -> faces.People:
    return faces.People.from_tables(catalog.face_state(), catalog.people_table())


def photos_of(catalog, people: faces.People, key: str) -> set[str]:
    names = names_by_id(catalog)
    return {names[a] for a in people.assets_of(key)}


def test_faces_are_grouped_named_in_the_browser_and_names_survive(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    for name, rgb in [("red.png", RED), ("green.png", GREEN), ("blue.png", BLUE), ("white.png", WHITE)]:
        photo(src / name, rgb)
    cfg = cfg_for(tmp_path, src)
    model = FakeFaces()
    summary, catalog = scan(cfg, face_model=model)
    assert summary["counts"]["faces_found"] == 4
    people = people_of(catalog)
    groups = people.groups(min_photos=1)
    assert sorted(photos_of(catalog, people, g.key) == {"red.png", "green.png"} for g in groups) == [False, True]
    ann = next(g for g in groups if "red.png" in photos_of(catalog, people, g.key))
    assert ann.key.startswith("c:") and ann.name == "" and people.groups() == []      # MIN_GROUP hides small ones

    # In the browser: name the group (an edit file), previewed locally with the same code the indexer merges with
    ops = [{"op": "name", "name": "Ann", "faces": list(ann.faces), "clusters": [ann.key[2:]]}]
    faces.write_edit(cfg.edits_dir, ops)
    preview = copy.deepcopy(people)
    preview.apply(ops)
    photo(src / "red2.png", RED)                                         # a new photo of Ann arrives
    summary, catalog = scan(cfg, catalog, face_model=model)
    assert summary["counts"]["people_edits"] == 1 and not list(cfg.edits_dir.glob("*.json"))
    assert len(list((cfg.edits_dir / "applied").glob("*.json"))) == 1
    people = people_of(catalog)
    ann_id = people.person_by_name("ann")
    assert photos_of(catalog, people, f"p:{ann_id}") == {"red.png", "green.png", "red2.png"}
    assert preview.assets_of(f"p:{preview.person_by_name('Ann')}") <= people.assets_of(f"p:{ann_id}")
    confirmed = {names_by_id(catalog)[f.asset_id]: f.confirmed for f in people.faces.values() if f.person == ann_id}
    assert confirmed == {"red.png": True, "green.png": True, "red2.png": False}   # joined later: inferred, unconfirmed

    # Not Ann after all in green.png; then Bob is named, and renaming him "Ann" merges the two
    green_ann = next(f for f, face in people.faces.items()
                     if face.person == ann_id and names_by_id(catalog)[face.asset_id] == "green.png")
    faces.write_edit(cfg.edits_dir, [{"op": "remove", "faces": [green_ann]}])
    summary, catalog = scan(cfg, catalog, face_model=model)
    people = people_of(catalog)
    assert photos_of(catalog, people, f"p:{ann_id}") == {"red.png", "red2.png"}
    bob = next(g for g in people.groups(min_photos=1) if "blue.png" in photos_of(catalog, people, g.key))
    faces.write_edit(cfg.edits_dir, [{"op": "name", "name": "Bob", "faces": list(bob.faces), "clusters": [bob.key[2:]]}])
    scan(cfg, catalog, face_model=model)
    people = people_of(catalog)
    assert sorted(people.names.values()) == ["Ann", "Bob"]
    assert people.assets_with_all([f"p:{ann_id}", f"p:{people.person_by_name('Bob')}"]) == frozenset()

    # A chosen picture is kept by the indexer; a rename that only changes capitals keeps the person
    pick = next(f for f, face in people.faces.items() if face.person == ann_id
                and f != next(g for g in people.groups(min_photos=1) if g.key == f"p:{ann_id}").cover)
    faces.write_edit(cfg.edits_dir, [{"op": "cover", "person": ann_id, "face": pick},
                                     {"op": "rename", "person": ann_id, "name": "ANN"}])
    scan(cfg, catalog, face_model=model)
    people = people_of(catalog)
    assert people.covers == {ann_id: pick} and people.names[ann_id] == "ANN"
    assert next(g for g in people.groups(min_photos=1) if g.key == f"p:{ann_id}").cover == pick
    faces.write_edit(cfg.edits_dir, [{"op": "rename", "person": ann_id, "name": "Ann"}])
    scan(cfg, catalog, face_model=model)
    people = people_of(catalog)

    # A new face recipe re-detects every photo: names, confirmations and removals stay (matched by position)
    monkeypatch.setattr(faces, "FACES_RECIPE", "test-recipe-2")
    summary, catalog = scan(cfg, catalog, face_model=model)
    assert summary["counts"]["derived"] == 5
    after = people_of(catalog)
    assert {k: photos_of(catalog, after, k) for k in (f"p:{p}" for p in after.names)} == \
        {k: photos_of(catalog, people, k) for k in (f"p:{p}" for p in people.names)}
    assert sorted(f.confirmed for f in after.faces.values() if f.person == ann_id) == [False, True]

    (src / "red2.png").unlink()                                          # its faces go with it
    scan(cfg, catalog, face_model=model)
    assert len(people_of(catalog).faces) == 4 and catalog.face_vectors.count_rows() == 4

    assert catalog.verify({"fam"})[0] == []
    publish.publish(cfg, catalog)                                        # faces go out, face embeddings never do
    gen = client.open_catalog(cfg.publish_dir, tmp_path / "cache")
    assert len(faces.People.from_tables(gen.catalog.face_state(), gen.catalog.people_table()).faces) == 4
    published = " ".join(gen.manifest["files"])
    assert "faces.lance" in published and all(name not in published for name in ("face_vectors", "derived", "dup_edges"))
    gen.close()

    # The indexing machine loses its working folder: restore from the share; names and embeddings come back
    before = people_of(catalog)
    named = {before.names[p]: photos_of(catalog, before, f"p:{p}") for p in before.names}
    confirmed = sorted((f.person, f.confirmed) for f in before.faces.values())
    del catalog
    shutil.rmtree(cfg.work_dir)
    assert indexer.restore(cfg)["assets"] == 4
    with pytest.raises(indexer.CatalogError, match="move it aside"):
        indexer.restore(cfg)
    summary, catalog = scan(cfg, face_model=model)
    assert summary["counts"] == {"derived": 4, "faces_found": 4}                  # re-read once, nothing re-embedded
    restored = people_of(catalog)
    assert {restored.names[p]: photos_of(catalog, restored, f"p:{p}") for p in restored.names} == named
    assert sorted((f.person, f.confirmed) for f in restored.faces.values()) == confirmed
    assert scan(cfg, catalog, face_model=model)[0]["counts"] == {"unchanged": 4}


def test_group_picture_prefers_upright_faces():
    """A face box wider than tall (in pixels) is a face on its side: shown only when no upright face exists."""
    face = lambda asset, box: faces.Face(asset, box, 0.9, "c1", "", False)  # noqa: E731
    people = faces.People({"side": face("a", (0.1, 0.4, 0.9, 0.6)),     # big, but lying down
                           "up": face("b", (0.4, 0.1, 0.6, 0.5)),
                           "small": face("c", (0.4, 0.4, 0.5, 0.5))})
    square = {"a": (1000, 1000, ""), "b": (1000, 1000, ""), "c": (1000, 1000, "")}
    assert people.groups(info=square)[0].cover == "up"
    assert people.groups(info=square | {"a": (1000, 5000, ""), "b": (5000, 1000, "")})[0].cover == "side"  # pixels


def test_group_picture_is_a_clear_face_newest_first():
    """Not the biggest face: a whole, sure, big enough one, from the newest day, then the surest."""
    face = lambda asset, box, score=0.9: faces.Face(asset, box, score, "c1", "", False)  # noqa: E731
    people = faces.People({"cut": face("a", (0.0, 0.0, 0.7, 1.0)),           # biggest, but cut by the frame
                           "unsure": face("b", (0.3, 0.2, 0.6, 0.8), 0.6),    # blurred, turned away or hidden
                           "tiny": face("c", (0.45, 0.45, 0.5, 0.5)),
                           "old": face("d", (0.3, 0.2, 0.6, 0.8), 0.95),
                           "new": face("e", (0.3, 0.2, 0.6, 0.8), 0.81)})
    dates = {"a": "2024-05-01", "b": "2024-05-01", "c": "2024-05-01", "d": "2010-01-01", "e": "2020-01-01T10:00:00"}
    assert people.groups(info={k: (2000, 1500, d) for k, d in dates.items()})[0].cover == "new"
    assert people.groups()[0].cover == "old"            # without photo sizes: the surest (none counts as clear)


def test_a_failing_face_detector_never_costs_the_photo(tmp_path):
    src = tmp_path / "photos"
    photo(src / "red.png", RED), photo(src / "blue.png", BLUE)
    cfg = cfg_for(tmp_path, src)
    summary, catalog = scan(cfg, face_model=FakeFaces(fail_on=BLUE))
    assert summary["counts"] == {"new": 2, "faces_found": 1, "faces_failed": 1}
    assert catalog.assets.count_rows() == 2                               # embedded and searchable all the same
    assert scan(cfg, catalog, face_model=FakeFaces())[0]["counts"] == {"unchanged": 2}    # not retried every run...
    summary, catalog = scan(cfg, catalog, face_model=FakeFaces(), retry_errors=True)       # ...only when asked
    assert summary["counts"] == {"unchanged": 1, "derived": 1, "faces_found": 1}


def test_recognised_text_and_place_names(tmp_path):
    src = tmp_path / "photos"
    exif = Image.Exif()
    exif.get_ifd(0x8825).update({1: "N", 2: (48.0, 51.0, 30.0), 3: "E", 4: (2.0, 17.0, 40.0)})    # Paris
    photo(src / "receipt.jpg", RED, exif=exif)
    photo(src / "plain.png", GREEN)
    ocr = lambda image: "HOME DEPOT\nTotal 42.17" if image.convert("RGB").getpixel((0, 0))[0] > 200 else ""  # noqa
    summary, catalog = scan(cfg_for(tmp_path, src), ocr_engine=ocr)
    assert summary["counts"]["texts_found"] == 1
    names = names_by_id(catalog)
    assert {names[a]: t for a, t in catalog.texts().items()} == {"receipt.jpg": "HOME DEPOT\nTotal 42.17"}
    receipt = next(r for r in catalog.asset_columns(["rel_path", "place_cc", "place_region", "place_city"]).to_pylist()
                   if r["rel_path"] == "receipt.jpg")
    assert (receipt["place_cc"], receipt["place_region"]) == ("FR", "Ile-de-France") and receipt["place_city"]
    assert [r["rel_path"] for r in catalog.browse(Filters(place=("FR",))).to_pylist()] == ["receipt.jpg"]
    assert catalog.facets()["places"][("FR",)] == 1
    assert catalog.browse(Filters(assets=frozenset())).num_rows == 0       # a text/people filter matching nothing


def test_real_face_model_finds_the_astronaut():
    if not (MODELS / "buffalo_sc" / "det_500m.onnx").is_file():
        pytest.skip("models/buffalo_sc not provisioned")
    found = faces.FaceModel(MODELS)(Image.open(Path(__file__).parent / "fixtures/reference/astronaut.jpg"))
    assert len(found) == 1
    box, score, vector, groupable = found[0]
    assert groupable and score > 0.7 and abs(float(np.linalg.norm(vector)) - 1) < 1e-4
    assert 0.3 < (box[0] + box[2]) / 2 < 0.7 and box[1] < 0.5            # a face in the upper middle
