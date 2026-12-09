"""Browser: catalog queries behind the gallery (filters, ordering, paging) and an offscreen run of the desktop app
against a published catalog (handoff §9, §10). Text search uses a stand-in encoder; the real one is covered by
test_publish's end-to-end test."""
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QPointF, QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import browser_gui  # noqa: E402
import client  # noqa: E402
import indexer  # noqa: E402
import publish  # noqa: E402
from AppStyles import DARK  # noqa: E402
from catalog import VECTOR_DIM, Catalog, Filters  # noqa: E402
from config import Config, Root  # noqa: E402
from tests.fakes import BLUE, GREEN, RED, WHITE, FakeImageSession, photo  # noqa: E402

RED_QUERY = np.eye(VECTOR_DIM, dtype=np.float32)[0]          # fake vectors: dim 0 = red (tests/fakes.py)


def shot(path: Path, rgb, day: str, make: str = "", model: str = ""):
    exif = Image.Exif()
    if make:
        exif[0x010F], exif[0x0110] = make, model
    photo(path, rgb, exif=exif.tobytes())
    stamp = time.mktime(time.strptime(day + " 12:00", "%Y-%m-%d %H:%M"))
    os.utime(path, (stamp, stamp))                     # no EXIF date: taken_at comes from the file time


@pytest.fixture
def published(tmp_path) -> tuple[Config, Catalog]:
    src = tmp_path / "photos"
    shot(src / "trip/red.png", RED, "2020-05-01", "Canon", "Canon EOS 20D")
    shot(src / "trip/day2/green.png", GREEN, "2020-05-02", "Canon", "Canon EOS 20D")
    shot(src / "tripod/blue.png", BLUE, "2021-01-10", "NIKON CORPORATION", "NIKON D70")
    shot(src / "white.png", WHITE, "2019-12-31")
    (tmp_path / "models").mkdir()
    for name in publish.MODEL_FILES:
        (tmp_path / "models" / name).write_bytes(name.encode())
    cfg = Config(work_dir=tmp_path / "work", models_dir=tmp_path / "models", publish_dir=tmp_path / "nas",
                 batch_size=4, workers=2, roots=(Root("fam", src),))
    catalog = Catalog(cfg.work_dir / "catalog", create=True)
    indexer.scan(cfg, catalog, FakeImageSession())
    publish.publish(cfg, catalog)
    return cfg, catalog


def names(rows) -> list[str]:
    return [r["rel_path"].rsplit("/", 1)[-1] for r in (rows.to_pylist() if hasattr(rows, "to_pylist") else rows)]


def test_filters_are_exact_and_inclusive(published):
    _, catalog = published
    assert names(catalog.browse()) == ["blue.png", "green.png", "red.png", "white.png"]       # newest first
    assert names(catalog.browse(Filters(date_from="2020-05-01", date_to="2020-05-02"))) == ["green.png", "red.png"]
    assert names(catalog.browse(Filters(root_id="fam", folder="trip"))) == ["green.png", "red.png"]   # not tripod/
    assert names(catalog.browse(Filters(camera=("NIKON CORPORATION", "NIKON D70")))) == ["blue.png"]
    assert names(catalog.browse(Filters(camera=("", "")))) == ["white.png"]
    assert names(catalog.browse(Filters(root_id="fam", folder="it's"))) == []                  # quoting is safe


def test_filtered_search_prefilters_and_pages_extend(published):
    _, catalog = published
    assert names(catalog.search(RED_QUERY, 1)) == ["red.png"]
    # the best match outside the filter must not hide the matches inside it (no top-K-then-filter)
    assert names(catalog.search(RED_QUERY, 1, Filters(root_id="fam", folder="tripod"))) == ["blue.png"]
    assert catalog.search(RED_QUERY, 2) == catalog.search(RED_QUERY, 4)[:2]
    facets = catalog.facets()
    assert facets["folders"][("fam", "")] == 4 and facets["folders"][("fam", "trip")] == 2
    assert facets["folders"][("fam", "trip/day2")] == 1 and facets["dates"] == ("2019-12-31", "2021-01-10")


def test_justified_rows():
    rows = browser_gui.pack_rows([1.5, 1.5, 1.0, 0.75, 1.5, 10.0], width=600, target=200, gap=4)
    for start, end, height in rows[:-1]:
        assert abs(sum([1.5, 1.5, 1.0, 0.75, 1.5, 10.0][start:end]) * height + 4 * (end - start - 1) - 600) < 1e-6
    assert rows[-1] == (5, 6, 60.0)                    # a wide panorama gets its own row, scaled to fit
    assert browser_gui.pack_rows([1.0], width=600, target=200) == [(0, 1, 200)]      # short last row: not stretched
    assert [g[1:] for g in browser_gui.day_groups(["2020-05-02T10:00", "2020-05-02T09:00", "2020-05-01T23:00", None])] \
        == [(0, 2), (2, 3), (3, 4)]

    QApplication.instance() or QApplication([])
    grid = browser_gui.Grid(DARK)
    grid.resize(808, 600)
    aspects = np.array([1.5, 1.5, 1.0, 0.75, 1.5, 4.0, 1.0, 1.0, 1.0], np.float32)
    grid.set_items([""] * 9, aspects, [("day 1", 0, 6), ("day 2", 6, 9)], None)
    width = grid.viewport().width() - 2 * browser_gui.GAP
    for r in range(len(grid.row_tops)):
        span = range(grid.row_starts[r], grid.row_starts[r + 1])
        assert len({float(grid.y[i]) for i in span}) == 1 and all(grid.x[i] < grid.x[i + 1] for i in span[:-1])
        right = grid.x[span[-1]] + grid.w[span[-1]] - browser_gui.GAP
        assert right <= width + 0.01 and (span[-1] + 1 in (6, 9) or abs(right - width) < 0.01)  # full rows: flush
    assert grid.headers[1][0] > grid.y[5] + grid.h[5] and abs(grid.y[6] - grid.headers[1][0] - browser_gui.HEADER_H) < 0.01
    assert grid.item_at(QPointF(grid.x[7] + 2, grid.y[7] + 2)) == 7


def wait_for(condition, seconds=20.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def test_desktop_app_end_to_end(published, tmp_path, monkeypatch):
    cfg, _ = published
    monkeypatch.setattr(browser_gui, "PAGE", 3)            # 4 photos: one full page, then More
    QApplication.instance() or QApplication([])          # must exist before any widget
    shutil.rmtree(cfg.work_dir)                         # only the share is left
    roots, share = {}, {"dir": cfg.publish_dir}
    window = browser_gui.MainWindow(lambda: client.open_catalog(share["dir"], tmp_path / "cache", roots),
                                    QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat), DARK,
                                    encoder_factory=lambda gen: (lambda text: RED_QUERY))
    window.resize(1000, 700)
    window.show()
    assert wait_for(lambda: window.shown_token == window.query_token and window.table is not None)
    assert window.table.num_rows == 4 and [g[0] for g in window.grid.groups][0].endswith("2021")
    assert wait_for(lambda: all(window.grid.loader.pixmap(k) for k in window.grid.keys))     # thumbnails from packs
    assert not window.banner.isVisible()

    assert wait_for(lambda: window.encoder is not None)
    window.search.setText("something red")
    window.run_query()
    assert wait_for(lambda: window.shown_token == window.query_token and window.mode[0] == "search")
    assert names(window.table)[0] == "red.png"
    assert window.table.num_rows == 3 and window.more_button.isVisible()
    window.more_button.click()
    assert wait_for(lambda: window.shown_token == window.query_token and window.table.num_rows == 4)
    assert not window.more_button.isVisible()           # the page was not filled: nothing more

    window.open_item(0)
    assert window.stack.currentWidget() is window.viewer
    assert wait_for(lambda: window.viewer.notice.text() == "")                  # the original decoded
    assert "red.png" in window.viewer.info.text() and "Canon EOS 20D" in window.viewer.info.text()
    window.viewer.step.emit(1)
    assert window.grid.current == 1
    window.viewer.back.emit()
    assert window.stack.currentWidget() is window.grid and window.mode == ("search", "something red")

    window.viewer.similar.emit(window.table["asset_id"][0].as_py())
    assert wait_for(lambda: window.shown_token == window.query_token and window.mode[0] == "similar")
    window.reset()
    assert wait_for(lambda: window.shown_token == window.query_token and window.mode == ("browse",))
    assert window.table.num_rows == 4

    roots["fam"] = str(tmp_path / "unplugged")         # a laptop that cannot reach the photos
    share["dir"] = tmp_path / "share-offline"         # ...nor the share
    window.reload()
    assert wait_for(lambda: window.banner.isVisible() and "cached catalog" in window.banner.text()
                    and "Offline: fam" in window.banner.text())
    assert window.table.num_rows == 4                  # still browsable from the cache
    window.close()


def test_query_parsing_is_conservative():
    from query import parse
    people, places = {"Ann": "p:1", "Mary Ann": "p:2"}, {"Paris": ("FR", "Ile-de-France", "Paris")}
    p = parse("Mary Ann and Ann at a restaurant in June 2018", people, places)
    assert (p.people, p.semantic, p.date_from, p.date_to) == (["p:2", "p:1"], "a restaurant", "2018-06-01", "2018-06-30")
    p = parse('receipts from "Home Depot"')
    assert (p.phrases, p.semantic) == (["Home Depot"], "receipts")
    assert parse("red truck in snow", people).semantic == "red truck in snow"          # nothing recognised: untouched
    assert parse("Annabelle on a swing", people).people == []                          # whole names only
    p = parse("birthday party 2018")
    assert (p.semantic, p.date_from, p.date_to) == ("birthday party", "2018-01-01", "2018-12-31")
    p = parse("photos of ann in paris", people, places)
    assert (p.people, p.place, p.semantic) == (["p:1"], ("FR", "Ile-de-France", "Paris"), "")   # browse, filtered
    nice = {"Nice": ("FR", "Provence-Alpes-Cote d'Azur", "Nice")}
    assert parse("a nice sunset", places=nice).place == () and parse("sunset in Nice", places=nice).place != ()
    assert parse("nice", places=nice).place == nice["Nice"]                          # the place name alone


def test_people_duplicates_and_understood_queries_in_the_app(tmp_path, monkeypatch):
    from tests.fakes import FakeFaces
    src = tmp_path / "photos"
    for name, rgb, day in [("ann1.png", RED, "2020-05-01"), ("ann2.png", RED, "2020-05-02"),
                           ("both.png", GREEN, "2020-05-03"), ("bob1.png", BLUE, "2021-01-01"),
                           ("bob2.png", BLUE, "2021-01-02"), ("receipt.png", WHITE, "2019-03-03")]:
        shot(src / name, rgb, day)
    blocks = np.random.default_rng(7).integers(0, 255, (6, 8, 3)).astype(np.uint8)
    base = Image.fromarray(blocks).resize((160, 120), Image.Resampling.BILINEAR)
    base.save(src / "orig.png")
    (src / "web").mkdir()
    base.resize((80, 60)).save(src / "web/orig-small.jpg", quality=90)
    (tmp_path / "models").mkdir()
    for name in publish.MODEL_FILES:
        (tmp_path / "models" / name).write_bytes(name.encode())
    cfg = Config(work_dir=tmp_path / "work", models_dir=tmp_path / "models", publish_dir=tmp_path / "nas",
                 batch_size=4, workers=2, roots=(Root("fam", src),))
    catalog = Catalog(cfg.work_dir / "catalog", create=True)
    ocr = lambda image: "HOME DEPOT" if image.convert("RGB").getpixel((0, 0)) == WHITE else ""  # noqa: E731
    indexer.scan(cfg, catalog, FakeImageSession(), face_model=FakeFaces(), ocr_engine=ocr)
    publish.publish(cfg, catalog)

    QApplication.instance() or QApplication([])
    edits = tmp_path / "edits"
    window = browser_gui.MainWindow(lambda: client.open_catalog(cfg.publish_dir, tmp_path / "cache"),
                                    QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat), DARK,
                                    encoder_factory=lambda gen: (lambda text: RED_QUERY), edits_dir=edits)
    window.resize(1000, 700)
    window.show()
    ready = lambda: window.shown_token == window.query_token and window.table is not None  # noqa: E731
    assert wait_for(lambda: ready() and window.people is not None)
    assert "orig-small.jpg" not in names(window.table) and window.table.num_rows == 7      # copies collapsed...
    assert list(window.grid.badges.values()) == ["+1"]                                       # ...and marked
    window.copies.setChecked(True)
    assert wait_for(lambda: ready() and window.table.num_rows == 8)
    window.copies.setChecked(False)
    assert wait_for(lambda: ready() and window.table.num_rows == 7)

    groups = window.people.groups()
    assert sorted(g.photos for g in groups) == [3, 3] and window.people_page.list.count() == 2
    assert wait_for(lambda: len(window.people_page.crops) == 2)                 # face crops from the packs
    ann = next(g for g in groups if window.people.faces[g.cover].box[0] < 0.5)
    page = window.people_page
    window.show_people_page()
    monkeypatch.setattr(browser_gui, "SAMPLES", 1)              # faces are added a batch at a time...
    page.list.setCurrentItem(page.items[ann.key])               # the side panel: close-up, photo, more faces
    assert page.panel.isVisible() and page.samples.count() == 1
    assert wait_for(lambda: page.samples.count() == 3)          # ...while they all fit: one face per photo
    assert wait_for(lambda: page.closeup.pixmap() is not None and not page.closeup.pixmap().isNull()
                    and not page.photo.pixmap().isNull())
    monkeypatch.setattr(browser_gui, "ask_name", lambda *a: "Ann")
    window.name_groups([ann.key])                                # writes an edit file, previewed at once
    assert len(list(edits.glob("*.json"))) == 1
    assert wait_for(lambda: sorted(window.people.names.values()) == ["Ann"])
    ann_key = f"p:{window.people.person_by_name('Ann')}"
    assert wait_for(lambda: page.group is not None and page.group.key == ann_key)      # still selected, renamed
    other = next(f for f in window.people.faces if window.people.faces[f].person == ann_key[2:] and f != ann.cover)
    page.set_cover.emit(ann_key[2:], other)                      # "Use as picture"
    assert wait_for(lambda: next(g for g in window.groups if g.key == ann_key).cover == other)
    assert len(list(edits.glob("*.json"))) == 2
    window.show_people([ann_key])
    assert wait_for(lambda: ready() and window.table.num_rows == 3)
    assert names(window.table) == ["both.png", "ann2.png", "ann1.png"] and window.chip_row.isVisible()

    window.reset()
    for text, expected in [("Ann", ["both.png", "ann2.png", "ann1.png"]),         # a name alone: filtered gallery
                           ('"home depot"', ["receipt.png"]),                     # text in the photo
                           ("Ann May 2020", ["both.png", "ann2.png", "ann1.png"]),
                           ("Ann 2021", [])]:
        window.search.setText(text)
        window.run_query()
        assert wait_for(lambda: ready() and window.mode == ("browse",)), text
        assert names(window.table) == expected, text
    window.search.setText("Ann in red")                         # name + semantic: ranked within Ann's photos
    window.run_query()
    assert wait_for(lambda: ready() and window.mode == ("search", "red"))
    assert set(names(window.table)) == {"both.png", "ann2.png", "ann1.png"}

    window.reset()
    assert wait_for(lambda: ready() and window.table.num_rows == 7)
    window.open_item(names(window.table).index("both.png"))
    assert 'href="person:p:' in window.viewer.info.text() and "Unnamed person" in window.viewer.info.text()
    window.open_item(names(window.table).index("orig.png"))
    assert "orig-small.jpg" in window.viewer.info.text()         # the other copy, linked
    window.open_item(names(window.table).index("receipt.png"))
    assert "HOME DEPOT" in window.viewer.info.text()

    bob = next(g for g in window.groups if not g.name)          # several groups at once: one person
    monkeypatch.setattr(browser_gui, "ask_name", lambda *a: "aNN")
    window.name_groups([ann_key, bob.key])
    assert wait_for(lambda: list(window.people.names.values()) == ["aNN"] and len(window.groups) == 1)
    window.close()


def test_name_dialog_keeps_capitals_as_typed():
    """Correcting 'ANn' to 'Ann': typed + Enter must not be swapped for the existing name (an editable combo box
    did exactly that)."""
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit
    QApplication.instance() or QApplication([])

    def answer(text):
        dialog = QApplication.activeModalWidget()
        edit = dialog.findChild(QLineEdit)
        edit.selectAll()
        QTest.keyClicks(edit, text)
        QTest.keyClick(edit, Qt.Key.Key_Return)
        QTimer.singleShot(2000, dialog, dialog.reject)    # never hang the suite if Enter did not close it
    for typed in ["Ann Lee", "ann lee"]:
        QTimer.singleShot(0, lambda: answer(typed))
        assert browser_gui.ask_name(None, ["ANn Lee", "Bob"], "Rename", "ANn Lee") == typed
