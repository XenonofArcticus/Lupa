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
from catalog import Catalog, Filters  # noqa: E402
from config import Config, Root  # noqa: E402
from tests.fakes import BLUE, GREEN, RED, WHITE, FakeImageSession, photo  # noqa: E402

RED_QUERY = np.eye(768, dtype=np.float32)[0]          # fake vectors: dim 0 = red (tests/fakes.py)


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


def test_desktop_app_end_to_end(published, tmp_path):
    cfg, _ = published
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
