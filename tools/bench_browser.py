"""Browser scale benchmark on a synthetic catalog (no real photos involved; handoff §12).

  python tools/bench_browser.py --assets 100000 --dir D:/lupa-bench

Builds N assets (random unit vectors, dates over 20 years, mixed aspect ratios, a few generated thumbnails shared by
all), publishes them to DIR/share, then measures with the real client and an offscreen desktop window: cache
assembly, gallery query, facets, layout, painting, exact vector search (plain and filtered) and memory.
"""
import argparse
import ctypes
import json
import os
import random
import statistics
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
from PIL import Image  # noqa: E402

import catalog as catalog_module  # noqa: E402
import client  # noqa: E402
import embedding  # noqa: E402
import indexer  # noqa: E402
import publish  # noqa: E402
from catalog import Catalog, Filters  # noqa: E402
from config import Config, Root  # noqa: E402


def rss_mb() -> float:
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + \
                       [(n, ctypes.c_size_t) for n in ("peak", "rss", "a", "b", "c", "d", "e", "f")]
        counters = Counters(cb=ctypes.sizeof(Counters))
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.rss / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def timed(fn, repeat=1):
    times, result = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t)
    return result, round(statistics.median(times), 3)


def build(base: Path, n: int) -> Config:
    work, models = base / "work", base / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in publish.MODEL_FILES:                  # stand-ins: only hashed and copied
        (models / name).write_bytes(name.encode())
    keys = []
    for i in range(24):                               # a few shared thumbnails, as WebP like the real ones
        img = Image.new("RGB", (512, 341), tuple(random.randrange(256) for _ in range(3)))
        digest = f"{i:040x}"
        key = indexer.thumb_key(digest)
        (work / "thumbnails" / key).parent.mkdir(parents=True, exist_ok=True)
        img.save(work / "thumbnails" / key, "WEBP", quality=80)
        keys.append(key)
    cfg = Config(work_dir=work, models_dir=models, publish_dir=base / "share", roots=(Root("synth", base / "photos"),))
    cat = Catalog(work / "catalog", create=True)
    rng, start = np.random.default_rng(1), datetime(2005, 1, 1)
    sizes = [(4000, 3000), (3000, 4000), (6000, 4000), (4000, 6000), (4000, 4000), (8000, 2000)]
    cameras = [("Canon", "Canon EOS 20D"), ("Canon", "Canon PowerShot SD750"), ("NIKON CORPORATION", "NIKON D70"),
               ("Apple", "iPhone 12"), ("", "")]
    for offset in range(0, n, 20000):
        m = min(20000, n - offset)
        vectors = rng.standard_normal((m, catalog_module.VECTOR_DIM), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        rows = []
        for i in range(m):
            taken = start + timedelta(seconds=int(rng.integers(0, 20 * 365 * 86400)))
            w, h = sizes[(offset + i) % len(sizes)]
            make, model = cameras[(offset + i) % len(cameras)]
            rows.append({"asset_id": uuid.uuid4().hex, "root_id": "synth",
                         "rel_path": f"{taken:%Y}/{taken:%Y-%m-%d}/IMG_{offset + i:07d}.JPG",
                         "filename": f"IMG_{offset + i:07d}.JPG", "size": 4_000_000, "mtime_ns": 0,
                         "content_hash": f"{offset + i:040x}", "media_type": "image/jpeg", "width": w, "height": h,
                         "orientation": 1, "taken_at": f"{taken:%Y-%m-%dT%H:%M:%S}", "taken_at_source": "exif",
                         "gps_lat": None, "gps_lon": None, "gps_source": "", "camera_make": make,
                         "camera_model": model, "meta_json": "{}", "vector": vectors[i].tolist(),
                         "vector_recipe": embedding.RECIPE_ID, "indexed_at": "", "thumb": keys[i % len(keys)]})
        cat.assets.add(pa.Table.from_pylist(rows, schema=catalog_module.ASSETS))
    publish.publish(cfg, cat)
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=int, default=100_000)
    parser.add_argument("--dir", required=True, help="scratch directory (created; reused if already built)")
    args = parser.parse_args()
    base = Path(args.dir)
    report = {"assets": args.assets}
    if not (base / "share" / "generations").is_dir():
        _, report["build_and_publish_s"] = timed(lambda: build(base, args.assets))
    cache = base / "cache"
    report["rss_start_mb"] = round(rss_mb())
    gen, report["open_catalog_cold_s"] = timed(lambda: client.open_catalog(base / "share", cache))
    gen, report["open_catalog_warm_s"] = timed(lambda: client.open_catalog(base / "share", cache), 3)
    table, report["browse_all_s"] = timed(gen.catalog.browse, 3)
    report["browse_arrow_mb"] = round(table.nbytes / 1e6, 1)
    _, report["browse_one_year_s"] = timed(lambda: gen.catalog.browse(Filters("2015-01-01", "2015-12-31")), 3)
    _, report["facets_s"] = timed(gen.catalog.facets, 3)
    query = np.random.default_rng(2).standard_normal(catalog_module.VECTOR_DIM).astype(np.float32)
    query /= np.linalg.norm(query)
    _, report["search_top200_s"] = timed(lambda: gen.catalog.search(query, 200), 5)
    _, report["search_top1000_s"] = timed(lambda: gen.catalog.search(query, 1000), 3)
    _, report["search_top200_one_year_s"] = timed(lambda: gen.catalog.search(query, 200, Filters("2015-01-01", "2015-12-31")), 5)
    _, report["search_top200_one_camera_s"] = timed(
        lambda: gen.catalog.search(query, 200, Filters(camera=("NIKON CORPORATION", "NIKON D70"))), 5)

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    import browser_gui
    from AppStyles import DARK
    app = QApplication.instance() or QApplication([])
    from PySide6.QtGui import QPixmapCache
    QPixmapCache.setCacheLimit(browser_gui.PIXMAP_CACHE_KB)
    t0 = time.perf_counter()
    window = browser_gui.MainWindow(lambda: client.open_catalog(base / "share", cache),
                                    QSettings(str(base / "ui.ini"), QSettings.Format.IniFormat), DARK,
                                    encoder_factory=lambda g: (lambda text: query))
    window.resize(1500, 950)
    window.show()

    def wait(condition, seconds=120):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not condition():
            app.processEvents()
            time.sleep(0.002)
        return condition()
    assert wait(lambda: window.shown_token == window.query_token and window.table is not None)
    report["gui_first_screen_s"] = round(time.perf_counter() - t0, 3)
    assert wait(lambda: window.grid.loader is not None and not window.grid.loader.pending)
    report["gui_first_thumbnails_s"] = round(time.perf_counter() - t0, 3)
    _, report["gui_relayout_s"] = timed(window.grid.relayout, 3)
    bar = window.grid.verticalScrollBar()
    paints = []
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        bar.setValue(int(bar.maximum() * fraction))
        t = time.perf_counter()
        window.grid.viewport().repaint()
        paints.append(time.perf_counter() - t)
        wait(lambda: not window.grid.loader.pending)
    report["gui_paint_screen_ms"] = round(1000 * statistics.median(paints), 1)
    report["gui_layout_height_px"] = window.grid.total
    window._load_encoder()
    wait(lambda: window.encoder is not None)
    window.search.setText("benchmark")
    t = time.perf_counter()
    window.run_query()
    assert wait(lambda: window.shown_token == window.query_token and window.mode[0] == "search")
    report["gui_search_to_results_s"] = round(time.perf_counter() - t, 3)
    report["rss_end_mb"] = round(rss_mb())
    window.close()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
