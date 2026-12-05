"""Fetch raster map tiles around a point into a resumable MBTiles file, and optionally convert it to one PMTiles file.

Coverage is a union of rings, each a radius in miles and the deepest zoom fetched inside it, so detail can fall off
with distance: `--ring 200:15 --ring 50:16` takes zooms 0-15 within 200 miles and adds zoom 16 within 50.
Tiles already in the file are skipped and 404s are remembered as absent, so an interrupted or widened run fetches
only what is missing.

Usage: python tools/fetch_tiles.py OUT.mbtiles URL_TEMPLATE --center LAT,LON --ring MILES:MAXZOOM [--ring ...]
           [--workers 8] [--attribution TEXT] [--pmtiles OUT.pmtiles]
URL_TEMPLATE uses {z}, {x} and {y}, e.g. https://example.org/MapServer/tile/{z}/{y}/{x}
Standard library only, except --pmtiles, which needs `pip install pmtiles`.
"""
import argparse
import math
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

EARTH_KM, MILE_KM, BATCH = 6371.0088, 1.609344, 2000


def tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def tile_center(x: int, y: int, z: int) -> tuple[float, float]:
    n = 2 ** z
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + .5) / n)))), (x + .5) / n * 360 - 180


def km_between(lat1, lon1, lat2, lon2) -> float:
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_KM * math.asin(math.sqrt(a))


def ring_tiles(lat: float, lon: float, miles: float, max_zoom: int) -> set[tuple[int, int, int]]:
    """Every tile up to max_zoom that touches the circle (tile centre within radius + half the tile's diagonal)."""
    km, out = miles * MILE_KM, set()
    dlat, dlon = math.degrees(km / EARTH_KM), math.degrees(km / (EARTH_KM * math.cos(math.radians(lat))))
    for z in range(max_zoom + 1):
        n = 2 ** z
        (x0, y0), (x1, y1) = tile_xy(min(lat + dlat, 85), lon - dlon, z), tile_xy(max(lat - dlat, -85), lon + dlon, z)
        for x in range(max(int(x0), 0), min(int(x1), n - 1) + 1):
            for y in range(max(int(y0), 0), min(int(y1), n - 1) + 1):
                clat, clon = tile_center(x, y, z)
                half_diagonal = EARTH_KM * 2 * math.pi * math.cos(math.radians(clat)) / n * 0.7072
                if km_between(lat, lon, clat, clon) <= km + half_diagonal:
                    out.add((z, x, y))
    return out


def fetch(url: str, tries: int = 6):
    """-> (bytes | None for 404, X-Cache values). Retries server errors, throttling and network failures."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "lupa-fetch-tiles/1"})
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
                if not r.headers.get_content_type().startswith("image/"):
                    raise ValueError(f"not an image: {r.headers.get_content_type()}")
                return data, "/".join(r.headers.get_all("X-Cache") or [])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, ""
            if e.code < 500 and e.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"gave up on {url}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("url")
    p.add_argument("--center", required=True, help="LAT,LON")
    p.add_argument("--ring", action="append", required=True, help="MILES:MAXZOOM")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--attribution", default="")
    p.add_argument("--pmtiles", help="also convert the finished file to this PMTiles file")
    a = p.parse_args()
    lat, lon = map(float, a.center.split(","))
    wanted = set()
    for ring in a.ring:
        miles, max_zoom = ring.split(":")
        wanted |= ring_tiles(lat, lon, float(miles), int(max_zoom))

    db = sqlite3.connect(a.out)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS tiles (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB,
                                          PRIMARY KEY (zoom_level, tile_column, tile_row));
        CREATE TABLE IF NOT EXISTS absent (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER,
                                           PRIMARY KEY (zoom_level, tile_column, tile_row));""")
    tms = lambda z, y: 2 ** z - 1 - y                                         # MBTiles rows count from the south
    have = {(z, x, tms(z, r)) for table in ("tiles", "absent")
            for z, x, r in db.execute(f"SELECT zoom_level, tile_column, tile_row FROM {table}")}
    todo = sorted(wanted - have)
    print(f"{len(wanted):,} tiles wanted, {len(wanted & have):,} already done, {len(todo):,} to fetch", flush=True)

    stats, started, failed = Counter(), time.time(), 0
    with ThreadPoolExecutor(a.workers) as pool:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            futures = [pool.submit(fetch, a.url.format(z=z, x=x, y=y)) for z, x, y in batch]
            for (z, x, y), future in zip(batch, futures):
                try:
                    data, cache = future.result()
                except Exception as e:                                     # left for the next run
                    failed += 1
                    print(f"failed {z}/{x}/{y}: {e}", flush=True)
                    continue
                if data is None:
                    db.execute("INSERT OR IGNORE INTO absent VALUES (?, ?, ?)", (z, x, tms(z, y)))
                    stats["absent"] += 1
                else:
                    db.execute("INSERT OR IGNORE INTO tiles VALUES (?, ?, ?, ?)", (z, x, tms(z, y), data))
                    stats["bytes"] += len(data)
                    stats["cache " + (cache or "-")] += 1
            db.commit()
            if failed > len(batch) // 2:
                raise SystemExit(f"stopping: {failed} failures; rerun to resume")
            done, rate = i + len(batch), (i + len(batch)) / (time.time() - started)
            print(f"{done:,}/{len(todo):,}  {rate:.1f} tiles/s  {stats['bytes'] / 1e9:.2f} GB  "
                  f"{dict((k, v) for k, v in stats.items() if k != 'bytes')}", flush=True)

    zooms = [z for z, _, _ in wanted]
    km = max(float(r.split(":")[0]) for r in a.ring) * MILE_KM
    dlat, dlon = math.degrees(km / EARTH_KM), math.degrees(km / (EARTH_KM * math.cos(math.radians(lat))))
    meta = {"name": "imagery", "format": "jpeg", "type": "overlay", "minzoom": min(zooms), "maxzoom": max(zooms),
            "bounds": f"{lon - dlon:.5f},{lat - dlat:.5f},{lon + dlon:.5f},{lat + dlat:.5f}",
            "center": f"{lon},{lat},{max(zooms) - 4}"}
    if a.attribution:                                                       # a rerun without it keeps the old one
        meta["attribution"] = a.attribution
    db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
    db.commit()
    db.close()
    if failed:
        raise SystemExit(f"{failed} tiles failed; rerun to fetch them before converting")
    if a.pmtiles:
        from pmtiles.convert import mbtiles_to_pmtiles
        mbtiles_to_pmtiles(a.out, a.pmtiles, None)
        print(f"wrote {a.pmtiles}", flush=True)


def _check():
    """Hand count: zooms 0-2 within 50 miles of 35N 135E are tiles (0,0,0), (1,1,0) and (2,3,1); each extra zoom
    level holds about 4x the tiles of the previous one."""
    tiles = ring_tiles(35.0, 135.0, 50, 2)
    assert tiles == {(0, 0, 0), (1, 1, 0), (2, 3, 1)}, tiles
    per_zoom = Counter(z for z, _, _ in ring_tiles(35.0, 135.0, 50, 14))
    assert 3.8 < per_zoom[14] / per_zoom[13] < 4.2, per_zoom


if __name__ == "__main__":
    _check()
    main()
