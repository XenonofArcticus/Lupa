# Desktop browser

`python lupa_browser.py`, or `Lupa.exe` in the Windows build (docs/DEPLOYMENT.md), opens the desktop app on the published catalog. It never writes to the share or to the photos: originals are only opened, in the app or in your default viewer.

## Starting

The catalog folder on the share (the one holding `generations` and `blobs`) is found in this order:
1. `--publish-dir`.
2. `publish_dir` in `browser.toml`, either the file given with `--config` or the per-user one (see [PUBLISHING.md](PUBLISHING.md#clients)).
3. Walking up from the program's location, for a copy launched from the share.
4. Otherwise, asking. The first run shows a folder picker and saves the choice in the per-user `browser.toml`.

```text
python lupa_browser.py                                   # GUI (same as: python lupa_browser.py gui)
python lupa_browser.py --publish-dir \\nas\PhotoSearch   # GUI on an explicit share
python lupa_browser.py search --html results.html        # command-line search, interactive
```

**First run on a machine:** the app downloads the search model (about 1.1 GB) into the local cache. Browsing works meanwhile. Search becomes available once the model has loaded, which takes about 10–15 s per session. Loading starts on the first keystroke in the search box, or 3 s after the gallery appears.

**Logs:** on the console when run with Python; `Lupa.exe` writes them to `%LOCALAPPDATA%\Lupa\cache\browser.log`.

**Naming people** needs a folder that the indexer reads names from: its `people_edits` setting, which defaults to `work_dir/people-edits` on the indexing machine. Point the browser at it with `people_edits = '...'` in `browser.toml` or `--people-edits DIR`. Without it, people and names are shown but cannot be changed.

**Missing originals:** each photo is opened from its root's published share path, so if a laptop reaches the photos somewhere else, map the root in `browser.toml`:

```toml
[roots]
family = 'P:\Family'
```

## Using it

- **Gallery:** every photo, newest first, grouped by day. Rows are justified to the window width, and the day being scrolled through stays pinned at the top. Ctrl+wheel changes the thumbnail size.
- **Search:** type a description such as "snowy mountain road" or "birthday cake with candles". Results appear after a short pause or on Enter, best match first.
  - Parts of a query that the catalog knows exactly become filters. The line under the search box shows how the query was understood:

    | You type | It becomes |
    |---|---|
    | a person's name | photos showing that person (several names: all of them) |
    | `2018`, `June 2018` | taken in that year or month |
    | `in`, `at`, `near` or `from` + a place name (city, region, country) | taken there, from the GPS position. A place name alone works too. |
    | `"home depot"` (in quotes) | those words appear in the photo (recognised text) or in its file path |

    For example, `Ann at the beach 2018` shows photos of Ann from 2018, ranked by "the beach". A name alone (`Ann`) shows all of her photos by date. Words that are not recognised stay part of the visual search.
  - Results come 1,000 at a time. **Show 1,000 more** in the status bar adds the next 1,000; there is no fixed cap.
  - Past searches are offered as you type. They are stored only on this computer.
  - Clear the box to return to the gallery.
- **Filters:** a date range, a folder (including its subfolders), a camera and a place. They apply to the gallery and to searches.
  - In a search, filters restrict what is ranked, rather than being applied to an already-cut top list.
  - The folder box accepts typing to find a folder.
  - Reset clears the search and all filters.
- **Viewer:** click a photo or press Enter. The thumbnail shows at once, then the original replaces it once loaded. For camera RAW files, the original is the full-size JPEG preview embedded in the file.
  - Wheel to zoom, drag to pan, double-click to switch between fit and 100 %.
  - The side panel shows the date and its source, camera, size, folder, location and original path.
  - Back returns to the same search, filters and position.
  - The side panel also lists the people in the photo (a name links to all their photos; "suggested" marks a name the indexer inferred), the place, text recognised in the photo, and the other files of the same photo.
- **Find similar:** shows photos that look like the one in the viewer, using its stored embedding. No model is needed for this.
- **People:** named people first, then unnamed groups of similar faces with at least 3 photos, largest first.
  - Each group's picture is the person's chosen face, else their newest clear one: upright, whole (not cut by the frame), big enough for a sharp close-up, and a sure detection, which favours sharp, frontal, unhidden faces. A face wider than tall is lying on its side and is used only when the group has no upright face. The biggest faces are not preferred: most are blurred or distorted close-ups and selfies.
  - Click a group to see it in the side panel: the face sharp from the original, the whole photo with the face marked, and more of its faces: clear ones first, the best one a day, newest first, then the rest, one per photo. Scrolling to the end adds more, so every photo of the person can be reached; click a face to see it. **Open photo** opens it in the viewer, and **Use as picture** makes it a named person's picture.
  - Double-click a group for its photos; select several (Ctrl+click or Shift+click) and press **Show photos** for photos showing all of them. The active people filters appear as buttons under the search box; click one to remove it.
  - **Name…** names the selected groups as one person, or renames a person; a name already in use merges them. The name is kept exactly as typed, so a rename can correct capitals. In the viewer, "name…" names a single face and "not them" removes a wrong one.
  - Changes show at once on this computer and reach every other browser after the indexer's next run and publish.
- **Copies:** files that are the same photo (copied, resized, exported from RAW, rotated) appear once, marked "+N". Tick **Copies** to show every file.
- **Warnings:** a yellow banner appears in two cases.
  - The share is unavailable or invalid: the app then shows the last catalog it downloaded, and thumbnails may be missing.
  - A photo root cannot be reached from this computer: originals there cannot be opened.
- **Reloading:** F5 re-opens the catalog, picking up a newer generation.

| Keys | Where | Action |
|---|---|---|
| Ctrl+F, Ctrl+L | anywhere | focus the search box |
| arrows, Home, End | gallery | move the selection |
| Enter | gallery | open the selected photo |
| Ctrl+wheel | gallery | thumbnail size |
| Left / Right | viewer | previous / next photo in the current list |
| F / 1 | viewer | fit / actual size |
| O | viewer | open the original in the default app |
| S | viewer | find similar photos |
| Esc, Backspace | viewer | back to the gallery |
| F5 | anywhere | reload the catalog |

## How it stays fast

- **No per-photo objects:** there are no widgets or decoded images per photo. The grid keeps tile positions in numpy arrays and paints only the visible rows.
- **Thumbnails:** they are read from the share's packs (one open handle per pack) and decoded on 4 background threads.
  - Visible rows come first, then one screen below and above.
  - Requests that have scrolled out of view are dropped before they touch the share.
  - Decoded thumbnails stay in a 256 MB memory cache.
- **Catalog queries:** they run on one background worker, against the local verified copy of the catalog.
- **The UI thread:** loading the model and decoding originals both run off it as well.

## Measured performance

Laptop: Windows 11, NVMe SSD, Quadro RTX 3000.

**Real NAS catalog, 9,427 photos over SMB:**
- the gallery is up in about 0.3 s from the local cache;
- the first screen of thumbnails arrives 0.4 s after that;
- jumping to the middle of the timeline fills the screen in 0.6 s;
- a text search (once the model is loaded) shows results with thumbnails in 0.9 s;
- the CR2 original opens in the viewer.

**Synthetic catalogs** (`tools/bench_browser.py`: random vectors, dates spread over 20 years, local share; times in seconds):

| Assets | Gallery first screen | Gallery query | Exact search, top 200 (filtered by year or camera) | Relayout on resize | Paint one screen | Process memory |
|---|---|---|---|---|---|---|
| 10,000 | 0.16 | 0.011 | 0.04 (0.04) | 0.02 | 7 ms | 201 MB |
| 100,000 | 0.65 | 0.10 | 0.19 (0.19–0.23) | 0.06 | 9 ms | 287 MB |
| 500,000 | 2.2 | 0.71 | 1.05 (1.02–1.21) | 0.70 | 9 ms | 417 MB |

**Reading the numbers against the handoff's provisional targets:**
- **Gallery first screen within 2 s:** met up to well past 100k photos. It is at the limit around 500k.
- **Warm search within 1 s at 100k:** met with 0.2 s.
- **Search above roughly 400k:** exact search is a brute-force scan that grows linearly with the number of photos. Past this size an ANN index becomes worthwhile.
- **Filter lists at 500k:** the folder and camera choices take 1.6 s to compute. They fill in after the gallery is already showing.

**People, text and copies.** Synthetic face tables, timed on the same laptop:

| Faces (photos) | Load faces and names | Group for the People view | Photos of one person | Per-photo face index |
|---|---|---|---|---|
| 150,000 (100k) | 1.0 s | 0.7 s | 0.02 s | 0.3 s |
| 750,000 (500k) | 4.3 s | 4.1 s | 0.09 s | 1.5 s |

- **Off the UI thread:** all of this runs on the catalog worker after the gallery is up, and again after a naming edit.
- **Filters as id lists:** a person or text filter becomes a list of asset ids. At 100k photos, a search restricted to 5,000 of them took 0.36 s, against 0.19 s unrestricted, and to 20,000 of them 0.83 s.
- **Duplicates:** the duplicate groups are loaded before the first gallery query. The table is small: one row per file that has a copy.

## Manual smoke test

1. Start with a fresh per-user cache: the gallery appears, and the status bar shows the photo count and publication time.
2. Scroll quickly through several years. Placeholders fill in with thumbnails, the pinned day heading follows, and memory stays bounded.
3. Ctrl+wheel to zoom the grid, then resize the window. Rows re-justify.
4. Search for something concrete, press **Show 1,000 more**, open a result, step with Left/Right, and press Esc. The same search and position are still there.
5. Set a date range, then a folder, then a camera. The gallery and the search both narrow. Reset restores everything.
6. In the viewer: zoom, pan, 100 %, Open original, Show in folder, Find similar.
7. Disconnect from the share (or rename the catalog folder), then press F5. A banner says the cached catalog is shown, and browsing still works.
8. Point a root in `browser.toml` at a missing path. The banner names the offline root, and the viewer shows the thumbnail with "Original unavailable".
9. Open People: groups show face crops. Double-click one; the gallery shows that person's photos and a removable filter button.
10. With `people_edits` set: name a group, then rename it to another group's name. The names show at once, and a file appears in the edits folder. Run `lupa_index.py scan --publish`: the file moves to `applied/`, and F5 shows the names coming from the catalog.
11. In the viewer: "not them" on a wrongly named face, and "name…" on an unnamed one.
12. Type a name, a year and a description (`Ann at the beach 2018`). The line under the search box shows what was understood.
13. Search for `"some words"` from a sign or document. Photos with that text, or with it in their path, appear.
14. A photo marked "+N": the viewer lists its other files. Tick **Copies** to see them in the gallery.

## Not yet

- A map view: it needs map tiles, from the internet or an offline tile set, which needs approval first.
- Multi-select and actions on several photos.
- An approximate-nearest-neighbour (ANN) index for very large catalogs.
- The upstream gallery (`python main.py`) is still in the tree: it scans folders itself and does not use the published catalog.
