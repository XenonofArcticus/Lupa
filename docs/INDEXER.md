# lupa-index: headless indexer

The indexer builds and updates a catalog from configured photo roots. It needs no display, no Qt and no server process, and is meant to run as a scheduled task.
Originals are only ever opened for reading.
It writes to a **local** working catalog plus thumbnails. `publish` copies a validated snapshot of that catalog to the NAS for clients: see [PUBLISHING.md](PUBLISHING.md).

## Commands

```text
python lupa_index.py scan    --config indexer.toml --publish  incremental scan, then publish (the scheduled operation)
python lupa_index.py scan    --config indexer.toml            incremental scan only
python lupa_index.py scan    --config indexer.toml --full     re-read, re-hash, re-embed everything; keeps asset ids
python lupa_index.py scan    --config indexer.toml --dry-run  enumerate and report the plan; no lock, model or writes
python lupa_index.py publish --config indexer.toml            publish the working catalog (PUBLISHING.md)
python lupa_index.py verify  --config indexer.toml            integrity check of the working catalog
python lupa_index.py restore --config indexer.toml            rebuild a lost working catalog from the share
python lupa_index.py search  --config indexer.toml "dog on the beach" -n 20
```

The Windows build runs the same commands as `lupa-index.exe ...`; `lupa-indexw.exe` is the same program without a console window, for Task Scheduler (docs/DEPLOYMENT.md). `restore` refuses to overwrite an existing working catalog (docs/DEPLOYMENT.md#recovery-and-rollback).

Other `scan` flags:
- `--retry-errors` retries files that have already failed three times while unchanged.
- `--allow-mass-removal` permits a removal that the guard below would refuse.

| Exit code | Meaning |
|---|---|
| 0 | OK. Per-file failures are normal in large archives; they are counted and stored, not fatal. |
| 1 | Unexpected failure (traceback in the log) |
| 2 | Usage, config or model provisioning error |
| 3 | Another run holds the lock (`work_dir/indexer.lock`) |
| 4 | Finished, but a root was unavailable, scanned only partially, or a mass removal was refused. `scan --publish` then does not publish. |
| 5 | `verify` found problems |
| 6 | Publishing failed; the previous generation stays current |

Output:
- Logs go to stderr. `scan`, `publish` and `restore` also append them to `work_dir/logs/indexer.log` (rotated at 5 MB, 4 kept).
- The run summary is printed to stdout as JSON and also saved as `work_dir/logs/scan-<run id>.json`. It holds counts, per-root status, ignored file extensions and timing.
- Per-file failures are stored in the catalog's `scan_errors` table.

## Configuration

Copy `indexer.example.toml`. Keys are strict: an unknown key is an error, not silently ignored.

- **Root ids** are stored in the catalog together with each file's path relative to its root. Absolute paths are never stored.
  - Changing a root's `path` (a new drive letter or server name) costs nothing.
  - Changing its `id` makes every file look new.
  - Roots that overlap (one inside another) are rejected.
- **`work_dir`** must be on local disk. LanceDB is never written over SMB.
- **Built-in excludes** are dot-files and dot-dirs, Synology `@eaDir` (thumbnails of every photo), `#recycle`, `#snapshot`, `$RECYCLE.BIN` and `System Volume Information`. `[index] exclude` adds patterns on top of these.
- **Indexed formats:**
  - JPEG, PNG, WebP, BMP, TIFF, GIF (first frame), AVIF.
  - HEIC/HEIF via `pillow-heif`.
  - Camera RAW via `rawpy` (LibRaw): CR2, CR3, CRW, NEF, NRW, ARW, SRF, SR2, DNG, RAF, ORF, RW2, RWL, PEF, SRW, X3F, 3FR, FFF, IIQ, ERF, MEF, MOS, KDC, DCR.
  - Anything else (video, sidecar JSON, or a RAW without `rawpy` installed) is counted under `ignored_extensions` in the summary rather than silently skipped. Video support is deferred.
- **`share_path`** (per `[[roots]]`, optional) is how *clients* reach the root, for example a UNC path when the indexer is a Linux box reading `/mnt/photos`. It is published as the default location; clients can still override it per machine.
- **`faces`** (`[index]`, default `true`) detects, embeds and groups faces. It needs `models/buffalo_sc` (see [Faces and people](#faces-and-people)); set it to `false` to skip faces.
- **`ocr`** (`[index]`, default `false`) recognises text in photos. It needs `rapidocr_onnxruntime` and costs about 0.5–1 s of CPU per photo (see [Text in photos](#text-in-photos)).
- **`people_edits`** (`[catalog]`, default `work_dir/people-edits`) is the folder where browsers save names given to people. Like `work_dir`, it may not overlap a photo root.
- **`index_paired_raw`** (`[index]`, default `false`) controls RAW+JPEG pairs. With the default, a RAW whose same-named JPEG/HEIC sits in the same folder is skipped as the same shot, so search does not return every photo twice. These files are counted as `<raw with jpeg/heic sibling>` and are never treated as deleted. Set it to `true` to index both.

### Camera RAW

RAW files are embedded and thumbnailed from the **camera-rendered JPEG preview** inside the file. That is what the camera showed, and it is much faster than demosaicing.
- **Orientation:** the preview is rotated by the RAW's orientation (LibRaw `flip`), because previews are stored in sensor orientation. A half-size LibRaw demosaic is the fallback when a file has no preview.
- **Metadata sources, in order:**
  1. The RAW's own EXIF, parsed without decoding pixels. TIFF-based formats (CR2, NEF, ARW, PEF, DNG) are read directly, ORF and RW2 after normalising their vendor magic number, and CR3 from its `CMT1` box.
  2. Else the preview's EXIF (RAF).
  3. Capture time falls back to LibRaw's reading of `DateTimeOriginal`.
- **Dimensions** are the full RAW size.

Tested on CC0 samples from raw.pixls.us. Every file got an EXIF capture time, camera make/model and an upright thumbnail (`tests/test_indexer.py::test_raw_samples`, run with `LUPA_RAW_SAMPLES=<dir>`):

| Format | Camera |
|---|---|
| CR2 | Canon 5D Mk III |
| CR3 | Canon EOS R |
| NEF | Nikon D750 |
| ARW | Sony A7 III |
| RAF | Fuji X-T3 |
| ORF | Olympus E-M10 |
| RW2 | Panasonic GH4 |
| PEF and DNG | Pentax K-3 |
| DNG | iPhone 12 Pro (portrait) |

GPS is read only where the EXIF is reachable (not CR3 or RAF yet).

## How a scan works

0. **People edits.** Name files that browsers left in `people_edits` are merged and then moved to `people_edits/applied/` ([Faces and people](#faces-and-people)).
1. **Enumerate** every root, recording size and `mtime_ns`.
   - Symlinks and junctions are not followed.
   - A file whose name differs from a sibling only by letter case is rejected and recorded as an error. Windows clients could not tell the two apart.
   - A root that is missing is marked `unavailable`. One with an unreadable directory is marked `partial`. Neither root gets any removals.
2. **Diff** against the catalog. A file is unchanged when its size and `mtime_ns` match and its vector was made with the current `embedding.RECIPE_ID`; unchanged files are never re-read. A recipe change re-embeds the affected rows and keeps their asset ids.
3. **Moves.** New files whose size matches a vanished asset are hashed first. When exactly one new file and exactly one vanished asset share a content hash, the asset keeps its id, vector and metadata under the new path. Any ambiguity means "new asset" plus "removed asset", never a guess.
4. **Process** new and changed files. Each file is read once. From the same bytes it is hashed (BLAKE2b-160), its metadata is extracted, it is decoded, and both the encoder input and the **thumbnail** are produced.
   - A file that changed while being read fails and is retried next run.
   - A file whose content hash is unchanged (only the timestamp moved) is just re-stamped.
   - **Thumbnails** go to `work_dir/thumbnails/ab/<content-hash>-t1.webp`: WebP q80, fit within a 512 px box, upright, never upscaled. This one-file-per-thumbnail store is local to the indexer; `publish` packs them into a few large files on the share.
   - Because thumbnails are keyed by content, duplicates share one and moves keep theirs. Changing `THUMB_VERSION` regenerates them without re-embedding.
   - A failed thumbnail does not cost the asset its embedding.
   - **Derived data** comes from the same decoded image: a duplicate signature, faces (when `faces = true`) and text (when `ocr = true`). An unchanged file that lacks one of them, because the feature was just enabled or its recipe changed, is read again once for it; it is not re-embedded.
   - A failing face detector or text recogniser never costs the file its embedding. That part is recorded as done-with-error, logged, counted (`faces_failed`, `text_failed`) and retried only with `--retry-errors` or a new recipe.
5. **Identity.** Each asset gets a random `asset_id` that stays fixed across content edits, moves and recipe changes. Identical files at different paths stay separate assets.
6. **Checkpoint.** Rows are written every 256 changes. A killed run loses at most the unflushed batch, and the next run continues where it stopped.
7. **Removal** only for roots whose enumeration completed. A root losing at least 20 assets and more than 25 % of its assets is refused (exit 4) unless `--allow-mass-removal` is given. This guards against an unmounted share that shows up as an empty directory.
8. **Retries.** A failing file is retried on each run while unchanged, up to three attempts, and then skipped until it changes (or `--retry-errors`).
9. **Orphaned roots.** Assets under root ids that are no longer configured are reported, never deleted.
10. **Places and duplicates.** GPS positions without a place name get one, and duplicate groups are rebuilt from the stored links. The published `duplicates` table is rewritten only when a group changed.

New summary counts: `derived` (unchanged files read again for derived data), `faces_found`, `texts_found`, `people_edits`, `places_named` and `duplicate_groups`. Counts that are zero are left out.

## Faces and people

**Detection and embedding.** InsightFace `buffalo_sc` runs on the CPU, one session pair per worker thread:
- **Detector:** SCRFD-500MF at a 640 px input, threshold 0.5.
- **Recogniser:** MobileFaceNet ArcFace, 512-d.
- **Input:** faces are found on the decoded, EXIF-oriented original and aligned from it, keeping the aspect ratio. Upstream squashed the image to 640×640 first (defect D4).
- **Stored:** each face's normalised box and detector score, published.
- **Private:** its embedding, in `work_dir/catalog-private`, never published.
- **Grouping:** only faces the detector is sure of (score ≥ 0.65) and that are at least 40 px across in the original are grouped. Smaller or weaker faces are kept but shown only as "Face" in the viewer.

**Grouping is conservative and incremental.**
- **Joining:** a new face joins the nearest existing group when its cosine similarity to that group's centroid reaches `faces.JOIN` (0.45). Otherwise it starts a new group.
- **Stable ids:** group ids never change, so a scheduled scan only places its new faces. There is no full-archive clustering pass, unlike upstream's DBSCAN (defect D7).
- **Splits over merges:** the same person may end up in two groups. Giving both the same name merges them, whereas a false merge would need faces removed by hand.

**Naming** is done in the browser (People view, or a face in the viewer) and only where `people_edits` is configured for it.
- **No shared writes:** the browser never writes the catalog. Each change is a new small JSON file in the edits folder.
- **Merging:** the indexer merges the files at the start of its next scan and moves them to `applied/`, then `--publish` delivers the names to every browser.
- **Preview:** the browser that made a change shows it at once.
- **Format:** files are plain JSON (`{"version": 1, "ops": [...]}`), so they can also be written by hand or by a script:

| Operation | Effect |
|---|---|
| `{"op": "name", "name": "Ann", "faces": [...], "clusters": [...]}` | The listed faces become Ann, *confirmed*. Other faces of the listed groups become Ann too, unless confirmed as someone else. A name that exists already (ignoring case) is the same person. |
| `{"op": "remove", "faces": [...]}` | Not this person: the faces become unnamed and move to a group of their own. |
| `{"op": "rename", "person": "<id>", "name": "Ann"}` | Renames. Renaming to an existing name merges the two people. |
| `{"op": "cover", "person": "<id>", "face": "<face id>"}` | The face that shows this person in the People view. If that photo goes, or its faces are found again with a new recipe, the picture is chosen automatically again. |

- **Suggested names:** a face that later joins a named group gets that person *unconfirmed*. The viewer marks it as suggested; uncertain matches are never presented as confirmed.
- **Face ids are stable:** an edit made against an older catalog still applies, and faces that disappeared since are ignored.
- **Recipe changes:** when `FACES_RECIPE` changes, faces are detected again. A new face overlapping an old one (IoU ≥ 0.5) on the same photo keeps its group, name and confirmation, so names survive model upgrades, as do faces explicitly removed from a person. A photo whose content changed starts afresh.

**Privacy.** Names and face boxes are published with the catalog; face embeddings are not. Give the edits folder the same restricted permissions as the catalog, writable only by the people who may name. On the indexing workstation it is local by default.

**License.** The `buffalo_sc` weights are for non-commercial research use only ([BASELINE.md](BASELINE.md#license-inventory-incomplete)).

## Duplicates

The same photo often exists several times: copied to two folders, resized for the web, exported from RAW to a subfolder, or saved as a proof stored sideways in its pixels. The gallery shows each such group once, marked "+N".

**How a file's signature is built.** It is a 32×32 grey image, normalised to zero mean and unit variance.

**When two files count as the same photo.** Their signatures must correlate at ≥ 0.99 in one of the four 90° rotations. Candidates come first from a cheaper 16×16 pass at ≥ 0.97.

**Why not the search embedding.** The SigLIP embedding cannot tell copies from bursts: neighbouring frames of a scene score 0.97–0.99 there, the same as a resized copy.

**Why metadata decides some cases.** Pixels cannot always tell a burst of a still scene from a copy. On the test set (one year of the archive), frames shot within one second reached a correlation of 0.993 even at 128×128. So two look-alike files are kept apart when:
- both have EXIF capture times and the times differ. Of 1,111 copies found there, none had a different time; or
- both names carry a camera frame number and the numbers differ (`IMG_1001` and `IMG_1002`).

Byte-identical files are always the same photo. A renamed export such as `Sunset.jpg` still matches its `IMG_1001.CR2`, because only one of the two names carries a number.

**Incremental.** Each new or changed photo is compared with every stored signature, and the links found are kept privately. Groups are their connected components.

**The primary member** is the one the gallery shows. It is chosen in this order:
1. a file with a camera date before an undated copy;
2. the most pixels;
3. a regular image before a RAW;
4. the shortest path.

Nothing is ever merged or deleted: every file stays an asset, and the "Copies" switch in the browser shows them all.

A flat image (a black frame, a blank page) has nothing to compare and is never grouped.

## Text in photos

With `ocr = true`, RapidOCR reads each photo, scaled to at most 1280 px. It runs PaddleOCR PP-OCRv4 detection and recognition as ONNX on the CPU, one engine per worker thread.
- **What is kept:** lines recognised with confidence ≥ 0.6, as text in the published `ocr` table.
- **How it is searched:** in the browser, words in "quotes" must appear in a photo's text or its file path.
- **Accuracy:** recognition is exact enough for signs, documents and screenshots. On the test set it read a banner in the background of an event's photos, often only in parts.
- **Install:** install it without its dependencies, because they name the CPU `onnxruntime` and would replace the accelerated one. The README's install steps do this.

## Places

GPS positions get the nearest place with at least 1000 inhabitants: city, region and country code.
- **Offline:** the lookup runs offline with `reverse_geocoder`, which bundles GeoNames data. It is LGPL, and the GeoNames data is CC BY; credit: GeoNames, geonames.org.
- **Names are approximate:** they are the nearest such place, so the Eiffel Tower is in "Vanves". Use them for filtering by place, not as an address.
- **Missing package:** without `reverse_geocoder`, positions stay unnamed and are named by a later scan once it is installed.
- **No map:** a map view would need map tiles from the internet or an offline tile set, which needs your approval first.

## Measured on the test set

The test set is a scratch copy of one year of the archive: 9,427 photos (2,332 of them CR2), read over SMB on the laptop from the earlier tests. Faces and text were filled in for an existing catalog: every original was read once more, and nothing was re-embedded.

**Time.** The pass took 83 minutes, about 1.9 files/s with 4 workers, mostly text recognition. Faces alone add about 0.1 s of CPU per photo. A rescan with nothing to do took 1.0 s.

**Faces.** 13,221 found. 386 groups have at least 3 photos and show in the People view.
- **Inspection:** the largest groups were looked at in contact sheets. They held one person each, including their weakest members (cosine 0.47–0.55 to the centroid).
- **Distinct people:** groups of different people had centroids at most 0.41 apart.
- **Splits:** two pairs of groups at 0.73 looked like one person split in two. Naming both merges them.

**Text.** Found in 2,907 photos. Much of it is a banner in the background of one event, read in parts, plus signs and T-shirt prints. Two quoted words from that banner find 60 photos.

**Duplicates.** 2,770 groups, hiding 2,914 files, so the gallery shows 6,513 tiles:
- 564 groups of byte-identical copies;
- 839 of a RAW plus a JPEG export in another folder;
- 1,367 of resized or re-encoded JPEGs.
- 667 of the hidden files had only a file date (2021). Before, they sorted to the top of the gallery.

**Share.** Publishing the new tables added 1.1 MB to the share.

## Catalog schema v4

The catalog is `work_dir/catalog/`: an embedded LanceDB directory plus `catalog.json`. The manifest records `schema_version`, `recipe_id`, `vector_dim`, counts and timestamps. Code in `catalog.py`.

`work_dir/catalog-private/` sits next to it and is never published. It holds:
- `face_vectors`: the face embeddings.
- `dup_edges`: the duplicate links.
- `derived`: per asset, the content hash, duplicate signature, and the face and text recipes already applied.

Schema history:
- v1 was the initial schema.
- v2 adds `assets.thumb`.
- v3 adds `assets.place_city`, `place_region` and `place_cc`, plus the `faces`, `people`, `duplicates` and `ocr` tables.
- v4 adds `people.cover`.

The indexer migrates older catalogs in place when it opens them, using LanceDB `add_columns`. Data missing after a migration (thumbnails, then faces, signatures and text) is filled in by the following scans without re-embedding. Read-only opens (`verify`, `search`, `scan --dry-run`, clients) never migrate and require the exact version.

`assets` (one row per successfully indexed file):

| Column | Meaning |
|---|---|
| `asset_id` | random hex id; the identity |
| `root_id`, `rel_path`, `filename` | location. `rel_path` is `/`-separated with the original spelling and Unicode. |
| `size`, `mtime_ns`, `content_hash` | change detection; BLAKE2b-160 of the file bytes |
| `media_type`, `width`, `height`, `orientation` | dimensions after EXIF orientation |
| `taken_at`, `taken_at_source` | ISO-8601 capture time and where it came from (see below) |
| `gps_lat`, `gps_lon`, `gps_source` | decimal degrees from `exif` or `takeout`; null when unknown (0,0 counts as unknown) |
| `camera_make`, `camera_model` | EXIF |
| `meta_json` | raw provenance: the EXIF time strings used, and the Takeout title, description, time and geo |
| `vector`, `vector_recipe` | 1024-d L2-normalised SigLIP2 embedding and the recipe that produced it |
| `indexed_at` | UTC time the row was (re)built |
| `thumb` | thumbnail key relative to the thumbnails directory (`ab/<hash>-t1.webp`); `""` if none |
| `place_city`, `place_region`, `place_cc` | nearest place to the GPS position; `""` without one |

`scan_errors` (one row per failing path):

| Column | Meaning |
|---|---|
| `key` | `root_id:rel_path` |
| `root_id`, `rel_path` | location |
| `size`, `mtime_ns` | fingerprint at failure time |
| `stage` | `scan`, `stat`, `read` or `decode` |
| `error` | the error message |
| `attempts` | failed attempts while the file was unchanged |
| `first_seen`, `last_seen` | UTC timestamps |

**Capture time:**
- **Source order:** EXIF `DateTimeOriginal`, then `DateTimeDigitized`, then a Google Takeout sidecar, then file mtime.
  - Only exact-name sidecars are used: `<file>.json` or `<file>.supplemental-metadata.json`. If both exist, neither is attached.
- **EXIF times** stay as naive wall-clock time unless EXIF records an offset (`2018-06-01T14:03:22+02:00`).
- **Takeout and mtime values** are UTC instants (`…Z`). No timezone is ever guessed.
- **Sorting** on the first 19 characters orders mixed sources to within a few hours. `taken_at_source` tells the browser how much to trust each value. Note that mtime on Takeout exports is the export time.

All searchable columns of a photo live in one table. LanceDB has no joins, and date, folder, place and recipe filters must apply as prefilters to the vector search.

Faces, names and text live in their own tables, so that a scan which finds a new face, or a name given in the browser, never rewrites photo rows (and their 3 KB vectors). Browsers turn a person or text filter into a list of asset ids, applied as an `asset_id IN (...)` prefilter.

| Table | Columns |
|---|---|
| `faces` | `face_id`, `asset_id`, `box` (x1, y1, x2, y2 in 0..1 of the upright image), `score`, `cluster` (group id; `""` = not grouped), `person` (`""` = unnamed), `confirmed` |
| `people` | `person_id`, `name`, `cover` (the chosen face id; `""` picks automatically) |
| `duplicates` | `asset_id`, `group` (the primary's asset id), `primary`; only files with copies have a row |
| `ocr` | `asset_id`, `text`; only photos with text have a row |

## Scheduling

Run as an account that can read the photo shares. Use **UNC paths** in the config: scheduled tasks do not see interactive mapped drive letters.

**Windows Task Scheduler:** the packaged indexer and a per-user task that needs no stored password are in [DEPLOYMENT.md](DEPLOYMENT.md#scheduling). For a dedicated account (from an elevated prompt; `/ru` names the account that has share access):

```bat
schtasks /create /tn "Lupa index" /sc daily /st 02:30 /ru DOMAIN\photoindex /rp * ^
  /tr "\"C:\Lupa\.venv\Scripts\python.exe\" C:\Lupa\lupa_index.py scan --publish --config C:\Lupa\indexer.toml"
```

Leave "Run whether user is logged on or not" enabled. A second trigger while a run is in progress exits with code 3; Task Scheduler's own "do not start a new instance" setting works as well.

**Linux (systemd timer)**, e.g. on the LAN box. Mount the share read-only with credentials in `/etc/fstab` (or use autofs). Do not point a root at a mount point that can silently be an empty directory without the mass-removal guard noticing.

```ini
# /etc/systemd/system/lupa-index.service
[Unit]
Description=Lupa photo indexer
RequiresMountsFor=/mnt/photos
[Service]
Type=oneshot
User=lupa
ExecStart=/opt/lupa/.venv/bin/python /opt/lupa/lupa_index.py scan --publish --config /etc/lupa/indexer.toml
SuccessExitStatus=4

# /etc/systemd/system/lupa-index.timer
[Timer]
OnCalendar=*-*-* 02:30
Persistent=true
[Install]
WantedBy=timers.target
```

Then run `systemctl enable --now lupa-index.timer`.
`SuccessExitStatus=4` keeps an offline root from marking the unit failed. Drop it if you want an alert for that case.
The cron equivalent is `30 2 * * * lupa /opt/lupa/.venv/bin/python /opt/lupa/lupa_index.py scan --publish --config /etc/lupa/indexer.toml`.

## Known limits

- **Memory:** the whole path index is held in memory during a scan, about 100 bytes per asset.
- **Hash audits:** there is no periodic audit for files changed in place with identical size and mtime. `scan --full` covers it.
- **Sidecar edits:** a sidecar edited without touching its photo is not re-read until the photo changes or `--full` is used.
- **Pipelining:** reading and decoding run in parallel threads, but each batch finishes before the encoder runs. There is no pipelining across batches yet.
- **Vector index:** search is exact (brute force). Choosing an ANN index is part of the scale benchmarks.
- **HEIC rotation:** the HEIC path relies on libheif applying rotation and pillow-heif resetting the EXIF orientation. This needs a check against real iPhone samples.
- **RAW coverage:** RAW orientation and metadata are verified on one sample per format. Portrait shots from dedicated cameras (non-zero LibRaw `flip` with a preview that carries no orientation tag) need a check against your own files.
- **CR3 make/model:** CR3 make/model come from `CMT1`. Its GPS (`CMT4`) is not read yet.
- **Face memory:** a scan holds every face embedding (2 KB per face) and every duplicate signature (2 KB per photo) in memory. At 500k photos that is about 2–3 GB, so an ANN index is the next step past that.
- **No re-splitting:** face groups are never re-split automatically. A wrong face is removed by hand ("not them").
- **OCR cost:** OCR roughly halves indexing throughput on a 4-core laptop. It is off by default.
