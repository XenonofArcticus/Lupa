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
python lupa_index.py search  --config indexer.toml "dog on the beach" -n 20
```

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
- Logs go to stderr.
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
5. **Identity.** Each asset gets a random `asset_id` that stays fixed across content edits, moves and recipe changes. Identical files at different paths stay separate assets.
6. **Checkpoint.** Rows are written every 256 changes. A killed run loses at most the unflushed batch, and the next run continues where it stopped.
7. **Removal** only for roots whose enumeration completed. A root losing at least 20 assets and more than 25 % of its assets is refused (exit 4) unless `--allow-mass-removal` is given. This guards against an unmounted share that shows up as an empty directory.
8. **Retries.** A failing file is retried on each run while unchanged, up to three attempts, and then skipped until it changes (or `--retry-errors`).
9. **Orphaned roots.** Assets under root ids that are no longer configured are reported, never deleted.

## Catalog schema v2

The catalog is `work_dir/catalog/`: an embedded LanceDB directory plus `catalog.json`. The manifest records `schema_version`, `recipe_id`, `vector_dim`, counts and timestamps. Code in `catalog.py`.

Schema history:
- v1 was the initial schema.
- v2 adds `assets.thumb`.

The indexer migrates older catalogs in place when it opens them, using LanceDB `add_columns`. Thumbnails missing after a migration are backfilled on the next scan without re-embedding. Read-only opens (`verify`, `search`, `scan --dry-run`, clients) never migrate and require the exact version.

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
| `vector`, `vector_recipe` | 768-d L2-normalised SigLIP2 embedding and the recipe that produced it |
| `indexed_at` | UTC time the row was (re)built |
| `thumb` | thumbnail key relative to the thumbnails directory (`ab/<hash>-t1.webp`); `""` if none |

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

All searchable columns live in one table. LanceDB has no joins, and date, folder and recipe filters must apply as prefilters to the vector search. Faces, people, OCR and thumbnails come in later schema versions.

## Scheduling

Run as an account that can read the photo shares. Use **UNC paths** in the config: scheduled tasks do not see interactive mapped drive letters.

**Windows Task Scheduler** (from an elevated prompt; `/ru` names the account that has share access):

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
