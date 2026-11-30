# lupa-index: headless indexer

The indexer builds and updates a catalog from configured photo roots. It needs no display, no Qt and no server process, and is meant to run as a scheduled task.
Originals are only ever opened for reading.
It writes to a **local** working catalog. Publishing that catalog to the NAS is the next milestone (`publish`, not implemented yet).

## Commands

```text
python lupa_index.py scan   --config indexer.toml            incremental scan (the scheduled operation)
python lupa_index.py scan   --config indexer.toml --full     re-read, re-hash, re-embed everything; keeps asset ids
python lupa_index.py scan   --config indexer.toml --dry-run  enumerate and report the plan; no lock, no model, no writes
python lupa_index.py verify --config indexer.toml            integrity check of the working catalog
python lupa_index.py search --config indexer.toml "dog on the beach" -n 20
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
| 4 | Finished, but a root was unavailable, scanned only partially, or a mass removal was refused |
| 5 | `verify` found problems |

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
- **Indexed formats** are JPEG, PNG, WebP, BMP, TIFF, GIF (first frame), AVIF, and HEIC/HEIF via `pillow-heif`.
  - Anything else (RAW, video, sidecar JSON) is counted under `ignored_extensions` in the summary rather than silently skipped.
  - Video support is deferred.

## How a scan works

1. **Enumerate** every root, recording size and `mtime_ns`.
   - Symlinks and junctions are not followed.
   - A file whose name differs from a sibling only by letter case is rejected and recorded as an error. Windows clients could not tell the two apart.
   - A root that is missing is marked `unavailable`. One with an unreadable directory is marked `partial`. Neither root gets any removals.
2. **Diff** against the catalog. A file is unchanged when its size and `mtime_ns` match and its vector was made with the current `embedding.RECIPE_ID`; unchanged files are never re-read. A recipe change re-embeds the affected rows and keeps their asset ids.
3. **Moves.** New files whose size matches a vanished asset are hashed first. When exactly one new file and exactly one vanished asset share a content hash, the asset keeps its id, vector and metadata under the new path. Any ambiguity means "new asset" plus "removed asset", never a guess.
4. **Process** new and changed files. Each file is read once: it is hashed (BLAKE2b-160), its metadata is extracted, and it is decoded and embedded, all from the same bytes. A file that changed while being read fails and is retried next run. A file whose content hash is unchanged (only the timestamp moved) is just re-stamped.
5. **Identity.** Each asset gets a random `asset_id` that stays fixed across content edits, moves and recipe changes. Identical files at different paths stay separate assets.
6. **Checkpoint.** Rows are written every 256 changes. A killed run loses at most the unflushed batch, and the next run continues where it stopped.
7. **Removal** only for roots whose enumeration completed. A root losing at least 20 assets and more than 25 % of its assets is refused (exit 4) unless `--allow-mass-removal` is given. This guards against an unmounted share that shows up as an empty directory.
8. **Retries.** A failing file is retried on each run while unchanged, up to three attempts, and then skipped until it changes (or `--retry-errors`).
9. **Orphaned roots.** Assets under root ids that are no longer configured are reported, never deleted.

## Catalog schema v1

The catalog is `work_dir/catalog/`: an embedded LanceDB directory plus `catalog.json`. The manifest records `schema_version`, `recipe_id`, `vector_dim`, counts and timestamps. Code in `catalog.py`.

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
  /tr "\"C:\Lupa\.venv\Scripts\python.exe\" C:\Lupa\lupa_index.py scan --config C:\Lupa\indexer.toml"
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
ExecStart=/opt/lupa/.venv/bin/python /opt/lupa/lupa_index.py scan --config /etc/lupa/indexer.toml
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
The cron equivalent is `30 2 * * * lupa /opt/lupa/.venv/bin/python /opt/lupa/lupa_index.py scan --config /etc/lupa/indexer.toml`.

## Known limits

- **Memory:** the whole path index is held in memory during a scan, about 100 bytes per asset.
- **Hash audits:** there is no periodic audit for files changed in place with identical size and mtime. `scan --full` covers it.
- **Sidecar edits:** a sidecar edited without touching its photo is not re-read until the photo changes or `--full` is used.
- **Pipelining:** reading and decoding run in parallel threads, but each batch finishes before the encoder runs. There is no pipelining across batches yet.
- **Vector index:** search is exact (brute force). Choosing an ANN index is part of the scale benchmarks.
- **HEIC rotation:** the HEIC path relies on libheif applying rotation and pillow-heif resetting the EXIF orientation. This needs a check against real iPhone samples.
