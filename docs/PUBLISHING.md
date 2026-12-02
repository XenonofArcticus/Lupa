# Publishing to the NAS and reading it from any machine

The indexer builds its catalog on local disk and **publishes** an immutable, validated copy (a "generation") to the share.
Clients (`lupa_browser.py`, and the desktop GUI next) only ever read from the share. They assemble the current generation in a per-user local cache and query that copy.
Search keeps working when the indexing machine is off. It also keeps working when the share is unreachable, from the last good cached generation.

## Layout on the share

Everything lives under one directory, `publish_dir`. Back it up or exclude it as a unit. Nothing is ever written next to the photos: the indexer only reads the photo roots, and the configuration refuses a `work_dir` or `publish_dir` inside a photo root.

```text
\nas\PhotoSearch\                 publish_dir
  generations\<id>.json           one generation: format, min_client, schema_version, recipe_id, counts, root share
                                  paths, catalog files (relative path -> size + SHA-256), model files, thumbnail packs.
                                  Ids are time-ordered; the newest one is the current generation.
  blobs\<sha256>                  immutable, content-addressed: LanceDB catalog files, thumbnail packs, query model files
  app\win-x64\Lupa.exe            the browser, run from the share (DEPLOYMENT.md)
```

**Backup-friendly by construction.** A publish adds new blobs plus one small generation file. It never modifies, replaces or renames onto an existing file.
- **No pointer file:** there is none to replace. Over SMB, renaming onto a file that clients keep opening was measured to fail for as long as they keep opening it (see the results below). Readers therefore can never block the publisher.
- **Rolling back:** delete the newest generation file(s); clients then pick the previous one.
- **Catalog:** stored as LanceDB fragments of at most 4096 rows (about 13 MB each, `catalog.FRAGMENT_ROWS`). Full fragments keep their bytes, so they keep their blob. Adding photos uploads only the newest, partly filled fragment plus the new rows.
- **Thumbnails:** WebP, 512 px box, stored in **packs** of up to 64 MB (about 2000 thumbnails). Each pack carries its own table of contents at its end, so no ever-growing index file exists. New thumbnails always go into new packs.
- **When a pack is rewritten:** only when more than half of it belongs to deleted or changed photos, or when 8 packs under 16 MB have piled up from incremental publishes. Those small packs are then merged, so the backup re-upload stays bounded and rare.
- **Example:** 100k photos come to roughly 25 catalog blobs plus about 50 packs, not 100k files.

**Permissions:** enforce read-only access with SMB permissions, not just the absence of write code in the client.

| Account | `PhotoSearch` share | Photo shares |
|---|---|---|
| indexer account | read + write | read |
| everyone else | read | read |

Catalog, thumbnails and face data are private: restrict the share to the people who may see the photos.

## `publish`

The command is `python lupa_index.py publish --config indexer.toml`. Scheduled tasks use `scan --publish` instead, which publishes only when every root scanned fully. Otherwise the previous generation stays current and the exit code is 4.

The steps run in order. A failure at any step before 6 exits with code 6, and the previous generation stays current.

1. Compact the working catalog (small fragments only) down to its latest version, under the indexer lock. Its directory is then a self-contained snapshot.
2. Hash every catalog file and the query model files (text encoder and tokenizer). Upload the blobs the share does not have yet. Each upload goes to a temporary name, is re-hashed on the share, and is then renamed to its digest.
3. Read the tables of contents of the current generation's thumbnail packs. Keep the packs that are still mostly live, then write the missing thumbnails (plus the live ones from retired packs) into new packs. These are verified the same way.
4. Check that every blob the new generation references exists on the share with the right size.
5. Pick an id strictly newer than every existing one, so publishes in the same second or after the clock was set back still sort correctly.
6. Write `generations/<id>.json` under a temporary name, then rename it to its new name. That rename is the moment the generation goes live.
7. Collect garbage:
   - delete generation files beyond the newest 3, never the current one and never anything younger than 24 h;
   - delete blobs and temporary files that no remaining generation references, once older than 24 h;
   - a deletion that fails, for example because a client still has a pack open, is retried at the next publish.

## Clients

```text
python lupa_browser.py status [--publish-dir \\nas\PhotoSearch] [--config browser.toml] [--cache-dir DIR]
python lupa_browser.py search "birthday cake" [-n 20] [...]
```

Exit codes: 0 OK, 1 failure, 2 usage error, 3 the share was unavailable or invalid so the result came from the local cache.

**Finding the catalog**, in order:
1. `--publish-dir`.
2. `publish_dir` in the settings file: `--config`, or the per-user `browser.toml` at `%APPDATA%\Lupa\browser.toml`, `~/.config/lupa/browser.toml` or `~/Library/Application Support/Lupa/browser.toml`.
3. Walking up from the program's own location. A client launched from `\\nas\PhotoSearch\app\...` finds the share (the directory with `generations` and `blobs`) without any configuration.

```toml
# browser.toml: every key optional
version = 1
publish_dir = '\\nas\PhotoSearch'
# cache_dir = 'D:\LupaCache'
# people_edits = '\\nas\PhotoSearchEdits'   # naming people: the indexer's people_edits folder (else naming is off)
[roots]                       # this machine reaches a root differently from the published share path
family = '/mnt/photos/Family'
```

**Cache:** the default is `%LOCALAPPDATA%\Lupa\cache`, `~/.cache/lupa` or `~/Library/Caches/Lupa`.
- A generation is assembled in a staging directory from the share's blobs, verified byte-for-byte against the SHA-256s in the generation file, and only then activated.
- Catalog files that an earlier cached generation already has are copied locally instead of over the network. A new generation therefore costs about the same as a publish: the changed fragments.
- The query model files are fetched by their SHA-256, once per model version, about 1.2 GB in total.
- Thumbnails are not cached. They are read on demand from the packs on the share: one open handle per pack, and one ranged read per thumbnail.
- The newest two generations are kept.
- Nothing is ever written to the share.

**Fallback:** the client falls back to the last good cached generation and reports `cached_only` and the reason when:
- the share is unreachable, or has no generation;
- a file fails its checksum;
- the manifest needs a newer client;
- the catalog was built with a different embedding recipe (no scores are ever computed across recipes).

**Pinning:** an open generation is a local, read-only copy. Publishing a new one never changes it under a running query. Reopening picks up the new one.

**Original paths:** they are built from the root's share path (from `[[roots]] share_path` in the indexer config, defaulting to the indexer's own path) plus the stored relative path. Any path from the share that would escape its base directory is rejected.

## Acceptance results on the real NAS

Measured on the target NAS over SMB from a Windows 11 laptop on the same LAN. The test set was a scratch copy of one year of the archive: 9,429 indexable files (JPEG, Canon CR2, a few TIFF), 15+ GB.

**Indexing:** scanning over SMB with DirectML ran at about 5 to 18 files/s.
- The low end was while the folder was still being copied in and other tests loaded the NAS.
- A no-change rescan took 14 s, of which enumerating about 10k files over SMB was about 1 s.
- Files that changed during the copy were picked up on the next run.
- Two genuinely damaged files (a truncated JPEG, and a 585 KB NEF that LibRaw cannot read) are recorded as scan errors with retry limits.

**Publication:** the first publish wrote 1.45 GB in 159 s, including re-reading everything to verify it:
- 1.08 GB text encoder and 34 MB tokenizer, uploaded once;
- 30 MB catalog;
- 8,722 thumbnails in 4 packs, about 250 MB.

The share then held 16 files. The earlier one-file-per-thumbnail layout had 8,746.

| Change | Bytes added on the share | Existing files changed |
|---|---|---|
| nothing (nightly no-op) | 4 KB | none |
| +18 photos | 491 KB (one small pack, one small fragment) | none |
| −18 photos | 2.8 KB (the now-dead pack is dropped later by garbage collection) | none |

**Pointer replacement over SMB (the reason there is no `CURRENT.json`):**
- Setup: two reader processes polled a pointer file nonstop, about 190 opens/s each.
- `os.replace` onto the pointer failed with "access denied" on all 20 retries over about 47 s. The readers themselves never saw an error.
- On local NTFS the same test let replaces through after retries (median 0.8 s).
- The current design never renames onto an existing file.

**Readers during publication:** 2 client processes opened the catalog about 2,800 times in a loop while 4 generations were published.
- Every open succeeded.
- Both readers saw every generation, in order, never going backwards.
- No publish was delayed.

**Interrupted upload:** the publisher was killed while uploading.
- What remained were completed catalog blobs plus a temporary model file. No generation file existed, so clients kept their previous state.
- The next publish completed normally.
- Garbage collection removed the leftover temporary file once its grace period had passed.

**Client:**
- **Start-up from an empty cache:** 16.8 s, mostly the one-time 1.1 GB model download.
- **Warm start:** 3.7 s, mostly interpreter start-up.
- **Next generation:** only the changed catalog files are fetched. Unchanged ones are copied from the local cache.
- **Loading the 1.1 GB text encoder:** dominates a one-shot CLI search at about 16 s. A GUI loads it once.

**Thumbnails:**

| | Size (median) | Qt decode | Read over SMB, sequential |
|---|---|---|---|
| WebP q80 (chosen) | 27.2 KiB | 2.8 ms | 2.1 ms from a pack (15.6 ms as one file each) |
| JPEG q85 | 39.7 KiB | 1.7 ms | |
| JPEG q80 | 33.9 KiB | | |

Reading the tables of contents of all packs costs about 90 ms once per session.

## Still to verify

- **Read-only credentials end to end:** needs a read-only NAS account.
- **Two separate machines reading during a publication:** so far this was two processes on one machine.
- **A real network drop:** so far a killed process stood in for one.
