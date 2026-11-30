# Publishing to the NAS and reading it from any machine

The indexer builds its catalog on local disk and **publishes** an immutable, validated copy (a "generation") to the share.
Clients (`lupa_browser.py`, and the desktop GUI next) only ever read from the share. They copy the current generation into a per-user local cache and query that copy.
Search keeps working when the indexing machine is off. It also keeps working when the share is unreachable, from the last good cached generation.

## Layout on the share

```text
\\nas\PhotoSearch\                       publish_dir
  CURRENT.json                          {format, generation, manifest_sha256, published_at}: replaced last, atomically
  generations\<id>\MANIFEST.json        format, min_client, schema_version, recipe_id, model sha256s, counts,
                                        root share paths, thumbnail format, size + sha256 of every catalog file
  generations\<id>\catalog\             LanceDB snapshot (latest version only, self-contained)
  thumbnails\ab\<content-hash>-t1.webp  shared by all generations, immutable, content-addressed (512 px box, WebP)
  models\<sha256>\text_encoder.onnx     the exact model files a generation was built with, content-addressed
  app\...                               (later) portable client builds per platform
```

**Permissions:** enforce read-only access with SMB permissions, not just the absence of write code in the client.

| Account | `PhotoSearch` share | Photo shares |
|---|---|---|
| indexer account | read + write | read |
| everyone else | read | read |

Catalog, thumbnails and face data are private: restrict the share to the people who may see the photos.

## `publish`

The command is `python lupa_index.py publish --config indexer.toml`. Scheduled tasks use `scan --publish` instead, which publishes only when every root scanned fully. Otherwise the previous generation stays current and the exit code is 4.

The steps run in order. A failure at any step before 9 exits with code 6, and the previous generation stays current.

1. Compact the working catalog down to its latest version (under the indexer lock), so its directory is a self-contained snapshot.
2. Hash the model files, and upload any the share does not have yet under `models/<sha256>/`.
3. Upload thumbnails the share lacks. One directory listing per prefix decides which ones those are.
4. Copy the snapshot to `generations/.staging-<id>/`, together with a `MANIFEST.json` that holds a SHA-256 for every file.
5. Validate what actually landed on the share: re-hash every file, open the catalog read-only, and compare row counts, the vector dimension, and that every referenced thumbnail exists.
6. Rename `.staging-<id>` to `<id>`.
7. Write `CURRENT.json` to a temporary file and `os.replace` it over the old one. On Windows/SMB a reader holding the file open causes a sharing violation, so this is retried briefly.
8. Collect garbage. Generations beyond the newest 3 are deleted, except CURRENT and anything younger than 24 h. Abandoned `.staging-*` directories go too. A deletion that fails because a client is still copying is retried at the next publish.
9. *(Not implemented yet.)* Shared thumbnails are never collected. They only grow by the thumbnails of changed or deleted photos.

## Clients

```text
python lupa_browser.py status [--publish-dir \\nas\PhotoSearch] [--config browser.toml] [--cache-dir DIR]
python lupa_browser.py search "birthday cake" [-n 20] [...]
```

Exit codes: 0 OK, 1 failure, 2 usage error, 3 the share was unavailable or invalid so the result came from the local cache.

**Finding the catalog**, in order:
1. `--publish-dir`.
2. `publish_dir` in the settings file: `--config`, or the per-user `browser.toml` at `%APPDATA%\Lupa\browser.toml`, `~/.config/lupa/browser.toml` or `~/Library/Application Support/Lupa/browser.toml`.
3. Walking up from the program's own location. A client launched from `\\nas\PhotoSearch\app\...` finds the share's `CURRENT.json` without any configuration.

```toml
# browser.toml: every key optional
version = 1
publish_dir = '\\nas\PhotoSearch'
# cache_dir = 'D:\LupaCache'
[roots]                       # this machine reaches a root differently from the published share path
family = '/mnt/photos/Family'
```

**Cache:** the default is `%LOCALAPPDATA%\Lupa\cache`, `~/.cache/lupa` or `~/Library/Caches/Lupa`.
- A generation is downloaded into a staging directory, verified byte-for-byte against `MANIFEST.json` (whose own hash is in `CURRENT.json`), and only then activated.
- The model files named in the manifest are fetched by their SHA-256. They are fetched once per model version, about 1.4 GB in total, and are what the text query is encoded with.
- The newest two generations are kept.
- Nothing is ever written to the share.

**Fallback:** the client falls back to the last good cached generation and reports `cached_only` and the reason when:
- `CURRENT.json` is unreachable;
- a file fails its checksum;
- the manifest needs a newer client;
- the catalog was built with a different embedding recipe (no scores are ever computed across recipes).

**Pinning:** an open generation is a local, read-only copy. Publishing a new one never changes it under a running query. Reopening picks up the new one.

**Original paths:** they are built from the root's share path (from `[[roots]] share_path` in the indexer config, defaulting to the indexer's own path) plus the stored relative path. Any path from the share that would escape its base directory is rejected.

## Still to verify on the real NAS

The tests use local directories in place of the share. The handoff's acceptance list needs the target NAS and SMB configuration for:
- atomicity of `CURRENT.json` replacement over SMB, and what a reader sees mid-replace;
- sharing violations between a reader and the publisher, and the retry timing;
- an interrupted upload (network drop);
- two machines reading during a publication;
- read-only credentials end to end;
- copy and start-up times over the LAN, and JPEG vs WebP thumbnail size and latency.
