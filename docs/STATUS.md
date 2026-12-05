# Implementation status

This report covers the NAS fork after handoff §14 steps 1–6 (branch `nas`).
- Platforms: Windows 11 x64 for both programs. The indexer also runs from source on Ubuntu 24.04 with a CUDA GPU, which is where the production index is made (the model needs CUDA; see below). No frozen Linux or macOS builds.
- Test data: unit and integration tests on synthetic images, plus a scratch copy of one year of the archive (9,429 files) on the target NAS.

## Deliverables (handoff §15)

| Deliverable | Where |
|---|---|
| Source fork with pinned upstream revision | this repository: `v1.0.0` (4aa1e4b) + branch `nas`; README |
| Reproducible build, dependency lock | `requirements-lock.txt`, `lupa.spec`; docs/DEPLOYMENT.md#build |
| Two entry points | `lupa_index.py` / `lupa-index.exe`, `lupa_browser.py` / `Lupa.exe` |
| Example configurations | `indexer.example.toml`; `browser.toml` in docs/PUBLISHING.md#clients |
| Tests | `tests/`, run with `pytest tests` (46 tests) |
| Benchmarks | docs/PUBLISHING.md#acceptance-results-on-the-real-nas, docs/BROWSER.md#measured-performance, docs/INDEXER.md#measured-on-the-test-set; `tools/bench_browser.py` |
| Model and licence inventory | docs/BASELINE.md; model checksums in docs/DEPLOYMENT.md |
| Catalog schema and migrations | docs/INDEXER.md#catalog-schema-v3 (`catalog.MIGRATIONS`) |
| Windows scheduling | docs/DEPLOYMENT.md#scheduling; Linux in docs/INDEXER.md#scheduling |
| NAS permissions and layout | docs/PUBLISHING.md#layout-on-the-share, docs/DEPLOYMENT.md#nas-layout-and-permissions |
| Deployment guide | docs/DEPLOYMENT.md |
| Recovery and rollback | docs/DEPLOYMENT.md#recovery-and-rollback |
| Manual GUI smoke test | docs/BROWSER.md#manual-smoke-test |

## Acceptance tests (handoff §13)

| Test | Result |
|---|---|
| Fresh index and scheduled rerun | **Passed.** Tests, and the NAS test copy: a rerun with nothing new takes about 1 s, and nothing is re-embedded. |
| Corrupt image in a batch | **Passed.** The upstream misassociation defect was fixed, with a regression test (`test_failed_decode_does_not_shift_embeddings`). Two damaged files on the NAS are recorded as errors. |
| Added, changed, renamed, deleted files | **Passed** (tests). Moves keep their asset id; copies stay separate assets and are grouped as duplicates. |
| Missing or partly unreadable root | **Passed** (tests): nothing is removed, nothing is published, exit code 4. |
| Different path mappings and Unicode | **Partly.** Roots are ids, and each PC can remap them in `browser.toml`. Paths keep their Unicode spelling. `Lupa.exe` from the share worked on a second PC (owner's test); a remapped root has not been tried there. |
| Indexer powered off | **Passed.** Browsers read only the published catalog, and also work from their cache when the share is gone. |
| Two readers during a publication | **Passed** with two processes on one PC: about 2,800 opens, 4 publications, no error. Two separate PCs not yet tried. |
| Interrupted upload | **Passed.** The publisher was killed mid-upload; clients kept the previous generation. |
| Read-only credentials | **Partly.** Using a NAS account that can only read the shares, the packaged `Lupa.exe` downloaded a small published catalog, its query model included, and searched it. The desktop window under that account has not been tried. The browser has no code that writes to the share. |
| Model mismatch | **Passed** (test): refused with an explicit message, never scored. A browser with a compatible cached catalog keeps using that. |
| Large catalog | **Passed** to 500k synthetic photos, with bounded memory and no per-photo widgets. Exact search reaches 1 s at 500k. |
| EXIF orientation and date, sidecars | **Passed** (tests), including RAW. HEIC rotation still needs real iPhone samples. |
| Face reclustering | **Passed** (tests): names survive a new face recipe and a `restore`. Faces that join a named group later stay unconfirmed. |
| Semantic relevance | **Partly.** The model is now SigLIP 2 Large-384 (docs/BASELINE.md). Embeddings match the Hugging Face reference (fidelity test). No labelled query set has been scored against the upstream baseline. |
| Offline operation | **Passed** by design: no network access except the shares. Geocoding and text recognition are offline. |
| Packaged programs (step 6) | **Passed** on this laptop and the NAS. The built indexer scanned, recognised text, published and restored. The scheduled task ran with result 0. `Lupa.exe` from the share found its catalog by itself, and its search results and scores matched the source version. Rebuilt for the Large-384 model: on a catalog published by the Linux indexer, its results again matched the source version. |

## Not implemented

- **Map view:** approved as MapLibre inside the browser, reading offline PMTiles files on the share. The OpenStreetMap vector tiles and a regional aerial imagery set are downloaded (`tools/fetch_tiles.py` fetches imagery); the view itself is not built.
- **ANN vector index:** search is exact. It is fine to about 400k photos, and slows linearly beyond that.
- **Linux and macOS builds:** only the Windows build is frozen. The Linux indexer runs from a source checkout.
- **Image search with an outside picture:** "find similar" works for photos in the catalog only.
- **Labelled relevance evaluation:** see the acceptance table.
- **Multi-select and batch actions in the browser.**
- **The upstream gallery** (`main.py`) is still in the tree, unchanged, separate from the catalog.

## Known defects and limits

The full list is in docs/INDEXER.md#known-limits; the most relevant:

- **DirectML and the Large-384 model:** both encoders fail on DirectML. The Windows indexer cannot index with this model until that is fixed, and browsers encode queries on the CPU (0.3–0.4 s each).
- **Query model download:** each PC fetches 2.3 GB once per model change.
- **Large-archive memory:** a scan keeps every face embedding and duplicate signature in memory, about 2–3 GB at 500k photos.
- **People view at very large scale:** at 750k faces it takes about 4 s to load, off the UI thread.
- **App updates and backups:** updating the browser on the share rewrites about 650 MB. Each PC then copies the new build once, about 27 s at its next start.
- **Security warning on IP-addressed shares:** Windows asks before every start until the address is added to the Local intranet zone (docs/DEPLOYMENT.md).
- **Duplicates without metadata:** two near-identical burst frames with neither EXIF times nor frame numbers are grouped as copies.
- **Exports in subfolders:** JPEG exports kept in a subfolder are not paired with their RAW; they show as a duplicate group instead.
- **After a `restore`:** unnamed face groups may split differently.

## Deferred by the owner

- **Read-only NAS account:** the desktop window under that account (see above).
- **A second PC:** the basic run passed. Path remapping, Unicode paths and readers on two machines during a publication are untested.
- **Production indexing:** now authorized. It runs on the Linux workstation; earlier runs used the scratch copy.
