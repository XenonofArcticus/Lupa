# Lupa upstream baseline: investigation notes

Investigated 2026-11-30 with a static review plus a runtime check of upstream on Windows 11 (Quadro RTX 3000 Max-Q 6 GB, DirectML).
No production photos were used: only scikit-image samples and synthetic images.

## Pinned upstream

| | Commit | License |
|---|---|---|
| tag `v1.0.0` (release 2026-07-05) | `4aa1e4b8de6c01fee46684930cf023369fe6b5eb` | **GPL-3.0** |
| `main` HEAD (2026-07-09) | `94e7a9f36645573f67cfaf4975ddfd28e450bb5f` | PolyForm Noncommercial 1.0.0 |

**This fork is branch `nas` from `4aa1e4b`.**
The code is functionally identical between the two upstream commits. HEAD only moves files into `src/`, fixes the imports, rewrites the README and swaps the LICENSE.
The GPL-3.0 grant on `4aa1e4b` is not revocable, so the fork takes GPL terms from the tag and includes no later upstream commits. This is not legal advice.
The upstream PolyForm text names `Required Notice: Copyright (c) 2026 Lucas Olivares Pérez`.

## Release artifact (reference models)

`Lupa_Windows_x64_Portable.zip` has sha256 `9d6a0ecbc1ef8f7f978e78a64c6fbf3bf98065850b8c845e1fc2a1ac31b61625`, which matches the GitHub release digest.

| File (`models/` in the zip) | sha256 | Notes |
|---|---|---|
| `model.onnx` (1.50 GB) | `6fc904b8cd8051d4e1a93bd7b3737cbf37a415c285419dec72d8b095ee44c857` | SigLIP2 base patch16-224, fp32. Exported by transformers 4.57.6. One combined graph. |
| `tokenizer.json` | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` | Gemma tokenizer. `<pad>`=0, `<eos>`=1, `<bos>`=2. Ships padding to 64 with id 0 and appends EOS. |
| `config.json` | `0adc992f983338576e0b89b080cc58371e9bcfda24c7d7c4aa7b771e827276a3` | |
| `preprocessor_config.json` | `0540e59bcd8f44c3d097169b846c4745186805fce5a876036f3f8c6d9edfcc32` | Resize 224×224 bilinear (no aspect preservation), rescale 1/255, mean/std 0.5 |
| `buffalo_sc/det_500m.onnx` | (2.5 MB) | SCRFD-500MF face detector |
| `buffalo_sc/w600k_mbf.onnx` | (13.6 MB) | MobileFaceNet ArcFace, 512-d |

Combined-graph I/O: inputs `input_ids[int64, N×64]` and `pixel_values[float, N×3×224×224]`. Outputs are `logits_per_image`, `logits_per_text`, `text_embeds[N×768]` and `image_embeds[N×768]`.

Split encoders produced by `tools/split_siglip_onnx.py` (onnx 1.23.2; the tool was removed with the model change below):

| File | Size | sha256 |
|---|---|---|
| `image_encoder.onnx` | 355 MiB | `49ae4b88da1d33a854028f27d9211330cef00366ca09d515ff1ae8c44b13f57f` |
| `text_encoder.onnx` | 1,077 MiB (the 256k×768 vocabulary table is about 750 MiB of that) | `536d6f963cf6060636db7dcc213d01a0d81792eadaae8e596f876a6e8eac04a4` |

Similarity is the dot product of L2-normalised vectors. LanceDB `metric("dot")` reports `_distance = 1 − dot`, so lower is better.

## License inventory (incomplete)

- Lupa code: GPL-3.0 (see above).
- SigLIP2 weights: Apache-2.0.
- InsightFace **buffalo_sc** weights: non-commercial research only.
  - Upstream's README wrongly names buffalo_l; buffalo_sc is what ships and loads.
  - The insightface Python package is licensed separately. It resolved to 2.1 here; the version upstream built with is unknown.
- PySide6 LGPL-3.0, LanceDB Apache-2.0, ONNX Runtime MIT, Nuitka Apache-2.0. Transitive dependencies still need a scan.
- Optional decoders:
  - `rawpy`: MIT; bundles LibRaw, LGPL-2.1 or CDDL-1.0.
  - `pillow-heif`: BSD-3; bundles libheif LGPL-3.0, plus libde265 LGPL-3.0 and x265 GPL-2.0.
  - All are compatible with this GPL-3.0 fork. Recheck if the project is ever distributed under other terms.
- Text recognition (optional): `rapidocr_onnxruntime` 1.4.4, Apache-2.0. It bundles PaddleOCR PP-OCRv4 detection and recognition models, Apache-2.0. Its dependencies `pyclipper` (MIT) and `shapely` (BSD-3) are also used.
- Place names: `reverse_geocoder` 1.5.1, LGPL (per its package metadata). It bundles GeoNames `cities1000` data, CC BY; credit: GeoNames, geonames.org.
- RAW test samples (not committed) come from https://raw.pixls.us under CC0. Point `LUPA_RAW_SAMPLES` at a folder of them.
- Test fixture photos (`tests/fixtures/reference/`) come from scikit-image sample data:
  - `astronaut`: NASA, public domain.
  - `rocket`: SpaceX, public domain.
  - `chelsea`, `coffee`, `camera`, `brick`: CC0.
  - `clock`: public domain.
  - `coins`: no known copyright restrictions.
  - `moon` and `page` were excluded because they carry no license statement.

## Install notes (from source)

- Python 3.12: `pip install -r requirements.txt`, then uninstall both `onnxruntime` and `onnxruntime-directml` and reinstall only `onnxruntime-directml` (Linux: `onnxruntime-gpu`).
  - insightface pulls in CPU `onnxruntime`, which overwrites the accelerated build because they share the package directory.
- Upstream's `requirements.txt` omitted `scikit-learn`, which is imported, and `pillow`. Both are added now. It is still unpinned; a lock is a later deliverable.
- Resolved versions on 2026-11-30: onnxruntime-directml 1.24.4, lancedb 0.42.0, PySide6 6.12.0, insightface 2.1, numpy 2.5.5.
- The reference environment for `tools/hf_reference.py` is separate: `torch` from the PyTorch CPU index, plus `transformers==4.57.6` (the version that exported the shipped ONNX).

## Upstream runtime result (unmodified v1.0.0, real models)

Model load took 11.9 s with DmlExecutionProvider. 10 images embedded in 0.9 s; face pass 0.7 s; about 0.2 s per query. Faces were found in `astronaut` and `camera`.
All 9 sample queries ranked the correct image first.

## Confirmed defects

| # | Where (upstream v1.0.0) | Defect | Evidence | Status |
|---|---|---|---|---|
| D1 | `ImageIndexingThread.py:103-111` | **Critical.** Failed decodes are dropped from the tensor batch, but results are zipped with the unfiltered paths. Embeddings shift onto the wrong paths and the last path loses its embedding. | `tests/test_indexing.py` fails on upstream | **Fixed** 3b44c2f |
| D2 | `ImageIndexingThread.py:38, 93-100` | The embedding input depends on whether the GUI already cached a thumbnail. Cached: 224px, EXIF-rotated, letterboxed with black bars. Not cached: squashed, unrotated original. JPEG `draft()` also lowers fidelity. | draft cos min 0.977 vs reference | **Fixed** b3f8d9f (recipe v1) |
| D3 | `ModelLoaderThread.py:13` | `enable_padding(pad_id=1)` pads with `<eos>`; HF pads with `<pad>`=0. SigLIP has no text attention mask and pools the last position. | Text cos vs reference min **0.686**, mean 0.859. Full ranking agreement 0/16. | **Fixed** b3f8d9f |
| D4 | `FaceIndexingThread.py:170-172` | The image is squashed to 640×640 without keeping aspect ratio or applying EXIF orientation before face detection and embedding. The bbox comment says `[top,right,bottom,left]` but `[x1,y1,x2,y2]` is stored. | code | **Avoided in the headless indexer** (`faces.py`): detection on the oriented original at its own aspect ratio, `[x1,y1,x2,y2]` boxes normalised to 0..1. The legacy GUI is unchanged. |
| D5 | `ImageIndexingThread.py:93`, `run()` | `stat()` runs outside try, so a missing or locked file kills the thread. Failed images are never recorded and get retried every run. | code | **Fixed in the headless indexer**: failures are stored in `scan_errors` with a retry policy (docs/INDEXER.md). The legacy GUI thread survives failures (b3f8d9f) but does not record them. |
| D6 | `VectorDatabase.py` (all `where`) | SQL is built with f-strings from paths and names. A `'` breaks queries; this is an injection risk. | code | **Avoided in new code**: `catalog.sql_str` escapes every literal. The legacy GUI `VectorDatabase.py` is unchanged. |
| D7 | `VectorDatabase.py:86` | The cluster cache key mismatch means the cache never hits. Full DBSCAN runs over all unnamed faces, and labels are unstable between runs. | code | **Avoided in the headless indexer**: incremental grouping with stable ids, no full-archive pass (`faces.py`). The legacy GUI is unchanged. |
| D8 | `GalleryApp.py:589-595` | The folder filter is applied after the top-20 vector search (top-K-then-filter). The person filter is a LanceDB prefilter and is correct. | code | open |
| D9 | `VectorDatabase.py:28`, `ModelLoaderThread`, `GalleryApp.prompt_add_folder` | `./.lancedb`, `./models`, `./image_paths.txt` are CWD-relative. Assets are keyed by absolute path, and the incremental check is path-only. | code | **Fixed in the headless indexer**: config-driven paths, root id + relative path, random asset ids, and size + mtime + content-hash change detection. The legacy GUI is unchanged. |
| D10 | `GalleryApp.py:678-702`, `thumbnails.clear_thumbnail_cache` | The Delete key sends originals to the recycle bin. `remove_folder` uses `startswith`, so `/A` also matches `/AB`. | code | open |
| D11 | GUI | Recursive scan at every startup and one `QListWidgetItem` per image, so it does not scale to 100k+. | code | open |
| D12 | combined ONNX graph | ONNX Runtime does not prune unrequested outputs, so every call runs both towers. Text query on CPU: 540 ms combined vs 138 ms split. | benchmark | **Fixed** b3f8d9f (split encoders) |

## Reference check and embedding recipe v1

- Reference: `google/siglip2-base-patch16-224` at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`, computed with transformers 4.57.6 and torch 2.15.0+cpu.
- Fixture: `tests/fixtures/reference/` holds 8 photos, 16 queries, and the HF pixel_values, input_ids and embeddings. Regenerate it with `tools/hf_reference.py`.
- Gate: `tools/compare_reference.py [models dir] [provider]` and `tests/test_reference_fidelity.py`. It requires cos ≥ 0.9999, identical token ids, and identical full ranking order.

Findings that led to recipe v1 (initial 10-image run):

| Check | Result |
|---|---|
| ONNX `model.onnx` vs torch on identical inputs | cos 1.000000 for images and text. The export is faithful. |
| DirectML vs CPU EP | cos 1.000000. Indexer and browser can use different providers. |
| Shipped `tokenizer.json` ids vs HF processor | identical; upstream's pad_id=1 differs (D3) |
| Upstream image preprocess with `draft` / without | cos min 0.977 / 1.000000 |
| Ranking: upstream as shipped / no draft + pad 0 | full order agrees 0/16 / 16/16 |
| Split encoders vs combined graph | cos 1.000000 |

Current result for `embedding.py` on the committed fixture: PASS on both CPU and DirectML. Cos is 1.000000 on every check and 16/16 rankings agree.
The gate fails when upstream's pad_id=1 is reintroduced.

**Recipe v1** (`embedding.py`, `RECIPE_ID = siglip2-base-patch16-224@75de2d55/recipe-v1`):

- Image steps, in order:
  1. Decode the original file (never a thumbnail, no `draft`).
  2. Apply `ImageOps.exif_transpose`.
  3. Composite transparency onto white.
  4. Convert to RGB and PIL-resize to 224×224 BILINEAR.
  5. Scale ×1/255, then (x−0.5)/0.5.
  6. Run `image_encoder.onnx` and L2-normalise.
- Text: lowercase, then the shipped `tokenizer.json` unmodified (EOS, pad 0 to 64; truncation to 64 added), then `text_encoder.onnx`, then L2-normalise.
- Score: dot product.
- EXIF orientation and white compositing are the deliberate additions; the HF reference leaves both undefined.
- Decode cost on a 24 MP JPEG, single-threaded CPU: full decode + resize 177 ms, `draft()` + resize 31 ms.
  - `draft()` may return as a speed option only after it passes the fidelity gate on user-approved representative photos, under a new RECIPE_ID.

## Model change: SigLIP 2 Large-384

The owner asked for a stronger model (2026-12-03). Recipe v1's steps are unchanged except the image size.
- **Model:** `google/siglip2-large-patch16-384` at revision `1b426889ea62b5a72bf9839009a1b184bfc9c178`.
  - `RECIPE_ID = siglip2-large-patch16-384@1b426889/recipe-v1`.
  - 384×384 input, 1024-d vectors.
  - Same tokenizer: the `tokenizer.json` sha256 is identical.
- **Export:** `tools/export_siglip_onnx.py`, using torch 2.15 with the dynamo exporter, onnx 1.23.2 and onnxscript 0.7.2.
  - It writes `image_encoder.onnx` and `text_encoder.onnx`.
  - The text tower's 256k×1024 token table is kept out of the graph as `token_embeddings.npy` (1 GB). With it inside, the text encoder would pass protobuf's 2 GB limit. Clients memory-map the table and read only a query's rows.
  - The text encoder takes `inputs_embeds`.
  - Sizes and checksums are in docs/DEPLOYMENT.md.
- **Gate** (fixture regenerated for this model):

  | Provider | Result |
  |---|---|
  | CPU | PASS: cos 1.000000, 16/16 rankings |
  | CUDA | PASS: cos 1.000000, 16/16 rankings |
  | DirectML | **Fails at run time**, in both towers (Reshape node errors). Queries therefore run on the CPU by default (`embedding.load_text_encoder`). |

- **Speed:**
  - Image encoding: 16.9 photos/s on an RTX 2070 SUPER (CUDA, batch 16); 0.5 photos/s on CPU.
  - A text query on a laptop CPU: 0.3–0.4 s, after about 6 s to load the model.
- **Earlier catalogs:** a catalog made with the base model (768-d) cannot be indexed into; the indexer refuses it with an explicit message. Index into a new `work_dir`.

## Design constraints from the run-from-share requirement

Requirement (2026-11-30): the query browser must run on any machine that can reach the NAS share, either without a local install (launched from the share) or with one.

- The browser needs only `text_encoder.onnx` (1,077 MiB fp32). Image-query search can load `image_encoder.onnx` on demand.
- Launching from the share would read about 1.1 GB over SMB on every start. Copy the model once into a per-user cache (`%LOCALAPPDATA%` / XDG cache) keyed by sha256, and verify it before use. That is a cache, not an install.
- fp16 or int8 text encoders would cut the size but change semantics. They are allowed only if they pass the fidelity gate, under a distinct fingerprint.
- Nothing may be written next to the executable or on the share. Settings, cache and history go in the per-user local profile.
- The catalog is located relative to the app's own location on the share, with an optional local config override for installed copies.
- Ship per-platform portable builds in separate directories on the share (e.g. `app/win-x64/`). Running executables from UNC paths needs testing for SmartScreen/zone prompts and for start-up latency over SMB.
- Result (step 6, docs/DEPLOYMENT.md):
  - **Zone prompt:** an IP-addressed share triggers "Open File – Security Warning" until the address is in the Local intranet zone. SmartScreen did not trigger: the files carry no download mark.
  - **Start-up over SMB:** loading the program over SMB cost about 8 s per start. `Lupa.exe` therefore copies its build once into the per-user cache and runs from there: 5–6 s per start.
