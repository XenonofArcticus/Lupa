# Lupa NAS fork

This repository is a fork of [lucasolip/Lupa](https://github.com/lucasolip/Lupa) at tag `v1.0.0` (commit `4aa1e4b`), which upstream released under GPL-3.0.
It is being adapted into a NAS photo search: a scheduled headless indexer publishes a read-only catalog to a NAS share, and desktop browsers search it from any machine that can reach the share.
- Work happens on branch `nas`. Each fork change is a separate commit (`git log v1.0.0..nas`).
- [docs/BASELINE.md](docs/BASELINE.md) records the upstream investigation, the defects found and fixed, the embedding recipe, and the model and license inventory.
- Upstream later relicensed under PolyForm Noncommercial; none of those later commits are included here.
- The InsightFace `buffalo_sc` face models are licensed for **non-commercial research use only**.

## Fork setup (from source)

Python 3.12:

```bash
python -m venv .venv
.venv/Scripts/activate                      # Linux: source .venv/bin/activate
pip install -r requirements.txt
pip uninstall -y onnxruntime onnxruntime-directml
pip install onnxruntime-directml            # Linux: onnxruntime-gpu. insightface and rapidocr install CPU onnxruntime over it.
```

On Windows, `pip install --no-deps -r requirements-lock.txt` instead reproduces the exact tested environment (docs/DEPLOYMENT.md#build).

Models live in `./models/`, relative to the working directory.
1. Take `model.onnx`, `tokenizer.json` and `buffalo_sc/` from the `models/` folder of the upstream v1.0.0 release zip. Alternatively, export SigLIP2 with optimum as described below.
2. Derive the split encoders that the app loads, and check them against the reference:

```bash
python tools/split_siglip_onnx.py path/to/model.onnx models
python tools/compare_reference.py models    # must print PASS
python -m pytest tests                      # includes the same gate when models/ is provisioned
python main.py
```

Databases built by upstream Lupa hold vectors from the old preprocessing. Clear them (Settings → Clear Database) and re-index.

### Headless indexer

```bash
cp indexer.example.toml indexer.toml        # set work_dir (local disk), publish_dir (share) and your [[roots]]
python lupa_index.py scan --config indexer.toml --dry-run
python lupa_index.py scan --config indexer.toml --publish   # the scheduled operation
```

On any machine that can read the share, with the indexer switched off:

```bash
python lupa_browser.py --publish-dir \\nas\PhotoSearch                      # the desktop app (remembers the share)
python lupa_browser.py search --publish-dir \\nas\PhotoSearch "dog on the beach"
python lupa_browser.py search --publish-dir \\nas\PhotoSearch --html r.html    # interactive; thumbnail page per query
python lupa_browser.py status --publish-dir \\nas\PhotoSearch
```

- [docs/INDEXER.md](docs/INDEXER.md) covers commands, exit codes, RAW support, scheduling and the catalog schema.
- [docs/PUBLISHING.md](docs/PUBLISHING.md) covers the NAS layout, permissions, client caching and offline fallback.
- `rawpy` (camera RAW) and `pillow-heif` (HEIC) are optional decoders. Without them, those files are reported as ignored.
- [docs/BROWSER.md](docs/BROWSER.md) covers the desktop app, its shortcuts and measured performance.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers the Windows builds (`Lupa.exe` run from the share, `lupa-index.exe`), offline model provisioning, scheduling, updating, and recovery.
- [docs/STATUS.md](docs/STATUS.md) is the implementation status: acceptance results, what is not implemented, known limits.
- Faces are grouped by the indexer and named in the browser; duplicate files are grouped; text in photos (optional) and place names make exact filters. See [docs/INDEXER.md](docs/INDEXER.md#faces-and-people).
- `python main.py` still starts the upstream gallery, which scans folders itself and keeps its own face database.

---

<img src="icon.png" alt="drawing" width="200"/>

# Lupa ⎯ Semantic search image gallery

Lupa is an open source image gallery for Windows and Linux with a focus on natural language search and local computing

## Features

- Everything runs completely locally: photos never leave your computer
- Use natural language to look for photos on your drive
- Face detection and encoding
- Automatic face grouping to assist naming
- Modern UI designed with Qt

## Downloads

You can download and install the program directly from the links below:
- [Windows x64 Installer (.exe)](https://github.com/lucasolip/Lupa/releases/download/untagged-53d90132d2a0f6c14924/Lupa-Windows-x64-Setup.zip)
- [Windows x64 Portable (.zip)](https://github.com/lucasolip/Lupa/releases/download/untagged-53d90132d2a0f6c14924/Lupa_Windows_x64_Portable.exe)
- [Linux x64 Portable (.zip)]()

You can also visit the [Releases page](https://github.com/lucasolip/Lupa/releases/latest) or [build it from source](#building-from-source). 

## Building from source

To build the binaries from source, we will use [conda](https://www.anaconda.com/download). Install Anaconda or Miniconda if you haven't yet, open a conda prompt and run the following commands:

```bash
git clone https://github.com/lucasolip/Lupa.git
cd Lupa
conda create --file environment.yaml
conda activate Lupa
nuitka main.py
```

An executable file will be generated under _/bin/main.dist_.

You can also use the venv module instead of conda if you prefer. Clone the repo like above and run:

```bash
python -m venv Lupa_env
cd ./Lupa_env/Scripts
activate
pip install -r requirements.txt
pip install --force-reinstall onnxruntime-directml
nuitka main.py
```

Or for Linux:
```bash
python -m venv Lupa_env
source ./Lupa_env/bin/activate
pip install -r requirements.txt
pip install --force-reinstall onnxruntime-gpu
nuitka main.py
```

**_Note_**: If building for Linux change the ```onnxruntime``` library in _environment.yaml_ from directml to the version that better suits your hardware. DirectML is an acceleration library for Windows DirectX only and ```onnxruntime-gpu``` depends on the availability of a CUDA GPU.

### Compiling SigLip2

To compile the semantic encoder model you will first need to install ```torch``` and ```transformers``` libraries to download the model from HuggingFace. Then, we will convert it to ONNX format for deployment. Install  ```optimum```, ```onnxruntime``` and then run the included command line tool to convert the model from torch to ONNX:

```bash
conda install torch transformers onnxruntime optimum
optimum-cli export onnx --model google/siglip2-base-patch16-224 models/
```

The ONNX model, along with the tokenizer and config files will be generated under the models folder.

## Future work

### Features
- [ ] Implement search by metadata (by filename, date, location...)
- [ ] Find repeated photos
- [ ] Move photos between folders
- [ ] Allow the user to use different encoding models
### Optimization
- [ ] Remove insightface dependency
- [ ] Parallelize disk image loading while encoding
- [ ] Implement paging and lazy loading for huge folders