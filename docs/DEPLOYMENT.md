# Deploying on Windows

The browser runs straight from the NAS share, with nothing installed on the computers that use it.
The indexer runs on one Windows PC, on a schedule.
Both are built with PyInstaller from this repository.

| What | Where | Written by |
|---|---|---|
| `Lupa.exe`, the browser | `<share>\PhotoSearch\app\win-x64\` | you, when updating |
| Published catalog: `generations\`, `blobs\` | `<share>\PhotoSearch\` | the indexer |
| `lupa-index.exe`, `lupa-indexw.exe` | the indexing PC, e.g. `C:\Lupa\indexer\` | you, when updating |
| Models | the indexing PC, e.g. `C:\Lupa\models\` | you, once |
| Configuration, working catalog, logs | the indexing PC, e.g. `C:\Lupa\indexer.toml`, `C:\Lupa\work\` | the indexer |
| Per-user settings, cache, log, local program copy | each PC: `%APPDATA%\Lupa\browser.toml`, `%LOCALAPPDATA%\Lupa\cache\`, `%LOCALAPPDATA%\Lupa\app\` | the browser |

## Build

On a Windows x64 PC with Python 3.12, in a clone of this repository:

```bat
python -m venv .venv
.venv\Scripts\python -m pip install --no-deps -r requirements-lock.txt
.venv\Scripts\python -m pytest tests
.venv\Scripts\pyinstaller --noconfirm lupa.spec
```

- `requirements-lock.txt` pins every package the builds were made and tested with. `--no-deps` keeps the DirectML build of ONNX Runtime; letting pip resolve would install the CPU build next to it.
- `pip check` then reports that insightface and rapidocr need `onnxruntime`. That is expected: `onnxruntime-directml` provides the same module.
- A fresh environment made this way passed all tests.
- The tests need the models in `models\` (next section); without them, the model tests are skipped.
- The build produces `dist\lupa-browser\` (`Lupa.exe`) and `dist\lupa-indexer\` (`lupa-index.exe` and `lupa-indexw.exe`).
- Neither folder contains any model.
- Do not run the build from a shell whose current folder is inside `dist\`: Windows then refuses to replace that folder.

## Models: offline provisioning

Only the indexing PC needs model files. Browsers take the query model (text encoder, token table and tokenizer, 2.3 GB) from the share, where every publication includes it, verify its checksum, and keep a per-user copy. Each PC downloads it once, and again only when the model changes. Browsers run it on the CPU.

The indexer reads the folder named by `[models] dir` in its configuration. The model is SigLIP 2 Large, 384 px (docs/BASELINE.md#model-change-siglip-2-large-384):

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `image_encoder.onnx` | 1,266,666,225 | `b57bcbaa53216234b347681de2e98bdc890ecb5b48a426f5bb54a1983b04e51d` |
| `text_encoder.onnx` | 1,215,042,564 | `12a237aa358cb0cbec89fffc30c38c7691d80bac658dd8d7389a53031c2354a1` |
| `token_embeddings.npy` | 1,048,576,128 | `1a8fe3272d04234619fc7b385393ffe07226abdde926c263635b3b1a98b9538a` |
| `tokenizer.json` | 34,363,039 | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` |
| `buffalo_sc\det_500m.onnx` | 2,524,817 | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| `buffalo_sc\w600k_mbf.onnx` | 13,616,099 | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |

- **Getting them:** copy the folder from a machine that has it. To make it from scratch, see the README: `tools\export_siglip_onnx.py` for the SigLIP 2 files, and the upstream v1.0.0 release zip for `buffalo_sc`. Those downloads are the only steps that need the internet.
- **Indexing hardware:** the image encoder needs a CUDA GPU in practice (16.9 photos/s on an RTX 2070 SUPER, 0.5 on CPU). It fails on DirectML, so a Windows indexer cannot use this model yet.
- **Checking a copy:** `Get-ChildItem C:\Lupa\models -Recurse -File | Get-FileHash -Algorithm SHA256` must print the hashes above.
- **A re-derived encoder:** if the hashes differ, it must still print PASS in `tools\compare_reference.py`.
- **Licence:** the `buffalo_sc` face models are licensed for non-commercial research use only (docs/BASELINE.md).

## Install the indexer

1. Copy the build: `robocopy dist\lupa-indexer C:\Lupa\indexer /MIR`.
2. Copy `indexer.example.toml` to `C:\Lupa\indexer.toml`. Set:
   - `work_dir` on a local disk, e.g. `C:\Lupa\work`;
   - `publish_dir`, e.g. `\\nas\Photos\PhotoSearch`;
   - `[models] dir`, e.g. `C:\Lupa\models`;
   - the `[[roots]]`.

   Use UNC paths for the share: scheduled tasks do not see mapped drive letters. Set `ocr = true` under `[index]` to recognise text in photos; it roughly halves indexing speed.
3. Check what it would do: `C:\Lupa\indexer\lupa-index.exe scan --dry-run --config C:\Lupa\indexer.toml`.
4. Run the first scan in a console window, so you can watch it: `C:\Lupa\indexer\lupa-index.exe scan --publish --config C:\Lupa\indexer.toml`.
   - It can take many hours on a large archive.
   - It can be stopped and restarted: finished batches are kept.
5. Schedule it (below).

## Put the browser on the share

```bat
robocopy dist\lupa-browser \\nas\Photos\PhotoSearch\app\win-x64 /MIR
```

`/MIR` makes that one folder an exact copy of the build. Nothing else on the share is touched.

**Starting it:**
- On any PC that can open the share, double-click `Lupa.exe` in `PhotoSearch\app\win-x64`, or make a shortcut to it.
- It finds the catalog by looking above its own folder on the share, so no setting is needed.
- It writes nothing next to itself or on the share.

**What it keeps on each PC.** Started from the share, `Lupa.exe` copies its build once into `%LOCALAPPDATA%\Lupa\app\` and runs that copy.
- **Why:** loading the program's 642 MB over SMB cost about 8 s on every start. A copy running from the share would also keep its files locked against updates.
- **Like the query model, this is a cache, not an install.** It holds:
  - the program (642 MB);
  - the query model (1.1 GB) and the catalog, in `%LOCALAPPDATA%\Lupa\cache`.
- **After an update**, the next start copies the new build and deletes the previous one once no copy of it is running.

**Measured** from the share, over the LAN, on a Windows 11 laptop (9,427-photo catalog):

| Start | Window shown |
|---|---|
| First start on a PC: copies the program; the query model follows in the background | 27 s |
| Every later start | 5–6 s |
| For comparison, running the program straight from the share, before this copy existed | 12.5–13 s |

**A share addressed by its IP address** (`\\192.168.1.20\...`) counts as the Internet zone for Windows. Double-clicking `Lupa.exe` there showed "Open File – Security Warning" in testing, before every start.
- **To trust the address:** once per user, in Internet Options → Security → Local intranet → Sites → Advanced, add `file://192.168.1.20`.
- **A share addressed by a plain name** (`\\nas\...`) is in the Local intranet zone already.

**An installed copy** instead of the share: copy `app\win-x64` to a local folder. On first start, choose the `PhotoSearch` folder; the choice is kept in `%APPDATA%\Lupa\browser.toml` as `publish_dir`.

**Naming people** is on only where `people_edits` is set in `browser.toml`. On the indexing PC, point it at the indexer's edits folder (by default `<work_dir>\people-edits`):

```toml
people_edits = 'C:\Lupa\work\people-edits'
```

Names given in the browser are merged and published by the next scan. Naming from other PCs needs an edits folder on the share they can write to, set as `people_edits` both there and in the indexer's configuration.

## Updating

- **Browser:** update `app\win-x64` with the same `robocopy` line at any time. Browsers run their local copy, so nothing on the share is held open, except for the second or two while one is starting. Each PC picks up the new build at its next start.
- **Indexer:** replace `C:\Lupa\indexer` while no scan runs.
- **Catalog changes between releases:** the browser opens only catalogs of its own schema version. Update the indexer, let it publish, then update the browser on the share. Browsers that are open in between keep showing their cached catalog with a notice.
- **Backups:** an update of the browser folder rewrites about 650 MB on the share, and each PC copies it once. A publication never rewrites anything (docs/PUBLISHING.md).
- **Rolling back:** keep the previous `dist` folders, and copy them back the same way.

## Scheduling

On a laptop or PC that someone is logged in to, the scan runs in the background without a window. No password is stored. In PowerShell, as the user who can open the shares:

```powershell
$exe = 'C:\Lupa\indexer\lupa-indexw.exe'
$action = New-ScheduledTaskAction -Execute $exe -Argument 'scan --publish --config C:\Lupa\indexer.toml'
$trigger = New-ScheduledTaskTrigger -Daily -At 02:30
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName 'Lupa index' -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Lupa photo search: scan the photo shares and publish the catalog'
```

How it behaves:
- **Computer asleep at 02:30:** the scan runs when it is next on, because of `-StartWhenAvailable`.
- **On battery:** Windows does not start the task, and stops it when the power is unplugged. That is harmless: the next run continues where it stopped.
- **No time limit**, because a first scan of a large archive can run longer than the default 3 days.
- **One run at a time:** a second start while a scan is running is skipped. The indexer's own lock would refuse it anyway (exit code 3).
- **An always-on indexing PC with nobody logged in:** use "Run whether user is logged on or not" with the account's password instead (`schtasks ... /ru`, see docs/INDEXER.md#scheduling).

**Tested** on the indexing laptop with exactly this block, for the test copy:
- "Last Run Result" was 0.
- A run with nothing new took about 25 s, mostly loading the models, and added nothing to the share.

**Checking on it:**
- **Last result:** Task Scheduler's "Last Run Result" column shows the exit code. 0 means published; 3 means another run held the lock; 4 means a root was offline, so nothing was published; 6 means publishing failed. The full list is in docs/INDEXER.md.
- **Logs:** `<work_dir>\logs\indexer.log` (rotated at 5 MB, 4 kept), plus `scan-<run id>.json` with the counts and timings of each run.
- **Run it now:** `Start-ScheduledTask 'Lupa index'`.
- **Remove it:** `Unregister-ScheduledTask 'Lupa index'`.

## NAS layout and permissions

The layout of the catalog itself is in docs/PUBLISHING.md.

| Folder | Indexing account | Everyone who browses |
|---|---|---|
| `PhotoSearch\generations`, `PhotoSearch\blobs` | read and write | read |
| `PhotoSearch\app` | read (you write it when updating) | read and execute |
| the photo shares | read | read (opening originals) |
| an edits folder on the share, only for naming from other PCs | read and write | write, for those who name |

The catalog holds face positions, names and thumbnails. Restrict `PhotoSearch` to the people who may see the photos.

## Recovery and rollback

| What happened | What to do |
|---|---|
| A bad publication | Delete the newest `generations\<id>.json`. Browsers go back to the previous one at their next start or F5. Then fix the working catalog from it, as in the next row, before the next scan publishes the bad state again. |
| The working catalog is lost or damaged: a broken disk, a new PC | Move `<work_dir>\catalog` and `<work_dir>\catalog-private` aside, if present. Run `lupa-index.exe restore --config C:\Lupa\indexer.toml`, then `scan --publish`. |
| `PhotoSearch` on the share is lost | Run `lupa-index.exe publish --config ...`. It republishes everything from the working catalog. Copy the browser back into `app\win-x64`. Browsers show their cached catalog until then. |
| Both are lost | Index from scratch. Names given to people cannot be recovered: they live only in the catalog. |
| A scan was interrupted: a crash, sleep, a power cut | Nothing. The next run continues. The lock goes with the process, so it never stays stuck. |
| A browser's cache is damaged | Close Lupa and delete `%LOCALAPPDATA%\Lupa\cache`. The next start copies the catalog again. |

**What `restore` brings back.** It copies the newest published catalog, checksum-verified, into the working folder:
- the embeddings, so nothing is re-embedded;
- metadata, names, confirmations and "not them" corrections;
- duplicate groups and recognised text.

The next scan then reads every photo once more. That rebuilds what is never published:
- thumbnails;
- face embeddings, which keep their names by being matched to the restored faces by position;
- duplicate signatures;
- text, if OCR is on.

Unnamed face groups may come back split differently.

**What to back up.** Either copy of the catalog is enough to keep the names:
- `PhotoSearch` on the share restores the working catalog;
- `work_dir` republishes `PhotoSearch`.

If `PhotoSearch` is excluded from the NAS backup, back up `work_dir` instead. Pending, not yet merged name changes live in the edits folder.
