# PyInstaller build of the two Windows programs (docs/DEPLOYMENT.md):
#   .venv\Scripts\pyinstaller --noconfirm lupa.spec
#   -> dist\lupa-browser\Lupa.exe        the desktop browser (copied to <share>\app\win-x64\)
#   -> dist\lupa-indexer\lupa-index.exe  the indexer, console; lupa-indexw.exe: the same without a window (scheduler)
# Neither bundles model files: the indexer reads [models] dir, the browser takes the query model from the share.
from PyInstaller.utils.hooks import collect_data_files

NEVER = ["tkinter", "torch", "transformers", "nuitka", "pytest", "IPython", "matplotlib", "pandas"]
INDEXER_ONLY = ["insightface", "cv2", "skimage", "sklearn", "scipy", "onnx", "rapidocr_onnxruntime",
                "reverse_geocoder", "albumentations"]

browser = Analysis(["lupa_browser.py"], datas=[("icon.png", ".")], excludes=NEVER + INDEXER_ONLY)
browser_exe = EXE(PYZ(browser.pure), browser.scripts, exclude_binaries=True, name="Lupa", icon="icon.png",
                  console=False)
COLLECT(browser_exe, browser.binaries, browser.datas, name="lupa-browser")

indexer = Analysis(["lupa_index.py"], excludes=NEVER + ["PySide6"],
                   datas=collect_data_files("rapidocr_onnxruntime") + collect_data_files("reverse_geocoder"))
indexer_pyz = PYZ(indexer.pure)
indexer_exe = EXE(indexer_pyz, indexer.scripts, exclude_binaries=True, name="lupa-index", icon="icon.png",
                  console=True)
indexer_quiet = EXE(indexer_pyz, indexer.scripts, exclude_binaries=True, name="lupa-indexw", icon="icon.png",
                    console=False)
COLLECT(indexer_exe, indexer_quiet, indexer.binaries, indexer.datas, name="lupa-indexer")
