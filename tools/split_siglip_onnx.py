"""Split optimum's combined SigLIP2 model.onnx into the image and text encoders that embedding.py loads.

ONNX Runtime does not prune unrequested outputs, so the combined graph runs both towers on every call
(about 4x slower per text query on CPU), and a search-only client would have to load the image tower too.
The split graphs are bit-for-bit equivalent in output (gate: tools/compare_reference.py).

Usage: python tools/split_siglip_onnx.py <model.onnx> <models dir>
"""
import hashlib, sys
from pathlib import Path

import onnx.utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import embedding

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name, inputs, outputs in [(embedding.IMAGE_ENCODER, ["pixel_values"], ["image_embeds"]),
                              (embedding.TEXT_ENCODER, ["input_ids"], ["text_embeds"])]:
    onnx.utils.extract_model(str(src), str(out / name), inputs, outputs, check_model=False)
    digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
    print(f"{name}: {(out / name).stat().st_size / 2**20:.0f} MiB sha256 {digest}")
