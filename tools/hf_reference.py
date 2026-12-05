"""Regenerate the HF transformers reference fixture that tools/compare_reference.py checks Lupa against.

Needs a separate environment (not a Lupa runtime dependency):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers==4.57.6 pillow numpy      # the version that exported the shipped ONNX
Usage: python tools/hf_reference.py [fixture dir]       (default: tests/fixtures/reference)
Reads the *.jpg in the fixture dir, writes reference_siglip2.npz there. Stores the HF pixel_values/input_ids too,
so the ONNX export can be checked on identical inputs.
"""
import sys
from pathlib import Path

import numpy as np
import torch, transformers
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-large-patch16-384"
REVISION = "1b426889ea62b5a72bf9839009a1b184bfc9c178"
QUERIES = ["a cat", "a cup of coffee", "rocket launch", "astronaut", "a man with a camera",
           "a page of printed text", "the moon", "old coins", "a clock", "a brick wall",
           "a woman in a space suit holding a helmet", "black and white photo", "food", "an animal",
           "something orange", "a photo taken at night"]          # all lowercase: SigLIP2 trained lowercased

fixture = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "tests/fixtures/reference"
photos = sorted(fixture.glob("*.jpg"))
model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)

img_in = proc(images=[Image.open(p).convert("RGB") for p in photos], return_tensors="pt")
txt_in = proc(text=QUERIES, padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    img = torch.nn.functional.normalize(model.get_image_features(**img_in), dim=-1).numpy()
    txt = torch.nn.functional.normalize(model.get_text_features(**txt_in), dim=-1).numpy()

out = fixture / "reference_siglip2.npz"
np.savez_compressed(
    out, names=np.array([p.name for p in photos]), image_embeds=img, pixel_values=img_in["pixel_values"].numpy(),
    queries=np.array(QUERIES), input_ids=txt_in["input_ids"].numpy(), text_embeds=txt,
    meta=np.array([f"model={MODEL}", f"revision={model.config._commit_hash}", f"transformers={transformers.__version__}",
                   f"torch={torch.__version__}", f"processor={type(proc).__name__}/{type(proc.tokenizer).__name__}"]),
)
print("\n".join(np.load(out)["meta"]))
