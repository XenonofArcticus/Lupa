"""Fidelity gate: Lupa's embedding recipe (embedding.py) vs the HF transformers reference fixture.

Usage: python tools/compare_reference.py [models dir] [onnxruntime provider]
       (defaults: ./models, CPUExecutionProvider). Exit status 0 = every check passed.
Use it before trusting any new model file, provider, quantisation or preprocessing change.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import embedding

FIXTURE = ROOT / "tests/fixtures/reference"
MIN_COSINE = 0.9999


def check(models: Path, provider: str = "CPUExecutionProvider") -> tuple[list[str], list[str]]:
    """Returns (report lines, failures)."""
    ref = np.load(FIXTURE / "reference_siglip2.npz")
    report, failures = list(ref["meta"]), []

    def gate(label, a, b):
        cos = np.sum(embedding.normalize(a) * embedding.normalize(b), axis=-1)
        report.append(f"{label:42} cos min {cos.min():.6f} mean {cos.mean():.6f}")
        if cos.min() < MIN_COSINE:
            failures.append(f"{label}: cos min {cos.min():.6f} < {MIN_COSINE}")

    image = ort.InferenceSession(str(models / embedding.IMAGE_ENCODER), providers=[provider])
    text = ort.InferenceSession(str(models / embedding.TEXT_ENCODER), providers=[provider])
    tokenizer = embedding.load_tokenizer(models / embedding.TOKENIZER)
    queries = [str(q) for q in ref["queries"]]

    ids = embedding.text_input_ids(tokenizer, queries)
    report.append(f"{'tokenizer ids == HF processor':42} {np.array_equal(ids, ref['input_ids'])}")
    if not np.array_equal(ids, ref["input_ids"]):
        failures.append("tokenizer ids differ from HF processor")

    gate("image encoder, HF pixel_values", embedding.encode_images(image, ref["pixel_values"]), ref["image_embeds"])
    pixels = np.stack([embedding.preprocess_image(FIXTURE / str(n)) for n in ref["names"]])
    img = embedding.encode_images(image, pixels)
    txt = embedding.encode_texts(text, tokenizer, queries)
    gate("image: recipe preprocess_image", img, ref["image_embeds"])
    gate("text: recipe tokenizer + encoder", txt, ref["text_embeds"])

    ours, theirs = txt @ img.T, ref["text_embeds"] @ ref["image_embeds"].T
    same = sum((np.argsort(-a) == np.argsort(-b)).all() for a, b in zip(ours, theirs))
    report.append(f"{'ranking: full order agrees':42} {same}/{len(queries)}  max|Δscore| {np.abs(ours - theirs).max():.5f}")
    if same != len(queries):
        failures.append(f"ranking differs from reference for {len(queries) - same} queries")
    return report, failures


if __name__ == "__main__":
    models = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models"
    provider = sys.argv[2] if len(sys.argv) > 2 else "CPUExecutionProvider"
    report, failures = check(models, provider)
    print("\n".join(report + [f"FAIL {f}" for f in failures] + ["PASS" if not failures else ""]))
    sys.exit(1 if failures else 0)
