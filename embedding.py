"""SigLIP2 embedding recipe v1: the single definition of what a stored image vector and a query vector mean.

Matches the HF transformers reference for google/siglip2-base-patch16-224 exactly (gate: tools/compare_reference.py,
tests/test_reference_fidelity.py), plus two deliberate additions the reference leaves undefined: EXIF orientation is
applied, and transparency is composited onto white (transformers' convert_rgb convention).
Anything that changes the vectors produced here needs a new RECIPE_ID and a re-embed. No Qt imports: shared by the
GUI threads, tools and tests.
"""
import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

RECIPE_ID = "siglip2-base-patch16-224@75de2d55/recipe-v1"
IMAGE_SIZE = 224
TEXT_LENGTH = 64

# Files expected in the models directory (tools/split_siglip_onnx.py derives the encoders from optimum's model.onnx)
IMAGE_ENCODER = "image_encoder.onnx"
TEXT_ENCODER = "text_encoder.onnx"
TOKENIZER = "tokenizer.json"


def preprocess_image(path) -> np.ndarray:
    """Original image file -> float32 CHW tensor in [-1, 1]. Raises if the file cannot be decoded."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img.convert("RGBA"))
        img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(img, np.float32) / 255.0
    return ((pixels - 0.5) / 0.5).transpose(2, 0, 1)


def load_tokenizer(path) -> Tokenizer:
    """The shipped tokenizer.json unmodified (appends <eos>, pads with <pad>=0 to 64); only truncation is added.
    SigLIP's text tower has no attention mask and pools the last position, so the pad id is part of the semantics."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=TEXT_LENGTH)
    return tokenizer


def text_input_ids(tokenizer: Tokenizer, texts: list[str]) -> np.ndarray:
    return np.array([e.ids for e in tokenizer.encode_batch([t.lower() for t in texts])], np.int64)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def encode_images(session, pixels: np.ndarray) -> np.ndarray:
    """Batch of preprocess_image tensors -> L2-normalised 768-d vectors (score = dot product)."""
    return normalize(session.run(["image_embeds"], {"pixel_values": pixels})[0])


def encode_texts(session, tokenizer: Tokenizer, texts: list[str]) -> np.ndarray:
    return normalize(session.run(["text_embeds"], {"input_ids": text_input_ids(tokenizer, texts)})[0])
