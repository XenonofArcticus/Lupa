"""SigLIP2 embedding recipe v1: the single definition of what a stored image vector and a query vector mean.

Matches the HF transformers reference for google/siglip2-base-patch16-224 exactly (gate: tools/compare_reference.py,
tests/test_reference_fidelity.py), plus two deliberate additions the reference leaves undefined: EXIF orientation is
applied, and transparency is composited onto white (transformers' convert_rgb convention).
Camera RAW files use the camera-rendered JPEG preview embedded in the file, oriented by the RAW's own orientation
(LibRaw `flip`; previews are stored in sensor orientation); a half-size LibRaw demosaic is the fallback.
Anything that changes the vectors produced here needs a new RECIPE_ID and a re-embed. No Qt imports: shared by the
GUI threads, tools and tests.
"""
import io
from dataclasses import dataclass
from datetime import datetime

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


RAW_EXTS = frozenset({".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf", ".orf",
                       ".rw2", ".rwl", ".pef", ".srw", ".x3f", ".3fr", ".fff", ".iiq", ".erf", ".mef", ".mos", ".kdc",
                       ".dcr"})
# PIL transpose that displays an image stored with the given EXIF orientation (same table as ImageOps.exif_transpose)
TRANSPOSE = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
             5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
             8: Image.Transpose.ROTATE_90}
LIBRAW_FLIP_TO_EXIF = {0: 1, 3: 3, 5: 8, 6: 6}


@dataclass
class RawPreview:
    image: Image.Image            # as stored: not yet oriented
    orientation: int              # EXIF orientation of the RAW (1 when LibRaw already rotated a demosaic)
    size: tuple[int, int]         # full RAW image size, unrotated
    taken_at: datetime | None     # LibRaw's capture time (EXIF DateTimeOriginal, naive wall-clock time)


def open_raw_preview(source) -> RawPreview:
    import rawpy                  # optional dependency: only RAW files need it
    with rawpy.imread(source) as raw:
        size, flip = (raw.sizes.width, raw.sizes.height), raw.sizes.flip
        taken_at = raw.other.timestamp or None
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            return RawPreview(Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True)), 1, size, taken_at)
    if thumb.format == rawpy.ThumbFormat.JPEG:
        image = Image.open(io.BytesIO(thumb.data))
        image.load()
    else:
        image = Image.fromarray(thumb.data)
    return RawPreview(image, LIBRAW_FLIP_TO_EXIF.get(flip, 1), size, taken_at)


def oriented_rgb(img: Image.Image, orientation: int | None = None) -> Image.Image:
    """Display orientation (the image's own EXIF tag unless `orientation` is given), transparency composited onto
    white, RGB."""
    if orientation is None:
        img = ImageOps.exif_transpose(img)
    elif orientation in TRANSPOSE:
        img = img.transpose(TRANSPOSE[orientation])
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img.convert("RGBA"))
    return img.convert("RGB")


def load_image(source, raw: bool = False) -> Image.Image:
    """Image file (path or file object) -> display-oriented RGB image. Raises if it cannot be decoded."""
    if raw:
        preview = open_raw_preview(source)
        return oriented_rgb(preview.image, preview.orientation)
    with Image.open(source) as img:
        return oriented_rgb(img)


def to_tensor(img: Image.Image) -> np.ndarray:
    """Display-oriented RGB image -> float32 CHW tensor in [-1, 1]."""
    pixels = np.asarray(img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), np.float32) / 255.0
    return ((pixels - 0.5) / 0.5).transpose(2, 0, 1)


def preprocess_image(source, raw: bool = False) -> np.ndarray:
    return to_tensor(load_image(source, raw))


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
