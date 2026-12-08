"""SigLIP2 embedding recipe v1: the single definition of what a stored image vector and a query vector mean.

Matches the HF transformers reference for google/siglip2-large-patch16-384 exactly (gate: tools/compare_reference.py,
tests/test_reference_fidelity.py), plus two deliberate additions the reference leaves undefined: EXIF orientation is
applied, and transparency is composited onto white (transformers' convert_rgb convention).
Camera RAW files use the camera-rendered JPEG preview embedded in the file, oriented by the RAW's own orientation
(LibRaw `flip`; previews are stored in sensor orientation); a half-size LibRaw demosaic is the fallback. A file with a
RAW name whose bytes are a JPEG or PNG (phone .DNG) is decoded as what it is; a file cut short decodes as far as it goes.
Anything that changes the vectors produced here needs a new RECIPE_ID and a re-embed. No Qt imports: shared by the
GUI threads, tools and tests.
"""
import io
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image, ImageFile, ImageOps
from tokenizers import Tokenizer

Image.MAX_IMAGE_PIXELS = 400_000_000      # own archive, not untrusted input; stitched panoramas exceed Pillow's default
ImageFile.LOAD_TRUNCATED_IMAGES = True    # old copies lost a few bytes at the end: keep the photo, not an error

RECIPE_ID = "siglip2-large-patch16-384@1b426889/recipe-v1"
IMAGE_SIZE = 384
TEXT_LENGTH = 64

# Files expected in the models directory (made by tools/export_siglip_onnx.py)
IMAGE_ENCODER = "image_encoder.onnx"
TEXT_ENCODER = "text_encoder.onnx"
TOKEN_EMBEDDINGS = "token_embeddings.npy"   # the text tower's token table, outside the graph (ONNX's 2 GB limit)
TOKENIZER = "tokenizer.json"
TEXT_FILES = (TEXT_ENCODER, TOKEN_EMBEDDINGS, TOKENIZER)  # what embedding a text query needs


RAW_EXTS = frozenset({".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf", ".orf",
                       ".rw2", ".rwl", ".pef", ".srw", ".x3f", ".3fr", ".fff", ".iiq", ".erf", ".mef", ".mos", ".kdc",
                       ".dcr"})
NOT_RAW = (b"\xff\xd8\xff", b"\x89PNG")   # JPEG, PNG: found under RAW names in real archives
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


def is_raw(ext: str, data: bytes) -> bool:
    """Decode as a camera RAW: a RAW extension, unless the bytes are really a JPEG or PNG."""
    return ext.lower() in RAW_EXTS and not data.startswith(NOT_RAW)


def open_raw_preview(source) -> RawPreview:
    import rawpy                  # optional dependency: only RAW files need it
    with rawpy.imread(source) as raw:
        size, flip = (raw.sizes.width, raw.sizes.height), raw.sizes.flip
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        try:
            taken_at = raw.other.timestamp or None   # rawpy unpacks the sensor data for this
        except rawpy.LibRawError:                   # damaged sensor data: the camera's preview can still be whole
            taken_at = None
        if thumb is None:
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
    """Batch of preprocess_image tensors -> L2-normalised vectors (score = dot product)."""
    return normalize(session.run(["image_embeds"], {"pixel_values": pixels})[0])


def encode_texts(session, table: np.ndarray, tokenizer: Tokenizer, texts: list[str]) -> np.ndarray:
    """table: the TOKEN_EMBEDDINGS array; looking ids up in it is the text tower's first layer."""
    embeds = np.asarray(table[text_input_ids(tokenizer, texts)], np.float32)
    return normalize(session.run(["text_embeds"], {"inputs_embeds": embeds})[0])


def providers(requested=()) -> list[str]:
    """The requested onnxruntime providers, else all available ones except TensorRT (it needs its own libraries
    and builds engines on first use). Loads onnxruntime-gpu's pip-installed CUDA libraries when CUDA is in the list."""
    import onnxruntime as ort
    chosen = list(requested) or [p for p in ort.get_available_providers() if p != "TensorrtExecutionProvider"]
    if "CUDAExecutionProvider" in chosen:
        ort.preload_dlls()
    return chosen


def load_text_encoder(files, requested=("CPUExecutionProvider",)):
    """files: name -> path for TEXT_FILES. -> encode(texts) -> L2-normalised vectors. The token table is
    memory-mapped: a query reads only its own rows of it. CPU by default: a query is one short text, and the
    large text tower fails on DirectML (Reshape node error), so browsers never depend on a PC's GPU driver."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(files[TEXT_ENCODER]), providers=providers(requested))
    table, tokenizer = np.load(files[TOKEN_EMBEDDINGS], mmap_mode="r"), load_tokenizer(files[TOKENIZER])
    return lambda texts: encode_texts(session, table, tokenizer, texts)
