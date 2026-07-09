import threading
from PySide6.QtGui import QColor, QIcon, QPixmap, QImageReader, QImage, QPainter
import hashlib
import json
from pathlib import Path

from PySide6.QtCore import QSize, QThread, Signal, QRect, Qt
from send2trash import send2trash

cache_dir = Path.home() / ".cache" / "Lupa"
THUMB_CACHE_DIR = cache_dir / "thumbnails"
FACE_CACHE_DIR = cache_dir / "faces"
THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
FACE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TARGET_SIZE = QSize(224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def clear_thumbnail_cache():
    send2trash(cache_dir)
    THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FACE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def make_placeholder_icon() -> QIcon:
    img = QImage(TARGET_SIZE, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor(55, 55, 55, 200))
    return QIcon(QPixmap.fromImage(img))

def letterbox(img: QImage, size : QSize) -> QImage:
    scaled = img.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    canvas = QImage(size, QImage.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.transparent)
    p = QPainter(canvas)
    p.drawImage(
        (size.width()  - scaled.width())  // 2,
        (size.height() - scaled.height()) // 2,
        scaled,
    )
    p.end()
    return canvas

def pil_thumbnail(image_path: Path, cache_path: Path) -> QImage | None:
    try:
        from PIL import Image, ImageOps
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)          # honour EXIF rotation
            img = img.convert("RGBA")
            img.thumbnail(
                (TARGET_SIZE.width(), TARGET_SIZE.height()), Image.LANCZOS
            )
            canvas = Image.new(
                "RGBA", (TARGET_SIZE.width(), TARGET_SIZE.height()), (0, 0, 0, 0)
            )
            canvas.paste(
                img,
                ((TARGET_SIZE.width()  - img.width)  // 2,
                 (TARGET_SIZE.height() - img.height) // 2),
            )
            canvas.save(str(cache_path), "PNG")
            raw = canvas.tobytes("raw", "RGBA")
            qimg = QImage(
                raw,
                TARGET_SIZE.width(), TARGET_SIZE.height(),
                TARGET_SIZE.width() * 4,
                QImage.Format_RGBA8888,
            )
            return qimg.copy()   # detach from the Python bytes buffer
    except Exception as e:
        print(f"Error in PIL thumbnail for {image_path}: {e}")
        return None


def load_thumbnail(image_path: Path) -> QImage | None:
    """
    Returns a square-padded QImage, loading from disk cache when possible.
    Thread-safe.  Primary path uses QImageReader; falls back to Pillow if
    the Qt WebP plugin is absent or the image is otherwise unreadable.
    """
    try:
        key = hashlib.blake2b(
            f"{image_path}:{image_path.stat().st_mtime}".encode(), digest_size=16
        ).hexdigest()
        cached = THUMB_CACHE_DIR / f"{key}.png"

        if cached.exists():
            img = QImage(str(cached))
            if not img.isNull():
                return img

        # ── Primary: QImageReader ──────────────────────────────────────────────
        reader = QImageReader(str(image_path))
        reader.setAutoTransform(True)
        original = reader.size()
        if original.isValid():
            reader.setScaledSize(original.scaled(TARGET_SIZE, Qt.KeepAspectRatio))
            img = reader.read()
            if not img.isNull():
                canvas = letterbox(img, TARGET_SIZE)
                canvas.save(str(cached), "PNG")
                return canvas

        # ── Fallback: Pillow (WebP, missing Qt plugin, etc.) ──────────────────
        return pil_thumbnail(image_path, cached)

    except Exception as e:
        print(f"Error loading thumbnail for {image_path}: {e}")
        return None

def load_face_image(key: str) -> QImage | None:
    image_path, bbox_json = key.split("\x00", 1)
    px = get_face_icon(image_path, bbox_json).pixmap(TARGET_SIZE)
    return px.toImage() if not px.isNull() else None

def get_face_icon(image_path: str, bbox_json: str) -> QIcon:
    image_path = Path(image_path)
    key = hashlib.blake2b(
        f"{image_path}:{image_path.stat().st_mtime}:{bbox_json}".encode(), digest_size=16
    ).hexdigest()
    cached = FACE_CACHE_DIR / f"{key}.jpg"

    if cached.exists():
        img = QImage(str(cached))
        if not img.isNull():
            return QIcon(QPixmap.fromImage(img))
    
    return crop_face_icon(str(image_path), bbox_json, str(cached))

def crop_face_icon(image_path: str, bbox_json: str, thumbnail_path: str) -> QIcon:
        # x1, y1, x2, y2
        left, top, right, bottom = json.loads(bbox_json)
        pad = 24
        
        x = max(0, int(left - pad))
        y = max(0, int(top - pad))
        w = int((right + pad) - x)
        h = int((bottom + pad) - y)
        
        reader = QImageReader(image_path)
        reader.setClipRect(QRect(x, y, w, h))
        
        image = reader.read()
        
        if not image.isNull():
            canvas = letterbox(image, QSize(100, 100))
            canvas.save(thumbnail_path)
            return QIcon(QPixmap.fromImage(canvas))
            
        return QIcon()

def face_key(image_path: str, bbox_json: str) -> str:
    return f"{image_path}\x00{bbox_json}"

class ThumbnailLoader(QThread):
    """
    Persistent background thread that decodes thumbnails on demand.

    • enqueue(paths)      – add paths to the back (background pre-cache)
    • reprioritize(paths) – move paths to the front (visible items first)
    """
    thumbnail_ready = Signal(str, object)   # (abs_path_str, QImage)

    def __init__(self, parent=None, loader_function=None):
        super().__init__(parent)
        self.pending: list[str] = []
        self.seen:    set[str]  = set()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.loader_function = loader_function or (lambda p: load_thumbnail(Path(p)))
        self.stopped = False

    def enqueue(self, paths: list[str]) -> None:
        with self.lock:
            new = [p for p in paths if p not in self.seen]
            if not new:
                return
            self.seen.update(new)
            self.pending.extend(new)
        self.wake.set()

    def reprioritize(self, paths: list[str]) -> None:
        paths_set = set(paths)
        with self.lock:
            rest = [p for p in self.pending if p not in paths_set]
            self.seen.update(paths)
            self.pending = list(paths) + rest
        self.wake.set()

    def stop(self) -> None:
        self.stopped = True
        self.wake.set()

    def evict(self, paths: list[str]) -> None:
        """Remove paths from seen/pending so they can be re-requested later."""
        with self.lock:
            paths_set = set(paths)
            self.seen -= paths_set
            self.pending = [p for p in self.pending if p not in paths_set]

    def run(self) -> None:
        while not self.stopped:
            self.wake.wait()
            self.wake.clear()
            while not self.stopped:
                with self.lock:
                    if not self.pending:
                        break
                    path_str = self.pending.pop(0)
                img = self.loader_function(path_str)
                if img and not img.isNull():
                    self.thumbnail_ready.emit(path_str, img)

