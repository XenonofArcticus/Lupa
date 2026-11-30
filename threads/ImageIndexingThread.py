import hashlib
from threading import Lock
from pathlib import Path
from PIL import Image
import numpy as np
import onnxruntime as ort
from VectorDatabase import VectorDatabase
import sys

from PySide6.QtCore import QSettings, QThread, Signal

class IndexingThread(QThread):
    """Encodes and inserts new images into the CLIP LanceDB table."""
    progress = Signal(int, int)
    finished = Signal(int)
    error = Signal(str)
    

    def __init__(self, model_session : ort.InferenceSession, db : VectorDatabase, 
                 image_paths : list[str], onnx_lock : Lock, settings : QSettings):
        super().__init__()
        self.model_session : ort.InferenceSession = model_session
        self.db : VectorDatabase = db
        self.image_paths : list[str] = image_paths
        self.onnx_lock = onnx_lock
        self.stopped = False
        self.settings = settings
        
        # Reference the same cache directory used in your main script
        self.thumb_cache_dir = Path.home() / ".cache" / "Lupa" / "thumbnails"

    def stop(self):
        self.stopped = True

    def preprocess_image(self, path : str) -> np.ndarray:
        try:
            with Image.open(path) as img:
                img.draft("RGB", (224, 224))
                # 1. Resize using Bilinear interpolation (SigLIP 2 default standard)
                img = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                img_np = np.array(img, dtype=np.float32)
                
                # 2. Rescale pixel values from [0, 255] to [0, 1]
                img_np = img_np / 255.0
                
                # 3. Normalize: (pixel - mean) / std | SigLIP 2 uses 0.5 across all dimensions
                img_np = (img_np - 0.5) / 0.5
                
                # 4. Transpose from HWC (Height, Width, Channel) to CHW expected by ONNX
                img_np = img_np.transpose(2, 0, 1)
                return img_np
        except:
            if sys.stdout:
                print("Failed to load image:", path)
            return None
    
    def get_image_embeddings(self, images : np.ndarray) -> np.ndarray:
        onnx_inputs = {
            "input_ids": np.zeros((1, 64), dtype=np.int64),
            "pixel_values": images
        }
        
        with self.onnx_lock:
            outputs = self.model_session.run(None, onnx_inputs)
        image_embeddings = outputs[3] # 3 is the index of image embeddings
        
        # Manual L2 Normalization
        return image_embeddings / np.linalg.norm(image_embeddings, axis=-1, keepdims=True)

    def run(self):
        existing = self.db.get_distinct(self.db.table, "path")

        new_paths = [p for p in self.image_paths if str(p) not in existing]
        total = len(new_paths)

        if total == 0:
            self.finished.emit(0)
            return
    
        batch = []
        batch_size = self.settings.value("batch_size", 8, type=int)

        for i in range(0, len(new_paths), batch_size):
            if self.stopped:
                return
            self.progress.emit(i + 1, total)
            batch_paths = new_paths[i : i + batch_size]
            decoded = []  # explicit (path, tensor) pairs: a failed decode must not shift later embeddings

            for path in batch_paths:
                # 1. Recreate the cache key to find the thumbnail
                picture = Path(path)
                key = hashlib.blake2b(f"{picture}:{picture.stat().st_mtime}".encode(), digest_size=16).hexdigest()
                cached_thumb = self.thumb_cache_dir / f"{key}.png"

                # 2. Prefer the cached thumbnail to avoid decoding huge JPEGs
                if cached_thumb.exists():
                    target_path = str(cached_thumb)
                else:
                    target_path = str(path)

                img = self.preprocess_image(target_path)
                if img is not None:
                    decoded.append((path, img))

            if not decoded:
                continue

            image_features = self.get_image_embeddings(np.stack([img for _, img in decoded]))
            if len(image_features) != len(decoded):
                self.error.emit(f"Encoder returned {len(image_features)} embeddings for {len(decoded)} images")
                return
            for (path, _), embedding in zip(decoded, image_features):
                batch.append({"path": str(path), "vector": embedding, "people": []})

            if len(batch) >= 50:
                self.db.merge_to_table(self.db.table, "path", batch)
                batch = []

        if batch:
            self.db.merge_to_table(self.db.table, "path", batch)

        self.finished.emit(total)