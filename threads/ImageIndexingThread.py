from threading import Lock
import numpy as np
import onnxruntime as ort
from VectorDatabase import VectorDatabase
import embedding
import sys

from PySide6.QtCore import QSettings, QThread, Signal

class IndexingThread(QThread):
    """Encodes and inserts new images into the SigLIP2 LanceDB table."""
    progress = Signal(int, int)
    finished = Signal(int)
    error = Signal(str)


    def __init__(self, image_session : ort.InferenceSession, db : VectorDatabase,
                 image_paths : list[str], onnx_lock : Lock, settings : QSettings):
        super().__init__()
        self.image_session : ort.InferenceSession = image_session
        self.db : VectorDatabase = db
        self.image_paths : list[str] = image_paths
        self.onnx_lock = onnx_lock
        self.stopped = False
        self.settings = settings

    def stop(self):
        self.stopped = True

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
            decoded = []  # explicit (path, tensor) pairs: a failed decode must not shift later embeddings

            # Always the original file: embeddings must not depend on whether a GUI thumbnail happens to exist
            for path in new_paths[i : i + batch_size]:
                try:
                    decoded.append((path, embedding.preprocess_image(path)))
                except Exception as e:
                    if sys.stdout:
                        print("Failed to load image:", path, e)

            if not decoded:
                continue

            with self.onnx_lock:
                image_features = embedding.encode_images(self.image_session, np.stack([img for _, img in decoded]))
            if len(image_features) != len(decoded):
                self.error.emit(f"Encoder returned {len(image_features)} embeddings for {len(decoded)} images")
                return
            for (path, _), vector in zip(decoded, image_features):
                batch.append({"path": str(path), "vector": vector, "people": []})

            if len(batch) >= 50:
                self.db.merge_to_table(self.db.table, "path", batch)
                batch = []

        if batch:
            self.db.merge_to_table(self.db.table, "path", batch)

        self.finished.emit(total)
