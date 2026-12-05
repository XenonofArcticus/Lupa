import onnxruntime as ort
from tokenizers import Tokenizer
from insightface.app import FaceAnalysis
from pathlib import Path
import embedding
import sys

from PySide6.QtCore import QThread, Signal

MODELS_DIR = Path("./models")

class ModelLoaderThread(QThread):
    """Loads the SigLIP2 image/text encoders and face models without blocking the UI."""
    finished = Signal(ort.InferenceSession, object, Tokenizer, FaceAnalysis)   # object: embedding.load_text_encoder
    error = Signal(str)

    def run(self):
        try:
            providers = ort.get_available_providers()

            tokenizer = embedding.load_tokenizer(MODELS_DIR / embedding.TOKENIZER)
            image_session = ort.InferenceSession(str(MODELS_DIR / embedding.IMAGE_ENCODER), providers=providers)
            text_session = embedding.load_text_encoder({n: MODELS_DIR / n for n in embedding.TEXT_FILES})

            detector = FaceAnalysis(
                name="buffalo_sc",
                root="./",
                allowed_modules=["detection", "recognition"],
                providers=providers
            )
            detector.prepare(ctx_id=0, det_size=(640, 640))

            self.finished.emit(image_session, text_session, tokenizer, detector)
        except Exception as e:
            if sys.stdout:
                print(f"Error loading model: {e}")
            self.error.emit(str(e))
