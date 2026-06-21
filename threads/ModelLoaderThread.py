import onnxruntime as ort
from tokenizers import Tokenizer
from insightface.app import FaceAnalysis
import sys

from PySide6.QtCore import QThread, Signal

class ModelLoaderThread(QThread):
    """Loads the CLIP model without blocking the UI."""
    finished = Signal(ort.InferenceSession, Tokenizer, FaceAnalysis)
    error = Signal(str)

    def run(self):
        try:
            providers = ort.get_available_providers()

            tokenizer = Tokenizer.from_file("./models/tokenizer.json")
            tokenizer.enable_padding(pad_id=1, length=64)
            tokenizer.enable_truncation(max_length=64)

            model_session = ort.InferenceSession("./models/model.onnx", providers=providers)

            detector = FaceAnalysis(
                name="buffalo_sc",
                root="./",
                allowed_modules=["detection", "recognition"],
                providers=providers
            )
            detector.prepare(ctx_id=0, det_size=(640, 640))

            self.finished.emit(model_session, tokenizer, detector)
        except Exception as e:
            if sys.stdout:
                print(f"Error loading model: {e}")
            self.error.emit(str(e))