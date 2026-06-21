import re
from threading import Lock
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from PySide6.QtCore import QSettings, QThread, Signal

from VectorDatabase import VectorDatabase

class SearchThread(QThread):
    results_ready = Signal(str, list)
    error = Signal(str, str)

    def __init__(self, model_session : ort.InferenceSession, tokenizer : Tokenizer, onnx_lock : Lock, db : VectorDatabase, query: str, settings : QSettings):
        super().__init__()
        self.model_session : ort.InferenceSession = model_session
        self.tokenizer : Tokenizer = tokenizer
        self.db : VectorDatabase = db
        self.query : str = query
        self.onnx_lock = onnx_lock
        self.token_pattern = re.compile(r"\b\w+(?:[-']\w+)*\b")
        self.settings = settings
    def get_text_embeddings(self, text : str) -> np.ndarray:
        encoded = self.tokenizer.encode(text.lower()) # Lowercase for SigLIP2
        
        onnx_inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "pixel_values": np.zeros((1, 3, 224, 224), dtype=np.float32) # dummy
        }
        
        with self.onnx_lock:
            outputs = self.model_session.run(None, onnx_inputs)
        text_embeddings = outputs[2] # 2 is the index of text embeddings
    
        # Manual L2 Normalization
        return text_embeddings / np.linalg.norm(text_embeddings, axis=-1, keepdims=True)

    def run(self) -> None:
        print(f"Searching for: '{self.query}'")

        max_results = self.settings.value("max_results", 20, type=int)
        max_person_name_size = self.settings.value("max_person_name_size", 3, type=int)

        tokens = self.token_pattern.findall(self.query)

        all_names = self.db.get_distinct(self.db.face_table, "person_name")
        all_names = list(map(str.lower, all_names))

        matches = []
        i = 0
        while i < len(tokens):
            matched = False
            for length in range(min(max_person_name_size, len(tokens) - i), 0, -1):
                candidate = " ".join(tokens[i:i+length]).lower()
                if candidate in all_names:
                    matches.append(candidate)
                    i += length
                    matched = True
                    break
            if not matched:
                i += 1
        print(matches)

        embedding = self.get_text_embeddings(self.query).tolist()
        if matches != []:
            results = (
                self.db.table.search(embedding)
                    .where(f"array_has_all(people, {matches})")
                    .limit(max_results)
                    .metric("dot")
                    .to_list()
            )
        else:
            results = (
                self.db.table.search(embedding)
                        .limit(max_results)
                        .metric("dot")
                        .to_list()
            )
        self.results_ready.emit(self.query, results)