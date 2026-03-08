from transformers import pipeline
from typing import Dict
import os

_cache: Dict[str, any] = {}


class Predictor:
    def predict(self, text: str, model_path: str = "./outputs") -> dict:
        if model_path not in _cache:
            if not os.path.exists(model_path):
                # Fall back to pretrained model for demo
                model_path = "distilbert-base-uncased-finetuned-sst-2-english"
            _cache[model_path] = pipeline("text-classification", model=model_path, top_k=None)

        pipe = _cache[model_path]
        results = pipe(text[:512])
        scores = {r["label"]: round(r["score"], 4) for r in results}
        top = max(scores, key=scores.get)
        return {"text": text, "label": top, "confidence": scores[top], "scores": scores}
