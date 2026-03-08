from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from app.predictor import Predictor

app = FastAPI(title="NLP Text Classifier", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

predictor = Predictor()


class PredictRequest(BaseModel):
    text: str
    model_path: Optional[str] = "./outputs"


class BatchRequest(BaseModel):
    texts: List[str]
    model_path: Optional[str] = "./outputs"


@app.post("/predict")
def predict(req: PredictRequest):
    return predictor.predict(req.text, req.model_path)


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    return {"results": [predictor.predict(t, req.model_path) for t in req.texts]}


@app.get("/health")
def health():
    return {"status": "ok"}
