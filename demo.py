"""Serve the two local checkpoints with a small RTL form and JSON endpoint."""
import os
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from infer import classify
from engine import analyze
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Mashair")


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    aspect: str = Field(default="", max_length=100)


@app.post("/predict")
def predict(review: Review):
    try:
        with inference_lock:
            return classify(review.text, review.aspect)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


app.mount("/assets", StaticFiles(directory="web"), name="assets")
inference_lock = Lock()


class Batch(BaseModel):
    texts: list[Annotated[str, Field(min_length=1, max_length=2000)]] = Field(
        min_length=1, max_length=12)
    aspect: str = Field(default="", max_length=100)


@app.get("/health")
def health():
    files = [
        f"runs/{name}/model.safetensors" for name in ("sentence", "aspect")]
    return {"service": "mashair", "ready": all(Path(f).is_file() for f in files)}


@app.post("/analyze")
def analyze_reviews(batch: Batch):
    if not health()["ready"]:
        raise HTTPException(503, "Run train.py first.")
    try:
        with inference_lock:
            return {"reviews": analyze(batch.texts, batch.aspect)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def index():
    return Path("web/index.html").read_text(encoding="utf-8")
