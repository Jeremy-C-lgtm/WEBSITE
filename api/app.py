"""FastAPI service for fencing point inference."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference.predictor import FencingPredictor


REPO_ROOT = Path(__file__).resolve().parents[1]
API_MODEL_CONFIG = REPO_ROOT / "configs" / "api_model.yaml"

app = FastAPI(title="Fencing Referee API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: FencingPredictor | None = None
_model_info: dict[str, Any] | None = None


def load_model_info() -> dict[str, Any]:
    if not API_MODEL_CONFIG.exists():
        raise FileNotFoundError(f"Missing API model config: {API_MODEL_CONFIG}")
    with API_MODEL_CONFIG.open(encoding="utf-8") as handle:
        info = yaml.safe_load(handle)
    checkpoint_path = Path(info["checkpoint_path"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path
    info["resolved_checkpoint_path"] = str(checkpoint_path)
    return info


def get_predictor() -> FencingPredictor:
    global _predictor, _model_info
    if _predictor is None:
        _model_info = load_model_info()
        checkpoint = Path(_model_info["resolved_checkpoint_path"])
        if not checkpoint.exists():
            raise FileNotFoundError(
                "Configured checkpoint does not exist. "
                f"Expected: {checkpoint}"
            )
        _predictor = FencingPredictor.from_checkpoint(str(checkpoint), device="auto")
    return _predictor


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model():
    info = load_model_info()
    checkpoint = Path(info["resolved_checkpoint_path"])
    return {
        "model_name": info.get("model_name"),
        "checkpoint_path": info.get("checkpoint_path"),
        "checkpoint_exists": checkpoint.exists(),
        "preprocessing": info.get("preprocessing"),
        "sampler": info.get("sampler"),
        "frame_size": info.get("frame_size"),
        "num_frames": info.get("num_frames"),
        "classes": info.get("classes"),
        "notes": info.get("notes", []),
    }


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    start_sec: float = Query(0.0, ge=0.0),
    end_sec: float | None = Query(None, gt=0.0),
):
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    if suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video type: {suffix}")

    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)

    try:
        result = predictor.predict_from_video(tmp_path, start_sec=start_sec, end_sec=end_sec)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "predicted_label": result.predicted_label,
        "predicted_side": "left" if result.predicted_label == "person_a" else "right",
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "model_name": load_model_info().get("model_name"),
    }
