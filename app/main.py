"""Phase 4: FastAPI inference server and web UI for dual-output tomato leaf analysis."""

from __future__ import annotations

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import v2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.db import db_ping, get_db_stats, init_db, list_predictions, log_prediction
from src.model import DualOutputResNet50

MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "best_dual_model.pt"))
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

PREPROCESS = v2.Compose([
    v2.ToImage(),
    v2.Resize((224, 224), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
])

STATE: dict[str, object] = {}


def format_disease_name(raw_name: str) -> str:
    """Format class identifier like 'Tomato_Yellow_Leaf_Curl_Virus' for display."""
    cleaned = raw_name.replace("Tomato_", "").replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else raw_name


def compute_foliage_fraction(image_rgb: np.ndarray) -> float:
    """Fraction of pixels with saturated green/yellow/brown plant hues (HSV)."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    foliage = (s > 35) & (v > 30) & (h >= 8) & (h <= 95)
    return float(np.mean(foliage))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    mongo_client, db_name = init_db()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    classes: list[str] = ckpt["classes"]
    model = DualOutputResNet50(
        num_classes=len(classes), dropout=0.3, pretrained=False, dual_head=True
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    STATE["model"] = model
    STATE["classes"] = classes
    STATE["device"] = device
    STATE["mongo_client"] = mongo_client
    STATE["db_name"] = db_name
    yield
    mongo_client.close()
    STATE.clear()


app = FastAPI(title="Tomato Leaf Disease & Severity API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, object]:
    client = STATE.get("mongo_client")
    return {
        "status": "ok",
        "model_loaded": "model" in STATE,
        "db_backend": "mongodb",
        "db_connected": db_ping(client),  # type: ignore[arg-type]
        "db_name": STATE.get("db_name", "uninitialized"),
        "device": str(STATE.get("device", "uninitialized")),
        "num_classes": len(STATE.get("classes", [])),
    }


@app.get("/predictions")
async def predictions(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, object]:
    client = STATE["mongo_client"]
    db_name: str = STATE["db_name"]  # type: ignore[assignment]
    return {"items": list_predictions(client, db_name, limit=limit)}  # type: ignore[arg-type]


@app.get("/stats")
async def stats() -> dict[str, object]:
    client = STATE["mongo_client"]
    db_name: str = STATE["db_name"]  # type: ignore[assignment]
    return get_db_stats(client, db_name)  # type: ignore[arg-type]


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 15 MB upload limit.")

    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            img_rgb = pil_img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Upload a valid JPG, PNG, or WebP image.",
        ) from exc

    rgb_np = np.array(img_rgb)
    foliage_frac = compute_foliage_fraction(rgb_np)

    model: DualOutputResNet50 = STATE["model"]  # type: ignore[assignment]
    classes: list[str] = STATE["classes"]      # type: ignore[assignment]
    device: torch.device = STATE["device"]     # type: ignore[assignment]

    tensor = PREPROCESS(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, pred_sev = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        conf_val, pred_idx = torch.max(probs, dim=0)

    confidence = round(float(conf_val.item()), 4)
    raw_class = classes[int(pred_idx.item())]
    severity = round(float(torch.clamp(pred_sev[0], 0.0, 10.0).item()), 2)

    is_leaf = (foliage_frac >= 0.04) and (confidence >= 0.45)
    warning = None
    if not is_leaf:
        warning = (
            "This image may not show a tomato leaf (low foliage color coverage or low model confidence). "
            "Treat the prediction with caution."
        )

    disease = format_disease_name(raw_class)
    foliage_rounded = round(foliage_frac, 4)
    prediction_id = log_prediction(
        STATE["mongo_client"],  # type: ignore[arg-type]
        STATE["db_name"],       # type: ignore[arg-type]
        filename=file.filename or "upload",
        disease=disease,
        raw_class=raw_class,
        confidence=confidence,
        severity=severity,
        is_leaf=is_leaf,
        foliage_fraction=foliage_rounded,
    )

    return {
        "prediction_id": prediction_id,
        "disease": disease,
        "raw_class": raw_class,
        "confidence": confidence,
        "severity": severity,
        "is_leaf": is_leaf,
        "foliage_fraction": foliage_rounded,
        "warning": warning,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
