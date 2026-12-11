"""Tests for severity heuristic and FastAPI inference endpoints (5 real leaves + bad inputs)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app
from src.severity import estimate_severity


def test_severity_edge_cases() -> None:
    pure_green = np.full((64, 64, 3), (40, 180, 40), dtype=np.uint8)
    pure_brown = np.full((64, 64, 3), (30, 80, 140), dtype=np.uint8)
    pure_grey = np.full((64, 64, 3), (180, 180, 180), dtype=np.uint8)
    assert estimate_severity(pure_green) == 0.0
    assert estimate_severity(pure_brown) == 10.0
    assert estimate_severity(pure_grey) == 0.0
    assert estimate_severity(np.empty((0, 0, 3), dtype=np.uint8)) == 0.0


def test_api_predict_real_and_bad_inputs() -> None:
    meta = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv")
    test_df = meta[meta["split"] == "test"]
    sample_classes = [
        "healthy",
        "Early_blight",
        "Late_blight",
        "Septoria_leaf_spot",
        "Tomato_Yellow_Leaf_Curl_Virus",
    ]

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        valid_classes = set(meta["class_name"].unique())

        # 5 real leaf images from held-out test set
        correct = 0
        for cls in sample_classes:
            row = test_df[test_df["class_name"] == cls].iloc[0]
            img_path = PROJECT_ROOT / row["filepath"]
            resp = client.post(
                "/predict",
                files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["raw_class"] in valid_classes
            assert 0.0 <= body["confidence"] <= 1.0
            assert 0.0 <= body["severity"] <= 10.0
            assert body["is_leaf"] is True
            assert body["warning"] is None
            if body["raw_class"] == cls:
                correct += 1
        assert correct >= 4, f"Expected at least 4/5 correct predictions, got {correct}/5"

        # Bad input 1: corrupt / non-image text file
        bad_txt = client.post(
            "/predict",
            files={"file": ("broken.txt", b"hello this is not an image", "text/plain")},
        )
        assert bad_txt.status_code == 400

        # Bad input 2: empty file
        empty_resp = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert empty_resp.status_code == 400

        # Bad input 3: valid image that is non-leaf (solid sky-blue canvas)
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), color=(65, 130, 230)).save(buf, format="PNG")
        non_leaf = client.post(
            "/predict",
            files={"file": ("sky.png", buf.getvalue(), "image/png")},
        )
        assert non_leaf.status_code == 200
        nl_body = non_leaf.json()
        assert nl_body["is_leaf"] is False
        assert nl_body["warning"] is not None
