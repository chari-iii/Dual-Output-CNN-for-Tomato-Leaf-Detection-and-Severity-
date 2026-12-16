"""Seed MongoDB (tomato_leaf_db) with dataset metadata and model training/evaluation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pymongo import ASCENDING, ReplaceOne

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.db import init_db


def seed_dataset_samples(db) -> int:
    meta_path = PROJECT_ROOT / "data" / "metadata.csv"
    df = pd.read_csv(meta_path)
    col = db["dataset_samples"]
    col.create_index([("filepath", ASCENDING)], unique=True)
    col.create_index([("split", ASCENDING), ("class_name", ASCENDING)])

    ops = []
    for row in df.to_dict(orient="records"):
        doc = {
            "filepath": str(row["filepath"]),
            "class_name": str(row["class_name"]),
            "label": int(row["label"]),
            "split": str(row["split"]),
            "severity": float(row["severity"]),
            "sha256": str(row["sha256"]),
            "pixel_md5": str(row["pixel_md5"]),
        }
        ops.append(ReplaceOne({"filepath": doc["filepath"]}, doc, upsert=True))

    for i in range(0, len(ops), 2000):
        col.bulk_write(ops[i : i + 2000], ordered=False)
    return col.count_documents({})


def seed_training_runs(db) -> int:
    results_dir = PROJECT_ROOT / "results"
    summary = json.loads((results_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    dual_hist = pd.read_csv(results_dir / "training_history.csv").to_dict(orient="records")
    base_hist = pd.read_csv(results_dir / "baseline_training_history.csv").to_dict(orient="records")

    col = db["training_runs"]
    col.create_index([("run_id", ASCENDING)], unique=True)

    runs = [
        {
            "run_id": "dual_output_resnet50",
            "backbone": "ResNet-50 (IMAGENET1K_V2)",
            "dual_head": True,
            "seed": 42,
            "test_metrics": {
                "accuracy": summary["dual_acc"],
                "macro_f1": summary["dual_macro_f1"],
                "weighted_f1": summary["dual_weighted_f1"],
                "severity_mae": summary["sev_mae"],
                "severity_rmse": summary["sev_rmse"],
                "severity_r2": summary["sev_r2"],
                "num_errors": summary["num_errors"],
                "test_size": summary["test_size"],
            },
            "epochs": dual_hist,
        },
        {
            "run_id": "baseline_single_resnet50",
            "backbone": "ResNet-50 (IMAGENET1K_V2)",
            "dual_head": False,
            "seed": 42,
            "test_metrics": {
                "accuracy": summary["base_acc"],
                "macro_f1": summary["base_macro_f1"],
                "weighted_f1": summary["base_weighted_f1"],
                "test_size": summary["test_size"],
            },
            "epochs": base_hist,
        },
    ]
    for run in runs:
        col.replace_one({"run_id": run["run_id"]}, run, upsert=True)
    return col.count_documents({})


def seed_sample_predictions() -> int:
    """Run 5 held-out test images through the FastAPI /predict endpoint to populate predictions."""
    from fastapi.testclient import TestClient
    from app.main import app

    df = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv")
    test_df = df[df["split"] == "test"]
    sample_classes = [
        "healthy",
        "Early_blight",
        "Late_blight",
        "Septoria_leaf_spot",
        "Tomato_Yellow_Leaf_Curl_Virus",
    ]
    with TestClient(app) as client:
        for cls in sample_classes:
            row = test_df[test_df["class_name"] == cls].iloc[0]
            img_path = PROJECT_ROOT / row["filepath"]
            resp = client.post(
                "/predict",
                files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
            )
            resp.raise_for_status()
        return int(client.get("/stats").json()["collections"]["predictions"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed MongoDB tomato_leaf_db collections.")
    parser.add_argument(
        "--with-predictions",
        action="store_true",
        help="Also run 5 held-out test leaves through POST /predict if predictions is empty.",
    )
    args = parser.parse_args()

    client, db_name = init_db()
    try:
        db = client[db_name]
        n_samples = seed_dataset_samples(db)
        n_runs = seed_training_runs(db)
        n_preds = db["predictions"].count_documents({})
    finally:
        client.close()

    if args.with_predictions and n_preds == 0:
        n_preds = seed_sample_predictions()

    print(
        f"Seeded MongoDB '{db_name}': "
        f"dataset_samples={n_samples}, training_runs={n_runs}, predictions={n_preds}"
    )


if __name__ == "__main__":
    main()
