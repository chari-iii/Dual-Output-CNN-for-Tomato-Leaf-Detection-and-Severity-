"""MongoDB persistence for tomato leaf disease and severity predictions."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

DEFAULT_MONGO_URI = "mongodb://127.0.0.1:27017"
DEFAULT_MONGO_DB = "tomato_leaf_db"
COLLECTION_NAME = "predictions"


def get_mongo_config() -> tuple[str, str]:
    """Read MongoDB URI and database name from environment variables."""
    uri = os.environ.get("MONGODB_URI", DEFAULT_MONGO_URI)
    db_name = os.environ.get("MONGODB_DB", DEFAULT_MONGO_DB)
    return uri, db_name


def init_db(uri: str | None = None, db_name: str | None = None) -> tuple[MongoClient, str]:
    """Connect to MongoDB, verify connectivity, and ensure the predictions index exists."""
    env_uri, env_db = get_mongo_config()
    final_uri = uri or env_uri
    final_db = db_name or env_db

    client = MongoClient(final_uri, serverSelectionTimeoutMS=3000)
    client.admin.command("ping")
    client[final_db][COLLECTION_NAME].create_index([("created_at", DESCENDING)])
    return client, final_db


def db_ping(client: MongoClient | None) -> bool:
    """Return True if the MongoDB client responds to ping."""
    if client is None:
        return False
    try:
        return client.admin.command("ping").get("ok") == 1.0
    except PyMongoError:
        return False


def log_prediction(
    client: MongoClient,
    db_name: str,
    *,
    filename: str,
    disease: str,
    raw_class: str,
    confidence: float,
    severity: float,
    is_leaf: bool,
    foliage_fraction: float,
) -> str:
    """Insert one prediction document into MongoDB and return its ObjectId string."""
    safe_name = (Path(filename).name or "upload")[:120]
    doc = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filename": safe_name,
        "disease": disease,
        "raw_class": raw_class,
        "confidence": float(confidence),
        "severity": float(severity),
        "is_leaf": bool(is_leaf),
        "foliage_fraction": float(foliage_fraction),
    }
    res = client[db_name][COLLECTION_NAME].insert_one(doc)
    return str(res.inserted_id)


def list_predictions(
    client: MongoClient, db_name: str, limit: int = 20
) -> list[dict[str, object]]:
    """Return the most recent predictions ordered newest-first."""
    bounded = max(1, min(int(limit), 100))
    cursor = client[db_name][COLLECTION_NAME].find().sort("_id", DESCENDING).limit(bounded)
    return [
        {
            "id": str(doc["_id"]),
            "created_at": doc["created_at"],
            "filename": doc["filename"],
            "disease": doc["disease"],
            "raw_class": doc["raw_class"],
            "confidence": float(doc["confidence"]),
            "severity": float(doc["severity"]),
            "is_leaf": bool(doc["is_leaf"]),
            "foliage_fraction": float(doc["foliage_fraction"]),
        }
        for doc in cursor
    ]


def get_db_stats(client: MongoClient, db_name: str) -> dict[str, object]:
    """Return document counts across all tomato_leaf_db collections."""
    db = client[db_name]
    return {
        "db_name": db_name,
        "collections": {
            "predictions": db[COLLECTION_NAME].count_documents({}),
            "dataset_samples": db["dataset_samples"].count_documents({}),
            "training_runs": db["training_runs"].count_documents({}),
        },
    }
