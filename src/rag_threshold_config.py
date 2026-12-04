
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


CONFIG_DIR = Path("data/processed/retrieval_configs")


def get_config_path(dataset_id):
    """Generate a safe, dataset-specific configuration path."""

    if not dataset_id or not str(dataset_id).strip():
        raise ValueError("Dataset ID cannot be empty.")

    dataset_hash = hashlib.sha256(
        str(dataset_id).encode("utf-8")
    ).hexdigest()[:16]

    return CONFIG_DIR / f"dataset_{dataset_hash}.json"


def save_retrieval_config(
    dataset_id,
    similarity_threshold,
    top_k=5,
    calibration_status="experimental",
    calibration_method="manual",
    metrics=None
):
    """Save retrieval settings for a specific dataset."""

    if not isinstance(similarity_threshold, (int, float)) or isinstance(
        similarity_threshold, bool
    ):
        raise TypeError("Similarity threshold must be a number.")

    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            "Similarity threshold must be between 0 and 1."
        )

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if metrics is not None and not isinstance(metrics, dict):
        raise TypeError("Metrics must be a dictionary.")

    if not isinstance(calibration_status, str) or not calibration_status.strip():
        raise ValueError("Calibration status cannot be empty.")

    if not isinstance(calibration_method, str) or not calibration_method.strip():
        raise ValueError("Calibration method cannot be empty.")

    config = {
        "dataset_id": str(dataset_id),
        "similarity_threshold": float(similarity_threshold),
        "top_k": top_k,
        "calibration_status": calibration_status,
        "calibration_method": calibration_method,
        "metrics": metrics or {},
        "updated_at": datetime.now(timezone.utc).isoformat()
    }

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    config_path = get_config_path(dataset_id)
    temporary_path = config_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(config_path)

    return config


def load_retrieval_config(dataset_id):
    """Load retrieval settings for a specific dataset."""

    config_path = get_config_path(dataset_id)

    if not config_path.exists():
        return None

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if config.get("dataset_id") != str(dataset_id):
        raise ValueError("Dataset configuration identity mismatch.")

    return config
