
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn


MODEL_DIR = Path("models")


def get_model_directory(dataset_id):
    """Generate a safe, dataset-specific model directory."""

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    dataset_hash = hashlib.sha256(
        dataset_id.encode("utf-8")
    ).hexdigest()[:12]

    dataset_slug = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        dataset_id
    ).strip("_")[:40]

    return MODEL_DIR / f"{dataset_slug}_{dataset_hash}"


def save_trained_model(
    training_result,
    prepared_data,
    dataset_id,
    evaluation_result=None
):
    """Save the complete trained pipeline and its metadata."""

    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not training_result.get("success"):
        raise ValueError("Model training was not successful.")

    pipeline = training_result.get("best_pipeline")

    if pipeline is None:
        raise ValueError("No trained model pipeline found.")

    required_training_fields = [
        "task_type",
        "best_model_name",
        "selection_metric",
        "best_cv_score",
        "cv_folds"
    ]

    required_prepared_fields = [
        "target_column",
        "feature_columns",
        "numerical_columns",
        "categorical_columns",
        "excluded_columns",
        "train_rows",
        "test_rows"
    ]

    for field in required_training_fields:
        if field not in training_result:
            raise ValueError(
                f"Missing training result field: {field}"
            )

    for field in required_prepared_fields:
        if field not in prepared_data:
            raise ValueError(
                f"Missing prepared data field: {field}"
            )

    if evaluation_result is not None:
        if not isinstance(evaluation_result, dict):
            raise TypeError("evaluation_result must be a dictionary.")

        if not evaluation_result.get("success"):
            raise ValueError("Model evaluation was not successful.")

    dataset_directory = get_model_directory(dataset_id)
    dataset_directory.mkdir(parents=True, exist_ok=True)

    model_path = dataset_directory / "model.joblib"
    metadata_path = dataset_directory / "model_metadata.json"

    metadata = {
        "dataset_id": dataset_id,
        "target_column": prepared_data["target_column"],
        "task_type": training_result["task_type"],
        "model_name": training_result["best_model_name"],
        "selection_metric": training_result["selection_metric"],
        "cross_validation_score": training_result["best_cv_score"],
        "cross_validation_folds": training_result["cv_folds"],
        "feature_columns": prepared_data["feature_columns"],
        "numerical_columns": prepared_data["numerical_columns"],
        "categorical_columns": prepared_data["categorical_columns"],
        "excluded_columns": prepared_data["excluded_columns"],
        "train_rows": prepared_data["train_rows"],
        "test_rows": prepared_data["test_rows"],
        "scikit_learn_version": sklearn.__version__,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_metrics": (
            evaluation_result["metrics"]
            if evaluation_result is not None
            else None
        )
    }

    # Save the fitted pipeline.
    joblib.dump(pipeline, model_path)

    # Save metadata.
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False
        )

    return {
        "success": True,
        "dataset_id": dataset_id,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "model_name": training_result["best_model_name"]
    }


def load_trained_model(dataset_directory):
    """Load a saved model pipeline and its metadata."""

    dataset_directory = Path(dataset_directory)

    model_path = dataset_directory / "model.joblib"
    metadata_path = dataset_directory / "model_metadata.json"

    if not model_path.is_file():
        raise FileNotFoundError("Saved model file not found.")

    if not metadata_path.is_file():
        raise FileNotFoundError("Model metadata file not found.")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError(
            "Scikit-learn version mismatch. "
            "Use a compatible version before loading this model."
        )

    pipeline = joblib.load(model_path)

    if not callable(getattr(pipeline, "predict", None)):
        raise TypeError("Loaded pipeline does not support prediction.")

    return {
        "success": True,
        "pipeline": pipeline,
        "metadata": metadata
    }


def load_model_by_dataset_id(dataset_id):
    """Load a saved model using its dataset ID."""

    dataset_directory = get_model_directory(dataset_id)

    loaded_result = load_trained_model(dataset_directory)

    if loaded_result["metadata"].get("dataset_id") != dataset_id:
        raise ValueError("Dataset ID does not match saved model metadata.")

    return loaded_result


def predict_with_saved_model(
    dataset_id,
    new_data,
    include_probabilities=True
):
    """
    Generate predictions using a saved dataset-specific model.

    new_data must be a pandas DataFrame containing the original
    training feature columns.
    """

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("new_data must be a pandas DataFrame.")

    if new_data.empty:
        raise ValueError("Prediction data cannot be empty.")

    loaded_result = load_model_by_dataset_id(dataset_id)

    pipeline = loaded_result["pipeline"]
    metadata = loaded_result["metadata"]

    feature_columns = metadata["feature_columns"]

    missing_columns = [
        column for column in feature_columns
        if column not in new_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required feature columns: {missing_columns}"
        )

    # Keep the original training feature order.
    prediction_data = new_data[feature_columns].copy()

    predictions = pipeline.predict(prediction_data)

    result = {
        "success": True,
        "dataset_id": dataset_id,
        "model_name": metadata["model_name"],
        "task_type": metadata["task_type"],
        "target_column": metadata["target_column"],
        "predictions": predictions.tolist(),
        "prediction_count": len(predictions)
    }

    if (
        include_probabilities
        and metadata["task_type"] in [
            "classification",
            "binary_classification",
            "multiclass_classification"
        ]
        and callable(getattr(pipeline, "predict_proba", None))
    ):
        probabilities = pipeline.predict_proba(prediction_data)

        result["class_probabilities"] = probabilities.tolist()

        classifier = pipeline.named_steps.get("model")

        if classifier is not None and hasattr(classifier, "classes_"):
            result["class_labels"] = classifier.classes_.tolist()

    return result
