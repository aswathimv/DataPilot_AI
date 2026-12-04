
import numpy as np
import pandas as pd

from src.ml_model_saver import (
    load_model_by_dataset_id,
    predict_with_saved_model
)


def validate_prediction_input(
    new_data,
    feature_columns,
    numerical_columns,
    categorical_columns,
    model=None
):
    """Validate prediction input before model inference."""

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError(
            "Prediction input must be a pandas DataFrame."
        )

    if new_data.empty:
        raise ValueError(
            "Prediction dataset cannot be empty."
        )

    if not isinstance(feature_columns, list):
        raise TypeError(
            "feature_columns must be a list."
        )

    missing_columns = [
        column for column in feature_columns
        if column not in new_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    prediction_data = new_data[feature_columns].copy()

    warnings = []

    # Validate numerical columns.
    for column in numerical_columns:

        if column in prediction_data.columns:

            try:
                prediction_data[column] = pd.to_numeric(
                    prediction_data[column],
                    errors="raise"
                )

            except (ValueError, TypeError):
                raise ValueError(
                    f"Column '{column}' must contain numerical values."
                )

            values = prediction_data[column].dropna()

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Column '{column}' contains infinite values."
                )

    # Validate categorical columns.
    for column in categorical_columns:

        if column in prediction_data.columns:

            prediction_data[column] = (
                prediction_data[column].astype("string")
            )

            # Check for categories not seen during training.
            if model is not None:
                preprocessor = model.named_steps["preprocessor"]

                categorical_feature_names = next(
                    columns
                    for name, transformer, columns in preprocessor.transformers_
                    if name == "categorical"
                )

                categorical_pipeline = (
                    preprocessor.named_transformers_["categorical"]
                )

                encoder = categorical_pipeline.named_steps["encoder"]

                encoder_categories = encoder.categories_
                feature_position = list(
                    categorical_feature_names
                ).index(column)

                known_categories = set(
                    str(value)
                    for value in encoder_categories[feature_position]
                )

                incoming_categories = set(
                    prediction_data[column]
                    .dropna()
                    .astype(str)
                    .unique()
                )

                unseen_categories = (
                    incoming_categories - known_categories
                )

                if unseen_categories:

                    warnings.append({
                        "column": column,
                        "unseen_categories": sorted(
                            unseen_categories
                        ),
                        "message": (
                            "Unseen categories will be ignored "
                            "by the encoder."
                        )
                    })

    return {
        "success": True,
        "validated_data": prediction_data,
        "row_count": len(prediction_data),
        "feature_count": len(feature_columns),
        "warnings": warnings
    }


def predict_dataset(
    dataset_id,
    new_data,
    include_probabilities=True
):
    """Validate input and generate predictions using a saved model."""

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    # Load the saved model and metadata.
    loaded_result = load_model_by_dataset_id(dataset_id)

    model = loaded_result["pipeline"]
    metadata = loaded_result["metadata"]

    # Validate prediction input.
    validation_result = validate_prediction_input(
        new_data=new_data,
        feature_columns=metadata["feature_columns"],
        numerical_columns=metadata["numerical_columns"],
        categorical_columns=metadata["categorical_columns"],
        model=model
    )

    prediction_data = validation_result["validated_data"]

    # Generate predictions.
    prediction_result = predict_with_saved_model(
        dataset_id=dataset_id,
        new_data=prediction_data,
        include_probabilities=include_probabilities
    )

    return {
        "success": True,
        "dataset_id": dataset_id,
        "model_name": prediction_result["model_name"],
        "task_type": prediction_result["task_type"],
        "target_column": prediction_result["target_column"],
        "prediction_count": prediction_result["prediction_count"],
        "predictions": prediction_result["predictions"],
        "class_probabilities": prediction_result.get(
            "class_probabilities"
        ),
        "class_labels": prediction_result.get("class_labels"),
        "input_validation": {
            "status": "passed",
            "row_count": validation_result["row_count"],
            "feature_count": validation_result["feature_count"]
        },
        "warnings": validation_result["warnings"]
    }
