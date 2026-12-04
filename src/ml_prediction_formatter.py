
import pandas as pd


def format_prediction_output(
    prediction_result,
    input_data
):
    """
    Format ML prediction results into a
    structured, user-friendly response.
    """

    if not prediction_result.get("success"):
        raise ValueError(
            "Prediction result indicates failure."
        )

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    predictions = prediction_result.get("predictions")

    if predictions is None:
        raise ValueError(
            "Prediction results are missing."
        )

    if len(predictions) != len(input_data):
        raise ValueError(
            "Prediction count does not match input row count."
        )

    # Preserve original input records.
    output_df = input_data.copy()

    # Add predictions.
    output_df["prediction"] = predictions

    # Add class probabilities when available.
    probabilities = prediction_result.get(
        "class_probabilities"
    )

    class_labels = prediction_result.get(
        "class_labels"
    )

    if probabilities is not None and class_labels is not None:

        if len(probabilities) != len(input_data):
            raise ValueError(
                "Probability count does not match input row count."
            )

        if len(class_labels) != len(probabilities[0]):
            raise ValueError(
                "Class labels do not match probability columns."
            )

        for index, label in enumerate(class_labels):

            output_df[
                f"probability_{label}"
            ] = [
                row[index]
                for row in probabilities
            ]

    # Build summary.
    summary = {
        "prediction_count": len(predictions),
        "task_type": prediction_result.get("task_type"),
        "model_name": prediction_result.get("model_name"),
        "target_column": prediction_result.get("target_column")
    }

    return {
        "success": True,
        "summary": summary,
        "predictions": output_df,
        "warnings": prediction_result.get("warnings", [])
    }
