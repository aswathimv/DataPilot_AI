
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(training_result, prepared_data):
    """
    Evaluate the selected trained pipeline on untouched test data.

    Supports classification and regression.
    """

    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was not successful.")

    required_keys = {
        "best_pipeline",
        "best_model_name",
        "task_type"
    }

    missing_keys = required_keys - set(training_result)

    if missing_keys:
        raise ValueError(
            f"Missing training result fields: {sorted(missing_keys)}"
        )

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was not successful.")

    X_test = prepared_data.get("X_test")
    y_test = prepared_data.get("y_test")

    if X_test is None or y_test is None:
        raise ValueError("Test features and target are required.")

    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Test data cannot be empty.")

    if len(X_test) != len(y_test):
        raise ValueError("Test features and target lengths must match.")

    pipeline = training_result["best_pipeline"]
    model_name = training_result["best_model_name"]
    task_type = training_result["task_type"]

    # Generate predictions using the selected trained pipeline
    predictions = pipeline.predict(X_test)

    if len(predictions) != len(y_test):
        raise ValueError("Prediction count does not match test samples.")

    # -------------------------------------
    # CLASSIFICATION EVALUATION
    # -------------------------------------

    if task_type in {
        "binary_classification",
        "multiclass_classification"
    }:

        labels = list(y_test.drop_duplicates())

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        weighted_precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        report = classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        classification_metrics = {
            "accuracy": round(float(accuracy), 4),
            "precision_weighted": round(
                float(weighted_precision), 4
            ),
            "recall_weighted": round(
                float(weighted_recall), 4
            ),
            "f1_weighted": round(
                float(weighted_f1), 4
            ),
            "f1_macro": round(
                float(macro_f1), 4
            )
        }

        return {
            "success": True,
            "model_name": model_name,
            "task_type": task_type,
            "test_samples": len(y_test),
            "metrics": classification_metrics,
            "class_labels": [str(label) for label in labels],
            "confusion_matrix": matrix.tolist(),
            "classification_report": report
        }

    # -------------------------------------
    # REGRESSION EVALUATION
    # -------------------------------------

    if task_type == "regression":

        actual = np.asarray(y_test, dtype=float)
        predicted = np.asarray(predictions, dtype=float)

        mae = mean_absolute_error(
            actual,
            predicted
        )

        mse = mean_squared_error(
            actual,
            predicted
        )

        rmse = float(np.sqrt(mse))

        r2 = (
            float(r2_score(actual, predicted))
            if len(actual) >= 2
            else None
        )

        return {
            "success": True,
            "model_name": model_name,
            "task_type": task_type,
            "test_samples": len(y_test),
            "metrics": {
                "mae": round(float(mae), 4),
                "mse": round(float(mse), 4),
                "rmse": round(rmse, 4),
                "r2_score": (
                    round(r2, 4)
                    if r2 is not None
                    else None
                )
            }
        }

    raise ValueError(f"Unsupported task type: {task_type}")
