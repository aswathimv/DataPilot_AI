
import pandas as pd

from src.ml_prediction_formatter import (
    format_prediction_output
)


# ==========================================
# 1. CLASSIFICATION FORMATTER TEST
# ==========================================

print("\n========== CLASSIFICATION FORMATTER TEST ==========")

classification_input = pd.DataFrame({
    "mean_radius": [14.2, 16.5, 12.8],
    "mean_texture": [20.1, 22.3, 18.5]
})

classification_result = {
    "success": True,
    "task_type": "binary_classification",
    "model_name": "Logistic Regression",
    "target_column": "diagnosis",
    "prediction_count": 3,
    "predictions": [0, 1, 0],
    "class_probabilities": [
        [0.95, 0.05],
        [0.10, 0.90],
        [0.88, 0.12]
    ],
    "class_labels": [0, 1],
    "warnings": []
}

formatted_classification = format_prediction_output(
    classification_result,
    classification_input
)

print("Summary:")
print(formatted_classification["summary"])

print("\nFormatted predictions:")
print(formatted_classification["predictions"])

assert len(
    formatted_classification["predictions"]
) == 3

assert "prediction" in (
    formatted_classification["predictions"].columns
)

assert "probability_0" in (
    formatted_classification["predictions"].columns
)

assert "probability_1" in (
    formatted_classification["predictions"].columns
)

print("\nClassification formatter test passed!")


# ==========================================
# 2. REGRESSION FORMATTER TEST
# ==========================================

print("\n========== REGRESSION FORMATTER TEST ==========")

regression_input = pd.DataFrame({
    "mean_radius": [15.2, 18.1, 13.5],
    "mean_texture": [19.4, 23.1, 17.8]
})

regression_result = {
    "success": True,
    "task_type": "regression",
    "model_name": "Extra Trees",
    "target_column": "mean_area",
    "prediction_count": 3,
    "predictions": [850.5, 1200.3, 720.8],
    "class_probabilities": None,
    "class_labels": None,
    "warnings": []
}

formatted_regression = format_prediction_output(
    regression_result,
    regression_input
)

print("Summary:")
print(formatted_regression["summary"])

print("\nFormatted predictions:")
print(formatted_regression["predictions"])

assert len(
    formatted_regression["predictions"]
) == 3

assert "prediction" in (
    formatted_regression["predictions"].columns
)

assert "probability_0" not in (
    formatted_regression["predictions"].columns
)

print("\nRegression formatter test passed!")


# ==========================================
# 3. INVALID INPUT TEST
# ==========================================

print("\n========== INVALID INPUT TEST ==========")

try:
    format_prediction_output(
        classification_result,
        []
    )

except TypeError as error:
    print("Expected validation error:", error)

else:
    raise AssertionError(
        "Expected TypeError for invalid input."
    )


# ==========================================
# 4. PREDICTION COUNT MISMATCH TEST
# ==========================================

print("\n========== PREDICTION COUNT TEST ==========")

invalid_result = classification_result.copy()

invalid_result["predictions"] = [0, 1]

try:
    format_prediction_output(
        invalid_result,
        classification_input
    )

except ValueError as error:
    print("Expected validation error:", error)

else:
    raise AssertionError(
        "Expected ValueError for prediction count mismatch."
    )


print("\nAll prediction formatter tests completed!")
