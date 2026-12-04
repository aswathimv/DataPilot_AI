
import pandas as pd

from src.data_loader import load_dataset
from src.ml_model_saver import load_model_by_dataset_id
from src.ml_prediction_service import predict_dataset


# ==========================================
# LOAD DATASETS
# ==========================================

df = load_dataset("data/raw/cancer_data.csv")

retail_df = load_dataset("data/raw/Online Retail.xlsx")


# ==========================================
# 1. CLASSIFICATION PREDICTION
# ==========================================

print("\n========== CLASSIFICATION SERVICE TEST ==========")

classification_id = "cancer_test_001"

classification_model = load_model_by_dataset_id(
    classification_id
)

classification_features = (
    classification_model["metadata"]["feature_columns"]
)

classification_data = df[
    classification_features
].iloc[:5].copy()

classification_result = predict_dataset(
    dataset_id=classification_id,
    new_data=classification_data,
    include_probabilities=True
)

print("Model:", classification_result["model_name"])
print("Task:", classification_result["task_type"])
print("Predictions:", classification_result["predictions"])
print("Probabilities:", classification_result["class_probabilities"])
print("Validation:", classification_result["input_validation"])

assert classification_result["success"] is True
assert classification_result["task_type"] == "binary_classification"
assert classification_result["prediction_count"] == 5
assert len(classification_result["class_probabilities"]) == 5
assert classification_result["input_validation"]["status"] == "passed"

print("Classification prediction test passed!")


# ==========================================
# 2. REGRESSION PREDICTION
# ==========================================

print("\n========== REGRESSION SERVICE TEST ==========")

regression_id = "cancer_regression_test_001"

regression_model = load_model_by_dataset_id(
    regression_id
)

regression_features = (
    regression_model["metadata"]["feature_columns"]
)

regression_data = df[
    regression_features
].iloc[10:15].copy()

regression_result = predict_dataset(
    dataset_id=regression_id,
    new_data=regression_data,
    include_probabilities=False
)

print("Model:", regression_result["model_name"])
print("Task:", regression_result["task_type"])
print("Predictions:", regression_result["predictions"])
print("Validation:", regression_result["input_validation"])

assert regression_result["success"] is True
assert regression_result["task_type"] == "regression"
assert regression_result["prediction_count"] == 5
assert regression_result["input_validation"]["status"] == "passed"
assert regression_result["class_probabilities"] is None

print("Regression prediction test passed!")


# ==========================================
# 3. TEST MISSING REQUIRED COLUMNS
# ==========================================

print("\n========== MISSING COLUMN TEST ==========")

invalid_data = pd.DataFrame({
    "mean_radius": [14.2],
    "mean_texture": [20.5]
})

try:
    predict_dataset(
        dataset_id=classification_id,
        new_data=invalid_data
    )

except ValueError as error:
    print("Expected validation error:", error)

else:
    raise AssertionError(
        "Missing required columns were not detected."
    )


# ==========================================
# 4. TEST EMPTY PREDICTION DATASET
# ==========================================

print("\n========== EMPTY DATASET TEST ==========")

empty_data = pd.DataFrame(
    columns=classification_features
)

try:
    predict_dataset(
        dataset_id=classification_id,
        new_data=empty_data
    )

except ValueError as error:
    print("Expected validation error:", error)

else:
    raise AssertionError(
        "Empty dataset was not rejected."
    )


# ==========================================
# 5. TEST INVALID NUMERICAL VALUES
# ==========================================

print("\n========== INVALID NUMERICAL VALUE TEST ==========")

numerical_columns = (
    classification_model["metadata"]["numerical_columns"]
)

assert numerical_columns, "Classification model needs numerical features."

invalid_data = df[
    classification_features
].iloc[:2].copy()

numeric_feature = numerical_columns[0]

invalid_data[numeric_feature] = "invalid_text"

try:
    predict_dataset(
        dataset_id=classification_id,
        new_data=invalid_data
    )

except ValueError as error:
    print("Expected validation error:", error)

else:
    raise AssertionError(
        "Invalid numerical values were not detected."
    )


# ==========================================
# 6. TEST UNSEEN CATEGORICAL VALUES
# ==========================================

print("\n========== UNSEEN CATEGORY TEST ==========")

regression_features = (
    regression_model["metadata"]["feature_columns"]
)

categorical_columns = (
    regression_model["metadata"]["categorical_columns"]
)

assert categorical_columns, (
    "Regression model should contain categorical features."
)

unseen_data = df[
    regression_features
].iloc[:2].copy()

categorical_feature = categorical_columns[0]

unseen_data[categorical_feature] = "UNSEEN_CATEGORY"

unseen_result = predict_dataset(
    dataset_id=regression_id,
    new_data=unseen_data,
    include_probabilities=False
)

print("Categorical feature:", categorical_feature)
print("Predictions:", unseen_result["predictions"])
print("Warnings:", unseen_result["warnings"])

assert unseen_result["success"] is True
assert unseen_result["prediction_count"] == 2

assert any(
    warning["column"] == categorical_feature
    for warning in unseen_result["warnings"]
), "Expected an unseen-category warning."

print("Unseen category test passed!")


# ==========================================
# 7. TEST MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES TEST ==========")

missing_data = df[
    classification_features
].iloc[:3].copy()

missing_data.iloc[0, 0] = float("nan")
missing_data.iloc[1, 1] = float("nan")

missing_result = predict_dataset(
    dataset_id=classification_id,
    new_data=missing_data
)

print("Predictions:", missing_result["predictions"])
print("Validation:", missing_result["input_validation"])

assert missing_result["success"] is True
assert missing_result["prediction_count"] == 3

print("Missing values test passed!")


# ==========================================
# 8. TEST MULTICLASS PREDICTION SERVICE
# ==========================================

print("\n========== MULTICLASS PREDICTION SERVICE TEST ==========")

multiclass_id = "online_retail_multiclass_test"

multiclass_model = load_model_by_dataset_id(
    multiclass_id
)

multiclass_features = (
    multiclass_model["metadata"]["feature_columns"]
)

multiclass_data = retail_df[
    multiclass_features
].iloc[:5].copy()

multiclass_result = predict_dataset(
    dataset_id=multiclass_id,
    new_data=multiclass_data,
    include_probabilities=True
)

print("Model:", multiclass_result["model_name"])
print("Task:", multiclass_result["task_type"])
print("Predictions:", multiclass_result["predictions"])
print("Class labels:", multiclass_result["class_labels"])
print("Warnings:", multiclass_result["warnings"])

assert multiclass_result["success"] is True

assert multiclass_result["task_type"] == "multiclass_classification"

assert multiclass_result["prediction_count"] == 5

assert len(multiclass_result["predictions"]) == 5

assert len(multiclass_result["class_probabilities"]) == 5

assert all(
    len(probabilities) == len(multiclass_result["class_labels"])
    for probabilities in multiclass_result["class_probabilities"]
)

assert multiclass_result["input_validation"]["status"] == "passed"

print("Multiclass prediction service test passed!")


# ==========================================
# FINAL RESULT
# ==========================================

print("\n==========================================")
print("ALL ML PREDICTION SERVICE TESTS PASSED!")
print("==========================================")
