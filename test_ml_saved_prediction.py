
from src.data_loader import load_dataset
from src.ml_model_saver import predict_with_saved_model


# -------------------------------------
# 1. Load original dataset
# -------------------------------------

df = load_dataset("data/raw/cancer_data.csv")


# -------------------------------------
# 2. Prepare unseen classification rows
# -------------------------------------

# Use feature columns only.
# Do not include the target column: diagnosis.

feature_columns = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness"
]

new_data = df[feature_columns].iloc[0:5].copy()


# -------------------------------------
# 3. Predict using saved model
# -------------------------------------

print("\n========== SAVED CLASSIFICATION MODEL ==========")

prediction_result = predict_with_saved_model(
    dataset_id="cancer_test_001",
    new_data=new_data,
    include_probabilities=True
)

print("Model:", prediction_result["model_name"])
print("Task:", prediction_result["task_type"])

print("\nPredictions:")
print(prediction_result["predictions"])

print("\nClass probabilities:")
print(prediction_result["class_probabilities"])


# -------------------------------------
# 4. Validate prediction results
# -------------------------------------

assert prediction_result["success"] is True

assert prediction_result["prediction_count"] == 5

assert len(prediction_result["predictions"]) == 5

assert len(prediction_result["class_probabilities"]) == 5

assert all(
    len(probabilities) == len(prediction_result["class_labels"])
    for probabilities in prediction_result["class_probabilities"]
)

print("\nSaved classification prediction test passed!")


# -------------------------------------
# 5. Test saved regression model
# -------------------------------------

print("\n========== SAVED REGRESSION MODEL ==========")

regression_feature_columns = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_smoothness",
    "diagnosis"
]

regression_data = df[regression_feature_columns].iloc[10:15].copy()

regression_data["diagnosis"] = (
    regression_data["diagnosis"].astype(str)
)

print("\nRegression input categories:")
print(regression_data["diagnosis"].unique())

regression_result = predict_with_saved_model(
    dataset_id="cancer_regression_test_001",
    new_data=regression_data,
    include_probabilities=False
)

print("Model:", regression_result["model_name"])
print("Task:", regression_result["task_type"])

print("\nPredicted values:")
print(regression_result["predictions"])


# -------------------------------------
# 6. Validate regression predictions
# -------------------------------------

assert regression_result["success"] is True

assert regression_result["task_type"] == "regression"

assert regression_result["prediction_count"] == 5

assert len(regression_result["predictions"]) == 5

assert "class_probabilities" not in regression_result

print("\nSaved regression prediction test passed!")
# -------------------------------------
# 7. Test saved multiclass model
# -------------------------------------

print("\n========== SAVED MULTICLASS MODEL ==========")

# Load Online Retail dataset
retail_df = load_dataset("data/raw/Online Retail.xlsx")

# Exact feature columns from model metadata
multiclass_feature_columns = [
    "Quantity",
    "UnitPrice",
    "Description"
]

# Prepare 5 rows for prediction
multiclass_data = retail_df[
    multiclass_feature_columns
].iloc[0:5].copy()

# Predict using saved multiclass model
multiclass_result = predict_with_saved_model(
    dataset_id="online_retail_multiclass_test",
    new_data=multiclass_data,
    include_probabilities=True
)

print("Model:", multiclass_result["model_name"])
print("Task:", multiclass_result["task_type"])

print("\nPredictions:")
print(multiclass_result["predictions"])

print("\nClass labels:")
print(multiclass_result["class_labels"])

print("\nClass probabilities:")
print(multiclass_result["class_probabilities"])


# -------------------------------------
# 8. Validate multiclass predictions
# -------------------------------------

assert multiclass_result["success"] is True

assert multiclass_result["task_type"] == "multiclass_classification"

assert multiclass_result["prediction_count"] == 5

assert len(multiclass_result["predictions"]) == 5

assert len(multiclass_result["class_probabilities"]) == 5

assert all(
    len(probabilities) == len(multiclass_result["class_labels"])
    for probabilities in multiclass_result["class_probabilities"]
)

print("\nSaved multiclass prediction test passed!")