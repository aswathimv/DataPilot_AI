from pathlib import Path

from src.data_loader import load_dataset

from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

from src.ml_preprocessing import prepare_ml_data
from src.ml_model_trainer import train_models
from src.ml_evaluation import evaluate_model
from src.ml_model_saver import save_trained_model, load_trained_model
from src.ml_explainability import get_feature_importance
from src.ml_shap_explainer import explain_model
# -------------------------------------
# 1. Load dataset
# -------------------------------------

df = load_dataset("data/raw/cancer_data.csv")


# -------------------------------------
# 2. Recommend and confirm target
# -------------------------------------

recommendation_report = recommend_target_columns(
    df,
    use_llm=False
)

confirmation = confirm_target_column(
    df=df,
    recommendation_report=recommendation_report,
    selected_column="diagnosis"
)


# -------------------------------------
# 3. Prepare ML data
# -------------------------------------

prepared_data = prepare_ml_data(
    df=df,
    target_column=confirmation["confirmed_target"],
    task_type=confirmation["task_type"],
    test_size=0.20,
    random_state=42
)


# -------------------------------------
# 4. Train and compare models
# -------------------------------------

training_result = train_models(
    prepared_data=prepared_data,
    cv=5,
    random_state=42
)


# -------------------------------------
# 5. Display results
# -------------------------------------

print("\n========== MODEL COMPARISON ==========")

for result in training_result["comparison_results"]:

    print(
        result["model_name"],
        "|",
        result["metric"],
        ":",
        result["mean_cv_score"],
        "| Standard deviation:",
        result["std_cv_score"]
    )


print("\n========== BEST MODEL ==========")

print("Model:", training_result["best_model_name"])

print("Selection Metric:", training_result["selection_metric"])

print("CV Score:", training_result["best_cv_score"])

print("CV Folds:", training_result["cv_folds"])


# -------------------------------------
# 6. Verify model training
# -------------------------------------

assert training_result["success"] is True

assert training_result["best_pipeline"] is not None

assert len(training_result["comparison_results"]) == 3

print("\nML model training test passed!")


# -------------------------------------
# 7. Evaluate selected model on test data
# -------------------------------------

print("\n========== HOLDOUT TEST EVALUATION ==========")

evaluation_result = evaluate_model(
    training_result=training_result,
    prepared_data=prepared_data
)

print("Model:", evaluation_result["model_name"])
print("Task:", evaluation_result["task_type"])
print("Test samples:", evaluation_result["test_samples"])

print("\nMetrics:")

for metric, value in evaluation_result["metrics"].items():
    print(f"{metric}: {value}")


if evaluation_result["task_type"] in {
    "binary_classification",
    "multiclass_classification"
}:

    print("\nConfusion Matrix:")
    print(evaluation_result["confusion_matrix"])

    print("\nClassification Report:")
    print(evaluation_result["classification_report"])


assert evaluation_result["success"] is True
assert evaluation_result["test_samples"] == len(
    prepared_data["y_test"]
)

print("\nML model evaluation test passed!")


# -------------------------------------
# 8. Save and reload trained model
# -------------------------------------

print("\n========== MODEL SAVING ==========")

save_result = save_trained_model(
    training_result=training_result,
    prepared_data=prepared_data,
    dataset_id="cancer_test_001",
    evaluation_result=evaluation_result
)

print(save_result)

assert save_result["success"] is True


# -------------------------------------
# 9. Verify saved model
# -------------------------------------

loaded_result = load_trained_model(
    Path(save_result["model_path"]).parent
)

assert loaded_result["success"] is True

loaded_pipeline = loaded_result["pipeline"]

# Compare predictions before and after saving
original_predictions = training_result["best_pipeline"].predict(
    prepared_data["X_test"]
)

reloaded_predictions = loaded_pipeline.predict(
    prepared_data["X_test"]
)

assert (original_predictions == reloaded_predictions).all()

print("\nModel save and reload test passed!")


# -------------------------------------
# 10. Feature Importance
# -------------------------------------

print("\n========== FEATURE IMPORTANCE ==========")

importance_result = get_feature_importance(
    training_result=training_result
)

print("Model:", importance_result["model_name"])
print("Method:", importance_result["importance_method"])

for item in importance_result["feature_importance"]:

    print(
        item["feature"],
        "| Importance:",
        item["importance"],
        "| Relative Importance:",
        item["relative_importance_pct"], "%"
    )

assert importance_result["success"] is True

assert importance_result["feature_count"] == 5

assert len(importance_result["feature_importance"]) == 5

total_percentage = sum(
    item["relative_importance_pct"]
    for item in importance_result["feature_importance"]
)

assert abs(total_percentage - 100) < 0.1

print("\nFeature importance test passed!")

print("\n========== SHAP EXPLAINABILITY ==========")

shap_result = explain_model(
    training_result=training_result,
    prepared_data=prepared_data
)

print("Model:", shap_result["model_name"])
print("Task:", shap_result["task_type"])

print("\nGlobal SHAP importance:")

for item in shap_result["global_feature_importance"]:
    print(item)

print("\nIndividual prediction:")
print(shap_result["individual_explanations"][0])

assert shap_result["success"] is True
assert len(shap_result["global_feature_importance"]) == 5

print("\nSHAP classification test passed!")