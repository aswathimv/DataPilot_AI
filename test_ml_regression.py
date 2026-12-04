
from src.data_loader import load_dataset

from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

from src.ml_preprocessing import prepare_ml_data
from src.ml_model_trainer import train_models
from src.ml_evaluation import evaluate_model
from src.ml_explainability import get_feature_importance
from src.ml_shap_explainer import explain_model
from src.ml_model_saver import save_trained_model

# 1. Load dataset
df = load_dataset("data/raw/cancer_data.csv")


# 2. Recommend and confirm mean_area as target
recommendation_report = recommend_target_columns(
    df,
    use_llm=False
)

confirmation = confirm_target_column(
    df=df,
    recommendation_report=recommendation_report,
    selected_column="mean_area"
)

print("\n========== CONFIRMED REGRESSION TARGET ==========")
print(confirmation)

assert confirmation["task_type"] == "regression"


# 3. Prepare data
prepared_data = prepare_ml_data(
    df=df,
    target_column="mean_area",
    task_type="regression",
    test_size=0.20,
    random_state=42
)

print("\nTraining diagnosis categories:")
print(prepared_data["X_train"]["diagnosis"].unique())

# 4. Train and compare regression models
training_result = train_models(
    prepared_data=prepared_data,
    cv=5,
    random_state=42
)

print("\n========== REGRESSION MODEL COMPARISON ==========")

for item in training_result["comparison_results"]:
    print(item)

print("\nSelected model:", training_result["best_model_name"])
print("CV RMSE:", training_result["best_cv_score"])


# 5. Evaluate selected model
evaluation_result = evaluate_model(
    training_result=training_result,
    prepared_data=prepared_data
)

print("\n========== REGRESSION EVALUATION ==========")
print(evaluation_result["metrics"])

assert evaluation_result["success"] is True


# 6. Feature importance
importance_result = get_feature_importance(
    training_result
)

print("\n========== REGRESSION FEATURE IMPORTANCE ==========")

for item in importance_result["feature_importance"]:
    print(item)

assert importance_result["success"] is True


# 7. SHAP explainability
shap_result = explain_model(
    training_result=training_result,
    prepared_data=prepared_data
)

print("\n========== REGRESSION SHAP ==========")

print("Model:", shap_result["model_name"])
print("Task:", shap_result["task_type"])

print("\nGlobal SHAP importance:")

for item in shap_result["global_feature_importance"]:
    print(item)

print("\nIndividual prediction:")
print(shap_result["individual_explanations"][0])


assert shap_result["success"] is True
assert shap_result["task_type"] == "regression"

print("\nComplete regression pipeline test passed!")

# 8. Save trained regression model
save_result = save_trained_model(
    training_result=training_result,
    prepared_data=prepared_data,
    dataset_id="cancer_regression_test_001",
    evaluation_result=evaluation_result
)

print("\n========== SAVED REGRESSION MODEL ==========")
print(save_result)

assert save_result["success"] is True