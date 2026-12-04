import pandas as pd

from src.ml_workflow import recommend_ml_workflow
from src.ml_workflow import train_ml_workflow_models
from src.ml_workflow import evaluate_ml_workflow_model
from src.ml_workflow import explain_ml_workflow_features
from src.ml_workflow import explain_ml_workflow_shap
from src.ml_workflow import save_ml_workflow_model

df = pd.read_csv("data/raw/cancer_data.csv")

result = recommend_ml_workflow(
    df,
    use_llm=False
)

print("\n========== ML WORKFLOW TARGET RECOMMENDATIONS ==========")
print(result)

from src.ml_workflow import confirm_ml_workflow_target


confirmation = confirm_ml_workflow_target(
    df=df,
    recommendation_report=result,
    selected_column="diagnosis",
    task_type="binary_classification"
)

print("\n========== TARGET CONFIRMATION ==========")
print(confirmation)

from src.ml_workflow import prepare_ml_workflow_data


prepared = prepare_ml_workflow_data(
    df=df,
    confirmation_result=confirmation
)

print("\n========== ML WORKFLOW PREPROCESSING ==========")
print("Success:", prepared["success"])
print("Target:", prepared["target_column"])
print("Task:", prepared["task_type"])
print("Training rows:", prepared["train_rows"])
print("Testing rows:", prepared["test_rows"])
print("Features:", prepared["feature_columns"])
print("Warnings:", prepared["warnings"])

training = train_ml_workflow_models(
    prepared_data=prepared,
    cv=5
)

print("\n========== ML WORKFLOW MODEL TRAINING ==========")
print("Success:", training["success"])
print("Task:", training["task_type"])
print("Best model:", training["best_model_name"])
print("Best CV score:", training["best_cv_score"])
print("Selection metric:", training["selection_metric"])

print("\nModel comparison:")

for model in training["comparison_results"]:
    print(model)

evaluation = evaluate_ml_workflow_model(
    training_result=training,
    prepared_data=prepared
)

print("\n========== ML WORKFLOW MODEL EVALUATION ==========")
print("Success:", evaluation["success"])
print("Model:", evaluation["model_name"])
print("Task:", evaluation["task_type"])
print("Test samples:", evaluation["test_samples"])

print("\nEvaluation metrics:")
for metric, value in evaluation["metrics"].items():
    print(f"{metric}: {value}")

print("\nConfusion Matrix:")
print(evaluation.get("confusion_matrix"))

importance = explain_ml_workflow_features(
    training_result=training,
    top_n=None
)

print("\n========== ML WORKFLOW FEATURE IMPORTANCE ==========")
print("Success:", importance["success"])
print("Model:", importance["model_name"])
print("Method:", importance["importance_method"])

print("\nFeature importance:")
for feature in importance["feature_importance"]:
    print(feature)

shap_result = explain_ml_workflow_shap(
    training_result=training,
    prepared_data=prepared,
    max_background_samples=40,
    max_explain_samples=10
)

print("\n========== ML WORKFLOW SHAP EXPLANATION ==========")
print("Success:", shap_result["success"])
print("Model:", shap_result["model_name"])
print("Task:", shap_result["task_type"])
print("Explainer:", shap_result["explainer"])
print("Explained samples:", shap_result["explained_samples"])

print("\nGlobal feature importance:")
for feature in shap_result["global_feature_importance"]:
    print(feature)

print("\nFirst individual explanation:")
if shap_result["individual_explanations"]:
    print(shap_result["individual_explanations"][0])

save_result = save_ml_workflow_model(
    training_result=training,
    prepared_data=prepared,
    dataset_id="cancer_workflow_test",
    evaluation_result=evaluation
)

print("\n========== ML WORKFLOW MODEL SAVING ==========")
print("Success:", save_result["success"])
print("Dataset ID:", save_result["dataset_id"])
print("Model:", save_result["model_name"])
print("Model path:", save_result["model_path"])
print("Metadata path:", save_result["metadata_path"])