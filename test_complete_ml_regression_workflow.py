from src.data_loader import load_dataset

from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

from src.ml_workflow import run_ml_workflow


# 1. Load dataset
df = load_dataset("data/raw/cancer_data.csv")


# 2. Recommend target columns
recommendation = recommend_target_columns(
    df=df,
    use_llm=False
)


# 3. Confirm regression target
confirmation = confirm_target_column(
    df=df,
    recommendation_report=recommendation,
    selected_column="mean_area",
    task_type="regression"
)


# 4. Run complete regression workflow
result = run_ml_workflow(
    df=df,
    confirmation_result=confirmation,
    dataset_id="cancer_regression_workflow_test",
    generate_shap=True,
    save_model=True
)


# 5. Display results
print("\n========== COMPLETE REGRESSION WORKFLOW ==========")

print("Success:", result["success"])
print("Dataset:", result["dataset_id"])
print("Target:", result["target_column"])
print("Task:", result["task_type"])

print("\nBest model:", result["training"]["best_model_name"])
print("CV score:", result["training"]["best_cv_score"])

print("\nEvaluation metrics:")
print(result["evaluation"]["metrics"])

print("\nFeature importance:")
for item in result["feature_importance"]["feature_importance"]:
    print(item)

print("\nSHAP success:", result["shap_explanation"]["success"])

print("\nModel saved:", result["model_saving"]["success"])