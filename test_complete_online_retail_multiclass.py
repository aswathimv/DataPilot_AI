import pandas as pd

from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

from src.ml_workflow import run_ml_workflow


# 1. Load dataset
df = pd.read_csv(
    "data/processed/online_retail_multiclass.csv"
)

# 2. Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

# 3. Recommend target
recommendation_report = recommend_target_columns(
    df,
    use_llm=False,
    max_recommendations=10
)

# 4. Confirm multiclass target
confirmation = confirm_target_column(
    df,
    recommendation_report,
    selected_column="Country",
    task_type="multiclass_classification"
)

print("\n========== TARGET CONFIRMATION ==========")
print(confirmation)


# 5. Run complete ML workflow
result = run_ml_workflow(
    df=df,
    confirmation_result=confirmation,
    dataset_id="online_retail_multiclass_test",
    test_size=0.20,
    random_state=42,
    max_categories=50,
    cv=5,
    top_n=10,
    generate_shap=True,
    save_model=True
)


# 6. Display results
print("\n========== COMPLETE MULTICLASS WORKFLOW ==========")

print("Success:", result["success"])

print("\nTarget:", result["target_column"])
print("Task:", result["task_type"])

print("\n========== EVALUATION ==========")
print(result["evaluation"])

print("\n========== FEATURE IMPORTANCE ==========")
print(result["feature_importance"])

print("\n========== SHAP ==========")
print(result["shap_explanation"])

print("\n========== MODEL SAVING ==========")
print(result["model_saving"])