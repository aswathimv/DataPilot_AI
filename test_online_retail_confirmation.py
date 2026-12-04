import pandas as pd

from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

# Load dataset
df = pd.read_csv(
    "data/processed/online_retail_multiclass.csv"
)

# Generate recommendations
recommendation_report = recommend_target_columns(
    df,
    use_llm=False,
    max_recommendations=10
)

# Confirm Country as multiclass target
confirmation = confirm_target_column(
    df,
    recommendation_report,
    selected_column="Country",
    task_type="multiclass_classification"
)

print("\n========== TARGET CONFIRMATION ==========")
print(confirmation)