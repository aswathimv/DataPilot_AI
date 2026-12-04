
from src.data_loader import load_dataset
from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)

# Load cancer dataset
df = load_dataset("data/raw/cancer_data.csv")

# Generate deterministic target recommendations
recommendation_report = recommend_target_columns(
    df,
    use_llm=False
)

print("\n========== TARGET RECOMMENDATIONS ==========")

for item in recommendation_report["recommended_targets"]:
    print(item["column"], item["task_type"], item["confidence"])

# Confirm the selected target
confirmation = confirm_target_column(
    df=df,
    recommendation_report=recommendation_report,
    selected_column="diagnosis"
)

print("\n========== CONFIRMED TARGET ==========")
print(confirmation)

assert confirmation["confirmed_target"] == "diagnosis"
assert confirmation["task_type"] == "binary_classification"
assert confirmation["requires_user_confirmation"] is False

print("\nTarget confirmation test passed!")
