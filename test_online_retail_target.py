import pandas as pd

from src.target_recommender import recommend_target_columns

# Load prepared dataset
df = pd.read_csv(
    "data/processed/online_retail_multiclass.csv"
)

# Recommend target columns
result = recommend_target_columns(
    df,
    use_llm=False,
    max_recommendations=10
)

print("\n========== ONLINE RETAIL TARGET RECOMMENDATIONS ==========")

print(result)