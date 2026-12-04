from src.data_loader import load_dataset
from src.target_recommender import (
    recommend_target_columns,
    confirm_target_column
)
from src.ml_preprocessing import prepare_ml_data


# Load dataset
df = load_dataset("data/raw/cancer_data.csv")


# Generate target recommendations
recommendation_report = recommend_target_columns(
    df,
    use_llm=False
)


# Confirm target
confirmation = confirm_target_column(
    df=df,
    recommendation_report=recommendation_report,
    selected_column="diagnosis"
)


# Prepare ML data
prepared = prepare_ml_data(
    df=df,
    target_column=confirmation["confirmed_target"],
    task_type=confirmation["task_type"],
    test_size=0.20,
    random_state=42
)


print("\n========== ML PREPROCESSING RESULTS ==========")

print("Target:", prepared["target_column"])
print("Task type:", prepared["task_type"])

print("\nNumerical features:")
print(prepared["numerical_columns"])

print("\nCategorical features:")
print(prepared["categorical_columns"])

print("\nExcluded columns:")
print(prepared["excluded_columns"])

print("\nTraining shape:", prepared["X_train"].shape)
print("Testing shape:", prepared["X_test"].shape)

print("\nTraining target distribution:")
print(prepared["y_train"].value_counts(normalize=True))

print("\nTesting target distribution:")
print(prepared["y_test"].value_counts(normalize=True))


# Verify target separation
assert "diagnosis" not in prepared["X_train"].columns
assert "diagnosis" not in prepared["X_test"].columns

# Verify train-test separation
assert set(prepared["X_train"].index).isdisjoint(
    set(prepared["X_test"].index)
)

# Verify preprocessing has not been fitted using test data
X_train_transformed = prepared["preprocessor"].fit_transform(
    prepared["X_train"]
)

X_test_transformed = prepared["preprocessor"].transform(
    prepared["X_test"]
)

print("\nProcessed training shape:", X_train_transformed.shape)
print("Processed testing shape:", X_test_transformed.shape)

assert X_train_transformed.shape[1] == X_test_transformed.shape[1]

print("\nML preprocessing test passed!")
