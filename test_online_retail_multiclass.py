import pandas as pd

# Load Online Retail dataset
df = pd.read_excel("data/raw/Online Retail.xlsx")

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing descriptions
df["Description"] = df["Description"].fillna("Unknown")

# Inspect target column
target = "Country"

print("\n========== MULTICLASS TARGET ANALYSIS ==========")

print("Dataset shape:", df.shape)
print("Target:", target)
print("Number of classes:", df[target].nunique())

print("\nCountry distribution:")
print(df[target].value_counts())

print("\nClass distribution percentages:")
print(
    (df[target].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nMissing target values:", df[target].isna().sum())