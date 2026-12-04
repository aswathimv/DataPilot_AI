import pandas as pd

# Load original dataset
df = pd.read_excel("data/raw/Online Retail.xlsx")

# Remove duplicates
df = df.drop_duplicates().copy()

# Remove rows without target
df = df.dropna(subset=["Country"]).copy()

# Group countries with fewer than 100 records
country_counts = df["Country"].value_counts()

rare_countries = country_counts[
    country_counts < 100
].index

df.loc[
    df["Country"].isin(rare_countries),
    "Country"
] = "Other"

# Limit each class to 300 records
sampled_groups = []

for country, group in df.groupby("Country"):
    sampled_group = group.sample(
        n=min(len(group), 300),
        random_state=42
    )

    sampled_groups.append(sampled_group)

df = pd.concat(
    sampled_groups,
    ignore_index=True
)

# Save separate working dataset
df.to_csv(
    "data/processed/online_retail_multiclass.csv",
    index=False
)

print("\n========== MULTICLASS DATASET ==========")
print("Shape:", df.shape)
print("Number of classes:", df["Country"].nunique())

print("\nClass distribution:")
print(df["Country"].value_counts())

print("\nDataset saved successfully!")