
from src.data_loader import load_dataset
from src.dataset_metadata import generate_dataset_metadata

# Load sample dataset
df = load_dataset("data/raw/cancer_data.csv")

# Generate metadata using Python + Gemini
metadata = generate_dataset_metadata(df)

print("\n========== DATASET OVERVIEW ==========")
print(metadata["dataset_overview"])

print("\n========== COLUMN METADATA ==========")

for column, details in metadata["columns"].items():

    print(f"\nColumn: {column}")
    print("Role:", details["role"])
    print("Description:", details["description"])
    print("Confidence:", details["confidence"])
    print("Missing:", details["missing_values"])
    print("Unique:", details["unique_values"])

print("\n========== POSSIBLE TARGET COLUMNS ==========")
print(metadata["possible_target_columns"])
