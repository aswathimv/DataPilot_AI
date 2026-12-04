import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent / "backend")
)
from app.services.dataset_service import (
    save_dataset_metadata,
    get_dataset_metadata,
    load_uploaded_dataset
)


# Use an existing uploaded dataset ID
dataset_id = "8cc939300d924e41ae5f218629411da6"

# Sample metadata for testing
test_metadata = {
    "dataset_overview": {
        "number_of_rows": 569,
        "number_of_columns": 6
    },
    "columns": {
        "mean_radius": {
            "column_name": "mean_radius",
            "description": "Average radius measurement.",
            "confidence": "high"
        }
    },
    "possible_target_columns": ["diagnosis"]
}


# Test 1: Save metadata
metadata_path = save_dataset_metadata(
    dataset_id,
    test_metadata
)

print("\nMetadata saved:", metadata_path)


# Test 2: Retrieve metadata
retrieved_metadata = get_dataset_metadata(dataset_id)

print("\nRetrieved metadata:")
print(retrieved_metadata)


# Test 3: Ensure original dataset still loads
df = load_uploaded_dataset(dataset_id)

print("\nOriginal dataset still loads:")
print("Shape:", df.shape)


# Test 4: Verify metadata matches
assert retrieved_metadata == test_metadata

print("\nAll dataset metadata service tests passed!")
