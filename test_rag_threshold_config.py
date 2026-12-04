
from src.rag_threshold_config import (
    save_retrieval_config,
    load_retrieval_config
)


dataset_id = "cancer_test_001"


# Save the current experimental cancer configuration
saved_config = save_retrieval_config(
    dataset_id=dataset_id,
    similarity_threshold=0.28,
    top_k=10,
    calibration_status="experimental",
    calibration_method="manual_evaluation",
    metrics={
        "mean_precision_at_10": 0.24,
        "mean_recall_at_10": 0.90,
        "mean_reciprocal_rank": 0.84
    }
)

print("\n========== SAVED CONFIGURATION ==========")
print(saved_config)


# Load the configuration
loaded_config = load_retrieval_config(dataset_id)

print("\n========== LOADED CONFIGURATION ==========")
print(loaded_config)


# Verify saved values
assert loaded_config is not None
assert loaded_config["dataset_id"] == dataset_id
assert loaded_config["similarity_threshold"] == 0.28
assert loaded_config["top_k"] == 10
assert loaded_config["calibration_status"] == "experimental"

print("\nDataset-specific configuration test passed!")
