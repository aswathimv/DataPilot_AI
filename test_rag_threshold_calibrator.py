
from src.rag_threshold_calibrator import calibrate_retrieval_threshold


DATASET_ID = "cancer_test_001"


# Evaluation questions with their expected relevant document IDs
evaluation_cases = [
    {
        "question": "Which features describe tumour size?",
        "relevant_ids": [
            "column_mean_radius_556dbde1",
            "column_mean_perimeter_0fbfe6dd",
            "column_mean_area_77475d56"
        ]
    },
    {
        "question": "What does mean_texture represent?",
        "relevant_ids": [
            "column_mean_texture_c2be8360"
        ]
    },
    {
        "question": "What is the target variable?",
        "relevant_ids": [
            "target_recommendations",
            "column_diagnosis_fe134dc5"
        ]
    },
    {
        "question": "How many records are present in the dataset?",
        "relevant_ids": [
            "dataset_overview"
        ]
    },
    {
        "question": "Which columns contain numerical measurements?",
        "relevant_ids": [
            "numerical_summary",
            "column_mean_radius_556dbde1",
            "column_mean_texture_c2be8360",
            "column_mean_perimeter_0fbfe6dd",
            "column_mean_area_77475d56",
            "column_mean_smoothness_bf27bd17"
        ]
    }
]


print("\n========== STARTING THRESHOLD CALIBRATION ==========")

result = calibrate_retrieval_threshold(
    dataset_id=DATASET_ID,
    evaluation_cases=evaluation_cases,
    top_k=10,
    minimum_mean_recall=0.80
)


print("\n========== THRESHOLD COMPARISON ==========")

for item in result["threshold_results"]:

    print(
        f"Threshold: {item['threshold']:.2f} | "
        f"Precision: {item['mean_precision']:.4f} | "
        f"Recall: {item['mean_recall']:.4f} | "
        f"F1: {item['mean_f1']:.4f} | "
        f"MRR: {item['mean_mrr']:.4f} | "
        f"Avg Documents: {item['mean_returned_documents']:.2f}"
    )


print("\n========== SELECTED CONFIGURATION ==========")

print("Dataset:", result["dataset_id"])
print("Selected threshold:", result["selected_threshold"])
print("Top K:", result["top_k"])
print("Recall requirement met:", result["recall_requirement_met"])
print("Selection reason:", result["selection_reason"])

print("\nSelected metrics:")
print(result["selected_metrics"])

print("\nSaved configuration:")
print(result["saved_config"])

assert result["success"] is True
assert 0.0 <= result["selected_threshold"] <= 1.0

print("\nThreshold calibration test completed!")
