
from src.rag_threshold_calibration import calibrate_retrieval_threshold
from src.rag_evaluation_cases import evaluation_cases


DATASET_ID = "cancer_test_001"


def main():

    print("\n========== STARTING RAG CALIBRATION ==========")

    result = calibrate_retrieval_threshold(
        dataset_id=DATASET_ID,
        evaluation_cases=evaluation_cases,
        top_k=10,
        minimum_mean_recall=0.80
    )

    print("\n========== RAG THRESHOLD CALIBRATION ==========")

    if not result.get("success"):
        print("Calibration failed:", result)
        return

    print("Dataset:", result["dataset_id"])
    print("Selected threshold:", result["selected_threshold"])
    print("Top K:", result["top_k"])
    print("Recall requirement met:", result["recall_requirement_met"])
    print("Selection reason:", result["selection_reason"])

    print("\n========== SELECTED METRICS ==========")

    for key, value in result["selected_metrics"].items():
        print(f"{key}: {value}")

    print("\n========== ALL THRESHOLD RESULTS ==========")

    for item in result["threshold_results"]:
        print(item)

    print("\n========== SAVED CONFIGURATION ==========")
    print(result["saved_config"])


if __name__ == "__main__":
    main()
