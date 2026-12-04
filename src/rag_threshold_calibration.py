
import math

from src.rag_retriever import retrieve_relevant_documents
from src.rag_vector_store import get_vector_store
from src.rag_threshold_config import save_retrieval_config


DEFAULT_CANDIDATE_THRESHOLDS = [
    round(value / 100, 2)
    for value in range(0, 51, 5)
]


def calibrate_retrieval_threshold(
    dataset_id,
    evaluation_cases,
    candidate_thresholds=None,
    top_k=10,
    minimum_mean_recall=0.80
):
    """
    Evaluate candidate similarity thresholds and save
    a dataset-specific retrieval configuration.

    Each evaluation case must contain:
        question: str
        relevant_ids: list[str]
    """

    # --------------------------------------------------
    # 1. Validate input parameters
    # --------------------------------------------------

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not isinstance(evaluation_cases, list) or not evaluation_cases:
        raise ValueError(
            "Evaluation cases must be a non-empty list."
        )

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if (
        not isinstance(minimum_mean_recall, (int, float))
        or isinstance(minimum_mean_recall, bool)
    ):
        raise TypeError(
            "Minimum mean recall must be a number."
        )

    if (
        not math.isfinite(minimum_mean_recall)
        or not 0.0 <= minimum_mean_recall <= 1.0
    ):
        raise ValueError(
            "Minimum mean recall must be between 0 and 1."
        )

    # --------------------------------------------------
    # 2. Validate candidate thresholds
    # --------------------------------------------------

    if candidate_thresholds is None:
        candidate_thresholds = DEFAULT_CANDIDATE_THRESHOLDS

    if (
        not isinstance(candidate_thresholds, list)
        or not candidate_thresholds
    ):
        raise ValueError(
            "Candidate thresholds must be a non-empty list."
        )

    thresholds = []

    for threshold in candidate_thresholds:

        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
        ):
            raise TypeError(
                "Every candidate threshold must be a number."
            )

        if (
            not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "Candidate thresholds must be between 0 and 1."
            )

        thresholds.append(float(threshold))

    thresholds = sorted(set(thresholds))

    # --------------------------------------------------
    # 3. Validate evaluation cases
    # --------------------------------------------------

    validated_cases = []

    for index, case in enumerate(evaluation_cases):

        if not isinstance(case, dict):
            raise TypeError(
                f"Evaluation case {index} must be a dictionary."
            )

        question = case.get("question")
        relevant_ids = case.get("relevant_ids")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Evaluation case {index} has an invalid question."
            )

        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
        ):
            raise ValueError(
                f"Evaluation case {index} must contain "
                "relevant document IDs."
            )

        if any(
            not isinstance(doc_id, str) or not doc_id.strip()
            for doc_id in relevant_ids
        ):
            raise ValueError(
                f"Evaluation case {index} contains "
                "an invalid document ID."
            )

        if len(set(relevant_ids)) != len(relevant_ids):
            raise ValueError(
                f"Evaluation case {index} contains duplicate document IDs."
            )

        validated_cases.append({
            "question": question,
            "relevant_ids": set(relevant_ids)
        })

    # --------------------------------------------------
    # 4. Verify expected documents exist in ChromaDB
    # --------------------------------------------------

    collection = get_vector_store(dataset_id)

    stored_ids = set(collection.get()["ids"])

    expected_ids = {
        doc_id
        for case in validated_cases
        for doc_id in case["relevant_ids"]
    }

    missing_ids = expected_ids - stored_ids

    if missing_ids:
        raise ValueError(
            f"Expected evaluation documents are missing: {missing_ids}"
        )

    # --------------------------------------------------
    # 5. Retrieve documents once per question
    # --------------------------------------------------

    # Apply different thresholds to the same ranked results.
    # This avoids repeating embedding generation and ChromaDB queries.

    base_results = []

    for case in validated_cases:

        result = retrieve_relevant_documents(
            question=case["question"],
            dataset_id=dataset_id,
            top_k=top_k,
            similarity_threshold=0.0
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Retrieval returned an invalid response."
            )

        if not result.get("success"):
            raise RuntimeError(
                "RAG retrieval failed during calibration: "
                f"{result.get('error', 'Unknown retrieval error')}"
            )

        if "results" not in result:
            raise RuntimeError(
                "Retrieval response is missing the results field."
            )

        if not isinstance(result["results"], list):
            raise RuntimeError(
                "Retrieval results must be a list."
            )

        base_results.append({
            "relevant_ids": case["relevant_ids"],
            "documents": result["results"]
        })

    # --------------------------------------------------
    # 6. Evaluate each candidate threshold
    # --------------------------------------------------

    threshold_results = []

    for threshold in thresholds:

        precisions = []
        precisions_at_k = []
        recalls = []
        f1_scores = []
        reciprocal_ranks = []
        returned_counts = []

        for case_result in base_results:

            relevant_ids = case_result["relevant_ids"]

            filtered_documents = [
                item
                for item in case_result["documents"]
                if item["similarity"] >= threshold
            ]

            retrieved_ids = [
                item["document_id"]
                for item in filtered_documents
            ]

            relevant_hits = [
                doc_id
                for doc_id in retrieved_ids
                if doc_id in relevant_ids
            ]

            hit_count = len(relevant_hits)
            returned_count = len(retrieved_ids)

            # Precision among documents actually returned
            precision = (
                hit_count / returned_count
                if returned_count > 0
                else 0.0
            )

            # Traditional Precision@K
            precision_at_k = hit_count / top_k

            # Recall
            recall = hit_count / len(relevant_ids)

            # F1 score
            if precision + recall > 0:
                f1 = (
                    2 * precision * recall
                    / (precision + recall)
                )
            else:
                f1 = 0.0

            # Reciprocal rank
            reciprocal_rank = 0.0

            for rank, doc_id in enumerate(
                retrieved_ids,
                start=1
            ):
                if doc_id in relevant_ids:
                    reciprocal_rank = 1 / rank
                    break

            precisions.append(precision)
            precisions_at_k.append(precision_at_k)
            recalls.append(recall)
            f1_scores.append(f1)
            reciprocal_ranks.append(reciprocal_rank)
            returned_counts.append(returned_count)

        question_count = len(validated_cases)

        threshold_results.append({
            "threshold": threshold,
            "mean_precision": (
                sum(precisions) / question_count
            ),
            "mean_precision_at_k": (
                sum(precisions_at_k) / question_count
            ),
            "mean_recall": (
                sum(recalls) / question_count
            ),
            "mean_f1": (
                sum(f1_scores) / question_count
            ),
            "mean_mrr": (
                sum(reciprocal_ranks) / question_count
            ),
            "mean_returned_documents": (
                sum(returned_counts) / question_count
            )
        })

    # --------------------------------------------------
    # 7. Select the best threshold
    # --------------------------------------------------

    # Prefer thresholds meeting the minimum recall requirement.

    eligible_results = [
        item
        for item in threshold_results
        if item["mean_recall"] >= minimum_mean_recall
    ]

    recall_requirement_met = bool(eligible_results)

    selection_pool = (
        eligible_results
        if eligible_results
        else threshold_results
    )

    # Select highest F1.
    # Break ties using precision, then higher threshold.

    best_result = max(
        selection_pool,
        key=lambda item: (
            item["mean_f1"],
            item["mean_precision"],
            item["threshold"]
        )
    )

    selection_reason = (
        "minimum_recall_requirement_met"
        if recall_requirement_met
        else "no_candidate_met_minimum_recall_best_f1_selected"
    )

    # --------------------------------------------------
    # 8. Save dataset-specific retrieval configuration
    # --------------------------------------------------

    # Keep calibration provisional until evaluation coverage
    # is sufficiently broad.

    saved_config = save_retrieval_config(
        dataset_id=dataset_id,
        similarity_threshold=best_result["threshold"],
        top_k=top_k,
        calibration_status="provisional",
        calibration_method="grid_search_macro_f1",
        metrics={
            "mean_precision": best_result["mean_precision"],
            "mean_precision_at_k": (
                best_result["mean_precision_at_k"]
            ),
            "mean_recall": best_result["mean_recall"],
            "mean_f1": best_result["mean_f1"],
            "mean_mrr": best_result["mean_mrr"],
            "minimum_mean_recall": minimum_mean_recall,
            "evaluation_question_count": len(validated_cases)
        }
    )

    # --------------------------------------------------
    # 9. Return calibration results
    # --------------------------------------------------

    return {
        "success": True,
        "dataset_id": dataset_id,
        "selected_threshold": best_result["threshold"],
        "top_k": top_k,
        "recall_requirement_met": recall_requirement_met,
        "selection_reason": selection_reason,
        "selected_metrics": best_result,
        "threshold_results": threshold_results,
        "saved_config": saved_config
    }
