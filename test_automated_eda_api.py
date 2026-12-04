import io
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from app.main import app, health_check
from app.routes.dataset import generate_dataset_eda
from app.services.dataset_service import (
    UPLOAD_DIR,
    load_uploaded_dataset,
    save_uploaded_dataset,
)


def run_coro(coro):
    """Step an async coroutine without creating a Windows socketpair event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        return exc.value


def assert_http_error(coro, expected_status):
    try:
        run_coro(coro)
    except HTTPException as exc:
        assert exc.status_code == expected_status, (
            f"Expected status {expected_status}, got {exc.status_code}: {exc.detail}"
        )
        return exc
    raise AssertionError(f"Expected HTTPException({expected_status}) was not raised.")


def main():
    # 1. Verify FastAPI app health and route registration
    assert health_check() == {"status": "healthy"}
    openapi_paths = app.openapi()["paths"]
    assert "/dataset/upload" in openapi_paths and "post" in openapi_paths["/dataset/upload"]
    assert "/dataset/{dataset_id}/metadata" in openapi_paths and "post" in openapi_paths["/dataset/{dataset_id}/metadata"]
    assert "/dataset/{dataset_id}/eda" in openapi_paths and "post" in openapi_paths["/dataset/{dataset_id}/eda"]

    # 2. Invalid dataset ID -> 400
    assert_http_error(generate_dataset_eda("not-a-valid-id"), 400)

    # 3. Missing dataset ID -> 404
    assert_http_error(generate_dataset_eda("00000000000000000000000000000000"), 404)

    # 4. Upload a sample CSV with missing values, duplicates, and outliers
    csv_bytes = (
        "age,salary,department,score\n"
        "25,50000,Engineering,82\n"
        "30,60000,Engineering,85\n"
        "30,60000,Engineering,85\n"
        "35,70000,Sales,78\n"
        "40,,Sales,90\n"
        "28,54000,Marketing,88\n"
        "32,62000,Marketing,84\n"
        "29,58000,Engineering,86\n"
        "45,75000,Sales,91\n"
        "50,500000,Executive,99\n"
    ).encode("utf-8")

    saved = save_uploaded_dataset(csv_bytes, "eda_test_sample.csv")
    dataset_id = saved["dataset_id"]

    mock_ai_payload = json.dumps({
        "executive_summary": "The sample workforce dataset has 10 rows, 1 missing salary value, 1 duplicate row, and 1 extreme salary outlier.",
        "key_findings": ["Salary is strongly skewed by an executive outlier at 500,000."],
        "data_quality_warnings": ["1 duplicate row and 1 missing value in salary require review."],
        "recommended_next_steps": ["Deduplicate rows and impute missing salary before modeling."],
    })

    try:
        # 5. Run Automated EDA with mocked LLM response
        with patch("src.llm_service.generate_response", return_value=mock_ai_payload):
            payload = run_coro(generate_dataset_eda(dataset_id))

        # Validate JSON encoding through FastAPI's jsonable_encoder
        encoded = json.loads(json.dumps(jsonable_encoder(payload)))
        assert encoded["success"] is True
        assert encoded["dataset_id"] == dataset_id
        assert encoded["message"] == "Automated EDA completed successfully."

        report = encoded["report"]
        assert report["dataset_overview"]["total_rows"] == 10
        assert report["dataset_overview"]["total_columns"] == 4
        assert report["dataset_overview"]["duplicate_rows"] == 1
        assert report["missing_value_analysis"]["total_missing_values"] == 1
        assert report["duplicate_analysis"]["duplicate_rows"] == 1
        assert "age" in report["numerical_analysis"]
        assert "histogram" in report["numerical_analysis"]["age"]
        assert len(report["numerical_analysis"]["age"]["histogram"]["counts"]) >= 1
        assert "department" in report["categorical_analysis"]
        assert report["correlation_analysis"] is not None
        assert "summary" in report["outlier_analysis"]
        assert "iqr_by_column" in report["outlier_analysis"]
        assert len(report["automated_insights"]) > 0
        assert report["ai_insights"]["status"] == "available"
        assert report["ai_insights"]["executive_summary"]

        # 6. Ensure original uploaded dataset still loads cleanly even with eda_report.json cached
        df = load_uploaded_dataset(dataset_id)
        assert df.shape == (10, 4)

        # 7. Second call returns cached report without recomputing
        cached_payload = run_coro(generate_dataset_eda(dataset_id))
        assert cached_payload["message"] == "Existing EDA report retrieved."

        # 8. Refresh call gracefully falls back if LLM raises an error
        with patch("src.llm_service.generate_response", side_effect=RuntimeError("LLM offline")):
            refresh_payload = run_coro(generate_dataset_eda(dataset_id, refresh=True))

        assert refresh_payload["message"] == "Automated EDA completed successfully."
        assert refresh_payload["report"]["ai_insights"]["status"] == "unavailable"
        assert len(refresh_payload["report"]["automated_insights"]) > 0

        print("All Automated EDA API tests passed!")
    finally:
        shutil.rmtree(UPLOAD_DIR / dataset_id, ignore_errors=True)


if __name__ == "__main__":
    main()
