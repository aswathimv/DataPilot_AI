import json
from unittest.mock import patch

import pandas as pd
import pytest


from src.data_loader import load_dataset
from src.target_recommender import confirm_target_column, recommend_target_columns


def test_deterministic_recommendations_and_exclusions():
    df = pd.DataFrame({
        "customer_id": [f"ID_{i}" for i in range(40)],
        "signup_date": pd.date_range("2024-01-01", periods=40, freq="D"),
        "constant_col": ["same"] * 40,
        "empty_col": [None] * 40,
        "age": [20 + (i % 35) for i in range(40)],
        "monthly_spend": [100.0 + i * 5.5 for i in range(40)],
        "churn": [0, 1] * 20,
    })

    report = recommend_target_columns(df, use_llm=False)

    assert report["requires_user_confirmation"] is True
    assert report["confirmed_target"] is None
    assert report["llm_used"] is False

    excluded_cols = {
        item["column"] for item in report["excluded_columns"]
    }

    assert {
        "customer_id", "signup_date", "constant_col", "empty_col"
    }.issubset(excluded_cols)

    assert report["primary_recommendation"]["column"] == "churn"
    assert report["primary_recommendation"]["task_type"] == "binary_classification"

    confirmed = confirm_target_column(df, report, "churn")

    assert confirmed["confirmed_target"] == "churn"
    assert confirmed["task_type"] == "binary_classification"
    assert confirmed["requires_user_confirmation"] is False

def test_online_retail_dataset_without_llm():
    df = load_dataset("data/raw/Online Retail.xlsx")

    report = recommend_target_columns(df, use_llm=False)

    assert report["requires_user_confirmation"] is True
    assert report["confirmed_target"] is None
    assert report["llm_used"] is False

    excluded_cols = {
        item["column"] for item in report["excluded_columns"]
    }

    assert "InvoiceDate" in excluded_cols
    assert "InvoiceNo" in excluded_cols
    assert "StockCode" in excluded_cols
    assert "CustomerID" in excluded_cols

    print("\n========== ONLINE RETAIL RECOMMENDATIONS ==========")

    for item in report["recommended_targets"]:
        print(
            item["column"],
            "|",
            item["task_type"],
            "|",
            item["confidence"],
            "|",
            item["reason"]
        )

def test_cancer_dataset_without_llm():
    df = load_dataset("data/raw/cancer_data.csv")
    report = recommend_target_columns(df, use_llm=False)

    assert report["primary_recommendation"]["column"] == "diagnosis"
    assert report["primary_recommendation"]["task_type"] == "binary_classification"
    assert report["primary_recommendation"]["confidence"] == "high"


def test_llm_ranking_filters_invalid_columns():
    df = pd.DataFrame({
        "patient_id": [1, 2, 3, 4, 5, 6],
        "feature_a": [1.1, 2.2, 3.3, 4.4, 5.5, 6.6],
        "outcome": [0, 1, 0, 1, 0, 1],
    })

    fake_llm_json = json.dumps({
        "recommendations": [
            {
                "column": "patient_id",  # Excluded ID - must be ignored
                "task_type": "regression",
                "confidence": "high",
                "score": 0.99,
                "reason": "Invalid suggestion",
            },
            {
                "column": "outcome",
                "task_type": "binary_classification",
                "confidence": "high",
                "score": 0.96,
                "reason": "Binary outcome column.",
            },
        ]
    })

    with patch("src.target_recommender.generate_response", return_value=fake_llm_json):
        report = recommend_target_columns(df, use_llm=True)

    assert report["llm_used"] is True
    recommended_cols = [item["column"] for item in report["recommended_targets"]]
    assert "patient_id" not in recommended_cols
    assert report["primary_recommendation"]["column"] == "outcome"
    assert report["primary_recommendation"]["score"] == 0.96


def test_llm_fallback_on_bad_json():
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0],
        "target": [0, 1, 0, 1],
    })

    with patch("src.target_recommender.generate_response", return_value="not valid json"):
        report = recommend_target_columns(df, use_llm=True)

    assert report["llm_used"] is False
    assert "llm_fallback_reason" in report
    assert report["primary_recommendation"]["column"] == "target"

def test_reject_recommendation_report_from_different_dataset():
    
    # Dataset A
    df_a = pd.DataFrame({
        "age": [25, 30, 35, 40],
        "salary": [20000, 30000, 40000, 50000],
        "churn": [0, 1, 0, 1]
    })

    # Dataset B has different column names
    df_b = pd.DataFrame({
        "age": [25, 30, 35, 40],
        "salary": [20000, 30000, 40000, 50000],
        "outcome": [0, 1, 0, 1]
    })

    report = recommend_target_columns(
        df_a,
        use_llm=False
    )

    with pytest.raises(ValueError, match="does not match"):
        confirm_target_column(
            df=df_b,
            recommendation_report=report,
            selected_column="outcome"
        )

    print("Dataset mismatch validation passed!")

if __name__ == "__main__":
    test_deterministic_recommendations_and_exclusions()
    test_online_retail_dataset_without_llm()
    test_cancer_dataset_without_llm()
    test_llm_ranking_filters_invalid_columns()
    test_llm_fallback_on_bad_json()
    test_reject_recommendation_report_from_different_dataset()
    print("All target_recommender tests passed!")

    