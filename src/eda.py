import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_inspection import identify_column_roles
from src.outlier_detection import (
    detect_outliers_iqr,
    detect_outlier_zscore,
    detect_outliers_isolation_forest,
    generate_outlier_comparison,
)


def make_json_serializable(value):
    """Convert pandas/NumPy objects into JSON-compatible Python values."""

    if isinstance(value, pd.DataFrame):
        return [
            make_json_serializable(record)
            for record in value.to_dict(orient="records")
        ]

    if isinstance(value, pd.Series):
        return [make_json_serializable(item) for item in value.tolist()]

    if isinstance(value, dict):
        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_serializable(item) for item in value]

    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()

    if isinstance(value, np.generic):
        return make_json_serializable(value.item())

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def analyze_numerical_features(df, column_roles):
    print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

    numerical_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Numerical" and column in df.columns
    ]

    numerical_report = {}

    for column in numerical_cols:
        series = pd.to_numeric(df[column], errors="coerce").dropna()

        if series.empty:
            print(f"\nSkipping {column}: no valid numerical values.")
            continue

        q1 = float(series.quantile(0.25))
        q2 = float(series.quantile(0.50))
        q3 = float(series.quantile(0.75))

        if series.nunique() > 1:
            bin_count = min(15, max(5, int(np.sqrt(len(series)))))
            counts, bin_edges = np.histogram(series.to_numpy(), bins=bin_count)
        else:
            single_val = float(series.iloc[0])
            counts = np.array([int(len(series))])
            bin_edges = np.array([single_val, single_val])

        numerical_report[column] = {
            "valid_count": int(series.count()),
            "missing_count": int(df[column].isna().sum()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std_dev": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "Q1": q1,
            "Q2": q2,
            "Q3": q3,
            "IQR": float(q3 - q1),
            "skewness": float(series.skew()) if series.nunique() > 1 else None,
            "kurtosis": float(series.kurtosis()) if series.nunique() > 1 else None,
            "is_constant": bool(series.nunique() == 1),
            "histogram": {
                "counts": [int(c) for c in counts.tolist()],
                "bin_edges": [float(edge) for edge in bin_edges.tolist()],
            },
        }

        print(f"\nColumn: {column}")
        for metric, value in numerical_report[column].items():
            print(f"{metric}: {value}")

    return numerical_report


def analyze_categorical_features(df, column_roles):
    print("\n========== CATEGORICAL FEATURE ANALYSIS ==========")

    categorical_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Categorical" and column in df.columns
    ]

    categorical_report = {}

    for column in categorical_cols:
        series = df[column].dropna()

        if series.empty:
            print(f"\nSkipping {column}: no valid values.")
            continue

        value_counts = series.value_counts()

        categorical_report[column] = {
            "unique_count": int(series.nunique()),
            "missing_count": int(df[column].isna().sum()),
            "most_frequent_value": str(value_counts.index[0]),
            "most_frequent_count": int(value_counts.iloc[0]),
            "least_frequent_value": str(value_counts.index[-1]),
            "least_frequent_count": int(value_counts.iloc[-1]),
            "top_10_values": {
                str(key): int(value)
                for key, value in value_counts.head(10).items()
            },
        }

        print(f"\nColumn: {column}")
        for metric, value in categorical_report[column].items():
            print(f"{metric}: {value}")

    return categorical_report


def plot_categorical_features(df, column_roles):
    print("\n========== CATEGORICAL FEATURE VISUALIZATION ==========")

    categorical_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Categorical" and column in df.columns
    ]

    for column in categorical_cols:
        series = df[column].dropna()

        if series.empty:
            print(f"Skipping {column}: no valid values.")
            continue

        top_values = series.value_counts().head(10)

        plt.figure(figsize=(12, 6))
        sns.barplot(x=top_values.values, y=top_values.index.astype(str))
        plt.title(f"Top 10 Categories - {column}")
        plt.xlabel("Frequency")
        plt.ylabel(column)
        plt.tight_layout()
        plt.show()


def plot_numerical_features(df, column_roles):
    print("\n========== NUMERICAL FEATURE VISUALIZATION ==========")

    numerical_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Numerical" and column in df.columns
    ]

    for column in numerical_cols:
        series = pd.to_numeric(df[column], errors="coerce").dropna()

        if series.empty:
            print(f"Skipping {column}: no valid numerical values.")
            continue

        if series.nunique() <= 1:
            print(f"Skipping {column}: constant values.")
            continue

        plt.figure(figsize=(10, 5))
        sns.histplot(series, bins=30, kde=True)
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(10, 4))
        sns.boxplot(x=series)
        plt.title(f"Box Plot of {column}")
        plt.xlabel(column)
        plt.tight_layout()
        plt.show()


def analyze_correlations(df, column_roles):
    print("\n========== CORRELATION ANALYSIS ==========")

    numerical_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Numerical" and column in df.columns
    ]

    numerical_df = df[numerical_cols].select_dtypes(include="number")
    numerical_df = numerical_df.dropna(axis=1, how="all")
    numerical_df = numerical_df.loc[:, numerical_df.nunique() > 1]

    if numerical_df.shape[1] < 2:
        print("At least two valid numerical columns are required.")
        return None

    correlation_matrix = numerical_df.corr()
    print("\nCorrelation Matrix:")
    print(correlation_matrix)

    return correlation_matrix


def plot_correlation_heatmap(correlation_matrix):
    if correlation_matrix is None:
        print("Heatmap skipped: insufficient numerical columns.")
        return

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def analyze_datetime_features(df, column_roles):
    print("\n========== DATE/TIME FEATURE ANALYSIS ==========")

    datetime_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Date/Time" and column in df.columns
    ]

    datetime_report = {}

    for column in datetime_cols:
        dates = pd.to_datetime(df[column], errors="coerce").dropna()

        if dates.empty:
            print(f"Skipping {column}: no valid dates.")
            continue

        datetime_report[column] = {
            "valid_count": int(dates.count()),
            "missing_count": int(df[column].isna().sum()),
            "minimum_date": str(dates.min()),
            "maximum_date": str(dates.max()),
            "date_range_days": int((dates.max() - dates.min()).days),
            "year_distribution": {
                str(key): int(value)
                for key, value in dates.dt.year.value_counts().sort_index().items()
            },
            "month_distribution": {
                str(key): int(value)
                for key, value in dates.dt.month.value_counts().sort_index().items()
            },
            "weekday_distribution": {
                str(key): int(value)
                for key, value in dates.dt.day_name().value_counts().items()
            },
        }

        print(f"\nColumn: {column}")
        for metric, value in datetime_report[column].items():
            print(f"{metric}: {value}")

    return datetime_report


def plot_datetime_features(df, column_roles):
    print("\n========== DATE/TIME VISUALIZATION ==========")

    datetime_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Date/Time" and column in df.columns
    ]

    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]

    for column in datetime_cols:
        dates = pd.to_datetime(df[column], errors="coerce").dropna()

        if dates.empty:
            print(f"Skipping {column}: no valid dates.")
            continue

        year_counts = dates.dt.year.value_counts().sort_index()
        plt.figure(figsize=(10, 5))
        sns.barplot(x=year_counts.index.astype(str), y=year_counts.values)
        plt.title(f"Records per Year - {column}")
        plt.xlabel("Year")
        plt.ylabel("Number of Records")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        month_counts = dates.dt.month.value_counts().sort_index()
        plt.figure(figsize=(10, 5))
        sns.barplot(x=month_counts.index, y=month_counts.values)
        plt.title(f"Records per Month - {column}")
        plt.xlabel("Month")
        plt.ylabel("Number of Records")
        plt.tight_layout()
        plt.show()

        weekday_counts = (
            dates.dt.day_name().value_counts().reindex(weekday_order, fill_value=0)
        )
        plt.figure(figsize=(10, 5))
        sns.barplot(x=weekday_counts.index, y=weekday_counts.values)
        plt.title(f"Records per Weekday - {column}")
        plt.xlabel("Weekday")
        plt.ylabel("Number of Records")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


def generate_eda_insights(
    df,
    column_roles,
    numerical_report,
    categorical_report,
    datetime_report,
    correlation_matrix,
    outlier_comparison_report,
):
    print("\n========== AUTOMATED EDA INSIGHTS ==========")
    insights = []

    # 1. Missing-value insights
    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        if missing_count > 0:
            percentage = (missing_count / len(df)) * 100 if len(df) else 0

            if percentage < 5:
                severity = "Low"
            elif percentage <= 20:
                severity = "Moderate"
            else:
                severity = "High"

            insights.append(
                f"{column} contains {missing_count} missing values "
                f"({percentage:.2f}%). Missing value severity: {severity}."
            )

    # 2. Data-quality insights
    if df.columns.duplicated().any():
        duplicate_columns = df.columns[df.columns.duplicated()].tolist()
        insights.append(f"Duplicate column names detected: {duplicate_columns}")

    for column in df.columns:
        unique_count = df[column].nunique(dropna=True)

        if unique_count == 0:
            insights.append(f"{column} contains no valid values.")

        if (
            pd.api.types.is_object_dtype(df[column].dtype)
            or pd.api.types.is_string_dtype(df[column].dtype)
            or isinstance(df[column].dtype, pd.CategoricalDtype)
        ):
            empty_count = (
                df[column].astype("string").str.strip().eq("").sum()
            )
            if empty_count > 0:
                insights.append(
                    f"{column} contains {empty_count} empty or whitespace-only values."
                )

        if unique_count == 1:
            insights.append(f"{column} contains only one unique value.")

        column_role = column_roles.get(column, {}).get("suggested_role")
        if column_role == "Categorical":
            unique_percentage = (
                (unique_count / len(df)) * 100 if len(df) else 0
            )
            if unique_percentage >= 80:
                insights.append(
                    f"{column} has high cardinality "
                    f"({unique_percentage:.2f}% unique values)."
                )

    # 3. Numerical insights
    for column, details in numerical_report.items():
        if details["is_constant"]:
            insights.append(f"{column} is a constant column.")

        if details["skewness"] is not None and abs(details["skewness"]) > 1:
            insights.append(
                f"{column} is highly skewed "
                f"(skewness: {details['skewness']:.2f})."
            )

        if details["kurtosis"] is not None and details["kurtosis"] > 3:
            insights.append(
                f"{column} has a heavy-tailed distribution "
                f"(kurtosis: {details['kurtosis']:.2f}). "
                "Extreme values may be present."
            )

        if details["min"] < 0:
            insights.append(f"{column} contains negative values.")

        if details["max"] > 0 and details["min"] < 0:
            insights.append(f"{column} contains both positive and negative values.")

    # 4. Categorical insights
    for column, details in categorical_report.items():
        if details["unique_count"] > 0 and len(df) > 0:
            dominant_percentage = (
                details["most_frequent_count"] / len(df)
            ) * 100

            if dominant_percentage >= 50:
                insights.append(
                    f"{details['most_frequent_value']} dominates {column}, "
                    f"representing {dominant_percentage:.2f}% of records."
                )

    # 5. Correlation insights
    if correlation_matrix is not None:
        columns = correlation_matrix.columns

        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                correlation = correlation_matrix.iloc[i, j]

                if abs(correlation) >= 0.7:
                    direction = "positive" if correlation > 0 else "negative"
                    insights.append(
                        f"{columns[i]} and {columns[j]} have a strong "
                        f"{direction} correlation ({correlation:.2f})."
                    )

    # 6. Outlier insights
    if outlier_comparison_report is not None:
        summary = outlier_comparison_report["summary"]
        total_flagged = summary["unique_flagged_rows"]
        flagged_percentage = summary["flagged_percentage"]

        if total_flagged > 0:
            insights.append(
                f"{total_flagged} records ({flagged_percentage:.2f}%) "
                "were flagged as potential outliers by the combined detection methods."
            )
        else:
            insights.append(
                "No potential outlier records were identified "
                "by the combined detection methods."
            )

    # 7. Date/time insights
    for column, details in datetime_report.items():
        insights.append(
            f"{column} contains dates ranging from "
            f"{details['minimum_date']} to {details['maximum_date']}."
        )

    if not insights:
        insights.append(
            "No significant patterns were detected using the current rules."
        )

    for index, insight in enumerate(insights, start=1):
        print(f"{index}. {insight}")

    return insights


def analyze_missing_values_report(df):
    """Build a structured missing-value summary across the dataset."""
    total_rows = int(len(df))
    total_columns = int(df.shape[1])
    total_cells = total_rows * total_columns
    total_missing = int(df.isna().sum().sum())
    complete_rows = int((~df.isna().any(axis=1)).sum()) if total_rows else 0

    per_column = []
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        percentage = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        if missing_count == 0:
            severity = "None"
        elif percentage < 5:
            severity = "Low"
        elif percentage <= 20:
            severity = "Moderate"
        else:
            severity = "High"

        per_column.append({
            "column": str(column),
            "missing_count": missing_count,
            "missing_percentage": percentage,
            "present_count": total_rows - missing_count,
            "severity": severity,
        })

    per_column.sort(key=lambda item: (-item["missing_count"], item["column"]))

    return {
        "total_cells": total_cells,
        "total_missing_values": total_missing,
        "missing_percentage": round((total_missing / total_cells) * 100, 2) if total_cells else 0.0,
        "columns_with_missing": sum(1 for item in per_column if item["missing_count"] > 0),
        "complete_rows": complete_rows,
        "complete_rows_percentage": round((complete_rows / total_rows) * 100, 2) if total_rows else 0.0,
        "per_column": per_column,
    }


def analyze_duplicates_report(df):
    """Build a structured duplicate-row and duplicate-column summary."""
    total_rows = int(len(df))
    duplicate_rows = int(df.duplicated().sum()) if total_rows else 0
    unique_rows = total_rows - duplicate_rows
    duplicate_columns = [str(col) for col in df.columns[df.columns.duplicated()].tolist()]

    return {
        "total_rows": total_rows,
        "duplicate_rows": duplicate_rows,
        "unique_rows": unique_rows,
        "duplicate_percentage": round((duplicate_rows / total_rows) * 100, 2) if total_rows else 0.0,
        "duplicate_columns": duplicate_columns,
        "has_duplicates": duplicate_rows > 0 or len(duplicate_columns) > 0,
    }


def _summarize_outlier_report(
    comparison_report,
    iqr_report=None,
    zscore_report=None,
    max_sample_rows=50,
):
    """Keep outlier summaries and bounded samples for JSON/UI performance."""
    if comparison_report is None:
        return None

    flagged_df = comparison_report.get("flagged_records")
    all_three_df = comparison_report.get("all_three_outliers")
    details_df = comparison_report.get("comparison_details")

    iqr_by_column = {}
    if isinstance(iqr_report, dict):
        for column, details in iqr_report.items():
            iqr_by_column[str(column)] = {
                key: details[key]
                for key in (
                    "Q1",
                    "Q3",
                    "IQR",
                    "lower_bound",
                    "upper_bound",
                    "outlier_count",
                    "outlier_percentage",
                    "sample_outliers",
                )
                if key in details
            }

    zscore_by_column = {}
    if isinstance(zscore_report, dict):
        for column, details in zscore_report.items():
            zscore_by_column[str(column)] = {
                key: details[key]
                for key in (
                    "mean",
                    "std_dev",
                    "threshold",
                    "outlier_count",
                    "outlier_percentage",
                    "sample_outliers",
                )
                if key in details
            }

    return {
        "summary": comparison_report.get("summary", {}),
        "iqr_by_column": iqr_by_column,
        "zscore_by_column": zscore_by_column,
        "total_flagged_records": int(len(flagged_df)) if flagged_df is not None else 0,
        "total_all_three_outliers": int(len(all_three_df)) if all_three_df is not None else 0,
        "flagged_records": (
            flagged_df.head(max_sample_rows)
            if isinstance(flagged_df, pd.DataFrame)
            else flagged_df
        ),
        "all_three_outliers": (
            all_three_df.head(max_sample_rows)
            if isinstance(all_three_df, pd.DataFrame)
            else all_three_df
        ),
        "comparison_details": (
            details_df.head(max_sample_rows)
            if isinstance(details_df, pd.DataFrame)
            else details_df
        ),
    }


def generate_ai_eda_insights(eda_report):
    """Generate concise AI narrative insights from a compact EDA summary."""
    from src.llm_service import generate_response

    compact_numerical = {
        col: {
            k: v
            for k, v in stats.items()
            if k != "histogram"
        }
        for col, stats in (eda_report.get("numerical_analysis") or {}).items()
    }

    compact_summary = {
        "dataset_overview": eda_report.get("dataset_overview"),
        "missing_value_analysis": {
            key: val
            for key, val in (eda_report.get("missing_value_analysis") or {}).items()
            if key != "per_column"
        },
        "top_missing_columns": [
            item
            for item in (eda_report.get("missing_value_analysis", {}).get("per_column") or [])
            if item.get("missing_count", 0) > 0
        ][:10],
        "duplicate_analysis": eda_report.get("duplicate_analysis"),
        "numerical_analysis": compact_numerical,
        "categorical_analysis": eda_report.get("categorical_analysis"),
        "datetime_analysis": eda_report.get("datetime_analysis"),
        "outlier_summary": (eda_report.get("outlier_analysis") or {}).get("summary"),
        "automated_insights": (eda_report.get("automated_insights") or [])[:15],
    }

    prompt = f"""
You are a senior data scientist summarizing an automated Exploratory Data Analysis (EDA) report.
Use ONLY the numbers and column names present in the JSON summary below. Do not invent values.

EDA Summary:
{json.dumps(compact_summary, indent=2, default=str)}

Return valid JSON only with this exact structure:
{{
  "executive_summary": "2-3 sentence high-level summary of dataset health, distributions, and standout findings.",
  "key_findings": ["concise bullet insight 1", "concise bullet insight 2"],
  "data_quality_warnings": ["warning 1 if any"],
  "recommended_next_steps": ["actionable preprocessing or modeling step 1", "step 2"]
}}
"""

    try:
        raw = generate_response(prompt).strip()
        if raw.startswith("```"):
            lines = raw.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines).strip()

        parsed = json.loads(raw)
        return {
            "status": "available",
            "executive_summary": parsed.get("executive_summary"),
            "key_findings": parsed.get("key_findings") or [],
            "data_quality_warnings": parsed.get("data_quality_warnings") or [],
            "recommended_next_steps": parsed.get("recommended_next_steps") or [],
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "executive_summary": None,
            "key_findings": [],
            "data_quality_warnings": [],
            "recommended_next_steps": [],
        }


def generate_eda_report(
    df,
    column_roles,
    numerical_report,
    categorical_report,
    datetime_report,
    correlation_matrix,
    outlier_comparison_report,
    insights,
    iqr_report=None,
    zscore_report=None,
    missing_value_report=None,
    duplicate_report=None,
):
    """Combine all EDA results into one JSON-compatible report."""

    missing_summary = (
        missing_value_report
        if missing_value_report is not None
        else analyze_missing_values_report(df)
    )
    duplicate_summary = (
        duplicate_report
        if duplicate_report is not None
        else analyze_duplicates_report(df)
    )
    compact_outliers = _summarize_outlier_report(
        outlier_comparison_report,
        iqr_report=iqr_report,
        zscore_report=zscore_report,
    )

    role_counts = {}
    for details in column_roles.values():
        role = details.get("suggested_role", "Needs Review")
        role_counts[role] = role_counts.get(role, 0) + 1

    eda_report = {
        "dataset_overview": {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
            "total_missing_values": missing_summary["total_missing_values"],
            "missing_percentage": missing_summary["missing_percentage"],
            "duplicate_rows": duplicate_summary["duplicate_rows"],
            "duplicate_percentage": duplicate_summary["duplicate_percentage"],
            "role_counts": role_counts,
        },
        "column_roles": column_roles,
        "missing_value_analysis": missing_summary,
        "duplicate_analysis": duplicate_summary,
        "numerical_analysis": numerical_report,
        "categorical_analysis": categorical_report,
        "datetime_analysis": datetime_report,
        "correlation_analysis": (
            correlation_matrix.to_dict()
            if correlation_matrix is not None
            else None
        ),
        "outlier_analysis": compact_outliers,
        "automated_insights": insights,
    }

    eda_report = make_json_serializable(eda_report)
    json.dumps(eda_report)  # Validate JSON serialization.

    print("\nEDA report is JSON serializable.")
    return eda_report


def run_eda_analysis(df, include_ai_insights=False):
    """
    Run the complete EDA workflow on a DataFrame.

    This function does not load a file, prompt for input, or modify the
    supplied DataFrame. Missing-value handling and duplicate removal remain
    separate, explicit user-controlled preprocessing steps.
    """

    if df is None or df.empty:
        raise ValueError("Dataset cannot be empty.")

    print("\n========== STARTING AUTOMATED EDA ==========")

    # 1. Identify column roles.
    column_roles = identify_column_roles(df)

    # 2. Missing-value and duplicate summaries.
    missing_value_report = analyze_missing_values_report(df)
    duplicate_report = analyze_duplicates_report(df)

    # 3. Detect outliers using the three existing methods.
    iqr_report = detect_outliers_iqr(df)
    zscore_report = detect_outlier_zscore(df)
    isolation_forest_report = detect_outliers_isolation_forest(
        df,
        column_roles,
    )

    # 4. Compare outlier detection results.
    comparison_report = generate_outlier_comparison(
        df,
        iqr_report,
        zscore_report,
        isolation_forest_report,
    )

    # 5. Numerical analysis.
    numerical_report = analyze_numerical_features(df, column_roles)

    # 6. Categorical analysis.
    categorical_report = analyze_categorical_features(df, column_roles)

    # 7. Correlation analysis.
    # This function calculates and returns the correlation matrix.
    correlation_matrix = analyze_correlations(df, column_roles)

    # 8. Date/time analysis.
    datetime_report = analyze_datetime_features(df, column_roles)

    # 9. Generate automated insights.
    insights = generate_eda_insights(
        df,
        column_roles,
        numerical_report,
        categorical_report,
        datetime_report,
        correlation_matrix,
        comparison_report,
    )
    if duplicate_report["duplicate_rows"] > 0:
        insights.insert(
            0,
            f"Dataset contains {duplicate_report['duplicate_rows']} duplicate rows "
            f"({duplicate_report['duplicate_percentage']:.2f}% of records).",
        )

    # 10. Generate the structured EDA report.
    eda_report = generate_eda_report(
        df,
        column_roles,
        numerical_report,
        categorical_report,
        datetime_report,
        correlation_matrix,
        comparison_report,
        insights,
        iqr_report=iqr_report,
        zscore_report=zscore_report,
        missing_value_report=missing_value_report,
        duplicate_report=duplicate_report,
    )

    if include_ai_insights:
        eda_report["ai_insights"] = generate_ai_eda_insights(eda_report)

    print("\n========== EDA COMPLETED ==========")
    return eda_report


if __name__ == "__main__":
    from src.data_loader import load_dataset
    from src.data_cleaning import remove_duplicates, handle_missing_values

    # Change this path when testing another dataset.
    # dataset_path = "data/raw/Online Retail.xlsx"
    dataset_path = "data/raw/cancer_data.csv"

    # 1. Load the dataset.
    df = load_dataset(dataset_path)

    # 2. Remove duplicates (explicit test-script preprocessing step).
    deduplicated_df = remove_duplicates(df)

    # 3. Identify roles to offer suitable missing-value strategies.
    column_roles = identify_column_roles(deduplicated_df)

    # 4. Ask the user how to handle missing values.
    user_choices = {}
    custom_values = {}

    for column in deduplicated_df.columns:
        missing_count = deduplicated_df[column].isna().sum()

        if missing_count == 0:
            continue

        print(f"\nColumn: {column}")
        print(f"Missing values: {missing_count}")

        column_role = column_roles[column]["suggested_role"]

        if (
            pd.api.types.is_numeric_dtype(deduplicated_df[column])
            and column_role == "Numerical"
        ):
            strategies = {
                "1": "leave_unchanged",
                "2": "drop_rows",
                "3": "mean",
                "4": "median",
                "5": "mode",
                "6": "constant",
            }
        else:
            strategies = {
                "1": "leave_unchanged",
                "2": "drop_rows",
                "3": "mode",
                "4": "constant",
            }

        print("\nAvailable strategies:")
        for key, value in strategies.items():
            print(f"{key}. {value}")

        choice = input("Choose a strategy: ").strip()
        strategy = strategies.get(choice, "leave_unchanged")
        user_choices[column] = strategy

        if strategy == "constant":
            custom_values[column] = input(
                f"Enter replacement value for {column}: "
            )

    # 5. Apply the selected missing-value strategies.
    cleaned_df = handle_missing_values(
        deduplicated_df,
        user_choices,
        custom_values,
    )

    # 6. Run the same reusable EDA workflow that the API can call later.
    eda_report = run_eda_analysis(cleaned_df)

    print("\n========== STRUCTURED EDA REPORT ==========")
    print("Available report sections:")
    for section in eda_report:
        print("-", section)

    print("\nDataset Overview:")
    print(eda_report["dataset_overview"])

    # 7. Save the report.
    output_directory = Path("data/processed")
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "eda_report.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            eda_report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nEDA report saved successfully at: {output_path}")
