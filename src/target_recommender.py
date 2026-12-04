import json
import re
import pandas as pd

from src.data_inspection import identify_column_roles
from src.llm_service import generate_response

TARGET_NAME_KEYWORDS = (
    "target",
    "label",
    "class",
    "diagnosis",
    "outcome",
    "result",
    "status",
    "churn",
    "fraud",
    "default",
    "survived",
    "disease",
    "cancer",
    "risk",
    "price",
    "salary",
    "revenue",
    "sales",
    "profit",
    "score",
    "rating",
    "y",
)

VALID_TASK_TYPES = {
    "binary_classification",
    "multiclass_classification",
    "regression",
}

VALID_CONFIDENCE_LEVELS = {"high", "medium", "low"}


def _clean_json_response(response_text):
    """Strip optional markdown code fences from an LLM JSON response."""
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _infer_column_role(series, column_name, existing_role=None):
    """Return a consistent column role, handling all pandas numeric/datetime dtypes."""
    if existing_role and existing_role != "Needs Review":
        return existing_role

    if pd.api.types.is_datetime64_any_dtype(series):
        return "Date/Time"

    if pd.api.types.is_bool_dtype(series):
        return "Categorical"

    if pd.api.types.is_numeric_dtype(series):
        if series.nunique(dropna=True) == 2:
            return "Categorical"
        return "Numerical"

    normalized = str(column_name).lower().replace(" ", "_")
    if normalized.endswith(("_id", "id", "_no", "no", "_code", "code", "_number", "number")):
        return "Possible Identifier"

    return "Categorical"


def _evaluate_column_candidate(df, column, role, description=None):
    """Profile a single column deterministically for target suitability."""
    series = df[column]
    total_rows = len(df)
    non_null_series = series.dropna()
    non_null_count = int(len(non_null_series))
    missing_count = int(series.isna().sum())
    missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
    unique_count = int(non_null_series.nunique())
    unique_pct = round((unique_count / non_null_count) * 100, 2) if non_null_count > 0 else 0.0

    profile = {
        "column": str(column),
        "data_type": str(series.dtype),
        "role": role,
        "description": description,
        "non_null_count": non_null_count,
        "missing_count": missing_count,
        "missing_percentage": missing_pct,
        "unique_count": unique_count,
        "unique_percentage": unique_pct,
    }

    # Exclusion checks
    if non_null_count == 0:
        return None, {"column": str(column), "reason": "Column contains only missing values."}

    if unique_count <= 1:
        return None, {"column": str(column), "reason": "Column is constant (only one unique value)."}

    if role == "Possible Identifier":
        return None, {"column": str(column), "reason": "Column looks like a unique identifier."}

    if role == "Date/Time" or pd.api.types.is_datetime64_any_dtype(series):
        return None, {"column": str(column), "reason": "Date/Time columns are not standard supervised targets."}

    is_numeric = pd.api.types.is_numeric_dtype(series)
    is_bool = pd.api.types.is_bool_dtype(series)

    # Exclude high-cardinality text/categorical columns
    if not is_numeric and not is_bool and unique_count > 20 and unique_pct >= 50.0:
        return None, {
            "column": str(column),
            "reason": f"High-cardinality text/categorical column ({unique_count} unique values, {unique_pct}%).",
        }

    warnings = []
    if missing_pct >= 20.0:
        warnings.append(f"High missingness ({missing_pct}% missing values).")
    elif missing_pct > 0:
        warnings.append(f"Contains {missing_count} missing values ({missing_pct}%).")

    if non_null_count < 30:
        warnings.append(f"Small sample size ({non_null_count} non-null rows).")

    # Infer ML task type
    if unique_count == 2:
        task_type = "binary_classification"
    elif not is_numeric:
        if unique_count > 50:
            return None, {
                "column": str(column),
                "reason": f"Too many classes for practical classification ({unique_count} unique values).",
            }
        task_type = "multiclass_classification"
    else:
        numeric_non_null = pd.to_numeric(non_null_series, errors="coerce").dropna()
        is_discrete_int = (
            not numeric_non_null.empty
            and (
                pd.api.types.is_integer_dtype(series)
                or bool((numeric_non_null % 1 == 0).all())
            )
        )
        if is_discrete_int and unique_count <= 20 and unique_pct < 20.0:
            task_type = "multiclass_classification"
        else:
            task_type = "regression"

    # Compute task-specific metrics & class balance checks
    if task_type in {"binary_classification", "multiclass_classification"}:
        value_counts = non_null_series.value_counts(normalize=True)
        class_distribution = {
            str(k): round(float(v) * 100, 2)
            for k, v in value_counts.head(10).items()
        }
        profile["class_distribution_pct"] = class_distribution
        min_class_pct = float(value_counts.min()) * 100
        max_class_pct = float(value_counts.max()) * 100
        if min_class_pct < 10.0 or max_class_pct > 85.0:
            warnings.append(
                f"Class imbalance detected (minority class: {min_class_pct:.1f}%, majority: {max_class_pct:.1f}%)."
            )
    else:
        numeric_series = pd.to_numeric(non_null_series, errors="coerce").dropna()
        profile["statistics"] = {
            "minimum": float(numeric_series.min()),
            "maximum": float(numeric_series.max()),
            "mean": float(numeric_series.mean()),
            "median": float(numeric_series.median()),
            "std_dev": float(numeric_series.std()) if len(numeric_series) > 1 else 0.0,
        }

    # Deterministic heuristic scoring (0.0 - 1.0)
    score = 0.40
    normalized_name = str(column).lower()
    name_tokens = set(re.split(r"[^a-z0-9]+", normalized_name)) - {""}

    exact_token_match = any(
    kw in name_tokens
    for kw in TARGET_NAME_KEYWORDS
    )

    substring_match = any(
        kw in normalized_name
        for kw in TARGET_NAME_KEYWORDS
        if kw != "y"
    )

    if exact_token_match:
        score += 0.30
    elif substring_match:
        score += 0.20

    if task_type == "binary_classification":
        score += 0.15
    elif task_type == "multiclass_classification":
        score += 0.10

    if missing_pct > 0:
        score -= min(0.25, missing_pct / 100.0)

    score = round(max(0.05, min(0.99, score)), 2)

    if score >= 0.75:
        confidence = "high"
    elif score >= 0.50:
        confidence = "medium"
    else:
        confidence = "low"

    reason_parts = [f"Eligible {task_type.replace('_', ' ')} candidate ({unique_count} unique values)."]
    if exact_token_match or substring_match:
        reason_parts.append("Column name matches common prediction target terminology.")
    return {
        "column": str(column),
        "task_type": task_type,
        "confidence": confidence,
        "score": score,
        "reason": " ".join(reason_parts),
        "warnings": warnings,
        "metrics": profile,
    }, None


def _rank_candidates_with_llm(df, candidates, excluded_columns, metadata=None):
    """Ask Gemini to rank and explain pre-validated target candidates."""
    metadata_targets = []
    if isinstance(metadata, dict):
        metadata_targets = metadata.get("possible_target_columns", [])

    all_columns_summary = []
    col_meta = metadata.get("columns", {}) if isinstance(metadata, dict) else {}
    for col in df.columns:
        info = col_meta.get(str(col), {})
        all_columns_summary.append({
            "column": str(col),
            "dtype": str(df[col].dtype),
            "description": info.get("description"),
        })

    prompt = f"""
You are an AI Data Science Copilot recommending candidate target columns for supervised machine learning.

Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns
All dataset columns:
{json.dumps(all_columns_summary, indent=2, default=str)}

Metadata prior target hints (hints only):
{json.dumps(metadata_targets, default=str)}

Pre-validated eligible target candidates (you MUST choose only from these exact column names):
{json.dumps(candidates, indent=2, default=str)}

Excluded columns (do NOT recommend these):
{json.dumps(excluded_columns, indent=2, default=str)}

Rules:
1. Only rank columns present in "Pre-validated eligible target candidates".
2. Both categorical/binary columns (classification) and numerical columns (regression) can be valid targets depending on the dataset domain.
3. Explain clearly why the top candidate(s) make sense as a prediction target given the other features.
4. Keep "task_type" as one of: "binary_classification", "multiclass_classification", "regression".
5. Keep "confidence" as one of: "high", "medium", "low".
6. Return valid JSON only (no markdown outside JSON).

Required JSON structure:
{{
  "recommendations": [
    {{
      "column": "exact_column_name",
      "task_type": "binary_classification|multiclass_classification|regression",
      "confidence": "high|medium|low",
      "score": 0.95,
      "reason": "Concise domain-grounded explanation."
    }}
  ]
}}
"""
    raw_response = generate_response(prompt)
    cleaned = _clean_json_response(raw_response)
    parsed = json.loads(cleaned)

    llm_recs = parsed.get("recommendations")
    if not isinstance(llm_recs, list):
        raise ValueError("LLM response missing 'recommendations' list.")

    candidate_by_name = {c["column"]: c for c in candidates}
    ranked = []
    seen = set()

    for item in llm_recs:
        if not isinstance(item, dict):
            continue
        col_name = item.get("column")
        if col_name not in candidate_by_name or col_name in seen:
            continue

        base = dict(candidate_by_name[col_name])
        seen.add(col_name)

        # task_type = item.get("task_type")
        # if task_type in VALID_TASK_TYPES:
        #     base["task_type"] = task_type
        # Keep the task type determined by Python's data profiling.
        # Gemini is used for ranking and explanations only.
        confidence = str(item.get("confidence", "")).lower()
        if confidence in VALID_CONFIDENCE_LEVELS:
            base["confidence"] = confidence

        raw_score = item.get("score")
        if isinstance(raw_score, (int, float)) and 0.0 <= float(raw_score) <= 1.0:
            base["score"] = round(float(raw_score), 2)

        reason = item.get("reason")
        if isinstance(reason, str) and reason.strip():
            base["reason"] = reason.strip()

        ranked.append(base)

    # Append any eligible candidates omitted by the LLM at the end
    for col_name, base in candidate_by_name.items():
        if col_name not in seen:
            ranked.append(base)

    return ranked


def recommend_target_columns(df, metadata=None, use_llm=True, max_recommendations=5):
    """
    Recommend candidate target columns and ML task types for a dataset.

    Recommendations are suggestions only and require explicit user confirmation
    before model training.
    """
    if df is None or df.empty:
        raise ValueError("Dataset cannot be empty.")

    if max_recommendations < 1:
        raise ValueError("max_recommendations must be at least 1.")

    column_metadata = metadata.get("columns", {}) if isinstance(metadata, dict) else {}
    detected_roles = None if column_metadata else identify_column_roles(df)

    candidates = []
    excluded_columns = []
    columns_list = list(df.columns)

    for column in columns_list:
        col_key = str(column)
        if col_key in column_metadata:
            existing_role = column_metadata[col_key].get("role")
            description = column_metadata[col_key].get("description")
        else:
            existing_role = detected_roles[column]["suggested_role"]
            description = None

        role = _infer_column_role(df[column], column, existing_role=existing_role)

        candidate, exclusion = _evaluate_column_candidate(
            df=df,
            column=column,
            role=role,
            description=description,
        )

        if candidate is not None:
            candidates.append(candidate)
        elif exclusion is not None:
            excluded_columns.append(exclusion)

    # Sort deterministically first
    candidates.sort(key=lambda item: (-item["score"], item["metrics"]["missing_percentage"], item["column"]))

    llm_used = False
    llm_error = None

    if use_llm and candidates:
        try:
            candidates = _rank_candidates_with_llm(
                df=df,
                candidates=candidates,
                excluded_columns=excluded_columns,
                metadata=metadata,
            )
            llm_used = True
        except Exception as exc:
            llm_error = str(exc)

    recommended_targets = candidates[:max_recommendations]

    result = {
        "dataset_overview": {
            "number_of_rows": int(df.shape[0]),
            "number_of_columns": int(df.shape[1]),
            "columns": [str(column) for column in df.columns],
        },
        "recommended_targets": recommended_targets,
        "primary_recommendation": recommended_targets[0] if recommended_targets else None,
        "excluded_columns": excluded_columns,
        "requires_user_confirmation": True,
        "confirmed_target": None,
        "llm_used": llm_used,
    }

    if llm_error is not None:
        result["llm_fallback_reason"] = llm_error

    return result


def confirm_target_column(df, recommendation_report, selected_column, task_type=None):
    """Validate and record the user's explicit target column confirmation."""
    if df is None or df.empty:
        raise ValueError("Dataset cannot be empty.")
    dataset_overview = recommendation_report.get("dataset_overview", {})

    if (
        dataset_overview.get("number_of_rows") != int(df.shape[0])
        or dataset_overview.get("number_of_columns") != int(df.shape[1])
        or dataset_overview.get("columns") != [str(column) for column in df.columns]
    ):
        raise ValueError(
            "Recommendation report does not match the current dataset. "
            "Generate recommendations again."
        )
    if selected_column not in df.columns:
        raise ValueError(f"Selected target column '{selected_column}' does not exist in dataset.")

    excluded_map = {
        item["column"]: item["reason"]
        for item in recommendation_report.get("excluded_columns", [])
    }
    if str(selected_column) in excluded_map and task_type is None:
        raise ValueError(
            f"Column '{selected_column}' was excluded ({excluded_map[str(selected_column)]}). "
            "Provide an explicit task_type to override."
        )

    matched = next(
        (
            rec for rec in recommendation_report.get("recommended_targets", [])
            if rec["column"] == str(selected_column)
        ),
        None,
    )

    if matched is None and task_type is None:
        role = _infer_column_role(df[selected_column], selected_column)
        candidate, _ = _evaluate_column_candidate(df, selected_column, role=role)
        if candidate is not None:
            matched = candidate

    resolved_task_type = task_type or (matched["task_type"] if matched else None)
    if resolved_task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"Invalid or missing task_type '{resolved_task_type}'. "
            f"Choose one of: {sorted(VALID_TASK_TYPES)}"
        )

    return {
        "confirmed_target": str(selected_column),
        "task_type": resolved_task_type,
        "requires_user_confirmation": False,
        "warnings": matched.get("warnings", []) if matched else [],
    }
