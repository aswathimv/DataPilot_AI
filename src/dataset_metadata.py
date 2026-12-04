
import json
import pandas as pd

from src.data_inspection import identify_column_roles
from src.llm_service import generate_response


def generate_dataset_metadata(df):

    if df is None or df.empty:
        raise ValueError("Dataset cannot be empty.")

    detected_roles = identify_column_roles(df)

    metadata = {
        "dataset_overview": {
            "number_of_rows": int(df.shape[0]),
            "number_of_columns": int(df.shape[1])
        },
        "columns": {}
    }

    # Step 1: Collect reliable information using Python
    for column in df.columns:

        series = df[column]

        role = detected_roles[column]["suggested_role"]

        column_info = {
            "column_name": str(column),
            "data_type": str(series.dtype),
            "role": role,
            "missing_values": int(series.isna().sum()),
            "unique_values": int(series.nunique())
        }

        if pd.api.types.is_numeric_dtype(series):

            column_info["statistics"] = {
                "minimum": (
                    float(series.min())
                    if series.notna().any() else None
                ),
                "maximum": (
                    float(series.max())
                    if series.notna().any() else None
                ),
                "mean": (
                    float(series.mean())
                    if series.notna().any() else None
                ),
                "median": (
                    float(series.median())
                    if series.notna().any() else None
                )
            }

        else:

            column_info["sample_values"] = (
                series.dropna()
                .astype(str)
                .unique()[:5]
                .tolist()
            )

        metadata["columns"][str(column)] = column_info

    # Step 2: Ask Gemini to interpret column information
    prompt = f"""
    You are a data science assistant.

    Analyze the following dataset metadata.

    Dataset metadata:
    {json.dumps(metadata, indent=2, default=str)}

    For every column, generate:

    1. A short, meaningful description.
    2. Its likely meaning based on available evidence.
    3. A confidence level: high, medium, or low.

    Also suggest possible target columns if appropriate.

    Rules:
    - Do not invent information.
    - Do not assume a categorical column is a target.
    - If the meaning is unclear, explicitly say so.
    - Base interpretations on column names, data types,
      statistics and sample values.
    - Return valid JSON only.

    Required JSON structure:

    {{
        "column_descriptions": {{
            "column_name": {{
                "description": "description",
                "confidence": "high/medium/low"
            }}
        }},
        "possible_target_columns": []
    }}
    """

    response = generate_response(prompt)

    # Step 3: Parse Gemini response
    try:
        cleaned_response = response.strip()

        # Remove Markdown code fences
        if cleaned_response.startswith("```"):
            lines = cleaned_response.splitlines()

            lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            cleaned_response = "\n".join(lines).strip()

        ai_metadata = json.loads(cleaned_response)

    except json.JSONDecodeError as e:
        raise ValueError(
            f"Gemini returned invalid JSON metadata: {e}"
        ) from e

    # Step 4: Combine Python metadata and Gemini metadata
    for column, details in metadata["columns"].items():

        description = ai_metadata.get(
            "column_descriptions", {}
        ).get(column, {})

        details["description"] = description.get(
            "description", "Description unavailable."
        )

        details["confidence"] = description.get(
            "confidence", "low"
        )

    metadata["possible_target_columns"] = ai_metadata.get(
        "possible_target_columns", []
    )

    return metadata
