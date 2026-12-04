
import textwrap
import re
import hashlib

from src.dataset_metadata import generate_dataset_metadata


def generate_dataset_documents(df, metadata=None):

    if df is None or df.empty:
        raise ValueError("Dataset cannot be empty.")

    if metadata is None:
        metadata = generate_dataset_metadata(df)

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")

    if not isinstance(metadata.get("columns"), dict):
        raise ValueError(
            "Metadata must contain a valid columns dictionary."
        )

    documents = []

    column_metadata = metadata["columns"]

    possible_targets = metadata.get(
        "possible_target_columns", []
    )

    def add_document(document_id, text, document_metadata):
        documents.append({
            "id": document_id,
            "text": text,
            "metadata": document_metadata
        })

    # Identify numerical and categorical columns
    numerical_columns = [
        column for column, details in column_metadata.items()
        if details.get("role") == "Numerical"
    ]

    categorical_columns = [
        column for column, details in column_metadata.items()
        if details.get("role") == "Categorical"
    ]

    # 1. Dataset overview
    overview = textwrap.dedent(f"""
        Dataset Overview

        Number of records: {df.shape[0]}
        Number of columns: {df.shape[1]}

        Dataset columns: {', '.join(df.columns.astype(str))}

        Numerical columns: {', '.join(numerical_columns) or 'None'}

        Categorical columns: {', '.join(categorical_columns) or 'None'}

        AI-suggested target candidates:
        {', '.join(map(str, possible_targets)) if possible_targets else 'None suggested'}

        No target variable has been confirmed by the user.
    """).strip()

    add_document(
        "dataset_overview",
        overview,
        {"document_type": "dataset_overview"}
    )

    # 2. Numerical features summary
    numerical_document = textwrap.dedent(f"""
        Numerical Features Summary

        The dataset contains {len(numerical_columns)} numerical columns.

        Numerical feature names:
        {', '.join(numerical_columns) if numerical_columns else 'None'}

        These columns contain numerical measurements suitable
        for statistical analysis and potentially machine learning.
    """).strip()

    add_document(
        "numerical_summary",
        numerical_document,
        {"document_type": "numerical_summary"}
    )

    # 3. Categorical features summary
    categorical_document = textwrap.dedent(f"""
        Categorical Features Summary

        The dataset contains {len(categorical_columns)} categorical columns.

        Categorical feature names:
        {', '.join(categorical_columns) if categorical_columns else 'None'}

        These columns represent categories, labels or discrete values.
    """).strip()

    add_document(
        "categorical_summary",
        categorical_document,
        {"document_type": "categorical_summary"}
    )

    # 4. Target recommendations
    if possible_targets:

        target_document = textwrap.dedent(f"""
            AI Target Variable Recommendations

            The following columns were suggested by AI as
            possible target variable candidates:

            {', '.join(map(str, possible_targets))}

            These are suggestions only.
            The user must confirm the target variable
            before machine learning model training.
        """).strip()

        add_document(
            "target_recommendations",
            target_document,
            {"document_type": "target_recommendations"}
        )

    # 5. Individual column documents
    for column in df.columns:

        column_name = str(column)
        column_info = column_metadata.get(column_name, {})

        lines = [
            f"Column Name: {column_name}",
            f"Description: {column_info.get('description', 'Description unavailable.')}",
            f"Data Type: {column_info.get('data_type')}",
            f"Column Role: {column_info.get('role')}",
            f"Missing Values: {column_info.get('missing_values')}",
            f"Unique Values: {column_info.get('unique_values')}",
        ]

        # Numerical statistics
        if (
            column_info.get("role") == "Numerical"
            and "statistics" in column_info
        ):

            stats = column_info["statistics"]

            lines.extend([
                f"Minimum Value: {stats.get('minimum')}",
                f"Maximum Value: {stats.get('maximum')}",
                f"Mean Value: {stats.get('mean')}",
                f"Median Value: {stats.get('median')}",
            ])

        # Categorical sample values
        elif "sample_values" in column_info:

            lines.append(
                f"Sample Values: {column_info['sample_values']}"
            )

        if column_name in possible_targets:

            lines.append(
                "AI Target Candidate: Suggested, not user-confirmed."
            )

        column_document = "\n".join(lines)

        # Create a stable ID from the column name
        slug = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            column_name
        ).strip("_").lower()

        column_hash = hashlib.sha1(
            column_name.encode("utf-8")
        ).hexdigest()[:8]

        document_id = f"column_{slug}_{column_hash}"

        add_document(
            document_id,
            column_document,
            {
                "document_type": "column",
                "column_name": column_name,
                "column_role": str(column_info.get("role", "Unknown"))
            }
        )

    return documents
