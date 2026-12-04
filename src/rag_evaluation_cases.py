
import hashlib
import re


def get_column_document_id(column_name):
    """Generate the document ID used for a column's RAG document."""
    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        column_name.lower()
    ).strip("_")

    column_hash = hashlib.sha1(
        column_name.encode("utf-8")
    ).hexdigest()[:8]

    return f"column_{slug}_{column_hash}"


evaluation_cases = [
    {
        "question": "Which features describe tumour size in this dataset?",
        "relevant_ids": [
            get_column_document_id("mean_radius"),
            get_column_document_id("mean_perimeter"),
            get_column_document_id("mean_area"),
        ],
    },
    {
        "question": "What does mean_texture represent?",
        "relevant_ids": [
            get_column_document_id("mean_texture"),
        ],
    },
    {
        "question": "What is the target variable in this dataset?",
        "relevant_ids": [
            "target_recommendations",
            get_column_document_id("diagnosis"),
        ],
    },
    {
        "question": "How many records are present in this dataset?",
        "relevant_ids": [
            "dataset_overview",
        ],
    },
    {
        "question": "Which numerical measurements are available?",
        "relevant_ids": [
            "numerical_summary",
            get_column_document_id("mean_radius"),
            get_column_document_id("mean_texture"),
            get_column_document_id("mean_perimeter"),
            get_column_document_id("mean_area"),
            get_column_document_id("mean_smoothness"),
        ],
    },
]
