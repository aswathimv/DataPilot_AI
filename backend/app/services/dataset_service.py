
import uuid
import json
from pathlib import Path

from src.data_loader import load_dataset


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory for uploaded datasets
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

# Ensure upload directory exists
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

GENERATED_ARTIFACT_NAMES = {"metadata.json", "eda_report.json"}


def _get_dataset_directory(dataset_id):
    """Validate dataset ID and return its upload directory."""
    if not dataset_id or not all(
        character in "0123456789abcdef"
        for character in dataset_id.lower()
    ):
        raise ValueError("Invalid dataset ID.")

    dataset_directory = UPLOAD_DIR / dataset_id
    if not dataset_directory.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_id}"
        )
    return dataset_directory


def _save_dataset_json(dataset_id, filename, payload):
    """Save a JSON artifact inside a dataset's directory."""
    dataset_directory = _get_dataset_directory(dataset_id)
    target_path = dataset_directory / filename
    with open(target_path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False
        )
    return str(target_path)


def _load_dataset_json(dataset_id, filename, missing_message):
    """Load a previously saved JSON artifact from a dataset's directory."""
    dataset_directory = _get_dataset_directory(dataset_id)
    target_path = dataset_directory / filename
    if not target_path.exists():
        raise FileNotFoundError(missing_message)

    with open(target_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_uploaded_dataset(file_contents, original_filename):
    """
    Save an uploaded dataset and generate a unique dataset ID.
    """

    # Validate file extension
    extension = Path(original_filename).suffix.lower()

    if extension not in [".csv", ".xlsx", ".xls"]:
        raise ValueError(
            "Unsupported file format. Use CSV or Excel."
        )

    # Generate unique dataset ID
    dataset_id = uuid.uuid4().hex

    # Create a dataset-specific directory
    dataset_directory = UPLOAD_DIR / dataset_id
    dataset_directory.mkdir(parents=True, exist_ok=False)

    # Preserve the original filename
    file_path = dataset_directory / Path(original_filename).name

    # Save uploaded file
    file_path.write_bytes(file_contents)

    return {
        "dataset_id": dataset_id,
        "filename": file_path.name,
        "file_path": str(file_path),
        "dataset_directory": str(dataset_directory)
    }


def get_dataset_path(dataset_id):
    """
    Retrieve the uploaded dataset path using its dataset ID.
    """

    dataset_directory = _get_dataset_directory(dataset_id)

    # Find the uploaded dataset file
    files = [
        path for path in dataset_directory.iterdir()
        if path.is_file() and path.name not in GENERATED_ARTIFACT_NAMES
    ]

    if len(files) != 1:
        raise FileNotFoundError(
            "Uploaded dataset file is missing or invalid."
        )

    return files[0]


def load_uploaded_dataset(dataset_id):
    """
    Load an uploaded dataset using its dataset ID.
    """

    file_path = get_dataset_path(dataset_id)

    df = load_dataset(file_path)

    return df


def save_dataset_metadata(dataset_id, metadata):
    """
    Save generated dataset metadata as a JSON file.
    """

    return _save_dataset_json(dataset_id, "metadata.json", metadata)


def get_dataset_metadata(dataset_id):
    """
    Retrieve previously generated dataset metadata.
    """

    return _load_dataset_json(
        dataset_id,
        "metadata.json",
        "Metadata has not been generated for this dataset.",
    )


def save_dataset_eda_report(dataset_id, eda_report):
    """
    Save generated automated EDA report as a JSON file.
    """

    return _save_dataset_json(dataset_id, "eda_report.json", eda_report)


def get_dataset_eda_report(dataset_id):
    """
    Retrieve previously generated automated EDA report.
    """

    return _load_dataset_json(
        dataset_id,
        "eda_report.json",
        "EDA report has not been generated for this dataset.",
    )
