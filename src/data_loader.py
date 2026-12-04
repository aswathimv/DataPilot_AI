
import pandas as pd
from pathlib import Path


def load_dataset(file_path):

    file_path = Path(file_path)

    # Check whether the file exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Identify file extension
    extension = file_path.suffix.lower()

    # Load dataset based on file format
    if extension == ".csv":
        df = pd.read_csv(file_path)

    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            "Unsupported file format. Use CSV or Excel."
        )

    return df


if __name__ == "__main__":

    dataset_path = "data/raw/Online Retail.xlsx"

    df = load_dataset(dataset_path)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst five records:")
    print(df.head())
