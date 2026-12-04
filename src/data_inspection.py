import pandas as pd

def inspect_dataset(df):

    print("\n====== Dataset Inspection ======\n")

    #Number of rows and columns
    print("\n Dataset shape:",df.shape)

    #Column names
    print("\n Column names:",df.columns.tolist())

    #Datatypes
    print("\n Datatypes:\n",df.dtypes)

    #Missing values
    print("\n Missing values:\n",df.isnull().sum())

    #Duplicate Rows
    print("\n Duplicate rows:",df.duplicated().sum())

    #Statistical summary
    print("\n Statistical summary:\n",df.describe(include='all'))

    #Numerical columns
    numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
    print("\n Numerical columns:", numerical_cols)  

    #Categorical columns
    categorical_cols = df.select_dtypes(include=['object', 'str', 'category', 'bool']).columns.tolist()
    print("\n Categorical columns:", categorical_cols) 

def is_datetime_column(series):
    """Check whether an object/string column contains date-like values."""

    if series.empty:
        return False

    # Already stored as datetime.
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    # Only inspect text-like columns.
    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    values = series.dropna()

    if values.empty:
        return False

    # Avoid treating arbitrary text as dates.
    try:
        parsed = pd.to_datetime(
            values,
            errors="coerce",
            format="mixed"
        )

        valid_percentage = parsed.notna().mean() * 100

        return valid_percentage >= 80

    except (ValueError, TypeError):
        return False
    
def identify_column_roles(df):

    print("\n========== COLUMN ROLE IDENTIFICATION ==========")

    column_roles = {}

    for column in df.columns:

        unique_count = df[column].nunique()
        total_count = len(df)

        unique_percentage = (
            (unique_count / total_count) * 100
            if total_count > 0 else 0
        )

        dtype = str(df[column].dtype)
        column_name = column.lower().replace(" ", "_")

        identifier_keywords = [
            "id", "code", "number", "no"
        ]

        name_suggests_identifier = column_name.endswith(
            ("_id", "id", "_no", "no",
             "_code", "code", "_number", "number")
        )

        is_highly_unique = unique_percentage >= 90
        is_binary = unique_count == 2

        # Detect dates BEFORE checking uniqueness.
        is_datetime = is_datetime_column(df[column])

        if is_datetime:
            role = "Date/Time"

        elif name_suggests_identifier:
            role = "Possible Identifier"

        elif is_highly_unique and dtype in ["object", "str"]:
            role = "Possible Identifier"

        elif dtype.startswith("datetime"):
            role = "Date/Time"

        elif dtype in ["object", "str", "category", "bool"]:
            role = "Categorical"

        elif dtype in ["int64", "float64"] and is_binary:
            role = "Categorical"

        elif dtype in ["int64", "float64"]:
            role = "Numerical"

        else:
            role = "Needs Review"

        column_roles[column] = {
            "data_type": dtype,
            "unique_count": int(unique_count),
            "unique_percentage": round(unique_percentage, 2),
            "suggested_role": role,
            "status": "Pending user confirmation"
        }

        print(f"\nColumn: {column}")
        print("Data type:", dtype)
        print("Unique values:", unique_count)
        print("Unique percentage:", round(unique_percentage, 2), "%")
        print("Suggested role:", role)

    return column_roles

if __name__ == "__main__":

    from src.data_loader import load_dataset

    dataset_path = "data/raw/Online Retail.xlsx"

    df = load_dataset(dataset_path)

    inspect_dataset(df)