import math

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_inspection import identify_column_roles


VALID_TASK_TYPES = {
    "binary_classification",
    "multiclass_classification",
    "regression",
}


def prepare_ml_data(
    df,
    target_column,
    task_type,
    test_size=0.20,
    random_state=42,
    max_categories=None,
):
    """
    Prepare features, target, train-test split, and preprocessing.

    The preprocessing transformer is returned unfitted.
    It must be fitted using training data only.
    """

    # -------------------------------------
    # 1. Validate inputs
    # -------------------------------------

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Dataset must be a non-empty DataFrame.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names are not supported.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"Invalid task type. Choose from: {sorted(VALID_TASK_TYPES)}"
        )

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or math.isnan(test_size)
    ):
        raise TypeError("test_size must be a number.")

    if isinstance(test_size, float) and not 0 < test_size < 1:
        raise ValueError("Float test_size must be between 0 and 1.")

    if isinstance(test_size, int) and test_size < 1:
        raise ValueError("Integer test_size must be at least 1.")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an integer.")

    if max_categories is not None and (
        isinstance(max_categories, bool)
        or not isinstance(max_categories, int)
        or max_categories < 2
    ):
        raise ValueError("max_categories must be an integer >= 2 or None.")

    # -------------------------------------
    # 2. Handle missing target values
    # -------------------------------------

    warnings = []

    target_missing = int(df[target_column].isna().sum())
    if target_missing > 0:
        warnings.append(
            f"Removed {target_missing} rows with missing values in target column '{target_column}'."
        )

    working_df = df.dropna(subset=[target_column]).copy()

    if working_df.empty:
        raise ValueError("Target column contains no valid values.")

    y = working_df[target_column].copy()

    if task_type in {
        "binary_classification",
        "multiclass_classification",
    }:
        class_count = int(y.nunique())

        if task_type == "binary_classification" and class_count != 2:
            raise ValueError(
                "Binary classification requires exactly 2 target classes."
            )

        if task_type == "multiclass_classification" and class_count < 2:
            raise ValueError(
                "Multiclass classification requires at least 2 classes."
            )

        value_counts = y.value_counts()
        if value_counts.min() < 2:
            raise ValueError(
                "Each class needs at least 2 samples for stratified splitting."
            )

        min_class_pct = float(value_counts.min() / len(y) * 100)
        if min_class_pct < 10.0:
            warnings.append(
                f"Target class imbalance detected (minority class represents {min_class_pct:.1f}% of rows)."
            )

    else:
        numeric_target = pd.to_numeric(y, errors="coerce")
        invalid_target = y.notna() & numeric_target.isna()

        if invalid_target.any():
            raise ValueError(
                "Regression target must contain numerical values."
            )

        y = numeric_target.astype(float)

    # -------------------------------------
    # 3. Separate features and target
    # -------------------------------------

    X = working_df.drop(columns=[target_column]).copy()

    # -------------------------------------
    # 4. Identify feature roles
    # -------------------------------------

    column_roles = identify_column_roles(X)

    numerical_columns = []
    categorical_columns = []
    excluded_columns = []

    for column in X.columns:
        dtype = X[column].dtype
        suggested_role = column_roles.get(column, {}).get("suggested_role")

        # Exclude likely identifiers
        if suggested_role == "Possible Identifier":
            excluded_columns.append({
                "column": str(column),
                "reason": "Possible identifier.",
            })
            continue

        # Exclude date/time columns in this first ML version
        if (
            suggested_role == "Date/Time"
            or pd.api.types.is_datetime64_any_dtype(dtype)
        ):
            excluded_columns.append({
                "column": str(column),
                "reason": "Date/time feature not yet transformed.",
            })
            continue

        # Respect the detected column role before checking the underlying dtype.
        # This is important for integer-coded categorical features, such as
        # a 0/1 category, which should be one-hot encoded rather than scaled.
        if (
            suggested_role == "Categorical"
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical_columns.append(column)

            unique_count = int(X[column].nunique(dropna=True))
            if unique_count == 0:
                warnings.append(
                    f"Categorical feature '{column}' contains only missing values."
                )
            elif unique_count == 1:
                warnings.append(
                    f"Categorical feature '{column}' is constant (1 unique value)."
                )
            elif unique_count > 50:
                warnings.append(
                    f"Categorical feature '{column}' has high cardinality ({unique_count} unique values)."
                )

        elif pd.api.types.is_numeric_dtype(dtype):
            numerical_columns.append(column)

            unique_count = int(X[column].nunique(dropna=True))
            if unique_count == 0:
                warnings.append(
                    f"Numerical feature '{column}' contains only missing values."
                )
            elif unique_count == 1:
                warnings.append(
                    f"Numerical feature '{column}' is constant (1 unique value)."
                )

        else:
            excluded_columns.append({
                "column": str(column),
                "reason": f"Unsupported data type: {dtype}",
            })

    feature_columns = numerical_columns + categorical_columns

    if not feature_columns:
        raise ValueError(
            "No usable numerical or categorical feature columns found."
        )

    X = X[feature_columns].copy()

    # -------------------------------------
    # 5. Normalize feature data types
    # -------------------------------------

    for column in numerical_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)

    for column in categorical_columns:
        series = X[column]
        X[column] = pd.Series(
            np.where(series.isna(), np.nan, series.astype(str)),
            index=X.index,
            dtype=object,
        )

    # -------------------------------------
    # 6. Prepare preprocessing pipelines
    # -------------------------------------

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="if_binary",
                        max_categories=max_categories,
                    ),
                ),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    # -------------------------------------
    # 7. Validate train-test split
    # -------------------------------------

    sample_count = len(X)

    if isinstance(test_size, float):
        test_count = math.ceil(sample_count * test_size)
    else:
        test_count = test_size

    train_count = sample_count - test_count

    if test_count < 1 or train_count < 1:
        raise ValueError(
            "Insufficient samples for the requested train-test split."
        )

    stratify_target = None

    if task_type in {
        "binary_classification",
        "multiclass_classification",
    }:
        class_count = int(y.nunique())

        if test_count < class_count or train_count < class_count:
            raise ValueError(
                "Train-test split is too small to represent every class."
            )

        stratify_target = y

    # -------------------------------------
    # 8. Split dataset
    # -------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    # -------------------------------------
    # 9. Return prepared data
    # -------------------------------------

    return {
        "success": True,
        "target_column": target_column,
        "task_type": task_type,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "feature_columns": feature_columns,
        "excluded_columns": excluded_columns,
        "target_missing_rows_removed": target_missing,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "warnings": warnings,
    }
