
import inspect

import pandas as pd

from src.data_inspection import identify_column_roles

from src.eda import (
    analyze_datetime_features,
    analyze_correlations,
    analyze_numerical_features,
    analyze_categorical_features,
    generate_eda_insights
)

from src.outlier_detection import (
    detect_outliers_iqr,
    detect_outlier_zscore,
    detect_outliers_isolation_forest,
    generate_outlier_comparison
)


def get_column_summary(df, column):

    if column not in df.columns:
        return {
            "error": f"Column '{column}' does not exist in the dataset."
        }

    column_roles = identify_column_roles(df)
    column_role = column_roles[column]["suggested_role"]

    series = df[column]

    summary = {
        "column": column,
        "data_type": str(series.dtype),
        "column_role": column_role,
        "total_values": int(series.count()),
        "missing_values": int(series.isnull().sum()),
        "unique_values": int(series.nunique())
    }

    if column_role == "Numerical":

        summary.update({
            "mean": float(series.mean()) if series.count() else None,
            "median": float(series.median()) if series.count() else None,
            "minimum": float(series.min()) if series.count() else None,
            "maximum": float(series.max()) if series.count() else None
        })

    else:

        summary["most_frequent_values"] = {
            str(key): int(value)
            for key, value in series.value_counts().head(10).items()
        }

    return summary


def get_numerical_analysis(df, column, operation):

    if column not in df.columns:
        return {
            "error": f"Column '{column}' does not exist."
        }

    column_roles = identify_column_roles(df)
    column_role = column_roles[column]["suggested_role"]

    if column_role != "Numerical":
        return {
            "error": f"Column '{column}' is not identified as numerical."
        }

    series = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if series.empty:
        return {
            "error": "No valid numerical values available."
        }

    operations = {
        "mean": lambda: float(series.mean()),
        "median": lambda: float(series.median()),
        "minimum": lambda: float(series.min()),
        "maximum": lambda: float(series.max()),
        "standard_deviation": lambda: float(series.std()),
        "sum": lambda: float(series.sum()),
        "all": lambda: {
            "mean": float(series.mean()),
            "minimum": float(series.min()),
            "maximum": float(series.max()),
            "count": int(series.count())
        }
    }

    if operation not in operations:
        return {
            "error": f"Unsupported operation: {operation}",
            "available_operations": list(operations.keys())
        }

    return {
        "column": column,
        "operation": operation,
        "result": operations[operation]()
    }


def get_categorical_analysis(df, column, operation):

    if column not in df.columns:
        return {
            "error": f"Column '{column}' does not exist."
        }

    column_roles = identify_column_roles(df)
    column_role = column_roles[column]["suggested_role"]

    if column_role != "Categorical":
        return {
            "error": f"Column '{column}' is not identified as categorical."
        }

    series = df[column].dropna()

    if series.empty:
        return {
            "error": "No valid categorical values available."
        }

    value_counts = series.value_counts()

    operations = {
        "most_frequent": lambda: {
            "category": str(value_counts.index[0]),
            "count": int(value_counts.iloc[0])
        },

        "value_counts": lambda: {
            str(key): int(value)
            for key, value in value_counts.items()
        },

        "percentages": lambda: {
            str(key): round(float(value / len(series) * 100), 2)
            for key, value in value_counts.items()
        },

        "unique_count": lambda: int(series.nunique())
    }

    if operation not in operations:
        return {
            "error": f"Unsupported operation: {operation}",
            "available_operations": list(operations.keys())
        }

    return {
        "column": column,
        "operation": operation,
        "result": operations[operation]()
    }

def get_datetime_analysis(df, column=None):
    try:
        column_roles = identify_column_roles(df)

        datetime_columns = [
            col
            for col, details in column_roles.items()
            if details.get("suggested_role") == "Date/Time"
        ]

        # Also detect columns already stored as datetime.
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                if col not in datetime_columns:
                    datetime_columns.append(col)

        # Dataset-level datetime discovery.
        if column is None or not str(column).strip():

            if not datetime_columns:
                return {
                    "success": True,
                    "datetime_columns": [],
                    "results": {},
                    "message": "No datetime columns were identified in this dataset."
                }

            datetime_report = analyze_datetime_features(
                df,
                column_roles
            )

            return {
                "success": True,
                "datetime_columns": datetime_columns,
                "results": {
                    col: datetime_report.get(col)
                    for col in datetime_columns
                }
            }

        # Individual-column analysis.
        if column not in df.columns:
            return {
                "success": False,
                "error": f"Column '{column}' does not exist in the dataset."
            }

        if column not in datetime_columns:
            return {
                "success": False,
                "error": f"Column '{column}' is not identified as Date/Time."
            }

        datetime_report = analyze_datetime_features(
            df,
            column_roles
        )

        if column not in datetime_report:
            return {
                "success": False,
                "error": "No valid dates available in this column."
            }

        return {
            "success": True,
            "column": column,
            "result": datetime_report[column]
        }

    except Exception as error:
        return {
            "success": False,
            "error": f"Datetime analysis failed: {str(error)}"
        }
def get_statistical_analysis(df, column):

    if column not in df.columns:
        return {
            "error": f"Column '{column}' does not exist."
        }

    column_roles = identify_column_roles(df)
    column_role = column_roles[column]["suggested_role"]

    if column_role != "Numerical":
        return {
            "error": f"Column '{column}' is not identified as Numerical."
        }

    numerical_report = analyze_numerical_features(
        df,
        column_roles
    )

    if column not in numerical_report:
        return {
            "error": "No valid numerical values available."
        }

    return {
        "column": column,
        "result": numerical_report[column]
    }


def get_automated_insights(df):

    column_roles = identify_column_roles(df)

    numerical_report = analyze_numerical_features(
        df,
        column_roles
    )

    categorical_report = analyze_categorical_features(
        df,
        column_roles
    )

    datetime_report = analyze_datetime_features(
        df,
        column_roles
    )

    correlation_matrix = analyze_correlations(
        df,
        column_roles
    )

    # Outlier analysis
    iqr_report = detect_outliers_iqr(df)

    zscore_report = detect_outlier_zscore(df)

    isolation_forest_report = detect_outliers_isolation_forest(
        df,
        column_roles
    )

    outlier_comparison_report = generate_outlier_comparison(
        df,
        iqr_report,
        zscore_report,
        isolation_forest_report
    )

    insights = generate_eda_insights(
        df,
        column_roles,
        numerical_report,
        categorical_report,
        datetime_report,
        correlation_matrix,
        outlier_comparison_report
    )

    return {
        "automated_insights": insights
    }


def get_correlation_analysis(df):

    column_roles = identify_column_roles(df)

    correlation_matrix = analyze_correlations(
        df,
        column_roles
    )

    if correlation_matrix is None:
        return {
            "error": "At least two valid numerical columns are required."
        }

    return {
        "correlation_matrix": correlation_matrix.to_dict()
    }


def execute_analysis_tool(df, tool_name, parameters=None):

    if parameters is None:
        parameters = {}

    if not isinstance(parameters, dict):
        return {
            "success": False,
            "error": "Tool parameters must be a dictionary."
        }

    tools = {
        "column_summary": get_column_summary,
        "numerical_analysis": get_numerical_analysis,
        "categorical_analysis": get_categorical_analysis,
        "datetime_analysis": get_datetime_analysis,
        "correlation_analysis": get_correlation_analysis,
        "statistical_analysis": get_statistical_analysis,
        "automated_insights": get_automated_insights
    }

    if tool_name not in tools:
        return {
            "success": False,
            "error": f"Unknown tool: {tool_name}",
            "available_tools": list(tools.keys())
        }

    function = tools[tool_name]
    signature = inspect.signature(function)

    # Exclude the dataset argument from parameter validation.
    allowed_parameters = {
        name
        for name in signature.parameters
        if name != "df"
    }

    # Reject unexpected parameters.
    invalid_parameters = set(parameters) - allowed_parameters

    if invalid_parameters:
        return {
            "success": False,
            "error": f"Invalid parameters: {sorted(invalid_parameters)}",
            "allowed_parameters": sorted(allowed_parameters)
        }

    # Only parameters without defaults are required.
    required_parameters = [
        name
        for name, parameter in signature.parameters.items()
        if name != "df"
        and parameter.default == inspect.Parameter.empty
    ]

    missing_parameters = [
        name
        for name in required_parameters
        if name not in parameters
        or parameters[name] is None
        or (
            isinstance(parameters[name], str)
            and not parameters[name].strip()
        )
    ]

    # Runtime diagnostics.
    print("\n========== ANALYSIS EXECUTOR DEBUG ==========")
    print("TOOL NAME:", tool_name)
    print("FUNCTION:", function.__name__)
    print("FUNCTION SIGNATURE:", signature)
    print("PARAMETERS RECEIVED:", parameters)
    print("REQUIRED PARAMETERS:", required_parameters)
    print("MISSING PARAMETERS:", missing_parameters)

    if missing_parameters:
        print("EXECUTION BLOCKED: Missing required parameters.")
        print("============================================\n")

        return {
            "success": False,
            "error": f"Missing parameters: {missing_parameters}",
            "required_parameters": required_parameters
        }

    try:
        result = function(
            df,
            **parameters
        )

        print("TOOL RESULT:", result)
        print("========== END ANALYSIS EXECUTOR DEBUG ==========\n")

        return result

    except Exception as error:

        print("TOOL EXECUTION ERROR:", repr(error))
        print("========== END ANALYSIS EXECUTOR DEBUG ==========\n")

        return {
            "success": False,
            "error": str(error)
        }


if __name__ == "__main__":

    from src.data_loader import load_dataset

    dataset_path = input("Enter dataset path: ").strip()
    df = load_dataset(dataset_path)

    print("\nAvailable columns:")
    for column in df.columns:
        print("-", column)

    # Test 1: Dataset-level datetime analysis.
    datetime_result = execute_analysis_tool(
        df,
        "datetime_analysis"
    )

    print("\n========== DATE/TIME ANALYSIS ==========")
    print(datetime_result)

    # Test 2: Column summary.
    selected_column = input(
        "\nEnter the column you want to analyse: "
    ).strip()

    summary = get_column_summary(
        df,
        selected_column
    )

    print("\n========== COLUMN SUMMARY ==========")
    print(summary)

    # Test 3: Numerical analysis.
    selected_operation = input(
        "\nEnter numerical operation (or press Enter to skip): "
    ).strip().lower()

    if selected_operation:

        result = get_numerical_analysis(
            df,
            selected_column,
            selected_operation
        )

        print("\n========== NUMERICAL ANALYSIS ==========")
        print(result)

    # Test 4: Categorical analysis.
    selected_categorical_operation = input(
        "\nEnter categorical operation (or press Enter to skip): "
    ).strip().lower()

    if selected_categorical_operation:

        result = get_categorical_analysis(
            df,
            selected_column,
            selected_categorical_operation
        )

        print("\n========== CATEGORICAL ANALYSIS ==========")
        print(result)

    # Test 5: Correlation analysis.
    correlation_result = get_correlation_analysis(df)

    print("\n========== CORRELATION ANALYSIS ==========")
    print(correlation_result)

    # Test 6: Statistical analysis.
    statistical_result = get_statistical_analysis(
        df,
        selected_column
    )

    print("\n========== STATISTICAL ANALYSIS ==========")
    print(statistical_result)

    # Test 7: Automated insights.
    insights_result = get_automated_insights(df)

    print("\n========== AUTOMATED INSIGHTS ==========")
    print(insights_result)

    # Test 8: Numerical tool dispatcher.
    result = execute_analysis_tool(
        df,
        "numerical_analysis",
        {
            "column": selected_column,
            "operation": "mean"
        }
    )

    print("\n========== NUMERICAL DISPATCHER TEST ==========")
    print(result)

    # Test 9: Categorical dispatcher.
    categorical_result = execute_analysis_tool(
        df,
        "categorical_analysis",
        {
            "column": selected_column,
            "operation": "value_counts"
        }
    )

    print("\n========== CATEGORICAL DISPATCHER TEST ==========")
    print(categorical_result)

    # Test 10: Dataset-level datetime dispatcher.
    datetime_dispatcher_result = execute_analysis_tool(
        df,
        "datetime_analysis",
        {}
    )

    print("\n========== DATETIME DISPATCHER TEST ==========")
    print(datetime_dispatcher_result)

    # Test 11: Correlation dispatcher.
    correlation_dispatcher_result = execute_analysis_tool(
        df,
        "correlation_analysis"
    )

    print("\n========== CORRELATION DISPATCHER TEST ==========")
    print(correlation_dispatcher_result)

    # Test 12: Automated insights dispatcher.
    insights_dispatcher_result = execute_analysis_tool(
        df,
        "automated_insights"
    )

    print("\n========== AUTOMATED INSIGHTS DISPATCHER TEST ==========")
    print(insights_dispatcher_result)

    # Test 13: Invalid parameter.
    invalid_result = execute_analysis_tool(
        df,
        "numerical_analysis",
        {
            "column": selected_column,
            "operation": "mean",
            "invalid_argument": "test"
        }
    )

    print("\n========== INVALID PARAMETER TEST ==========")
    print(invalid_result)

    # Test 14: Missing required parameters.
    missing_result = execute_analysis_tool(
        df,
        "numerical_analysis",
        {}
    )

    print("\n========== MISSING PARAMETER TEST ==========")
    print(missing_result)
