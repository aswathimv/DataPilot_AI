
from src.analysis_tools import execute_analysis_tool


AVAILABLE_TOOLS = {
    "column_summary": {
        "description": "Get a summary of a dataset column.",
        "parameters": ["column"]
    },
    "numerical_analysis": {
        "description": "Calculate numerical statistics for a numerical column.",
        "parameters": ["column", "operation"]
    },
    "categorical_analysis": {
        "description": "Analyze categorical values, counts and percentages.",
        "parameters": ["column", "operation"]
    },
    "datetime_analysis": {
        "description": (
            "Identify all datetime columns in the dataset, "
            "or analyze a specific datetime column."
        ),
        "parameters": ["column"]
    },
    "correlation_analysis": {
        "description": (
            "Analyze correlations between numerical columns "
            "across the entire dataset."
        ),
        "parameters": []
    },
    "statistical_analysis": {
        "description": (
            "Get detailed statistical information for a numerical column."
        ),
        "parameters": ["column"]
    },
    "automated_insights": {
        "description": "Generate automated insights for the entire dataset.",
        "parameters": []
    }
}


def route_tool_request(df, tool_request):

    print("\n========== TOOL ROUTER DEBUG ==========")

    if not isinstance(tool_request, dict):
        return {
            "success": False,
            "error": "Tool request must be a dictionary."
        }

    tool_name = tool_request.get("tool_name")
    parameters = tool_request.get("parameters", {})

    print("DEBUG TOOL REQUEST:", tool_request)
    print("DEBUG TOOL NAME:", tool_name)
    print("DEBUG PARAMETERS BEFORE:", parameters)

    if tool_name not in AVAILABLE_TOOLS:
        return {
            "success": False,
            "error": f"Unknown tool: {tool_name}",
            "available_tools": list(AVAILABLE_TOOLS.keys())
        }

    if parameters is None:
        parameters = {}

    if not isinstance(parameters, dict):
        return {
            "success": False,
            "error": "Tool parameters must be a dictionary."
        }

    parameters = parameters.copy()

    # Dataset-level tools do not require column arguments.
    if tool_name in [
        "correlation_analysis",
        "automated_insights"
    ]:
        parameters = {}

    # Datetime analysis supports both dataset-level and
    # individual-column requests.
    if tool_name == "datetime_analysis":
        parameters = (
            {"column": parameters["column"]}
            if parameters.get("column")
            else {}
        )

    print("DEBUG PARAMETERS AFTER:", parameters)

    allowed_parameters = set(
        AVAILABLE_TOOLS[tool_name]["parameters"]
    )

    invalid_parameters = set(parameters) - allowed_parameters

    if invalid_parameters:
        return {
            "success": False,
            "error": f"Invalid parameters: {sorted(invalid_parameters)}",
            "allowed_parameters": sorted(allowed_parameters)
        }

    column = parameters.get("column")

    if column is not None and column not in df.columns:
        return {
            "success": False,
            "error": f"Column '{column}' does not exist.",
            "available_columns": df.columns.tolist()
        }

    print("DEBUG EXECUTING TOOL:", tool_name)
    print("DEBUG FINAL PARAMETERS:", parameters)

    result = execute_analysis_tool(
        df,
        tool_name,
        parameters
    )

    # Normalize the result contract.
    if not isinstance(result, dict):
        result = {
            "success": False,
            "error": "Analysis tool returned an invalid result."
        }
    else:
        result = result.copy()

        if "success" not in result:
            result["success"] = "error" not in result

    print("DEBUG TOOL RESULT:", result)
    print("========== END TOOL ROUTER DEBUG ==========\n")

    return result
