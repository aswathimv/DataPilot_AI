
from src.data_loader import load_dataset
from src.analysis_tools import execute_analysis_tool
from src.tool_router import route_tool_request

df = load_dataset("data/raw/cancer_data.csv")


# TEST 1: Valid numerical analysis
print("\n========== VALID TOOL TEST ==========")

result = execute_analysis_tool(
    df,
    "numerical_analysis",
    {
        "column": "mean_radius",
        "operation": "mean"
    }
)

print(result)
assert result["success"] is True


# TEST 2: Invalid operation
print("\n========== INVALID OPERATION TEST ==========")

result = execute_analysis_tool(
    df,
    "numerical_analysis",
    {
        "column": "mean_radius",
        "operation": "invalid_operation"
    }
)

print(result)
assert result["success"] is False


# TEST 3: Missing parameters
print("\n========== MISSING PARAMETER TEST ==========")

result = execute_analysis_tool(
    df,
    "numerical_analysis",
    {}

)

print(result)
assert result["success"] is False


# TEST 4: Unexpected parameters
print("\n========== UNEXPECTED PARAMETER TEST ==========")

result = execute_analysis_tool(
    df,
    "numerical_analysis",
    {
        "column": "mean_radius",
        "operation": "mean",
        "invalid_argument": "test"
    }
)

print(result)
assert result["success"] is False


# TEST 5: Invalid parameter type
print("\n========== INVALID PARAMETER TYPE TEST ==========")

result = execute_analysis_tool(
    df,
    "numerical_analysis",
    ["mean_radius"]
)

print(result)
assert result["success"] is False


# TEST 6: Error propagation through tool router
print("\n========== ROUTER ERROR PROPAGATION TEST ==========")

result = route_tool_request(
    df,
    {
        "tool_name": "numerical_analysis",
        "parameters": {
            "column": "mean_radius",
            "operation": "invalid_operation"
        }
    }
)

print(result)
assert result["success"] is False


print("\nAll analysis tool validation tests passed!")
