import pandas as pd

from src.tool_router import route_tool_request


# Sample dataset
df = pd.DataFrame({
    "Age": [25, 30, 35, 40, 45],
    "Salary": [25000, 30000, 35000, 40000, 45000],
    "Department": ["HR", "IT", "IT", "HR", "Finance"]
})


# Test 1: Numerical analysis
request = {
    "tool_name": "numerical_analysis",
    "parameters": {
        "column": "Salary",
        "operation": "mean"
    }
}

result = route_tool_request(df, request)

print("\n========== NUMERICAL ANALYSIS ==========")
print(result)


# Test 2: Automated insights
request = {
    "tool_name": "automated_insights",
    "parameters": {}
}

result = route_tool_request(df, request)

print("\n========== AUTOMATED INSIGHTS ==========")
print(result)


# Test 3: Invalid column
request = {
    "tool_name": "numerical_analysis",
    "parameters": {
        "column": "InvalidColumn",
        "operation": "mean"
    }
}

result = route_tool_request(df, request)

print("\n========== INVALID COLUMN TEST ==========")
print(result)