
import pandas as pd
import traceback
from src.data_loader import load_dataset
from src.llm_tool_service import ask_dataset_question


# Sample dataset
df = pd.DataFrame({
    "Age": [25, 30, 35, 40, 45],
    "Salary": [25000, 30000, 35000, 40000, 45000],
    "Department": ["HR", "IT", "IT", "HR", "Finance"]
})


# Questions to test
questions = [
    "What is the average salary?",
    "What is the most frequent department?",
    "How many records are in the dataset?"
]


for question in questions:

    print("\n========== USER QUESTION ==========")
    print(question)

    try:
        result = ask_dataset_question(df, question)

        print("\nSuccess:", result.get("success"))
        print("Tool Called:", result.get("tool_called"))

        print("\n========== TOOL REQUEST ==========")
        print(result.get("tool_request"))

        print("\n========== PYTHON ANALYSIS ==========")
        print(result.get("analysis_result"))

        print("\n========== GEMINI ANSWER ==========")
        print(result.get("answer"))

        if not result.get("success"):
            print("Error:", result.get("error"))

    except Exception:
        traceback.print_exc()

# ==========================================
# TEST 4: RAG + GEMINI METADATA QUESTION
# ==========================================

print("\n========== TEST 4: RAG + GEMINI ==========")

cancer_df = load_dataset("data/raw/cancer_data.csv")

rag_result = ask_dataset_question(
    df=cancer_df,
    question="What does mean_texture represent?",
    dataset_id="cancer_test_001",
    top_k=5
)

print("Success:", rag_result.get("success"))
print("Retrieved Context:")

for item in rag_result.get("retrieved_context", []):
    print(item["document_id"])

print("Answer:", rag_result.get("answer"))

assert rag_result["success"] is True
assert rag_result.get("answer")


# ==========================================
# TEST 5: RAG + PYTHON CALCULATION + GEMINI
# ==========================================

print("\n========== TEST 5: RAG + PYTHON + GEMINI ==========")

combined_result = ask_dataset_question(
    df=cancer_df,
    question="Calculate the mean of mean_radius.",
    dataset_id="cancer_test_001",
    top_k=5
)

print("Success:", combined_result.get("success"))
print("Tool Called:", combined_result.get("tool_called"))
print("Tool Request:", combined_result.get("tool_request"))
print("Analysis Result:", combined_result.get("analysis_result"))
print("Gemini Answer:", combined_result.get("answer"))

assert combined_result["success"] is True
assert combined_result["tool_called"] is True
assert combined_result["analysis_result"]["result"]["result"] is not None
