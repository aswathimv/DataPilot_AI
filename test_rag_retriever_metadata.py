
from src.rag_retriever import retrieve_relevant_documents


# TEST 1: Retrieve structured documents
print("\n========== TEST 1: STRUCTURED RETRIEVAL ==========")

result = retrieve_relevant_documents(
    question="Customer age is a numerical column.",
    dataset_id="rag_store_compatibility_test",
    top_k=2,
    similarity_threshold=0.0
)

print("Retrieval status:", result["retrieval_status"])

for item in result["results"]:
    print("\nDocument ID:", item["document_id"])
    print("Document:", item["document"])
    print("Metadata:", item["metadata"])
    print("Distance:", item["distance"])
    print("Similarity:", round(item["similarity"], 4))

assert result["success"] is True
assert result["retrieval_status"] == "success"

# Check that the expected structured document was retrieved
assert any(
    item["document_id"] == "column_customer_age"
    for item in result["results"]
)

# Verify the returned metadata
column_result = next(
    item for item in result["results"]
    if item["document_id"] == "column_customer_age"
)

assert column_result["metadata"]["document_type"] == "column"
assert column_result["metadata"]["column_name"] == "age"
assert column_result["metadata"]["column_role"] == "Numerical"

print("\nStructured retrieval test passed!")


# TEST 2: Empty collection
print("\n========== TEST 2: EMPTY COLLECTION ==========")

empty_result = retrieve_relevant_documents(
    question="What is the average age?",
    dataset_id="empty_collection_test_001"
)

assert empty_result["retrieval_status"] == "empty_collection"
assert empty_result["results"] == []

print("Empty collection test passed!")


# TEST 3: Invalid question type
print("\n========== TEST 3: INVALID QUESTION TYPE ==========")

try:
    retrieve_relevant_documents(
        question=123,
        dataset_id="rag_store_compatibility_test"
    )
except TypeError as error:
    print("Expected error:", error)
else:
    raise AssertionError("Invalid question type was not rejected.")


# TEST 4: Boolean similarity threshold
print("\n========== TEST 4: BOOLEAN THRESHOLD ==========")

try:
    retrieve_relevant_documents(
        question="What is customer age?",
        dataset_id="rag_store_compatibility_test",
        similarity_threshold=True
    )
except TypeError as error:
    print("Expected error:", error)
else:
    raise AssertionError("Boolean threshold was not rejected.")


print("\nAll retrieval metadata tests passed!")
