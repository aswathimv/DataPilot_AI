
from src.rag_embedding import generate_embeddings
from src.rag_vector_store import (
    store_documents,
    get_collection_info,
    get_vector_store
)


dataset_id = "rag_store_compatibility_test"


# TEST 1: Original plain-string document format
print("\n========== TEST 1: PLAIN STRING DOCUMENTS ==========")

old_documents = [
    "Customer dataset contains salary information.",
    "Employee dataset contains department information."
]

old_embeddings = generate_embeddings(old_documents)

old_result = store_documents(
    old_documents,
    old_embeddings,
    dataset_id
)

print(old_result)

assert old_result["success"] is True
assert get_collection_info(dataset_id)["document_count"] == 2


# TEST 2: New structured document format
print("\n========== TEST 2: STRUCTURED DOCUMENTS ==========")

new_documents = [
    {
        "id": "dataset_overview",
        "text": "This dataset contains customer information.",
        "metadata": {
            "document_type": "dataset_overview"
        }
    },
    {
        "id": "column_customer_age",
        "text": "Customer age is a numerical column.",
        "metadata": {
            "document_type": "column",
            "column_name": "age",
            "column_role": "Numerical"
        }
    }
]

document_texts = [
    document["text"]
    for document in new_documents
]

new_embeddings = generate_embeddings(document_texts)

new_result = store_documents(
    new_documents,
    new_embeddings,
    dataset_id
)

print(new_result)


# TEST 3: Verify IDs and metadata in ChromaDB
print("\n========== TEST 3: VERIFY STORED METADATA ==========")

collection = get_vector_store(dataset_id)
stored_data = collection.get()

stored_ids = set(stored_data["ids"])
expected_ids = {
    document["id"]
    for document in new_documents
}

assert stored_ids == expected_ids
assert len(stored_data["metadatas"]) == 2
assert all(metadata is not None for metadata in stored_data["metadatas"])

print("Stored IDs:", stored_ids)
print("Stored metadata:", stored_data["metadatas"])


# TEST 4: Verify old documents were replaced
print("\n========== TEST 4: DOCUMENT REPLACEMENT ==========")

info = get_collection_info(dataset_id)

assert info["document_count"] == 2

print(info)
print("\nAll vector store compatibility tests passed!")
