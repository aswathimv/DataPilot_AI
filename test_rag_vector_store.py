
from src.data_loader import load_dataset
from src.dataset_metadata import generate_dataset_metadata
from src.rag_document_loader import generate_dataset_documents
from src.rag_embedding import generate_embeddings
from src.rag_vector_store import (
    store_documents,
    get_collection_info
)


# Load dataset
dataset_id = "cancer_test_001"

df = load_dataset("data/raw/cancer_data.csv")


# Generate AI-powered dataset metadata
metadata = generate_dataset_metadata(df)


# Extract descriptions and column roles
column_descriptions = {
    column: details["description"]
    for column, details in metadata["columns"].items()
}

column_roles = {
    column: details["role"]
    for column, details in metadata["columns"].items()
}


# Generate RAG documents using metadata
documents = generate_dataset_documents(
    df,
    metadata=metadata
)


print("\n========== GENERATED RAG DOCUMENTS ==========")

for document in documents:
    print("\n", document)


# Generate embeddings
embeddings = generate_embeddings(documents)


# Store documents in ChromaDB
result = store_documents(
    documents,
    embeddings,
    dataset_id
)

print("\n========== VECTOR STORE RESULTS ==========")
print(result)


# Check collection information
info = get_collection_info(dataset_id)

print("\n========== COLLECTION INFO ==========")
print(info)


def test_document_replacement():

    dataset_id = "replacement_test_001"

    # First upload: 10 documents
    documents_v1 = [
        f"Old document {i}" for i in range(10)
    ]

    embeddings_v1 = generate_embeddings(documents_v1)

    store_documents(
        documents_v1,
        embeddings_v1,
        dataset_id
    )

    info_v1 = get_collection_info(dataset_id)

    print("\nFirst upload:", info_v1)

    assert info_v1["document_count"] == 10

    # Second upload: only 7 documents
    documents_v2 = [
        f"New document {i}" for i in range(7)
    ]

    embeddings_v2 = generate_embeddings(documents_v2)

    store_documents(
        documents_v2,
        embeddings_v2,
        dataset_id
    )

    info_v2 = get_collection_info(dataset_id)

    print("\nSecond upload:", info_v2)

    assert info_v2["document_count"] == 7

    print("\nDocument replacement test passed!")

if __name__ == "__main__":
    test_document_replacement()