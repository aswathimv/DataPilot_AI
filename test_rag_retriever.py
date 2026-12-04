
from src.data_loader import load_dataset
from src.dataset_metadata import generate_dataset_metadata
from src.rag_document_loader import generate_dataset_documents
from src.rag_embedding import generate_embeddings
from src.rag_vector_store import store_documents
from src.rag_retriever import retrieve_relevant_documents


# Load dataset
dataset_id = "cancer_test_001"

df = load_dataset("data/raw/cancer_data.csv")


# Generate dataset metadata using Gemini
metadata = generate_dataset_metadata(df)


# Generate enriched structured RAG documents
documents = generate_dataset_documents(df, metadata=metadata)

# Extract document text for embedding generation
document_texts = [
    document["text"]
    for document in documents
]

# Generate embeddings
embeddings = generate_embeddings(document_texts)

# Store documents with their IDs and metadata
store_result = store_documents(
    documents,
    embeddings,
    dataset_id
)

print("\n========== VECTOR STORE RESULTS ==========")
print(store_result)


# Test semantic retrieval
questions = [
    "Which features describe tumour size?",
    "What is the target variable?",
    "How many records are present in the dataset?",
    "What does mean_texture represent?",
    "Which columns contain numerical measurements?"
]


for question in questions:

    print("\n========== USER QUESTION ==========")
    print(question)

    result = retrieve_relevant_documents(
        question=question,
        dataset_id=dataset_id,
        top_k=3,
        similarity_threshold=0.30
    )

    print("\n========== RETRIEVED DOCUMENTS ==========")

    for item in result["results"]:

        print("\nDocument ID:")
        print(item["document_id"])

        print("\nRetrieved Document:")
        print(item["document"])

        print("\nMetadata:")
        print(item["metadata"])

        print("Distance:", item["distance"])
        print("Similarity:", round(item["similarity"], 4))


    # ==========================================
# TEST EMPTY VECTOR COLLECTION
# ==========================================

print("\n========== EMPTY COLLECTION TEST ==========")

empty_dataset_id = "empty_collection_test_001"

empty_result = retrieve_relevant_documents(
    question="What is the average age?",
    dataset_id=empty_dataset_id
)

print(empty_result)

assert empty_result["success"] is True
assert empty_result["retrieval_status"] == "empty_collection"
assert empty_result["results"] == []

print("Empty collection test passed!") 

# ==========================================
# TEST INVALID INPUT PARAMETERS
# ==========================================

print("\n========== INVALID INPUT TESTS ==========")


# Test 1: Empty question
try:
    retrieve_relevant_documents("", "cancer_test_001")
except ValueError:
    print("Empty question test passed!")


# Test 2: Empty dataset ID
try:
    retrieve_relevant_documents("What is the target?", "")
except ValueError:
    print("Empty dataset ID test passed!")


# Test 3: Invalid top_k
try:
    retrieve_relevant_documents(
        "What is the target?",
        "cancer_test_001",
        top_k="three"
    )
except TypeError:
    print("Invalid top_k test passed!")


# Test 4: Invalid similarity threshold
try:
    retrieve_relevant_documents(
        "What is the target?",
        "cancer_test_001",
        similarity_threshold=1.5
    )
except ValueError:
    print("Invalid similarity threshold test passed!")


# ==========================================
# TEST SIMILARITY THRESHOLD FILTERING
# ==========================================

print("\n========== SIMILARITY THRESHOLD TEST ==========")

threshold_result = retrieve_relevant_documents(
    question="What is mean_texture?",
    dataset_id="cancer_test_001",
    top_k=3,
    similarity_threshold=0.99
)

print(threshold_result)

assert threshold_result["success"] is True

assert all(
    item["similarity"] >= 0.99
    for item in threshold_result["results"]
)

if not threshold_result["results"]:
    assert threshold_result["retrieval_status"] == "no_relevant_documents"

print("Similarity threshold filtering test passed!")

# ==========================================
# TEST DATASET ISOLATION
# ==========================================

print("\n========== DATASET ISOLATION TEST ==========")

dataset_a = "isolation_test_a"
dataset_b = "isolation_test_b"

documents_a = [
    "Dataset A contains information about customer salaries."
]

documents_b = [
    "Dataset B contains information about weather temperatures."
]

embeddings_a = generate_embeddings(documents_a)
embeddings_b = generate_embeddings(documents_b)

store_documents(
    documents_a,
    embeddings_a,
    dataset_a
)

store_documents(
    documents_b,
    embeddings_b,
    dataset_b
)

# Query Dataset A
result_a = retrieve_relevant_documents(
    question="What information is available?",
    dataset_id=dataset_a
)

# Query Dataset B
result_b = retrieve_relevant_documents(
    question="What information is available?",
    dataset_id=dataset_b
)

print("\nDataset A results:")
for item in result_a["results"]:
    print(item["document"])

print("\nDataset B results:")
for item in result_b["results"]:
    print(item["document"])


# Verify isolation
assert all(
    "customer salaries" in item["document"]
    for item in result_a["results"]
)

assert all(
    "weather temperatures" in item["document"]
    for item in result_b["results"]
)

assert not any(
    "weather temperatures" in item["document"]
    for item in result_a["results"]
)

assert not any(
    "customer salaries" in item["document"]
    for item in result_b["results"]
)

print("\nDataset isolation test passed!")