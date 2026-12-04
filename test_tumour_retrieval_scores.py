
from src.rag_retriever import retrieve_relevant_documents

result = retrieve_relevant_documents(
    question="Which features describe tumour size?",
    dataset_id="cancer_test_001",
    top_k=10,
    similarity_threshold=0.0
)

print("\n========== TUMOUR FEATURE SIMILARITY SCORES ==========")

for item in result["results"]:
    print(
        item["document_id"],
        round(item["similarity"], 4)
    )
