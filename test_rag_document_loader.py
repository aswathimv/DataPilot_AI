
from src.data_loader import load_dataset
from src.rag_document_loader import generate_dataset_documents


# Load sample dataset for testing
df = load_dataset("data/raw/cancer_data.csv")

# Generate documents automatically
documents = generate_dataset_documents(df)

print("\n========== GENERATED RAG DOCUMENTS ==========")

for index, document in enumerate(documents, start=1):
    print(f"\n--- Document {index} ---")
    print(document)

print("\nTotal documents generated:", len(documents))
