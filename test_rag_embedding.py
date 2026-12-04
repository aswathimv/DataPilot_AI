
from src.data_loader import load_dataset
from src.rag_document_loader import generate_dataset_documents
from src.rag_embedding import generate_embeddings, load_embedding_model

# Load dataset
df = load_dataset("data/raw/cancer_data.csv")

# Generate RAG documents
documents = generate_dataset_documents(df)

print("Total documents:", len(documents))

# Load embedding model
print("\nLoading embedding model...")
model = load_embedding_model()

# Generate embeddings
print("\nGenerating embeddings...")
embeddings = generate_embeddings(documents, model)

# Display results
print("\n========== EMBEDDING RESULTS ==========")

print("Number of documents:", len(documents))
print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0][:10])

print("\nEmbedding generation successful!")
