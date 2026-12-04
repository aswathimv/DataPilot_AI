from functools import lru_cache
from sentence_transformers import SentenceTransformer


# Lightweight embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the Sentence Transformers model.
    The model runs locally after its first download.
    """
    model = SentenceTransformer(MODEL_NAME)
    return model


def generate_embeddings(documents, model=None):
    """
    Convert text documents into numerical embeddings.
    """

    if not documents:
        raise ValueError("No documents provided for embedding.")

    if model is None:
        model = load_embedding_model()

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings
