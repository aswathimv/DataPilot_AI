
from src.rag_embedding import generate_embeddings


def retrieve_relevant_documents(
    question,
    dataset_id,
    top_k=3,
    similarity_threshold=0.0
):
    """Retrieve relevant documents with IDs and metadata.

    ChromaDB is imported only when retrieval is requested.
    This allows the API to start even if ChromaDB is unavailable.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not dataset_id or not str(dataset_id).strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if (
        not isinstance(similarity_threshold, (int, float))
        or isinstance(similarity_threshold, bool)
    ):
        raise TypeError("similarity_threshold must be a number.")

    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            "similarity_threshold must be between 0 and 1."
        )

    try:
        # Lazy import: ChromaDB is not loaded during API startup.
        from src.rag_vector_store import get_vector_store

        collection = get_vector_store(dataset_id)

        document_count = collection.count()

        if document_count == 0:
            return {
                "success": True,
                "dataset_id": str(dataset_id),
                "question": question,
                "similarity_threshold": similarity_threshold,
                "retrieval_status": "empty_collection",
                "results": []
            }

        question_embedding = generate_embeddings([question])

        query_results = collection.query(
            query_embeddings=question_embedding.tolist(),
            n_results=min(top_k, document_count),
            include=[
                "documents",
                "distances",
                "metadatas"
            ]
        )

        retrieved_documents = []

        for i, document in enumerate(query_results["documents"][0]):

            distance = query_results["distances"][0][i]

            similarity = max(
                0.0,
                min(1.0, 1.0 - distance)
            )

            if similarity >= similarity_threshold:
                retrieved_documents.append({
                    "document_id": query_results["ids"][0][i],
                    "document": document,
                    "metadata": (
                        query_results["metadatas"][0][i] or {}
                    ),
                    "distance": distance,
                    "similarity": similarity
                })

        return {
            "success": True,
            "dataset_id": str(dataset_id),
            "question": question,
            "similarity_threshold": similarity_threshold,
            "retrieval_status": (
                "success"
                if retrieved_documents
                else "no_relevant_documents"
            ),
            "results": retrieved_documents
        }

    except (ImportError, OSError) as error:
        # Keep the AI assistant usable without RAG.
        return {
            "success": False,
            "dataset_id": str(dataset_id),
            "question": question,
            "similarity_threshold": similarity_threshold,
            "retrieval_status": "unavailable",
            "results": [],
            "error": (
                "RAG retrieval is temporarily unavailable: "
                f"{type(error).__name__}: {error}"
            )
        }
