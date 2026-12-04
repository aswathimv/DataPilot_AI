
from pathlib import Path
import hashlib
import chromadb

DB_PATH = Path("data/chroma_db")


def get_collection_name(dataset_id):
    if not dataset_id or not str(dataset_id).strip():
        raise ValueError("Dataset ID cannot be empty.")

    dataset_hash = hashlib.sha256(
        str(dataset_id).encode("utf-8")
    ).hexdigest()[:16]

    return f"dataset_{dataset_hash}"


def get_vector_store(dataset_id):
    DB_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection_name = get_collection_name(dataset_id)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "dataset_id": str(dataset_id)
        }
    )

    # Validate collection metadata
    if collection.metadata.get("dataset_id") != str(dataset_id):
        raise ValueError(
            "Vector collection dataset ID does not match."
        )

    if collection.metadata.get("hnsw:space") != "cosine":
        raise ValueError(
            "Vector collection must use cosine distance."
        )

    return collection


def store_documents(documents, embeddings, dataset_id):

    if not documents:
        raise ValueError("No documents provided.")

    if len(documents) != len(embeddings):
        raise ValueError(
            "Documents and embeddings count must match."
        )

    document_ids = []
    document_texts = []
    document_metadatas = []

    structured_documents = isinstance(documents[0], dict)

    for index, document in enumerate(documents):

        if structured_documents:

            if not isinstance(document, dict):
                raise TypeError(
                    "All documents must use the same format."
                )

            required_fields = {"id", "text", "metadata"}

            if not required_fields.issubset(document):
                raise ValueError(
                    "Each structured document must contain "
                    "id, text, and metadata."
                )

            document_id = document["id"]
            document_text = document["text"]
            document_metadata = document["metadata"]

            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("Document ID must be a non-empty string.")

            if not isinstance(document_text, str) or not document_text.strip():
                raise ValueError("Document text must be a non-empty string.")

            if not isinstance(document_metadata, dict):
                raise TypeError("Document metadata must be a dictionary.")

            if not all(
                isinstance(value, (str, int, float, bool))
                for value in document_metadata.values()
            ):
                raise TypeError(
                    "Metadata values must be strings, integers, floats, or booleans."
                )

            document_ids.append(document_id)
            document_texts.append(document_text)
            document_metadatas.append(document_metadata)

        else:

            if not isinstance(document, str):
                raise TypeError(
                    "All documents must use the same format."
                )

            document_ids.append(f"document_{index}")
            document_texts.append(document)

    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Document IDs must be unique.")

    collection = get_vector_store(dataset_id)

    if structured_documents:
        collection.upsert(
            ids=document_ids,
            documents=document_texts,
            embeddings=embeddings.tolist(),
            metadatas=document_metadatas
        )
    else:
        collection.upsert(
            ids=document_ids,
            documents=document_texts,
            embeddings=embeddings.tolist()
        )

    existing_data = collection.get()
    existing_ids = existing_data["ids"]

    outdated_ids = [
        doc_id for doc_id in existing_ids
        if doc_id not in document_ids
    ]

    if outdated_ids:
        collection.delete(ids=outdated_ids)

    return {
        "success": True,
        "dataset_id": str(dataset_id),
        "stored_documents": len(document_texts),
        "collection_name": collection.name
    }


def get_collection_info(dataset_id):

    collection = get_vector_store(dataset_id)

    return {
        "dataset_id": str(dataset_id),
        "collection_name": collection.name,
        "document_count": collection.count()
    }
