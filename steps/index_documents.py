"""Step 4 : Indexation dans ChromaDB."""

import logging
from typing import Any, Dict, List

import chromadb
from zenml import log_artifact_metadata, step

from configs.settings import CHROMA_COLLECTION, CHROMA_PERSIST_DIR

logger = logging.getLogger(__name__)
BATCH_SIZE = 500


@step(enable_cache=False)
def index_documents(
    chunks_with_embeddings: List[Dict],
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
) -> str:
    """Indexe les chunks dans ChromaDB."""
    client = chromadb.PersistentClient(path=persist_dir)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["chunk_id"] for c in chunks_with_embeddings]
    docs = [c["content"] for c in chunks_with_embeddings]
    embs = [c["embedding"] for c in chunks_with_embeddings]
    metas: Any = [{"source": c["source"]} for c in chunks_with_embeddings]

    for i in range(0, len(ids), BATCH_SIZE):
        end = min(i + BATCH_SIZE, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=docs[i:end],
            embeddings=embs[i:end],
            metadatas=metas[i:end],
        )

    total = collection.count()
    log_artifact_metadata(
        metadata={"collection_name": collection_name, "num_vectors": total},
    )
    logger.info("%d vecteurs indexés", total)
    return collection_name
