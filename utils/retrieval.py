"""Fonctions de retrieval (Dense et Hybrid BM25+Dense)."""

from typing import Dict, List

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from configs.settings import (
    CHROMA_COLLECTION,
    CHROMA_PERSIST_DIR,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
)


def dense_retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
) -> List[Dict]:
    """Recherche dense par similarité cosinus."""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_emb = model.encode([query], normalize_embeddings=True)[0].tolist()
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    output = []
    assert results["documents"] is not None
    assert results["metadatas"] is not None
    assert results["distances"] is not None
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({"content": doc, "source": meta["source"], "distance": dist})
    return output


def hybrid_retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
) -> List[Dict]:
    """Recherche hybride BM25 + Dense avec fusion par rang."""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Dense
    query_emb = model.encode([query], normalize_embeddings=True)[0].tolist()
    dense_results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        include=["documents", "metadatas"],
    )

    # BM25
    all_data = collection.get(include=["documents", "metadatas"])
    all_docs = all_data["documents"]
    all_metas = all_data["metadatas"]
    assert all_docs is not None
    assert all_metas is not None
    tokenized_corpus = [doc.lower().split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:top_k]

    # Fusion
    scores: Dict[str, Dict] = {}
    dense_weight = 1 - bm25_weight
    for rank, idx in enumerate(bm25_top):
        key = all_docs[idx][:100]
        scores[key] = {
            "content": all_docs[idx],
            "source": all_metas[idx]["source"],
            "score": 0.0,
        }
        scores[key]["score"] += bm25_weight / (rank + 1)

    assert dense_results["documents"] is not None
    assert dense_results["metadatas"] is not None
    for rank, (doc, meta) in enumerate(
        zip(dense_results["documents"][0], dense_results["metadatas"][0])
    ):
        key = doc[:100]
        if key not in scores:
            scores[key] = {"content": doc, "source": meta["source"], "score": 0.0}
        scores[key]["score"] += dense_weight / (rank + 1)

    ranked = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]
