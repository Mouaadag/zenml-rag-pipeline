#
"""Step 5 : Inférence RAG."""

import logging
import os
from typing import Dict

from groq import Groq
from zenml import step

from configs.settings import (
    CHROMA_COLLECTION,
    CHROMA_PERSIST_DIR,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_TOP_K,
    GROQ_API_KEY,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    SYSTEM_PROMPT,
)
from utils.retrieval import dense_retrieve, hybrid_retrieve

logger = logging.getLogger(__name__)


def _call_llm(question: str, context: str) -> str:
    """Appelle le LLM Groq avec le contexte fourni."""
    api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY manquante")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
            {"role": "user", "content": question},
        ],
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )
    return response.choices[0].message.content or ""


@step
def rag_inference(
    question: str,
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, str]:
    """Inférence RAG avec retrieval dense."""
    results = dense_retrieve(
        query=question,
        top_k=top_k,
        collection_name=collection_name,
        persist_dir=persist_dir,
    )
    context = "\n\n---\n\n".join(r["content"] for r in results)
    sources = sorted(set(r["source"] for r in results))
    answer = _call_llm(question, context)
    return {
        "question": question,
        "answer": answer,
        "sources": ", ".join(sources),
        "retriever": "dense",
        "num_chunks": str(len(results)),
    }


@step
def rag_hybrid_inference(
    question: str,
    collection_name: str = CHROMA_COLLECTION,
    persist_dir: str = CHROMA_PERSIST_DIR,
    top_k: int = DEFAULT_TOP_K,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
) -> Dict[str, str]:
    """Inférence RAG avec retrieval hybride."""
    results = hybrid_retrieve(
        query=question,
        top_k=top_k,
        bm25_weight=bm25_weight,
        collection_name=collection_name,
        persist_dir=persist_dir,
    )
    context = "\n\n---\n\n".join(r["content"] for r in results)
    sources = sorted(set(r["source"] for r in results))
    answer = _call_llm(question, context)
    return {
        "question": question,
        "answer": answer,
        "sources": ", ".join(sources),
        "retriever": "hybrid_bm25_dense",
        "bm25_weight": str(bm25_weight),
        "num_chunks": str(len(results)),
    }
