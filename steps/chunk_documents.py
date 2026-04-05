"""Step 2 : Découpage des documents en chunks."""

import logging
from typing import Annotated, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from zenml import log_artifact_metadata, step

from configs.settings import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

logger = logging.getLogger(__name__)


@step(enable_cache=True)
def chunk_documents(
    documents: List[Tuple[str, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Annotated[List[Dict[str, str]], "chunks"]:
    """Découpe les documents en chunks avec overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Dict[str, str]] = []
    for text, filename in documents:
        text_chunks = splitter.split_text(text)
        for i, chunk_text in enumerate(text_chunks):
            all_chunks.append({
                "content": chunk_text,
                "source": filename,
                "chunk_id": f"{filename}_chunk_{i:04d}",
            })

    lengths = [len(c["content"]) for c in all_chunks]
    log_artifact_metadata(
        artifact_name="chunks",
        metadata={
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "total_chunks": len(all_chunks),
            "avg_chunk_length": sum(lengths) // max(len(lengths), 1),
        },
    )
    logger.info("%d chunks générés", len(all_chunks))
    return all_chunks
