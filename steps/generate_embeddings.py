"""Step 3 : Génération des embeddings."""

import logging
from typing import Annotated, Dict, List

from sentence_transformers import SentenceTransformer
from zenml import log_artifact_metadata, step

from configs.settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


@step(enable_cache=True)
def generate_embeddings(
    chunks: List[Dict[str, str]],
    model_name: str = EMBEDDING_MODEL,
) -> Annotated[List[Dict], "chunks_with_embeddings"]:
    """Génère les embeddings pour chaque chunk."""
    logger.info("Chargement du modèle %s", model_name)
    model = SentenceTransformer(model_name)

    texts = [c["content"] for c in chunks]
    logger.info("Encodage de %d chunks...", len(texts))
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,
        batch_size=64,
    )

    enriched: List[Dict] = []
    for chunk, emb in zip(chunks, embeddings):
        enriched_chunk = chunk.copy()
        enriched_chunk["embedding"] = emb.tolist()
        enriched.append(enriched_chunk)

    log_artifact_metadata(
        artifact_name="chunks_with_embeddings",
        metadata={
            "model_name": model_name,
            "embedding_dim": len(embeddings[0]),
            "num_embeddings": len(embeddings),
        },
    )
    logger.info("%d embeddings générés", len(embeddings))
    return enriched
