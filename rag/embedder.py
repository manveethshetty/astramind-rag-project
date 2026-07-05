"""
embedder.py
Wraps the bge-small-en-v1.5 sentence-transformers model to convert text
into embedding vectors for storage in / querying against Chroma.
"""

from typing import List
from sentence_transformers import SentenceTransformer

from rag.config import EMBEDDING_MODEL_NAME
from rag.utils import get_logger

logger = get_logger(__name__)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None  # lazy-loaded singleton, so the model loads once per process


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Embed a batch of document chunks (no query prefix).
    Used at ingestion time, when storing chunks into Chroma.
    """
    model = _get_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 20,
    )
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """
    Embed a single user query, with the BGE query instruction prefix.
    Used at search time, right before querying Chroma.
    """
    model = _get_model()
    prefixed = QUERY_PREFIX + query
    embedding = model.encode(prefixed, normalize_embeddings=True)
    return embedding.tolist()