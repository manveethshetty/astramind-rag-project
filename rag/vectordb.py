"""
vectordb.py
Wraps a persistent ChromaDB collection. We embed text ourselves via
embedder.py (so we control the BGE query-prefix logic), and hand Chroma
already-computed vectors rather than letting it manage embedding internally.
"""

from typing import List, Dict, Any
import chromadb

from rag.config import CHROMA_DIR, COLLECTION_NAME
from rag.splitter import Chunk
from rag.embedder import embed_documents, embed_query
from rag.utils import get_logger

logger = get_logger(__name__)

_client = None
_collection = None


def _get_collection():
    """Lazy singleton: one persistent client + collection per process."""
    global _client, _collection
    if _collection is None:
        logger.info(f"Connecting to Chroma at {CHROMA_DIR}")
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def add_chunks(chunks: List[Chunk]) -> None:
    """Embed and upsert a list of Chunks into the collection."""
    if not chunks:
        logger.warning("add_chunks called with empty chunk list, skipping")
        return

    collection = _get_collection()
    texts = [c.text for c in chunks]
    embeddings = embed_documents(texts)

    ids = [c.chunk_id for c in chunks]
    metadatas = [{"source": c.source, "page": c.page} for c in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    logger.info(f"Upserted {len(chunks)} chunks into '{COLLECTION_NAME}'")


def semantic_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """
    Embed the query and return the top_k most similar chunks.
    Each result: {"chunk_id": ..., "text": ..., "source": ..., "page": ..., "score": ...}
    """
    collection = _get_collection()
    query_vec = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
    )

    hits = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
        similarity = 1 - dist
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": meta.get("source"),
                "page": meta.get("page"),
                "score": similarity,
            }
        )
    return hits


def collection_count() -> int:
    """Number of chunks currently stored — useful for a Streamlit sidebar stat."""
    return _get_collection().count()


def reset_collection() -> None:
    """Wipe the collection entirely (e.g. when the user clears their knowledge base)."""
    global _collection
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    client.delete_collection(name=COLLECTION_NAME)
    _collection = None
    logger.info(f"Deleted collection '{COLLECTION_NAME}'")