"""
search.py
Hybrid retrieval: combines Chroma's semantic (embedding) search with a
BM25 keyword search over the same chunks, then merges both ranked lists
into a single blended score. Semantic search catches paraphrased/conceptual
matches; BM25 catches exact terms (acronyms, product names, numbers) that
embeddings sometimes under-weight.
"""

from typing import List, Dict, Any
from rank_bm25 import BM25Okapi

from rag.vectordb import semantic_search, _get_collection
from rag.config import TOP_K_SEMANTIC, TOP_K_KEYWORD, TOP_K_FINAL, HYBRID_ALPHA
from rag.utils import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + lowercase tokenizer, sufficient for BM25."""
    return text.lower().split()


def _keyword_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """
    Builds a BM25 index fresh from every chunk currently in Chroma, and
    returns the top_k keyword matches. Rebuilding per-call is O(n) in the
    number of chunks; fine at bootcamp/demo scale, but a natural next
    optimization would be caching this index and invalidating it on
    add_chunks/reset_collection.
    """
    collection = _get_collection()
    all_data = collection.get(include=["documents", "metadatas"])

    ids = all_data["ids"]
    texts = all_data["documents"]
    metas = all_data["metadatas"]

    if not texts:
        return []

    tokenized_corpus = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(_tokenize(query))

    # Pair each chunk with its BM25 score, sort descending, take top_k.
    ranked = sorted(
        zip(ids, texts, metas, scores), key=lambda x: x[3], reverse=True
    )[:top_k]

    hits = []
    for chunk_id, text, meta, score in ranked:
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": meta.get("source"),
                "page": meta.get("page"),
                "score": float(score),
            }
        )
    return hits


def _normalize_scores(hits: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Min-max normalize scores within a result list to a 0-1 range, keyed by
    chunk_id. Needed because BM25 scores and cosine similarity live on
    completely different numeric scales (BM25 is unbounded, cosine is
    -1 to 1) — without normalizing, one score would dominate the blend
    regardless of the alpha weight.
    """
    if not hits:
        return {}
    scores = [h["score"] for h in hits]
    lo, hi = min(scores), max(scores)
    spread = hi - lo
    if spread == 0:
        return {h["chunk_id"]: 1.0 for h in hits}
    return {h["chunk_id"]: (h["score"] - lo) / spread for h in hits}


def hybrid_search(query: str, top_k: int = TOP_K_FINAL) -> List[Dict[str, Any]]:
    """
    Runs semantic + keyword search independently, normalizes both score
    sets, blends them with HYBRID_ALPHA, and returns the top_k merged
    results sorted by combined score.
    """
    semantic_hits = semantic_search(query, top_k=TOP_K_SEMANTIC)
    keyword_hits = _keyword_search(query, top_k=TOP_K_KEYWORD)

    semantic_norm = _normalize_scores(semantic_hits)
    keyword_norm = _normalize_scores(keyword_hits)

    # Union of every chunk_id seen in either result list, so a chunk that
    # scored high on only one method still gets considered.
    all_chunks: Dict[str, Dict[str, Any]] = {}
    for hit in semantic_hits + keyword_hits:
        all_chunks[hit["chunk_id"]] = hit  # last write wins for text/metadata, identical either way

    combined = []
    for chunk_id, hit in all_chunks.items():
        sem_score = semantic_norm.get(chunk_id, 0.0)
        kw_score = keyword_norm.get(chunk_id, 0.0)
        blended = HYBRID_ALPHA * sem_score + (1 - HYBRID_ALPHA) * kw_score
        combined.append({**hit, "score": blended})

    combined.sort(key=lambda h: h["score"], reverse=True)
    logger.info(
        f"Hybrid search for '{query[:50]}...': "
        f"{len(semantic_hits)} semantic + {len(keyword_hits)} keyword "
        f"-> {len(combined)} merged -> top {top_k} returned"
    )
    return combined[:top_k]