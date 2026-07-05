"""
splitter.py
Splits RawDocuments into overlapping token-bounded chunks, preserving
source filename + page number on every chunk so retrieval results can
be cited back to their origin.
"""

from dataclasses import dataclass
from typing import List
import tiktoken

from rag.loader import RawDocument
from rag.config import CHUNK_SIZE, CHUNK_OVERLAP
from rag.utils import get_logger

logger = get_logger(__name__)

_encoding = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: str  # unique id: f"{source}::{page}::{chunk_index}"


def _split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Token-based sliding window split of a single string."""
    tokens = _encoding.encode(text)
    if len(tokens) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(_encoding.decode(chunk_tokens))
        if end >= len(tokens):
            break
        start = end - overlap
    return chunks


def split_documents(
    raw_docs: List[RawDocument],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Chunk]:
    """
    Converts a list of RawDocuments into a flat list of Chunks.
    Chunk boundaries never cross a page/document boundary.
    """
    all_chunks: List[Chunk] = []

    for doc in raw_docs:
        pieces = _split_text(doc.text, chunk_size, overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{doc.source}::p{doc.page}::c{idx}"
            all_chunks.append(
                Chunk(text=piece, source=doc.source, page=doc.page, chunk_id=chunk_id)
            )

    logger.info(f"Split {len(raw_docs)} raw docs into {len(all_chunks)} chunks")
    return all_chunks