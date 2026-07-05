"""
pipeline.py
Orchestration layer -- wires together loader -> splitter -> embedder ->
vectordb for ingestion, and search -> generator for querying. This is the
only module app.py should need to import directly; it hides the individual
module wiring behind two simple entry points: ingest_files() and
answer_query().
"""

from pathlib import Path
from typing import List, Dict, Any, Generator, Tuple

from rag.loader import load_file
from rag.splitter import split_documents
from rag.vectordb import add_chunks, collection_count
from rag.search import hybrid_search
from rag.generator import generate_answer_stream
from rag.memory import ConversationMemory, condense_query
from rag.config import TOP_K_FINAL
from rag.utils import get_logger

logger = get_logger(__name__)


def ingest_files(filepaths: List[Path]) -> int:
    """
    Runs the full ingestion flow for a list of uploaded files:
    load -> split -> embed + store in Chroma.
    Returns the total number of chunks added.
    """
    total_chunks = 0
    for filepath in filepaths:
        try:
            raw_docs = load_file(filepath)
            chunks = split_documents(raw_docs)
            add_chunks(chunks)
            total_chunks += len(chunks)
            logger.info(f"Ingested {filepath.name}: {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Failed to ingest {filepath.name}: {e}")

    return total_chunks


def retrieve_context(query: str, top_k: int = TOP_K_FINAL) -> List[Dict[str, Any]]:
    """
    Runs hybrid retrieval for a query. Exposed separately from
    answer_query() so the UI can display retrieved chunks (for citations)
    even before/independent of showing the generated answer.
    """
    return hybrid_search(query, top_k=top_k)


def answer_query(
    query: str,
    memory: ConversationMemory = None,
    top_k: int = TOP_K_FINAL,
) -> Tuple[Generator[str, None, None], List[Dict[str, Any]], str]:
    """
    Full query flow, now memory-aware:
    1. If a ConversationMemory with prior turns is passed, condense the
       raw follow-up question into a standalone question first.
    2. Retrieve context using the standalone question (this is what fixes
       retrieval quality on follow-ups like "what about its safety data?").
    3. Generate the answer using the standalone question too, so the LLM
       isn't working from an ambiguous pronoun either.

    Returns (answer_stream, context_chunks, standalone_question) -- the
    standalone_question is returned mainly for debugging/UI transparency,
    e.g. showing the user "searched for: ..." if the rewrite changed things.

    Note: this function does NOT mutate `memory` itself. The caller
    (app.py) is responsible for calling memory.add_turn() for both the
    user's original question and the assistant's final answer, since only
    the caller knows when the full streamed answer has finished.
    """
    if collection_count() == 0:
        logger.warning("Query received but knowledge base is empty")

    if memory is not None and not memory.is_empty():
        standalone_question = condense_query(query, memory)
    else:
        standalone_question = query

    context_chunks = retrieve_context(standalone_question, top_k=top_k)
    answer_stream = generate_answer_stream(standalone_question, context_chunks)
    return answer_stream, context_chunks, standalone_question