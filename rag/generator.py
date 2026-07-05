"""
generator.py
Sends the retrieved context + user question to Groq's LLM and streams
the response back token-by-token, so the Streamlit UI can render it live
instead of waiting for the full answer to be generated.
"""

from typing import List, Dict, Any, Generator
from groq import Groq

from rag.config import GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from rag.prompts import build_rag_prompt
from rag.utils import get_logger

logger = get_logger(__name__)

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Add it to your .env file before running the app."
    )

_client = Groq(api_key=GROQ_API_KEY)


def generate_answer_stream(
    query: str, context_chunks: List[Dict[str, Any]]
) -> Generator[str, None, None]:
    """
    Streams the LLM's answer piece by piece. Yields text fragments as they
    arrive, rather than returning the full string at once.
    """
    messages = build_rag_prompt(query, context_chunks)

    logger.info(f"Sending query to Groq ({GROQ_MODEL}): '{query[:60]}...'")

    stream = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def generate_answer(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Non-streaming convenience wrapper — collects the full stream into one
    string. Useful for tests or any code path that doesn't need live
    token-by-token rendering.
    """
    return "".join(generate_answer_stream(query, context_chunks))