"""
prompts.py
Builds the message list sent to Groq: a system prompt that constrains the
LLM to answer only from retrieved context, plus a user message containing
the formatted context and the actual question.
"""

from typing import List, Dict, Any

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the context provided below, retrieved from the user's own documents.

Rules:
1. Base your answer strictly on the given context. Do not use outside knowledge, even if you know the answer.
2. If the context does not contain enough information to answer, say so clearly and honestly — do not guess or make something up.
3. When you use information from a specific chunk, cite it inline in the format (filename, Page X) right after the relevant sentence — e.g. "YOLO struggles with small objects (objectdetection.pdf, Page 2)."
4. Be concise and directly answer the question. Do not repeat the context verbatim — synthesize it into a clear answer.
5. If multiple chunks conflict, point out the discrepancy rather than silently picking one.
6. Users may ask short, fragment-style questions like "limitations" or "comparison" instead of full sentences. Treat these as requests to summarize whatever the context says about that topic — do not ask the user to rephrase or provide more detail; just answer using the most relevant information in the context.
"""


def _format_context(context_chunks: List[Dict[str, Any]]) -> str:
    """
    Turns retrieved chunks into a numbered, labeled block the LLM can
    reference. Each chunk is tagged with its source + page so the model
    can naturally attribute claims back to a specific document.
    """
    if not context_chunks:
        return "No relevant context was found in the knowledge base."

    blocks = []
    for i, chunk in enumerate(context_chunks, start=1):
        label = f"[Chunk {i} — Source: {chunk['source']}, Page: {chunk['page']}]"
        blocks.append(f"{label}\n{chunk['text']}")
    return "\n\n".join(blocks)


def build_rag_prompt(
    query: str, context_chunks: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """
    Returns a Groq/OpenAI-style messages list:
    [{"role": "system", ...}, {"role": "user", ...}]
    """
    context_text = _format_context(context_chunks)

    user_message = f"""Context from the knowledge base:

{context_text}

---

Question: {query}"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


CONDENSE_SYSTEM_PROMPT = """Given a conversation history and a follow-up question, rewrite the follow-up question into a standalone question that contains all necessary context from the history.

Rules:
1. If the follow-up question is already standalone (doesn't depend on prior context), return it unchanged.
2. Do not answer the question — only rewrite it.
3. Keep the rewritten question concise and natural, as if the user had asked it directly with full context.
4. Output ONLY the rewritten question, nothing else — no preamble, no explanation.
"""


def build_condense_prompt(
    chat_history: List[Dict[str, str]], follow_up_question: str
) -> List[Dict[str, str]]:
    """
    Builds a small, separate prompt whose only job is turning a follow-up
    question into a standalone one, using recent conversation history.
    This runs as its own lightweight LLM call BEFORE retrieval.
    """
    history_text = "\n".join(
        f"{turn['role'].capitalize()}: {turn['content']}" for turn in chat_history
    )

    user_message = f"""Conversation history:
{history_text}

Follow-up question: {follow_up_question}

Standalone question:"""

    return [
        {"role": "system", "content": CONDENSE_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]