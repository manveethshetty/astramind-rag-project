"""
memory.py
Handles conversational memory for multi-turn RAG:
1. Stores chat history as a simple list of {"role", "content"} turns.
2. Condenses a follow-up question into a standalone question (using
   recent history) BEFORE it gets embedded and searched -- this is the
   query-rewriting step that makes hybrid_search work correctly on
   follow-up questions like "what about its safety data?"
"""

from typing import List, Dict

from groq import Groq
from rag.config import GROQ_API_KEY, GROQ_MODEL
from rag.prompts import build_condense_prompt
from rag.utils import get_logger

logger = get_logger(__name__)

_client = Groq(api_key=GROQ_API_KEY)

# How many recent turns to include when condensing a follow-up question.
# Keeping this small (not the whole conversation) keeps the condense call
# fast and cheap -- most follow-ups only depend on the last 1-2 exchanges.
MAX_HISTORY_TURNS = 3


class ConversationMemory:
    """
    Holds chat history for a single session. In the Streamlit app, one
    instance of this lives in st.session_state so it persists across
    reruns for that user's session, but is not shared between users.
    """

    def __init__(self):
        self.history: List[Dict[str, str]] = []

    def add_turn(self, role: str, content: str) -> None:
        """role is 'user' or 'assistant'."""
        self.history.append({"role": role, "content": content})

    def recent_history(self) -> List[Dict[str, str]]:
        """Returns the last MAX_HISTORY_TURNS*2 messages (user+assistant pairs)."""
        return self.history[-(MAX_HISTORY_TURNS * 2):]

    def is_empty(self) -> bool:
        return len(self.history) == 0

    def clear(self) -> None:
        self.history = []


def condense_query(follow_up_question: str, memory: ConversationMemory) -> str:
    """
    Rewrites a follow-up question into a standalone question using recent
    chat history. If there's no history yet (first question in the
    conversation), skips the LLM call entirely and returns the question
    unchanged -- there's nothing to condense against, and it saves an
    unnecessary API call + latency on every first message.
    """
    if memory.is_empty():
        return follow_up_question

    messages = build_condense_prompt(memory.recent_history(), follow_up_question)

    logger.info(f"Condensing follow-up question: '{follow_up_question[:60]}...'")

    response = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.0,
        max_tokens=300,
    )

    standalone_question = response.choices[0].message.content.strip()
    logger.info(f"Condensed to: '{standalone_question}'")
    return standalone_question