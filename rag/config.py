"""
Central configuration for RAG-Pro.
Every other module reads settings from here instead of hardcoding values,
so the whole pipeline can be tuned from one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"

UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Embedding model ---
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# --- Chunking ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- Retrieval ---
TOP_K_SEMANTIC = 8
TOP_K_KEYWORD = 8
TOP_K_FINAL = 4
HYBRID_ALPHA = 0.5

# --- Generation ---
GROQ_MODEL = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 1024

# --- Chroma collection ---
COLLECTION_NAME = "rag_pro_docs"

# --- Supported file types ---
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}