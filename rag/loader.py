"""
loader.py
Handles ingestion of uploaded documents into plain text + metadata.
Every extracted piece of text carries its source filename and page number
(where applicable) so citations can be traced back later in the pipeline.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List

from pypdf import PdfReader
import docx

from rag.config import SUPPORTED_EXTENSIONS
from rag.utils import get_logger

logger = get_logger(__name__)


@dataclass
class RawDocument:
    """A single page/section of raw text pulled from a source file."""
    text: str
    source: str          # original filename
    page: int = 1         # 1-indexed page number (docx/txt/md default to 1)
    metadata: dict = field(default_factory=dict)


def load_file(filepath: Path) -> List[RawDocument]:
    ext = filepath.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}"
        )

    logger.info(f"Loading file: {filepath.name}")

    if ext == ".pdf":
        return _load_pdf(filepath)
    elif ext == ".docx":
        return _load_docx(filepath)
    elif ext in (".txt", ".md"):
        return _load_text(filepath)

    raise ValueError(f"No loader implemented for {ext}")


def _load_pdf(filepath: Path) -> List[RawDocument]:
    docs = []
    reader = PdfReader(str(filepath))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            docs.append(RawDocument(text=text, source=filepath.name, page=i))
    logger.info(f"Extracted {len(docs)} pages from {filepath.name}")
    return docs


def _load_docx(filepath: Path) -> List[RawDocument]:
    document = docx.Document(str(filepath))
    full_text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    if not full_text.strip():
        return []
    return [RawDocument(text=full_text, source=filepath.name, page=1)]


def _load_text(filepath: Path) -> List[RawDocument]:
    text = filepath.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [RawDocument(text=text, source=filepath.name, page=1)]


def load_all(directory: Path) -> List[RawDocument]:
    """Load every supported file in a directory."""
    all_docs = []
    for filepath in Path(directory).iterdir():
        if filepath.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                all_docs.extend(load_file(filepath))
            except Exception as e:
                logger.error(f"Failed to load {filepath.name}: {e}")
    return all_docs