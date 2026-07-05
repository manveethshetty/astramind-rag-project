"""
utils.py
Shared helpers used across the RAG pipeline. Currently just logging setup,
but this is the place to add token counting, text cleaning, etc. as needed.
"""

import sys
from loguru import logger as _logger

from rag.config import LOG_DIR

_configured = False


def _configure_once():
    global _configured
    if _configured:
        return
    _logger.remove()  # drop default stderr handler to avoid duplicate logs
    _logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    _logger.add(
        LOG_DIR / "app.log",
        rotation="5 MB",
        retention=3,
        level="DEBUG",
        format="{time} | {level} | {name}:{function}:{line} | {message}",
    )
    _configured = True


def get_logger(name: str):
    """Returns a logger tagged with the calling module's name."""
    _configure_once()
    return _logger.bind(module=name)