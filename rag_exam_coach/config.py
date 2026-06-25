"""Central configuration: model names, paths, and chunking parameters.

User-facing text (questions, evaluations, UI labels) is intentionally Turkish,
because this is a Turkish-language study assistant. The engineering layer is English.
"""
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = three levels up: src/rag_exam_coach/config.py -> repo root
ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")

# Silence harmless pypdf "wrong pointing object" warnings on import
logging.getLogger("pypdf").setLevel(logging.ERROR)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Models ---
CHAT_MODEL = "gemini-2.5-flash"
CHAT_MODEL_PRO = "gemini-2.5-pro"           # used in the Phase 5 comparison
EMBED_MODEL = "models/gemini-embedding-001"

# --- Paths (kept stable so the existing vector store is reused) ---
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "ders_notlari"

# --- Chunking ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def require_api_key() -> None:
    """Raise a clear error if the API key is missing."""
    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_api_key_here":
        raise RuntimeError("Set a valid GOOGLE_API_KEY in your .env file (see .env.example).")
