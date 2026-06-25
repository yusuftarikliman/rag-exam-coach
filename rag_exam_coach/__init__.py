"""rag-exam-coach: a multi-agent RAG study assistant.

Generates exam questions from your own course notes and grades your answers
against them, using two LLM agents over a shared retrieval tool.
"""
from .pipeline import generate_question, evaluate_answer
from .retrieval import get_sources, search_notes, get_vectorstore

__all__ = [
    "generate_question",
    "evaluate_answer",
    "get_sources",
    "search_notes",
    "get_vectorstore",
]
__version__ = "0.1.0"
