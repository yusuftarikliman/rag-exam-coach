"""Vector store access and the note-search tool shared by both agents."""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools import tool

from . import config


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Connect to the persisted Chroma collection (does NOT re-embed)."""
    config.require_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(
        model=config.EMBED_MODEL, google_api_key=config.GOOGLE_API_KEY
    )
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )


@tool
def search_notes(query: str) -> str:
    """Search the course notes and return the most relevant passages.
    Call this before writing a question or grading an answer."""
    docs = get_vectorstore().similarity_search(query, k=4)
    return "\n\n".join(
        f"[{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


def get_sources(query: str, k: int = 4):
    """Return (source, page, text) tuples for a query — used by the UI to show citations."""
    docs = get_vectorstore().similarity_search(query, k=k)
    return [
        (d.metadata.get("source", "?"), d.metadata.get("page", "?"), d.page_content)
        for d in docs
    ]
