"""The two agents (question generator and answer evaluator) and a text helper."""
from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

from . import config
from .retrieval import search_notes


def _llm(temperature: float) -> ChatGoogleGenerativeAI:
    config.require_api_key()
    return ChatGoogleGenerativeAI(
        model=config.CHAT_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=temperature,
    )


def message_text(message) -> str:
    """Extract plain text from a Gemini message.

    Gemini 2.5 is a "thinking" model and may return content as a list of parts
    (including a thought signature); this keeps only the human-readable text.
    """
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()


@lru_cache(maxsize=1)
def question_agent():
    """ReAct agent that searches the notes and writes an exam question (creative -> temp 0.7)."""
    return create_agent(_llm(0.7), [search_notes])


@lru_cache(maxsize=1)
def evaluator_agent():
    """ReAct agent that grades an answer against the notes (consistent -> temp 0.0)."""
    return create_agent(_llm(0.0), [search_notes])
