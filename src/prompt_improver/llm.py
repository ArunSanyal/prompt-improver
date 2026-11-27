"""Model construction and a small helper for plain-text calls."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .config import Settings


class ChatModel(Protocol):
    """Anything with a LangChain-style ``invoke`` (real models and test fakes)."""

    def invoke(self, input: str) -> Any:  # noqa: A002 - matches LangChain's signature
        ...


def build_llm(settings: Settings, model_name: str) -> ChatOpenAI:
    """Return a deterministic (temperature 0) chat model for ``model_name``."""
    return ChatOpenAI(
        model=model_name,
        api_key=SecretStr(settings.api_key),
        base_url=settings.base_url,
        temperature=0,
    )


def describe_error(exc: Exception) -> str:
    """One-line description of an API error (status code plus a short message, no HTML dumps)."""
    status = getattr(exc, "status_code", None)
    message = " ".join(str(exc).split())
    if "<html" in message.lower():
        message = "the server returned an HTML error page"
    detail = f"HTTP {status}: {message}" if status else message
    return f"{type(exc).__name__}: {detail[:200]}"


def ask(llm: ChatModel, prompt: str) -> str:
    """Send ``prompt`` and return the reply text."""
    reply = llm.invoke(prompt)
    content = getattr(reply, "content", reply)
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)
