"""LLM factory with provider auto-detection and structured output retry helper."""

from __future__ import annotations

import os
from typing import Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return a configured LangChain chat model based on environment variables."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()

    if not provider:
        if os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("GOOGLE_API_KEY"):
            provider = "google"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            raise RuntimeError(
                "No LLM API key found. Set OPENAI_API_KEY, GOOGLE_API_KEY, or ANTHROPIC_API_KEY in .env."
            )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)

    if provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model or "gemini-3.8-flash", temperature=temperature)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model or "claude-3-5-haiku-latest", temperature=temperature)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def invoke_structured(llm: BaseChatModel, schema: Type[T], messages: list, max_retries: int = 2) -> T:
    """Invoke an LLM with structured output and retry on malformed responses."""
    structured_llm = llm.with_structured_output(schema)
    last_err: Exception | None = None
    for _ in range(max_retries + 1):
        try:
            result = structured_llm.invoke(messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to obtain valid {schema.__name__} after {max_retries + 1} attempts: {last_err}")
