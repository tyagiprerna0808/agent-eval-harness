"""Provider-agnostic chat adapter (only needed for the optional LLM-as-judge).

`LLM_PROVIDER` selects the backend: ``anthropic`` (default) | ``openai`` | ``ollama``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

Message = dict[str, str]


@runtime_checkable
class LLM(Protocol):
    def complete(self, messages: list[Message], *, system: str | None = None,
                 max_tokens: int = 512) -> str: ...


@dataclass
class AnthropicLLM:
    model: str = os.getenv("LLM_MODEL", "claude-opus-4-8")

    def __post_init__(self) -> None:
        import anthropic

        self._client = anthropic.Anthropic()

    def complete(self, messages, *, system=None, max_tokens=512):
        kwargs = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        return "".join(b.text for b in resp.content if b.type == "text")


@dataclass
class OpenAILLM:
    model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    base_url: str | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        import openai

        self._client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key)

    def complete(self, messages, *, system=None, max_tokens=512):
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        resp = self._client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, messages=msgs
        )
        return resp.choices[0].message.content or ""


def get_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    if provider == "ollama":
        return OpenAILLM(
            model=os.getenv("LLM_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
        )
    raise ValueError(f"unknown LLM_PROVIDER: {provider!r}")
