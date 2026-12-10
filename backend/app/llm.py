"""Provider-agnostic LLM wrapper.

Configured via env vars (see ``.env.example``):

* ``LLM_PROVIDER=mock``              deterministic offline responses, no API key
* ``LLM_PROVIDER=openai_compatible`` any OpenAI-style ``/chat/completions`` endpoint
                                     (``LLM_BASE_URL``, ``LLM_API_KEY``, ``LLM_MODEL``)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from app.config import Settings, get_settings


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    data: dict[str, Any] | None = Field(
        default=None, description="Parsed JSON when json_mode=True and parsing succeeded"
    )


class LLMProvider(Protocol):
    name: str

    async def complete(
        self, messages: list[Message], *, json_mode: bool = False
    ) -> LLMResponse: ...


class MockProvider:
    """Deterministic, offline provider. Same input -> same output."""

    name = "mock"

    def __init__(self, model: str = "mock-1") -> None:
        self.model = model

    async def complete(
        self, messages: list[Message], *, json_mode: bool = False
    ) -> LLMResponse:
        payload = "\n".join(f"{m.role}:{m.content}" for m in messages)
        digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        if json_mode:
            data: dict[str, Any] = {"mock": True, "digest": digest, "reasoning": "mock response"}
            return LLMResponse(
                text=json.dumps(data), provider=self.name, model=self.model, data=data
            )
        text = f"[mock:{digest}] Acknowledged: {last_user[:120]}"
        return LLMResponse(text=text, provider=self.name, model=self.model)


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required for LLM_PROVIDER=openai_compatible")
        self.s = settings

    async def complete(
        self, messages: list[Message], *, json_mode: bool = False
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.s.llm_model,
            "messages": [m.model_dump() for m in messages],
            "temperature": self.s.llm_temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=self.s.llm_timeout_s) as client:
            r = await client.post(
                f"{self.s.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.s.llm_api_key}"},
                json=body,
            )
            r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        data = None
        if json_mode:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None
        return LLMResponse(text=text, provider=self.name, model=self.s.llm_model, data=data)


def get_llm(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    if s.llm_provider == "mock":
        return MockProvider(model=s.llm_model)
    if s.llm_provider == "openai_compatible":
        return OpenAICompatibleProvider(s)
    raise ValueError(f"Unknown LLM_PROVIDER: {s.llm_provider}")
