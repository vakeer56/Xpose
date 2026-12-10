import asyncio

import pytest

from app.config import Settings
from app.llm import Message, MockProvider, OpenAICompatibleProvider, get_llm


def run(coro):
    return asyncio.run(coro)


def test_default_is_mock():
    llm = get_llm(Settings(_env_file=None))
    assert isinstance(llm, MockProvider)


def test_mock_text_is_deterministic():
    llm = MockProvider()
    msgs = [Message(role="system", content="s"), Message(role="user", content="is this fake?")]
    a, b = run(llm.complete(msgs)), run(llm.complete(msgs))
    assert a.text == b.text and "is this fake?" in a.text
    assert a.provider == "mock" and a.data is None
    other = run(llm.complete([Message(role="user", content="different")]))
    assert other.text != a.text


def test_mock_json_mode():
    r = run(MockProvider().complete([Message(role="user", content="x")], json_mode=True))
    assert r.data is not None and r.data["mock"] is True


def test_real_provider_requires_key():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(Settings(_env_file=None, llm_provider="openai_compatible"))
