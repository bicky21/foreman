"""Phase 3 live tests against your local Ollama.

Skipped unless you opt in, because they are slow and need Ollama running:
    $env:FOREMAN_LIVE_TESTS = "1"
    python -m pytest -m live -v
"""

import dataclasses
import os

import pytest

from app.config import load_settings
from app.graphs.router import build_router_graph
from app.nodes.llm_classify import make_llm_classify_node
from app.services.llm import get_chat_model, ollama_available, ollama_models

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("FOREMAN_LIVE_TESTS") != "1", reason="set FOREMAN_LIVE_TESTS=1 to run"),
]


@pytest.fixture(scope="module")
def settings():
    s = load_settings()
    if s.llm_provider != "ollama":
        # These tests are about the LOCAL model: when the main provider is a cloud one,
        # test the Ollama fallback model instead.
        model = os.getenv("FOREMAN_OLLAMA_TEST_MODEL") or s.llm_fallback_model
        if not model:
            pytest.skip("provider is not ollama and FOREMAN_LLM_FALLBACK_MODEL is empty")
        s = dataclasses.replace(s, llm_provider="ollama", llm_model=model)
    if not ollama_available(s.ollama_base_url):
        pytest.skip("Ollama is not running")
    if s.llm_model not in ollama_models(s.ollama_base_url):
        pytest.skip(f"model {s.llm_model} not pulled")
    return s


def test_plain_invoke(settings) -> None:
    reply = get_chat_model(settings).invoke("Reply with exactly one word: hello")
    assert reply.content.strip()


def test_streaming_yields_chunks(settings) -> None:
    chunks = list(get_chat_model(settings).stream("Count from 1 to 5."))
    assert len(chunks) > 1


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("Fix the IndexError in my Python function", "coding"),
        ("Is this email asking for my bank password a phishing attempt?", "security"),
    ],
)
def test_llm_routing(settings, task: str, expected: str) -> None:
    graph = build_router_graph(make_llm_classify_node(get_chat_model(settings)))
    out = graph.invoke({"task": task})
    assert out["category"] == expected, out["trace"]
