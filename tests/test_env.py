"""Phase 1 smoke tests: right Python, LangGraph works, config never leaks secrets."""

import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import load_settings


def test_python_is_311_or_312() -> None:
    assert (3, 11) <= sys.version_info[:2] <= (3, 12), (
        f"venv uses Python {sys.version.split()[0]}; recreate .venv with Python 3.12 (Windows: py -3.12 -m venv .venv, Ubuntu: python3.12 -m venv .venv)"
    )


def test_running_inside_venv() -> None:
    assert sys.prefix != sys.base_prefix, "not running inside the .venv"


class EchoState(TypedDict):
    text: str


def test_one_node_graph_runs() -> None:
    builder = StateGraph(EchoState)
    builder.add_node("upper", lambda state: {"text": state["text"].upper()})
    builder.add_edge(START, "upper")
    builder.add_edge("upper", END)
    graph = builder.compile()

    assert graph.invoke({"text": "hello foreman"}) == {"text": "HELLO FOREMAN"}


def test_settings_mask_secrets(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-never-appear")
    settings = load_settings()

    assert "sk-test" not in repr(settings)
    assert "sk-test" not in str(settings.safe_dict())
    assert settings.safe_dict()["anthropic_api_key"] == "set"
