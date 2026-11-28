"""Placeholder specialist agents.

Each is a plain function node. In later phases each becomes a real
LLM-backed subgraph with its own tools - the graph wiring stays the same.
"""

from __future__ import annotations

from collections.abc import Callable

from app.schemas.state import ForemanState


def _make_agent(name: str, prefix: str) -> Callable[[ForemanState], dict]:
    def node(state: ForemanState) -> dict:
        return {
            "agent": name,
            "result": f"[{name}] {prefix}: {state.get('task', '')}",
            "trace": [name],
        }

    node.__name__ = name
    return node


research_agent = _make_agent("research_agent", "Would research")
coding_agent = _make_agent("coding_agent", "Would write code for")
security_agent = _make_agent("security_agent", "Would analyse security of")
support_agent = _make_agent("support_agent", "Would troubleshoot")


def fallback_node(state: ForemanState) -> dict:
    return {
        "agent": "fallback",
        "result": "Sorry, I could not tell what kind of task this is. Please rephrase.",
        "trace": ["fallback"],
    }


def finalize_node(state: ForemanState) -> dict:
    return {"trace": ["finalize"]}
