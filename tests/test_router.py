"""Phase 2 tests: classifier, routing, reducers, graph structure."""

import pytest

from app.graphs.router import ROUTES, build_router_graph, route_by_category
from app.nodes.classify import classify_text


@pytest.fixture(scope="module")
def graph():
    return build_router_graph()


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("Explain the history of transformers", "research"),
        ("Fix this python function bug", "coding"),
        ("Check this email for phishing", "security"),
        ("My wifi is slow after the install", "support"),
        ("hello there", "unknown"),
        ("", "unknown"),
    ],
)
def test_classify_text(task: str, expected: str) -> None:
    category, _ = classify_text(task)
    assert category == expected


def test_whole_word_matching() -> None:
    # 'unicode' contains 'code' but must not count as coding.
    assert classify_text("unicode")[0] == "unknown"


def test_tie_is_unknown() -> None:
    # one coding word + one security word -> tie -> unknown
    assert classify_text("python malware")[0] == "unknown"


@pytest.mark.parametrize(
    ("task", "agent"),
    [
        ("Explain why the sky is blue", "research_agent"),
        ("Refactor this python script", "coding_agent"),
        ("Audit the firewall rules", "security_agent"),
        ("Printer error after reset", "support_agent"),
        ("banana", "fallback"),
    ],
)
def test_graph_routes_to_correct_agent(graph, task: str, agent: str) -> None:
    out = graph.invoke({"task": task})
    assert out["agent"] == agent
    assert out["result"]


def test_trace_reducer_appends_in_order(graph) -> None:
    out = graph.invoke({"task": "debug my python code"})
    assert out["trace"][0].startswith("classify -> coding")
    assert out["trace"][1:] == ["coding_agent", "finalize"]


def test_only_one_agent_runs(graph) -> None:
    out = graph.invoke({"task": "debug my python code"})
    agents_in_trace = [t for t in out["trace"] if t in ROUTES.values()]
    assert agents_in_trace == ["coding_agent"]


def test_route_function_handles_missing_category() -> None:
    assert route_by_category({}) == "fallback"


def test_graph_structure(graph) -> None:
    nodes = set(graph.get_graph().nodes)
    assert {"classify", "finalize", *ROUTES.values()} <= nodes
    assert "classify" in graph.get_graph().draw_mermaid()


def test_stream_updates_yields_each_node(graph) -> None:
    steps = [list(chunk)[0] for chunk in graph.stream({"task": "phishing threat"}, stream_mode="updates")]
    assert steps == ["classify", "security_agent", "finalize"]
