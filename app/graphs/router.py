"""Phase 2: the first Foreman orchestrator graph.

    START -> classify -> (conditional) -> one agent | fallback -> finalize -> END
"""

from __future__ import annotations

from typing import Literal
from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from app.nodes.agents import (
    coding_agent,
    fallback_node,
    finalize_node,
    research_agent,
    security_agent,
    support_agent,
)
from app.nodes.classify import classify_node
from app.schemas.state import ForemanState

AgentNode = Literal["research_agent", "coding_agent", "security_agent", "support_agent", "fallback"]

ROUTES: dict[str, AgentNode] = {
    "research": "research_agent",
    "coding": "coding_agent",
    "security": "security_agent",
    "support": "support_agent",
    "unknown": "fallback",
}


def route_by_category(state: ForemanState) -> AgentNode:
    """Routing function for the conditional edge.

    Must be pure: it only READS state and returns the next node's name.
    """
    return ROUTES.get(state.get("category", "unknown"), "fallback")


def build_router_graph(classifier: Callable[[ForemanState], dict] | None = None):
    """Compile the router. `classifier` defaults to the keyword classifier;
    pass make_llm_classify_node(model) to route with an LLM. The rest of the
    graph is identical either way."""
    builder = StateGraph(ForemanState)

    builder.add_node("classify", classifier or classify_node)
    builder.add_node("research_agent", research_agent)
    builder.add_node("coding_agent", coding_agent)
    builder.add_node("security_agent", security_agent)
    builder.add_node("support_agent", support_agent)
    builder.add_node("fallback", fallback_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "classify")
    # The list of possible targets lets LangGraph validate the graph and
    # draw the branches correctly in diagrams.
    builder.add_conditional_edges("classify", route_by_category, list(ROUTES.values()))
    for node in ROUTES.values():
        builder.add_edge(node, "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()
