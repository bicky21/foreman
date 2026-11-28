"""Phase 2 demo: run the router graph on sample tasks and print the Mermaid diagram.

    python scripts/run_router.py
    python scripts/run_router.py "Explain how LangGraph works"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graphs.router import build_router_graph  # noqa: E402

SAMPLES = [
    "Explain why LangGraph uses a state machine",
    "Fix the bug in my python function",
    "Is this email a phishing attempt?",
    "My wifi keeps dropping after the update install",
    "Tell me a joke",
]


def main() -> None:
    graph = build_router_graph()
    tasks = sys.argv[1:] or SAMPLES

    for task in tasks:
        print(f"\nTASK: {task}")
        # stream_mode="updates" yields {node_name: update} after each node runs
        for chunk in graph.stream({"task": task}, stream_mode="updates"):
            for node, update in chunk.items():
                print(f"  step  {node:<15} -> {update}")

    print("\n--- Mermaid diagram (paste into https://mermaid.live) ---")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
