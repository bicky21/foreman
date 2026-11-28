"""Rule-based task classifier.

Phase 2 deliberately uses keywords instead of an LLM: the graph mechanics
can then be tested quickly and deterministically. In Phase 3 an LLM
classifier replaces this behind the same function signature.
"""

from __future__ import annotations

import re

from app.schemas.state import Category, ForemanState

KEYWORDS: dict[Category, frozenset[str]] = {
    "research": frozenset(
        {"research", "explain", "compare", "summarize", "summarise", "what", "why", "history", "paper"}
    ),
    "coding": frozenset(
        {"code", "python", "function", "bug", "debug", "refactor", "script", "class", "api", "test"}
    ),
    "security": frozenset(
        {"security", "vulnerability", "cve", "malware", "phishing", "exploit", "firewall", "audit", "threat"}
    ),
    "support": frozenset(
        {"error", "install", "printer", "wifi", "network", "slow", "crash", "password", "login", "reset"}
    ),
}

_WORD = re.compile(r"[a-z0-9]+")


def classify_text(text: str) -> tuple[Category, float]:
    """Return (category, confidence) for a task string.

    Whole-word matching only, so 'unicode' does not count as 'code'.
    No keyword hits, or a tie between categories, gives 'unknown'.
    """
    words = set(_WORD.findall(text.lower()))
    scores = {cat: len(words & kws) for cat, kws in KEYWORDS.items()}
    best = max(scores.values(), default=0)
    if best == 0:
        return "unknown", 0.0
    winners = [cat for cat, score in scores.items() if score == best]
    if len(winners) > 1:
        return "unknown", 0.0
    return winners[0], round(best / sum(scores.values()), 2)


def classify_node(state: ForemanState) -> dict:
    """Graph node: read state['task'], write category + confidence."""
    category, confidence = classify_text(state.get("task", ""))
    return {
        "category": category,
        "confidence": confidence,
        "trace": [f"classify -> {category} ({confidence})"],
    }
