"""Tool permission policy: which role may call which tool, and what needs a human.

Deny by default. A role gets nothing unless it is listed. This is the same
idea as least-privilege IAM: the research agent cannot run code even if the
model asks for it, because the runtime never offers or executes that tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.tools.base import Risk


@dataclass(frozen=True)
class RolePolicy:
    allowed_tools: frozenset[str]
    # Calls at or below this risk run without a human. Above it, approval is required.
    auto_approve_up_to: Risk = Risk.READ_ONLY


@dataclass(frozen=True)
class ToolPolicy:
    roles: dict[str, RolePolicy] = field(default_factory=dict)

    def allows(self, role: str, tool: str) -> bool:
        rp = self.roles.get(role)
        return rp is not None and (tool in rp.allowed_tools or "*" in rp.allowed_tools)

    def needs_approval(self, role: str, risk: Risk) -> bool:
        rp = self.roles.get(role)
        return rp is None or risk > rp.auto_approve_up_to

    def tools_for(self, role: str, available: list[str]) -> list[str]:
        return [t for t in available if self.allows(role, t)]


def _p(*tools: str, auto: Risk = Risk.READ_ONLY) -> RolePolicy:
    return RolePolicy(frozenset(tools), auto)


# Tool names grow as phases add tools; unknown names in a policy are harmless.
DEFAULT_POLICY = ToolPolicy(
    roles={
        "research_agent": _p("list_files", "read_file", "search_docs", "recall", "remember"),
        "coding_agent": _p("list_files", "read_file", "run_python", "lint_python", "search_docs", "recall", "remember"),
        "security_agent": _p("list_files", "read_file", "scan_secrets", "scan_dependencies", "lint_python", "search_docs", "recall", "remember"),
        "support_agent": _p("list_files", "read_file", "system_diagnostics", "system_logs", "search_docs", "recall", "remember"),
        # Humans with the admin role (Phase 9) may call anything, still with approval for risky tools.
        "admin": _p("*"),
    }
)
