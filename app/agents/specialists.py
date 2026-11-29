"""The four specialist agents: same ReAct engine, different role, prompt and tool permissions.

What an agent may DO is decided by app/security/policy.py (its role), not by
its prompt. The prompt only shapes how it works.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import Runnable

from app.agents.tool_agent import build_tool_agent
from app.memory.longterm import make_memory_tools
from app.tools.base import ToolCallRequest, ToolContext
from app.tools.runtime import ToolRuntime


@dataclass(frozen=True)
class Specialist:
    role: str
    prompt: str
    max_steps: int


SPECIALISTS: dict[str, Specialist] = {
    "research": Specialist(
        "research_agent",
        "You are Foreman's research agent. You answer questions from the documents in the workspace. "
        "Search first (search_docs: the default hybrid mode matches meaning and words; use mode='keyword' for "
        "exact names, error codes or identifiers), then read the most relevant passages (read_file) before "
        "answering. "
        "Every claim needs a citation. If the documents don't contain the answer, say so plainly.",
        max_steps=8,
    ),
    "coding": Specialist(
        "coding_agent",
        "You are Foreman's coding agent. You read, analyse and test Python code in the workspace. "
        "Prefer lint_python for finding problems (it is free and safe). Use run_python only when executing "
        "code is necessary to answer (tests, reproducing a bug, computing a result); it needs human approval "
        "and runs in a sandbox without network. Show exact error messages and propose concrete fixes.",
        max_steps=10,
    ),
    "security": Specialist(
        "security_agent",
        "You are Foreman's application-security agent. For a security review, cover: leaked secrets "
        "(scan_secrets), vulnerable dependencies (scan_dependencies on requirements files), and insecure code "
        "(lint_python). Report each finding with severity, evidence (file:line, CVE/GHSA id, CWE) and the fix. "
        "Rank critical and high issues first. Never print a secret value; refer to it by file:line. "
        "For dependency upgrades, recommend exactly the safe_version the tool computed, per package. "
        "Evidence must be quoted from tool output (the 'code' and 'evidence' fields, or read_file): never "
        "write code from memory. A fix for command injection must not use a shell at all: pass an argument "
        "list with shell=False, never 'sh -c' or 'bash -c', and validate the input.",
        max_steps=10,
    ),
    "support": Specialist(
        "support_agent",
        "You are Foreman's technical support agent for this Linux machine. Start with system_diagnostics. "
        "Use system_logs only if the problem may be in services or logs (it needs approval). Explain the "
        "likely cause in plain language, then give safe, numbered steps the user can run themselves. "
        "Never suggest destructive commands (rm -rf, dd, mkfs, chmod -R 777) and mark any command needing sudo.",
        max_steps=6,
    ),
}


def build_specialist(
    name: str,
    runtime: ToolRuntime,
    model_factory: Callable[[list[Any]], Runnable[Any, Any]],
    approver: Callable[[ToolCallRequest], bool] | None = None,
    thread_id: str = "default",
    user_id: str = "local",
    checkpointer: Any = None,
    summarizer: Runnable[Any, Any] | None = None,
    store: Any = None,
):
    if name not in SPECIALISTS:
        raise ValueError(f"unknown agent {name!r}; choose from {', '.join(SPECIALISTS)}")
    spec = SPECIALISTS[name]
    ctx = ToolContext(role=spec.role, thread_id=thread_id, user_id=user_id, approver=approver)
    memory = make_memory_tools(spec.role, user_id, runtime.policy, runtime.audit) if store is not None else []
    return build_tool_agent(
        None, runtime, ctx, spec.prompt, spec.max_steps,  # type: ignore[arg-type]
        model_factory=model_factory, checkpointer=checkpointer, summarizer=summarizer,
        store=store, extra_tools=memory,
    )
