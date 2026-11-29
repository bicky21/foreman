"""Phase 6: the Foreman orchestrator. A supervisor plans; specialists run in parallel as subgraphs.

    START -> start_turn -> plan --(Send x N)--> worker (specialist subgraph -> reviewer subgraph) --+
                               \\--(no subtasks)--> fallback -------------------------------------+--> synthesize -> END

Key LangGraph ideas:
  * Send (map-reduce): `plan` returns one Send("worker", payload) per subtask. LangGraph runs those
    workers in the SAME super-step, in parallel, each with its own input. Their state updates are
    merged by the `results` reducer. RunnableConfig["max_concurrency"] caps how many run at once
    (free-tier token limits make this matter).
  * Subgraphs: each specialist is a compiled graph with its OWN state schema (messages, steps,
    summary...). The worker node maps parent -> child (instruction -> HumanMessage) and child ->
    parent (final answer + evidence). Compiled without a checkpointer, a child inherits the
    parent's: its steps are saved under their own namespace (worker:<task id>) and the store is
    shared, so long-term memory works inside workers.
  * Per-turn reset: in a persistent thread, `results` must start empty every turn; the custom
    reducer resets when it receives None.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

from app.agents.reviewer import reviewer_notes
from app.agents.tool_agent import final_answer
from app.nodes.planner import Plan, Planner

EVIDENCE_PER_TOOL = 1500
EVIDENCE_PER_WORKER = 8000
HISTORY_CHARS = 3000


def reset_or_add(left: list | None, right: list | None) -> list:
    """Reducer: append, except None resets (used at the start of each turn)."""
    if right is None:
        return []
    return [*(left or []), *right]


class OrchestratorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the user-facing conversation (thread memory)
    task: str
    plan: list[dict]
    results: Annotated[list[dict], reset_or_add]  # one per worker, merged from parallel branches
    answer: str
    trace: Annotated[list[str], reset_or_add]


class WorkerInput(TypedDict):
    index: int
    agent: str
    instruction: str


SpecialistFactory = Callable[[str], Any]  # agent name -> compiled specialist graph (no checkpointer)


HISTORY_SECTION_CHARS = 450  # per agent section of an answer


def _compact_answer(text: str) -> str:
    """Keep the START of every agent section, not the end of the whole answer.

    Live bug: the history kept the last 3,000 chars of the conversation. In a 2-agent answer
    the security section comes first and the support section last, so the planner only saw
    the support report and routed "which of the SECURITY issues is easiest?" to support.
    """
    parts = text.split("\n## ")
    return "\n## ".join(p[:HISTORY_SECTION_CHARS] + (" ..." if len(p) > HISTORY_SECTION_CHARS else "") for p in parts)


def _history(messages: list[AnyMessage]) -> str:
    """Recent user/assistant turns for the planner (tool traffic lives inside the workers)."""
    lines: list[str] = []
    for m in messages[:-1]:
        if isinstance(m, HumanMessage):
            lines.append(f"USER: {m.content}")
        elif isinstance(m, AIMessage) and m.content:
            lines.append(f"ASSISTANT: {_compact_answer(str(m.content))}")
    while lines and sum(len(x) for x in lines) > HISTORY_CHARS:
        lines.pop(0)  # drop whole OLDEST turns, never the start of the latest answer
    return "\n".join(lines)


def collect_evidence(messages: list[AnyMessage]) -> list[dict]:
    """The tool results a worker's answer is based on (for the reviewer, 6.4)."""
    out, used = [], 0
    for m in messages:
        if isinstance(m, ToolMessage):
            text = m.content if isinstance(m.content, str) else str(m.content)
            text = text[:EVIDENCE_PER_TOOL]
            if used + len(text) > EVIDENCE_PER_WORKER:
                break
            used += len(text)
            out.append({"tool": m.name, "output": text})
    return out


def build_orchestrator(planner: Planner, specialist: SpecialistFactory, checkpointer: Any = None, store: Any = None,
                       reviewer: Any = None):
    """`reviewer` = app.agents.reviewer.build_reviewer(model), or None to skip review."""
    graphs: dict[str, Any] = {}

    def specialist_graph(name: str):
        if name not in graphs:
            graphs[name] = specialist(name)
        return graphs[name]

    def start_turn(state: OrchestratorState) -> dict:
        last = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
        task = str(last.content) if last else state.get("task", "")
        return {"task": task, "results": None, "trace": None, "plan": [], "answer": ""}

    def plan(state: OrchestratorState) -> dict:
        t0 = time.perf_counter()
        result, how = planner(state["task"], _history(state.get("messages", [])))
        steps = [f"{s.agent}: {s.instruction[:80]}" for s in result.subtasks]
        return {
            "plan": [s.model_dump() for s in result.subtasks],
            "trace": [f"plan[{how}, {time.perf_counter() - t0:.1f}s] {len(steps)} subtask(s): "
                      + ("; ".join(steps) or result.reason or "none")],
        }

    def fan_out(state: OrchestratorState) -> list[Send] | str:
        if not state.get("plan"):
            return "fallback"
        return [Send("worker", WorkerInput(index=i, agent=s["agent"], instruction=s["instruction"]))
                for i, s in enumerate(state["plan"])]

    def worker(inp: WorkerInput) -> dict:
        """Parent -> child mapping: the instruction becomes the specialist's only user message."""
        t0 = time.perf_counter()
        try:
            out = specialist_graph(inp["agent"]).invoke({"messages": [HumanMessage(inp["instruction"])]})
        except Exception as exc:  # one failing specialist must not sink the others
            return {"results": [{**inp, "answer": f"(the {inp['agent']} agent failed: {type(exc).__name__})",
                                 "ok": False, "tools": [], "evidence": []}],
                    "trace": [f"worker[{inp['agent']}] FAILED: {type(exc).__name__}"]}
        msgs = out.get("messages", [])
        tools = [m.name for m in msgs if isinstance(m, ToolMessage)]
        answer, evidence = final_answer(out), collect_evidence(msgs)
        trace = [f"worker[{inp['agent']}] {len(tools)} tool call(s), {time.perf_counter() - t0:.1f}s"]
        review: dict = {}
        if reviewer is not None and answer.strip():
            t1 = time.perf_counter()
            rv = reviewer.invoke({"task": inp["instruction"], "answer": answer, "evidence": evidence,
                                  "revisions": 0, "log": []})
            answer = rv.get("answer", answer)
            notes = reviewer_notes(rv)
            if notes:
                answer = f"{answer}\n\n{notes}"
            review = {"verdict": rv.get("verdict"), "revisions": rv.get("revisions", 0),
                      "open_issues": len(rv.get("issues", [])) if rv.get("verdict") == "revise" else 0}
            trace.append(f"review[{inp['agent']}] {' -> '.join(rv.get('log', []))} ({time.perf_counter() - t1:.1f}s)")
        return {
            "results": [{**inp, "answer": answer, "ok": True, "tools": tools, "evidence": evidence, "review": review}],
            "trace": trace,
        }

    def fallback(state: OrchestratorState) -> dict:
        return {"answer": "I couldn't match this to one of my specialists (research, coding, security, support). "
                          "Could you say what you'd like done, e.g. 'review exec_demo for security issues'?"}

    def synthesize(state: OrchestratorState) -> dict:
        """Child -> parent mapping. Deterministic join: no extra LLM call (and no new claims) on top of
        what the specialists produced; each section keeps its own agent's evidence."""
        results = sorted(state.get("results", []), key=lambda r: r["index"])
        if state.get("answer"):  # fallback already answered
            answer = state["answer"]
        elif len(results) == 1:
            answer = results[0]["answer"]
        else:
            answer = "\n\n".join(f"## {r['agent'].capitalize()} agent\n_{r['instruction']}_\n\n{r['answer']}"
                                 for r in results)
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    g = StateGraph(OrchestratorState)
    g.add_node("start_turn", start_turn)
    g.add_node("plan", plan)
    g.add_node("worker", worker)
    g.add_node("fallback", fallback)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "start_turn")
    g.add_edge("start_turn", "plan")
    g.add_conditional_edges("plan", fan_out, ["worker", "fallback"])
    g.add_edge("worker", "synthesize")  # waits for ALL parallel workers of the super-step
    g.add_edge("fallback", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile(checkpointer=checkpointer, store=store)


__all__ = ["OrchestratorState", "Plan", "build_orchestrator", "reset_or_add"]
