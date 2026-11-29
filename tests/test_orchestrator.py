"""Phase 6.1-6.3: supervisor planning, parallel specialists (Send), subgraphs, synthesis."""

from __future__ import annotations

import threading
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from app.agents.specialists import build_specialist
from app.graphs.orchestrator import build_orchestrator, reset_or_add
from app.memory.checkpoint import open_checkpointer, thread_config
from app.memory.longterm import namespace, open_store
from app.nodes.planner import Plan, Subtask, keyword_plan, make_llm_planner
from app.observability.audit import MemoryAuditLog
from app.tools.factory import build_default_runtime
from tests.test_agent import ScriptedModel, call


def fixed_planner(*subtasks: tuple[str, str]):
    seen: list[tuple[str, str]] = []

    def planner(task: str, history: str):
        seen.append((task, history))
        return Plan(subtasks=[Subtask(agent=a, instruction=i) for a, i in subtasks]), "test"

    planner.seen = seen  # type: ignore[attr-defined]
    return planner


class FakeSpecialists:
    """Each 'specialist' is a tiny compiled graph that sleeps, then answers."""

    def __init__(self, delays: dict[str, float] | None = None, fail: set[str] | None = None) -> None:
        self.delays, self.fail = delays or {}, fail or set()
        self.active = self.peak = 0
        self.lock = threading.Lock()
        self.inputs: list[tuple[str, str]] = []

    def __call__(self, name: str):
        def node(state):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.inputs.append((name, state["messages"][-1].content))
            try:
                time.sleep(self.delays.get(name, 0.05))
                if name in self.fail:
                    raise RuntimeError("boom")
                return {"messages": [AIMessage(content=f"{name} answer to: {state['messages'][-1].content}")]}
            finally:
                with self.lock:
                    self.active -= 1

        g = StateGraph(MessagesState)
        g.add_node("n", node)
        g.add_edge(START, "n")
        g.add_edge("n", END)
        return g.compile()


def ask(app, text: str, thread: str = "t", **cfg):
    return app.invoke({"messages": [HumanMessage(text)]}, {**thread_config(thread), **cfg})


@pytest.fixture
def saver(tmp_path):
    with open_checkpointer(tmp_path / "f.db") as s:
        yield s


def test_single_subtask_goes_to_the_right_specialist(saver) -> None:
    spec = FakeSpecialists()
    app = build_orchestrator(fixed_planner(("security", "scan exec_demo")), spec, checkpointer=saver)
    out = ask(app, "is exec_demo safe?")
    assert spec.inputs == [("security", "scan exec_demo")]  # child sees ONLY its instruction
    assert out["answer"] == "security answer to: scan exec_demo"
    assert [type(m).__name__ for m in out["messages"]] == ["HumanMessage", "AIMessage"]


def test_subtasks_run_in_parallel_and_keep_plan_order(saver) -> None:
    spec = FakeSpecialists(delays={"security": 0.4, "support": 0.1})  # support finishes first
    app = build_orchestrator(fixed_planner(("security", "audit"), ("support", "health")), spec, checkpointer=saver)
    t0 = time.perf_counter()
    out = ask(app, "audit and check laptop")
    assert time.perf_counter() - t0 < 0.7 and spec.peak == 2  # in parallel, not 0.5 s in sequence
    assert out["answer"].index("## Security agent") < out["answer"].index("## Support agent")  # plan order
    assert [r["agent"] for r in sorted(out["results"], key=lambda r: r["index"])] == ["security", "support"]


def test_max_concurrency_limits_parallel_workers(saver) -> None:
    spec = FakeSpecialists(delays={a: 0.2 for a in ("research", "coding", "security")})
    app = build_orchestrator(fixed_planner(("research", "task a"), ("coding", "task b"), ("security", "task c")), spec,
                             checkpointer=saver)
    ask(app, "three things", max_concurrency=1)
    assert spec.peak == 1  # free-tier friendly: one model conversation at a time


def test_no_subtasks_falls_back_politely(saver) -> None:
    spec = FakeSpecialists()
    out = ask(build_orchestrator(fixed_planner(), spec, checkpointer=saver), "hello!")
    assert "couldn't match" in out["answer"] and spec.inputs == []


def test_one_failing_specialist_does_not_sink_the_others(saver) -> None:
    spec = FakeSpecialists(fail={"support"})
    app = build_orchestrator(fixed_planner(("security", "audit"), ("support", "health")), spec, checkpointer=saver)
    out = ask(app, "both")
    assert "security answer to: audit" in out["answer"] and "support agent failed" in out["answer"]
    assert any("FAILED" in t for t in out["trace"])


def test_results_and_trace_reset_every_turn(saver) -> None:
    spec = FakeSpecialists()
    app = build_orchestrator(fixed_planner(("research", "question")), spec, checkpointer=saver)
    ask(app, "first")
    out = ask(app, "second")
    assert len(out["results"]) == 1 and len(out["trace"]) == 2  # not accumulated from turn 1
    assert [m.content for m in out["messages"] if isinstance(m, HumanMessage)] == ["first", "second"]


def test_planner_sees_the_conversation_to_resolve_references(saver) -> None:
    planner = fixed_planner(("security", "review it"))
    app = build_orchestrator(planner, FakeSpecialists(), checkpointer=saver)
    ask(app, "review exec_demo")
    ask(app, "fix those")
    task, history = planner.seen[-1]
    assert task == "fix those" and "USER: review exec_demo" in history and "ASSISTANT: security answer" in history


def test_reset_or_add_reducer() -> None:
    assert reset_or_add([1], [2]) == [1, 2] and reset_or_add([1, 2], None) == [] and reset_or_add(None, [3]) == [3]


# --- planner -------------------------------------------------------------------


class StructuredFake:
    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc

    def with_structured_output(self, schema):
        from langchain_core.runnables import RunnableLambda

        def run(_):
            if self.exc:
                raise self.exc
            return self.result

        return RunnableLambda(run)


def test_llm_planner_dedupes_and_caps() -> None:
    dup = Plan(subtasks=[Subtask(agent="security", instruction="Audit X"), Subtask(agent="security", instruction="audit x ")])
    plan, how = make_llm_planner(StructuredFake(dup))("audit x", "")
    assert how == "llm" and len(plan.subtasks) == 1


def test_llm_planner_failure_falls_back_to_keywords() -> None:
    plan, how = make_llm_planner(StructuredFake(exc=TimeoutError()))("check this email for phishing", "")
    assert "keyword fallback" in how and plan.subtasks[0].agent == "security"


def test_keyword_plan_unknown_is_empty() -> None:
    assert keyword_plan("banana").subtasks == []


def test_plan_schema_rejects_too_many_subtasks() -> None:
    with pytest.raises(ValueError):
        Plan(subtasks=[Subtask(agent="research", instruction=f"q{i}") for i in range(4)])


# --- real specialists as subgraphs --------------------------------------------------


def test_real_specialist_subgraph_collects_evidence_and_uses_parent_store(tmp_path) -> None:
    ws = tmp_path / "workspace"
    (ws / "exec_demo").mkdir(parents=True)
    (ws / "exec_demo" / "requirements.txt").write_text("jinja2==2.10\n")
    rt = build_default_runtime(workspace_dir=ws, audit=MemoryAuditLog())
    model = ScriptedModel(script=[
        AIMessage(content="", tool_calls=[call("read_file", {"path": "exec_demo/requirements.txt"}, "r")]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "exec_demo pins jinja2 2.10",
                                                            "evidence": "jinja2==2.10"}, "m")]),
        AIMessage(content="exec_demo pins jinja2==2.10 [exec_demo/requirements.txt:1]"),
    ])
    with open_checkpointer(tmp_path / "f.db") as saver, open_store(tmp_path / "m.db") as store:
        def factory(name):  # no checkpointer: the subgraph inherits the orchestrator's
            return build_specialist(name, rt, model_factory=lambda tools: model.bind_tools(tools), store=store)

        app = build_orchestrator(fixed_planner(("security", "what does exec_demo pin?")), factory,
                                 checkpointer=saver, store=store)
        out = ask(app, "what does exec_demo pin?", thread="orch-1")
        [res] = out["results"]
        assert res["tools"] == ["read_file", "remember"]
        assert any("jinja2==2.10" in e["output"] for e in res["evidence"])
        assert len(store.search(namespace("local"))) == 1  # memory written from inside the worker
        namespaces = {r[0] for r in saver.conn.execute("SELECT DISTINCT checkpoint_ns FROM checkpoints")}
        assert "" in namespaces and any(ns.startswith("worker:") for ns in namespaces)  # child steps persisted


def test_planner_history_keeps_every_agent_section(saver) -> None:
    """Live bug: a long 2-agent answer was cut from the END, so the security section vanished."""
    planner = fixed_planner(("security", "audit it"), ("support", "check health"))
    long = FakeSpecialists()
    app = build_orchestrator(planner, long, checkpointer=saver)
    ask(app, "audit exec_demo and check my laptop")
    # make the stored answer long, like the live run (security first, support last)
    state = app.get_state(thread_config("t")).values
    big = "## Security agent\nCRITICAL: jinja2 CVE findings " + "x" * 5000 + "\n\n## Support agent\nswap 52% " + "y" * 5000
    app.update_state(thread_config("t"), {"messages": [AIMessage(content=big, id=state["messages"][-1].id)]})
    ask(app, "Which of the security issues is easiest to fix?")
    _, history = planner.seen[-1]
    assert "jinja2 CVE findings" in history and "swap 52%" in history and len(history) <= 3000
