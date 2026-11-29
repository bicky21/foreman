"""Phase 5.1-5.4: durable threads, resume after crash, summarisation, time travel."""

from __future__ import annotations

import stat

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.tool_agent import build_tool_agent, final_answer
from app.memory.checkpoint import ThreadIdError, list_threads, open_checkpointer, thread_config
from app.observability.audit import MemoryAuditLog
from app.tools.base import ToolContext
from app.tools.factory import build_default_runtime
from tests.test_agent import ScriptedModel, call

FAKE_KEY = "gsk_" + "Mem0ryLeakCheck9" * 3


@pytest.fixture
def rt(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "docs").mkdir(parents=True)
    (ws / "docs" / "a.md").write_text("# Audit\n\nEvery call is logged.\n")
    (ws / "config.py").write_text(f'API_KEY = "{FAKE_KEY}"\n')
    return build_default_runtime(workspace_dir=ws, audit=MemoryAuditLog())


@pytest.fixture
def db(tmp_path):
    return tmp_path / "data" / "foreman.db"


CTX = ToolContext("research_agent")


def agent(rt, saver, script, **kw):
    model = ScriptedModel(script=script)
    return build_tool_agent(model, rt, CTX, "You research.", checkpointer=saver, **kw), model


def test_conversation_survives_a_process_restart(rt, db) -> None:
    with open_checkpointer(db) as saver:  # "process 1"
        g, _ = agent(rt, saver, [AIMessage(content="", tool_calls=[call("search_docs", {"query": "audit"}, "c1")]),
                                 AIMessage(content="Every call is logged [docs/a.md:1-3].")])
        g.invoke({"messages": [HumanMessage("How is auditing done?")]}, thread_config("t1"))

    with open_checkpointer(db) as saver:  # "process 2": new connection, new graph object
        g, model = agent(rt, saver, [AIMessage(content="It's one JSON line per call, as I said.")])
        out = g.invoke({"messages": [HumanMessage("Remind me what you found?")]}, thread_config("t1"))
    seen = model.seen[0]
    assert any(isinstance(m, HumanMessage) and m.content == "How is auditing done?" for m in seen)
    assert any(isinstance(m, ToolMessage) for m in seen)  # earlier tool results came back from disk
    assert final_answer(out) == "It's one JSON line per call, as I said."
    assert sum(isinstance(m, HumanMessage) for m in out["messages"]) == 2


def test_threads_are_isolated(rt, db) -> None:
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="secret plan A")])
        g.invoke({"messages": [HumanMessage("thread A")]}, thread_config("a"))
        g2, model = agent(rt, saver, [AIMessage(content="hi")])
        g2.invoke({"messages": [HumanMessage("thread B")]}, thread_config("b"))
        assert not any("plan A" in str(m.content) for m in model.seen[0])
        assert {t.thread_id for t in list_threads(saver)} == {"a", "b"}


def test_step_budget_resets_every_turn(rt, db) -> None:
    turn = [AIMessage(content="", tool_calls=[call("list_files", {}, "x")]), AIMessage(content="done")]
    with open_checkpointer(db) as saver:
        g, model = agent(rt, saver, [*turn, AIMessage(content="", tool_calls=[call("list_files", {}, "y")]),
                                     AIMessage(content="done again")], max_steps=2)
        g.invoke({"messages": [HumanMessage("1")]}, thread_config("t"))
        out = g.invoke({"messages": [HumanMessage("2")]}, thread_config("t"))
    assert final_answer(out) == "done again" and out["steps"] == 2  # not 4: turn 2 got its own budget


def test_duplicate_guard_is_per_turn(rt, db) -> None:
    """Turn 2 'I changed the files, check again' must really re-run the tool."""
    same = {"query": "audit"}
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="", tool_calls=[call("search_docs", same, "a")]), AIMessage(content="1"),
                                 AIMessage(content="", tool_calls=[call("search_docs", same, "b")]), AIMessage(content="2")])
        g.invoke({"messages": [HumanMessage("first")]}, thread_config("t"))
        g.invoke({"messages": [HumanMessage("I edited the docs, search again")]}, thread_config("t"))
    assert [e["tool"] for e in rt.audit.events].count("search_docs") == 2


def test_resume_after_crash_does_not_rerun_finished_tools(rt, db) -> None:
    class Crash(Exception):
        pass

    class CrashingModel(ScriptedModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if len(self.seen) == 1:  # second model call: the "laptop dies"
                self.seen.append(messages)
                raise Crash("power cut")
            return super()._generate(messages, stop, run_manager, **kw)

    with open_checkpointer(db) as saver:
        model = CrashingModel(script=[AIMessage(content="", tool_calls=[call("search_docs", {"query": "audit"}, "c")])])
        g = build_tool_agent(model, rt, CTX, "x", checkpointer=saver)
        with pytest.raises(Crash):
            g.invoke({"messages": [HumanMessage("q")]}, thread_config("t"))
        state = g.get_state(thread_config("t"))
        assert state.next == ("agent",)  # saved right after the tool ran, waiting for the model

    with open_checkpointer(db) as saver:  # restart, resume with invoke(None)
        g, _ = agent(rt, saver, [AIMessage(content="recovered answer")])
        out = g.invoke(None, thread_config("t"))
    assert final_answer(out) == "recovered answer"
    assert [e["tool"] for e in rt.audit.events].count("search_docs") == 1  # not run again


def test_long_thread_is_summarised_at_a_turn_boundary(rt, db) -> None:
    summarizer = ScriptedModel(script=[AIMessage(content="- user asked about auditing\n- found: one JSON line per call")])
    big = "x" * 3000
    script = []
    for i in range(4):
        script += [AIMessage(content="", tool_calls=[call("list_files", {"pattern": f"*{i}"}, f"c{i}")]),
                   AIMessage(content=f"answer {i} {big}")]
    with open_checkpointer(db) as saver:
        g, model = agent(rt, saver, script, summarizer=summarizer, summarize_after_chars=8_000)
        for i in range(4):
            out = g.invoke({"messages": [HumanMessage(f"question {i}")]}, thread_config("t"))
    msgs = out["messages"]
    assert out["summary"].startswith("- user asked about auditing")
    assert isinstance(msgs[0], HumanMessage)  # cut at a turn boundary: no orphan ToolMessage first
    assert [m.content for m in msgs if isinstance(m, HumanMessage)] == ["question 2", "question 3"]
    ids_called = {c["id"] for m in msgs if isinstance(m, AIMessage) for c in m.tool_calls}
    assert ids_called == {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    last_prompt = model.seen[-1]
    notes = [m for m in last_prompt if isinstance(m, SystemMessage) and "conversation_notes" in m.content]
    assert notes and 'untrusted="true"' in notes[0].content
    assert "one JSON line per call" not in last_prompt[0].content  # NOT merged into the system prompt


def test_failing_summarizer_never_breaks_the_turn(rt, db) -> None:
    class Broken(ScriptedModel):
        def _generate(self, *a, **k):
            raise RuntimeError("summariser down")

    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="ok " * 3000) for _ in range(4)],
                     summarizer=Broken(script=[]), summarize_after_chars=1_000)
        for i in range(4):
            out = g.invoke({"messages": [HumanMessage(f"q{i}")]}, thread_config("t"))
    assert final_answer(out).startswith("ok") and "summary" not in out
    assert sum(isinstance(m, HumanMessage) for m in out["messages"]) == 4  # nothing dropped


def test_time_travel_fork_keeps_original_history(rt, db) -> None:
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="answer one"), AIMessage(content="answer two"),
                                 AIMessage(content="forked answer")])
        g.invoke({"messages": [HumanMessage("one")]}, thread_config("t"))
        g.invoke({"messages": [HumanMessage("two")]}, thread_config("t"))
        history = list(g.get_state_history(thread_config("t")))
        after_one = next(h for h in history if not h.next and final_answer(h.values) == "answer one")
        cfg = {"configurable": {"thread_id": "t", "checkpoint_id": after_one.config["configurable"]["checkpoint_id"]}}
        g.invoke({"messages": [HumanMessage("two, but different")]}, cfg)
        latest = g.get_state(thread_config("t")).values
        assert len(list(g.get_state_history(thread_config("t")))) > len(history)  # old branch still stored
        old = g.get_state({"configurable": {"thread_id": "t", "checkpoint_id": history[0].config["configurable"]["checkpoint_id"]}})
    users = [m.content for m in latest["messages"] if isinstance(m, HumanMessage)]
    assert users == ["one", "two, but different"] and final_answer(latest) == "forked answer"
    assert final_answer(old.values) == "answer two"  # the original timeline is still readable


def test_owner_is_recorded(rt, db) -> None:
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="hi")])
        g.invoke({"messages": [HumanMessage("q")]}, thread_config("t"))
        assert g.get_state(thread_config("t")).values["owner"] == "research_agent"


def test_database_is_private_and_holds_no_raw_secrets(rt, db) -> None:
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content="", tool_calls=[call("read_file", {"path": "config.py"}, "r")]),
                                 AIMessage(content="I read it.")])
        g.invoke({"messages": [HumanMessage("read config.py")]}, thread_config("t"))
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    raw = b"".join(p.read_bytes() for p in db.parent.glob("foreman.db*"))  # db + WAL files
    assert FAKE_KEY.encode() not in raw  # tool output was redacted before it was ever stored
    assert b"REDACTED" in raw


@pytest.mark.parametrize("bad", ["", "../etc", "a b", "x" * 65, "-start", "semi;colon"])
def test_thread_id_validation(bad) -> None:
    with pytest.raises(ThreadIdError):
        thread_config(bad)


def test_active_branch_after_fork(rt, db) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("threads_cli", Path(__file__).parent.parent / "scripts" / "threads.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    with open_checkpointer(db) as saver:
        g, _ = agent(rt, saver, [AIMessage(content=f"a{i}") for i in range(3)])
        g.invoke({"messages": [HumanMessage("one")]}, thread_config("t"))
        g.invoke({"messages": [HumanMessage("two")]}, thread_config("t"))
        rows = list(g.get_state_history(thread_config("t")))
        pre_two = next(r for r in rows if r.metadata["source"] == "input" and r.values.get("messages"))
        abandoned = {r.config["configurable"]["checkpoint_id"] for r in rows if r.metadata["step"] > pre_two.metadata["step"]}
        g.invoke({"messages": [HumanMessage("two, redone")]},
                 {"configurable": {"thread_id": "t", "checkpoint_id": pre_two.config["configurable"]["checkpoint_id"]}})
        active = cli.active_branch(list(g.get_state_history(thread_config("t"))))
    assert pre_two.config["configurable"]["checkpoint_id"] in active
    assert not active & abandoned  # the old turn-two checkpoints are on the other branch
