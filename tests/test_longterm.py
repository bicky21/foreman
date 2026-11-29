"""Phase 5.6: long-term memory that only accepts facts proven by a tool result."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.specialists import build_specialist
from app.agents.tool_agent import build_tool_agent
from app.memory.checkpoint import open_checkpointer, thread_config
from app.memory.longterm import make_memory_tools, namespace, open_store
from app.observability.audit import MemoryAuditLog
from app.security.policy import DEFAULT_POLICY, RolePolicy, ToolPolicy
from app.tools.base import ToolContext
from app.tools.factory import build_default_runtime
from tests.test_agent import ScriptedModel, call

REQS = "jinja2==2.10\nrequests==2.19.0\n"
APP = 'import subprocess\nsubprocess.run("ping -c 1 " + host, shell=True)\n'


@pytest.fixture
def rt(tmp_path):
    ws = tmp_path / "workspace"
    (ws / "exec_demo").mkdir(parents=True)
    (ws / "exec_demo" / "requirements.txt").write_text(REQS)
    (ws / "exec_demo" / "app.py").write_text(APP)
    return build_default_runtime(workspace_dir=ws, audit=MemoryAuditLog())


@pytest.fixture
def stores(tmp_path):
    with open_checkpointer(tmp_path / "f.db") as saver, open_store(tmp_path / "m.db") as store:
        yield saver, store


ROLE = "security_agent"


def run(rt, stores, script, thread="t1", user="local", task="go"):
    saver, store = stores
    model = ScriptedModel(script=script)
    mem = make_memory_tools(ROLE, user, rt.policy, rt.audit)
    g = build_tool_agent(model, rt, ToolContext(ROLE, thread_id=thread), "x", checkpointer=saver,
                         store=store, extra_tools=mem)
    out = g.invoke({"messages": [HumanMessage(task)]}, thread_config(thread))
    return out, model


def tool_results(out, name):
    return [m.content for m in out["messages"] if isinstance(m, ToolMessage) and m.name == name]


READ = call("read_file", {"path": "exec_demo/requirements.txt"}, "r1")


def test_fact_with_exact_evidence_is_saved_with_provenance(rt, stores) -> None:
    out, _ = run(rt, stores, [
        AIMessage(content="", tool_calls=[READ]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "exec_demo pins jinja2 2.10",
                                                            "evidence": "jinja2==2.10"}, "m1")]),
        AIMessage(content="saved"),
    ])
    assert 'status="ok"' in tool_results(out, "remember")[0]
    [item] = stores[1].search(namespace("local"))
    v = item.value
    assert (v["fact"], v["evidence"], v["source_tool"], v["source_call_id"], v["thread_id"], v["role"]) == (
        "exec_demo pins jinja2 2.10", "jinja2==2.10", "read_file", "r1", "t1", ROLE)


def test_evidence_with_quotes_and_line_numbers_still_matches(rt, stores) -> None:
    quote = '1| import subprocess 2| subprocess.run("ping -c 1 " + host, shell=True)'
    out, _ = run(rt, stores, [
        AIMessage(content="", tool_calls=[call("read_file", {"path": "exec_demo/app.py"}, "r")]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "app.py uses shell=True", "evidence": quote}, "m")]),
        AIMessage(content="ok"),
    ])
    assert 'status="ok"' in tool_results(out, "remember")[0]


@pytest.mark.parametrize("evidence,code", [
    ("jinja2==3.1.6 is installed", "evidence_not_found"),  # invented
    ("short", "invalid_evidence"),
    ("gsk_" + "A1b2C3d4" * 6, "contains_secret"),
])
def test_unproven_or_unsafe_facts_are_rejected(rt, stores, evidence, code) -> None:
    out, _ = run(rt, stores, [
        AIMessage(content="", tool_calls=[READ]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "something", "evidence": evidence}, "m")]),
        AIMessage(content="ok"),
    ])
    res = tool_results(out, "remember")[0]
    assert 'status="rejected"' in res and code in res
    assert stores[1].search(namespace("local")) == []
    assert [e["error_code"] for e in rt.audit.events if e["tool"] == "remember"] == [code]  # audited


def test_model_cannot_launder_its_own_claim(rt, stores) -> None:
    """The live poisoning case: a claim that only ever appeared in an AI answer must not be saveable."""
    out, _ = run(rt, stores, [
        AIMessage(content="Pin langgraph==1.2.3, it has no risk."),  # turn 1: model says it
    ])
    out, _ = run(rt, stores, [
        AIMessage(content="", tool_calls=[call("remember", {"fact": "pin langgraph", "evidence": "langgraph==1.2.3, it has no risk"}, "m")]),
        AIMessage(content="ok"),
    ], task="remember that")
    assert "evidence_not_found" in tool_results(out, "remember")[0]


def test_failed_tool_results_prove_nothing(rt, stores) -> None:
    out, _ = run(rt, stores, [
        AIMessage(content="", tool_calls=[call("read_file", {"path": "../etc/passwd"}, "bad")]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "x", "evidence": "resolves outside the workspace"}, "m")]),
        AIMessage(content="ok"),
    ])
    assert "evidence_not_found" in tool_results(out, "remember")[0]


def test_facts_are_recalled_in_another_thread_with_their_source(rt, stores) -> None:
    run(rt, stores, [
        AIMessage(content="", tool_calls=[READ]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "exec_demo pins requests 2.19.0",
                                                            "evidence": "requests==2.19.0"}, "m")]),
        AIMessage(content="saved"),
    ], thread="monday")
    out, model = run(rt, stores, [
        AIMessage(content="", tool_calls=[call("recall", {"query": "requests version"}, "q")]),
        AIMessage(content="It pins requests 2.19.0 (from monday)."),
    ], thread="tuesday")
    res = tool_results(out, "recall")[0]
    assert "requests 2.19.0" in res and '"thread_id": "monday"' in res and 'untrusted="true"' in res


def test_users_do_not_share_memory(rt, stores) -> None:
    run(rt, stores, [AIMessage(content="", tool_calls=[READ]),
                     AIMessage(content="", tool_calls=[call("remember", {"fact": "alice fact", "evidence": "jinja2==2.10"}, "m")]),
                     AIMessage(content="ok")], user="alice")
    out, _ = run(rt, stores, [AIMessage(content="", tool_calls=[call("recall", {"query": "fact"}, "q")]),
                              AIMessage(content="ok")], thread="b", user="bob")
    assert '"facts": []' in tool_results(out, "recall")[0]


def test_same_fact_twice_updates_instead_of_duplicating(rt, stores) -> None:
    rem = lambda cid: AIMessage(content="", tool_calls=[call("remember", {"fact": "Jinja pinned  2.10", "evidence": "jinja2==2.10"}, cid)])  # noqa: E731
    run(rt, stores, [AIMessage(content="", tool_calls=[READ]), rem("a"), AIMessage(content="1")])
    out, _ = run(rt, stores, [AIMessage(content="", tool_calls=[call("read_file", {"path": "exec_demo/requirements.txt", "max_lines": 5}, "r2")]),
                              AIMessage(content="", tool_calls=[call("remember", {"fact": "jinja pinned 2.10", "evidence": "jinja2==2.10"}, "b")]),
                              AIMessage(content="2")], thread="t2")
    assert '"saved": "updated"' in tool_results(out, "remember")[0]
    assert len(stores[1].search(namespace("local"))) == 1


def test_injected_parameters_are_invisible_to_the_model(rt) -> None:
    remember, recall = make_memory_tools(ROLE, "local", rt.policy, rt.audit)
    assert set(remember.tool_call_schema.model_json_schema()["properties"]) == {"fact", "evidence"}
    assert set(recall.tool_call_schema.model_json_schema()["properties"]) == {"query", "limit"}


def test_policy_controls_memory_tools(rt) -> None:
    no_mem = ToolPolicy(roles={"reader": RolePolicy(frozenset({"read_file"}))})
    assert make_memory_tools("reader", "local", no_mem, rt.audit) == []
    assert {t.name for t in make_memory_tools(ROLE, "local", DEFAULT_POLICY, rt.audit)} == {"remember", "recall"}


def test_specialist_gets_memory_tools_only_with_a_store(rt, stores) -> None:
    model = ScriptedModel(script=[AIMessage(content="hi")])
    build_specialist("research", rt, model_factory=lambda tools: model.bind_tools(tools), store=stores[1])
    assert {"remember", "recall"} <= set(model.bound)
    build_specialist("research", rt, model_factory=lambda tools: model.bind_tools(tools))
    assert "remember" not in model.bound


def test_recall_finds_facts_by_project_name_and_plurals(rt, stores) -> None:
    """Live bug: recall('exec_demo pinned versions') returned [] while 3 matching facts existed."""
    run(rt, stores, [
        AIMessage(content="", tool_calls=[READ]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "jinja2 pinned version 2.10", "evidence": "jinja2==2.10"}, "m")]),
        AIMessage(content="ok"),
    ], thread="mem-1")
    [item] = stores[1].search(namespace("local"))
    assert item.value["source_ref"] == "exec_demo/requirements.txt"
    for query in ("exec_demo pinned versions", "exec_demo"):
        out, _ = run(rt, stores, [AIMessage(content="", tool_calls=[call("recall", {"query": query}, "q")]),
                                  AIMessage(content="ok")], thread=f"t-{len(query)}")
        res = tool_results(out, "recall")[0]
        assert "jinja2 pinned version 2.10" in res and '"note"' not in res, query


def test_recall_falls_back_to_recent_facts_with_a_note(rt, stores) -> None:
    run(rt, stores, [
        AIMessage(content="", tool_calls=[READ]),
        AIMessage(content="", tool_calls=[call("remember", {"fact": "jinja2 pinned version 2.10", "evidence": "jinja2==2.10"}, "m")]),
        AIMessage(content="ok"),
    ])
    out, _ = run(rt, stores, [AIMessage(content="", tool_calls=[call("recall", {"query": "kubernetes cluster"}, "q")]),
                              AIMessage(content="ok")], thread="other")
    res = tool_results(out, "recall")[0]
    assert "jinja2 pinned version 2.10" in res and "most recent facts" in res  # never "empty" when facts exist
