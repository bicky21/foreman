"""Long-term memory: facts that outlive a thread, each one tied to the tool result that proves it.

Checkpointer vs Store
---------------------
* Checkpointer (Phase 5.1): the full state of ONE thread. Short-term memory.
* Store (here): small items shared ACROSS threads, organised by namespace,
  e.g. ("facts", "local") for one user. Long-term memory.

Why provenance is mandatory
---------------------------
Earlier in this phase a weak fallback model invented a version pin and a "no risk" claim, and
later turns repeated them as facts (memory poisoning). In one thread, time travel removed it.
In LONG-TERM memory a wrong fact would follow every future conversation, so `remember` only
accepts a fact when its `evidence` appears verbatim in a successful tool result in THIS
conversation. The model can't remember its own guesses; only what a tool actually showed.

Remaining risk (documented, not solved): a tool result can contain attacker-written text
(a README, a log line). Provenance makes such a fact traceable to its file and thread, and
recall returns facts fenced as untrusted data; humans review and delete with scripts/memory.py.

Both tools use LangGraph's injection: `state`, `store` and `config` are filled in by ToolNode,
are not part of the schema the model sees, and so can't be forged by the model.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from app.observability.audit import AuditSink
from app.security.policy import ToolPolicy
from app.security.redaction import find_secrets, redact_text
from app.tools.search import Bm25Index, Chunk

MIN_EVIDENCE_CHARS = 12
MAX_FACT_CHARS = 300
MAX_EVIDENCE_CHARS = 400
MAX_FACTS_PER_USER = 500
_WS = re.compile(r"\s+")
# read_file's "  12| " line-number gutters. Stripped wherever they follow a line start, whitespace or a
# quote: a model quoting two lines often joins them on one line ("1| a 2| b"), and both sides of the
# comparison must be normalised the same way.
_LINE_PREFIX = re.compile(r'(?:^|(?<=[\s"]))\d+\|\s?', re.MULTILINE)


@contextmanager
def open_store(db_path: Path) -> Iterator[SqliteStore]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # SqliteStore runs its own BEGIN/COMMIT, so the connection must be in autocommit mode.
    conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None, timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        store = SqliteStore(conn)
        store.setup()
        yield store
    finally:
        conn.close()


def namespace(user_id: str) -> tuple[str, str]:
    return ("facts", user_id)


def _norm(text: str) -> str:
    """Compare text the way a careful human would: ignore whitespace runs and line-number gutters."""
    return _WS.sub(" ", _LINE_PREFIX.sub("", text)).strip().lower()


def _fact_key(fact: str) -> str:
    return hashlib.sha256(_norm(fact).encode()).hexdigest()[:24]


def find_evidence(state: dict, evidence: str) -> ToolMessage | None:
    """The successful ToolMessage in this conversation that contains `evidence`, or None."""
    needle = _norm(evidence)
    for m in reversed(state.get("messages", [])):
        if not isinstance(m, ToolMessage) or m.name in ("remember", "recall"):
            continue
        text = m.content if isinstance(m.content, str) else str(m.content)
        if 'status="ok"' not in text:
            continue  # errors and denials prove nothing
        # Tool output is JSON inside the fence: unescape it so quotes and newlines match.
        haystack = _norm(text.replace('\\"', '"').replace("\\n", "\n"))
        if needle in haystack:
            return m
    return None


def source_ref(state: dict, tool_call_id: str) -> str | None:
    """What the source tool looked at (e.g. exec_demo/requirements.txt), from the call's own arguments."""
    for m in state.get("messages", []):
        for c in getattr(m, "tool_calls", None) or []:
            if c.get("id") == tool_call_id:
                args = c.get("args") or {}
                ref = args.get("path") or args.get("query")
                return str(ref)[:200] if ref else None
    return None


def _fence(status: str, payload: dict[str, Any]) -> str:
    body = json.dumps({"status": status, **payload}, ensure_ascii=False)
    return f'<tool_output tool="memory" status="{status}" untrusted="true">\n{body}\n</tool_output>'


def _search_text(v: dict) -> str:
    return " ".join(str(x) for x in (v.get("fact"), v.get("evidence"), v.get("source_ref"), v.get("source_tool")) if x)


def make_memory_tools(role: str, user_id: str, policy: ToolPolicy, audit: AuditSink) -> list[BaseTool]:
    """remember / recall for one role, or [] where the policy doesn't allow them."""

    def log(tool_name: str, status: str, config: RunnableConfig, args: dict, code: str | None = None) -> None:
        audit.write({"event": "tool_call", "tool": tool_name, "status": status, "error_code": code, "role": role,
                     "user_id": user_id, "thread_id": (config.get("configurable") or {}).get("thread_id"),
                     "args": args})

    @tool
    def remember(
        fact: str,
        evidence: str,
        state: Annotated[dict, InjectedState],
        store: Annotated[BaseStore, InjectedStore()],
        config: RunnableConfig,
    ) -> str:
        """Save a durable fact to long-term memory for future conversations (versions, configuration,
        decisions, confirmed findings). `evidence` must be an EXACT quote (12-400 chars) from a successful
        tool result in this conversation; facts without such evidence are rejected. Never save guesses,
        opinions, or anything the user did not ask to keep."""
        args = {"fact": fact, "evidence": evidence}

        def reject(code: str, msg: str) -> str:
            log("remember", "rejected", config, args, code)
            return _fence("rejected", {"error_code": code, "error": msg})

        fact, evidence = fact.strip(), evidence.strip()
        if not fact or len(fact) > MAX_FACT_CHARS:
            return reject("invalid_fact", f"fact must be 1-{MAX_FACT_CHARS} characters")
        if not MIN_EVIDENCE_CHARS <= len(evidence) <= MAX_EVIDENCE_CHARS:
            return reject("invalid_evidence", f"evidence must be {MIN_EVIDENCE_CHARS}-{MAX_EVIDENCE_CHARS} characters")
        if find_secrets(fact) or find_secrets(evidence):
            return reject("contains_secret", "facts and evidence must not contain credentials")
        source = find_evidence(state, evidence)
        if source is None:
            return reject("evidence_not_found", "the evidence is not an exact quote from a successful tool result "
                          "in this conversation; quote the tool output exactly, or do not save this fact")
        ns = namespace(user_id)
        key = _fact_key(fact)
        existing = store.get(ns, key)
        if existing is None and len(store.search(ns, limit=MAX_FACTS_PER_USER)) >= MAX_FACTS_PER_USER:
            return reject("memory_full", f"long-term memory holds {MAX_FACTS_PER_USER} facts; ask a human to prune it")
        value = {
            "fact": redact_text(fact),
            "evidence": redact_text(evidence),
            "source_tool": source.name,
            "source_ref": source_ref(state, source.tool_call_id),  # searchable: "exec_demo/requirements.txt"
            "source_call_id": source.tool_call_id,
            "thread_id": (config.get("configurable") or {}).get("thread_id"),
            "role": role,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        store.put(ns, key, value)
        log("remember", "ok", config, args)
        return _fence("ok", {"saved": "updated" if existing else "new", "key": key, "source_tool": source.name})

    @tool
    def recall(
        query: str,
        store: Annotated[BaseStore, InjectedStore()],
        config: RunnableConfig,
        limit: int = 5,
    ) -> str:
        """Search long-term memory (facts saved in earlier conversations). Each fact comes with its
        evidence and source. Facts may be outdated: re-check with a tool before relying on one for a
        decision. An empty query returns the most recent facts."""
        limit = max(1, min(int(limit), 10))
        items = store.search(namespace(user_id), limit=MAX_FACTS_PER_USER)
        recent = sorted(items, key=lambda it: it.value.get("saved_at", ""), reverse=True)
        note = None
        chosen = []
        if query.strip() and items:
            # One shared word is enough here: facts are short and few, missing one costs more than an
            # extra one (the agent re-checks). A live run with the 2-of-3 document rule found NOTHING
            # for "exec_demo pinned versions" although 3 matching facts existed.
            idx = Bm25Index([Chunk(it.key, 0, 0, None, _search_text(it.value)) for it in items])
            by_key = {it.key: it for it in items}
            chosen = [by_key[c.file] for _, c in idx.search(query, limit, min_match=1)]
            if not chosen:
                note = "no fact shares a word with the query; these are the most recent facts instead"
        if not chosen:
            chosen = recent[:limit]
        facts = [{"fact": it.value["fact"], "evidence": it.value["evidence"], "source_tool": it.value["source_tool"],
                  "source_ref": it.value.get("source_ref"), "thread_id": it.value.get("thread_id"),
                  "saved_at": it.value.get("saved_at")} for it in chosen]
        log("recall", "ok", config, {"query": query, "limit": limit})
        payload: dict[str, Any] = {"query": query, "facts": facts, "total_facts": len(items)}
        if note:
            payload["note"] = note
        return _fence("ok", payload)

    return [t for t in (remember, recall) if policy.allows(role, t.name)]
