"""Durable agent state: a SQLite checkpointer plus thread helpers.

How LangGraph persistence works
-------------------------------
Compile a graph with a checkpointer and pass {"configurable": {"thread_id": ...}}
on every call. After EVERY super-step (each node that runs), LangGraph saves a
checkpoint: the full state values, which node runs next, and pending writes.

  * Same thread_id later       -> the graph loads the latest checkpoint and continues the conversation
  * Process killed mid-run      -> invoke(None, config) resumes from the last saved step
  * get_state_history(config)   -> every past checkpoint: replay or fork from any of them ("time travel")

A thread is one conversation. Different threads never see each other's state.
PostgreSQL (Phase 9) uses the same interface: PostgresSaver instead of SqliteSaver.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


class ThreadIdError(ValueError):
    pass


def validate_thread_id(thread_id: str) -> str:
    """Thread ids end up in logs, URLs (Phase 8) and SQL parameters: keep them boring."""
    if not _THREAD_ID.match(thread_id or ""):
        raise ThreadIdError("thread id must be 1-64 chars: letters, digits, '.', '_' or '-', starting with a letter/digit")
    return thread_id


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": validate_thread_id(thread_id)}}


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    new = not db_path.exists()
    # check_same_thread=False: LangGraph may touch the saver from worker threads (ToolNode runs tools
    # in parallel). SqliteSaver serialises access with its own lock.
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
    conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL, much faster than FULL
    conn.execute("PRAGMA busy_timeout=30000")
    if new:
        os.chmod(db_path, 0o600)  # conversations can contain private data: owner-only
    return conn


@contextmanager
def open_checkpointer(db_path: Path) -> Iterator[SqliteSaver]:
    conn = connect(db_path)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


@dataclass(frozen=True)
class ThreadInfo:
    thread_id: str
    checkpoints: int
    last_checkpoint_id: str


def list_threads(saver: SqliteSaver) -> list[ThreadInfo]:
    """All threads, most recent first. (Checkpoint ids are time-ordered UUIDv6, so MAX = latest.)"""
    rows = saver.conn.execute(
        "SELECT thread_id, COUNT(*), MAX(checkpoint_id) FROM checkpoints "
        "WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
    ).fetchall()
    return [ThreadInfo(t, n, last) for t, n, last in rows]
