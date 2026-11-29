"""Inspect saved agent conversations (threads) in data/foreman.db.

    python scripts/threads.py list
    python scripts/threads.py show    review-1          # notes + transcript of the latest state
    python scripts/threads.py history review-1          # every checkpoint (time travel)
    python scripts/threads.py delete  review-1

Fork from an old checkpoint (time travel) with run_agent.py:
    python scripts/run_agent.py security "Check only the dependencies" --thread review-1 --checkpoint <id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from app.agents.tool_agent import build_tool_agent  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.memory.checkpoint import ThreadIdError, list_threads, open_checkpointer, thread_config  # noqa: E402
from app.tools.base import ToolContext  # noqa: E402
from app.tools.runtime import ToolRuntime  # noqa: E402


def reader_graph(saver):
    """Same graph shape as the agents, never invoked: only used to read state from the checkpointer."""
    return build_tool_agent(None, ToolRuntime(), ToolContext(role="reader"), "", checkpointer=saver)  # type: ignore[arg-type]


def short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def cmd_list(saver) -> None:
    g = reader_graph(saver)
    threads = list_threads(saver)
    if not threads:
        print("No threads yet. Start one: python scripts/run_agent.py <agent> \"task\" --thread NAME")
        return
    print(f"{'THREAD':<28} {'OWNER':<16} {'TURNS':>5} {'MSGS':>5} {'CKPTS':>6}  UPDATED")
    for t in threads:
        st = g.get_state(thread_config(t.thread_id))
        msgs = st.values.get("messages", [])
        turns = sum(isinstance(m, HumanMessage) for m in msgs)
        print(f"{t.thread_id:<28} {st.values.get('owner', '?'):<16} {turns:>5} {len(msgs):>5} {t.checkpoints:>6}  "
              f"{(st.created_at or '')[:19]}{'  (interrupted: --resume)' if st.next else ''}")


def cmd_show(saver, thread_id: str) -> None:
    st = reader_graph(saver).get_state(thread_config(thread_id))
    if not st.values:
        print(f"No thread {thread_id!r}.")
        return
    print(f"thread {thread_id}  owner={st.values.get('owner')}  next={st.next or 'done'}")
    if st.values.get("summary"):
        print("\n--- notes (older turns, summarised) ---\n" + st.values["summary"])
    print("\n--- messages ---")
    for m in st.values.get("messages", []):
        if isinstance(m, HumanMessage):
            print(f"\nUSER: {short(m.content, 300)}")
        elif isinstance(m, AIMessage):
            for c in m.tool_calls:
                print(f"  agent -> {c['name']}({short(json.dumps(c['args']), 100)})")
            if m.content:
                print(f"AGENT: {short(m.content, 600)}")
        elif isinstance(m, ToolMessage):
            print(f"  tool  <- {m.name}: {len(str(m.content))} chars")


def cmd_history(saver, thread_id: str) -> None:
    g = reader_graph(saver)
    rows = list(g.get_state_history(thread_config(thread_id)))
    if not rows:
        print(f"No thread {thread_id!r}.")
        return
    print(f"{'CHECKPOINT ID':<38} {'STEP':>4} {'SOURCE':<7} {'MSGS':>4}  NEXT          LAST MESSAGE")
    for st in rows:  # newest first
        md = st.metadata or {}
        msgs = st.values.get("messages", [])
        last = msgs[-1] if msgs else None
        desc = ""
        if isinstance(last, HumanMessage):
            desc = "user: " + short(last.content, 50)
        elif isinstance(last, AIMessage):
            desc = ("calls " + ", ".join(c["name"] for c in last.tool_calls)) if last.tool_calls else "answer: " + short(last.content, 45)
        elif isinstance(last, ToolMessage):
            desc = f"result of {last.name}"
        print(f"{st.config['configurable']['checkpoint_id']:<38} {md.get('step', '?'):>4} {md.get('source', '?'):<7} "
              f"{len(msgs):>4}  {','.join(st.next) or '-':<13} {desc}")
    print("\nFork from any row: run_agent.py <agent> \"new instruction\" --thread "
          f"{thread_id} --checkpoint <CHECKPOINT ID>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "show", "history", "delete"])
    ap.add_argument("thread", nargs="?")
    args = ap.parse_args()
    if args.command != "list" and not args.thread:
        ap.error(f"{args.command} needs a thread id")
    s = load_settings()
    db = s.data_dir / "foreman.db"
    if not db.exists():
        print(f"No database yet at {db}.")
        return 0
    try:
        with open_checkpointer(db) as saver:
            if args.command == "list":
                cmd_list(saver)
            elif args.command == "show":
                cmd_show(saver, args.thread)
            elif args.command == "history":
                cmd_history(saver, args.thread)
            elif args.command == "delete":
                thread_config(args.thread)  # validate
                if input(f"Delete thread {args.thread!r} and all its checkpoints? [y/N] ").strip().lower() == "y":
                    saver.delete_thread(args.thread)
                    print("Deleted.")
    except ThreadIdError as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
