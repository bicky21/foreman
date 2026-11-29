"""Foreman: one entry point. A supervisor plans, specialist agents run (in parallel when useful).

    python scripts/foreman.py "Audit exec_demo for security problems and check if my laptop is healthy"
    python scripts/foreman.py "Which of those is easiest to fix?" --thread audit-1
    python scripts/foreman.py "..." --concurrency 1        # one specialist at a time (free-tier friendly)

Compare: scripts/run_agent.py talks to ONE specialist directly.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from app.agents.reviewer import build_reviewer  # noqa: E402
from app.agents.specialists import build_specialist  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.graphs.orchestrator import build_orchestrator  # noqa: E402
from app.memory.checkpoint import ThreadIdError, open_checkpointer, thread_config, validate_thread_id  # noqa: E402
from app.memory.longterm import open_store  # noqa: E402
from app.nodes.planner import make_llm_planner  # noqa: E402
from app.security.redaction import redact_obj, redact_text  # noqa: E402
from app.services.llm import LLMConfigError, get_agent_model, get_chat_model  # noqa: E402
from app.tools.base import ToolCallRequest  # noqa: E402
from app.tools.factory import build_default_runtime  # noqa: E402

_STATUS = re.compile(r'status="(\w+)"')
_ask_lock = threading.Lock()  # parallel specialists must not prompt the human at the same time


def ask_human(req: ToolCallRequest) -> bool:
    with _ask_lock:
        print(f"\n  >>> APPROVAL NEEDED: {req.tool} ({req.risk.name}) requested by {req.context.role}")
        body = req.args.get("code") or json.dumps(req.args)
        print("  " + "\n  ".join(str(body).splitlines()))
        return input("  Allow? [y/N] ").strip().lower() in {"y", "yes"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--thread", help="conversation id to continue")
    ap.add_argument("--concurrency", type=int, default=2, help="max specialists running at once (default 2)")
    ap.add_argument("--no-review", action="store_true", help="skip the reviewer (saves 1-3 LLM calls per specialist)")
    args = ap.parse_args()
    try:
        thread_id = validate_thread_id(args.thread or f"foreman-{time.strftime('%Y%m%d-%H%M%S')}")
    except ThreadIdError as exc:
        ap.error(str(exc))

    logging.basicConfig(format="  [log] %(message)s")
    for name in ("groq._base_client", "openai._base_client"):
        logging.getLogger(name).setLevel(logging.INFO)

    s = load_settings()
    runtime = build_default_runtime()
    print(f"foreman  provider={s.llm_provider} model={s.llm_model}  thread={thread_id}  "
          f"concurrency={args.concurrency}  review={'off' if args.no_review else 'on'}")
    with open_checkpointer(s.data_dir / "foreman.db") as saver, open_store(s.data_dir / "memory.db") as store:
        try:
            planner = make_llm_planner(get_chat_model(s))
            summarizer = get_chat_model(s)
        except LLMConfigError as exc:
            print(f"Config error: {exc}")
            return 1

        def specialist(name: str):  # no checkpointer: inherits the orchestrator's (own namespace per worker)
            return build_specialist(name, runtime, model_factory=lambda tools: get_agent_model(tools, s),
                                    approver=ask_human, thread_id=thread_id, store=store, summarizer=summarizer)

        reviewer = None if args.no_review else build_reviewer(get_chat_model(s))
        app = build_orchestrator(planner, specialist, checkpointer=saver, store=store, reviewer=reviewer)
        config = {**thread_config(thread_id), "max_concurrency": max(1, args.concurrency)}
        t0 = time.perf_counter()
        owners: dict[tuple, str] = {}
        try:
            for ns, update in app.stream({"messages": [HumanMessage(args.task)]}, config,
                                         stream_mode="updates", subgraphs=True):
                for delta in update.values():
                    if not isinstance(delta, dict):
                        continue
                    who = owners.get(ns, "foreman")
                    if delta.get("owner"):  # first update from a specialist subgraph tells us who it is
                        owners[ns] = who = delta["owner"].replace("_agent", "")
                    for line in delta.get("trace") or []:
                        print(f"  [{who}] {line}")
                    if not ns:
                        continue
                    for m in delta.get("messages", []):
                        if isinstance(m, AIMessage):
                            for c in m.tool_calls:
                                print(f"  [{who}] -> {c['name']}({json.dumps(redact_obj(c['args']))[:120]})")
                        elif isinstance(m, ToolMessage):
                            st = _STATUS.search(str(m.content))
                            print(f"  [{who}] <- {m.name}: {st.group(1) if st else '?'}")
        except KeyboardInterrupt:
            print(f"\nStopped. Progress is saved in thread {thread_id}.")
            return 130
        except Exception as exc:
            print(f"\nFailed: {type(exc).__name__}: {redact_text(str(exc))[:300]}")
            return 1
        final = app.get_state(thread_config(thread_id)).values
        print("\n" + "=" * 70 + "\n" + (final.get("answer") or "(no answer)") + "\n" + "=" * 70)
        print(f"time {time.perf_counter() - t0:.1f}s  thread={thread_id} (continue with --thread {thread_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
