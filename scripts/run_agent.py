"""Run one Foreman specialist agent on a task, with live progress and approval prompts.

    python scripts/run_agent.py security "Review workspace/exec_demo for security problems"
    python scripts/run_agent.py support  "My laptop feels slow, what's wrong?"
    python scripts/run_agent.py research "How does the tool runtime handle timeouts?"
    python scripts/run_agent.py coding   "Lint exec_demo/vuln_app.py and explain the worst issue"

Memory (Phase 5): add --thread NAME to keep a conversation across runs.
    python scripts/run_agent.py security "Review exec_demo" --thread review-1
    python scripts/run_agent.py security "Which of those issues is easiest to fix?" --thread review-1
    python scripts/run_agent.py security --thread review-1 --resume     # continue a run that was killed
    python scripts/threads.py list | show review-1 | history review-1

Uses FOREMAN_LLM_PROVIDER from .env (groq recommended), falling back to
FOREMAN_LLM_FALLBACK_MODEL on Ollama if the cloud call fails.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from app.agents.specialists import SPECIALISTS, build_specialist  # noqa: E402
from app.agents.tool_agent import final_answer  # noqa: E402
from app.memory.checkpoint import ThreadIdError, open_checkpointer, thread_config, validate_thread_id  # noqa: E402
from app.memory.longterm import open_store  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.security.redaction import redact_obj, redact_text  # noqa: E402
from app.services.llm import LLMConfigError, get_agent_model, get_chat_model  # noqa: E402
from app.tools.base import ToolCallRequest  # noqa: E402
from app.tools.factory import build_default_runtime  # noqa: E402

_STATUS = re.compile(r'status="(\w+)"')


def ask_human(req: ToolCallRequest) -> bool:
    print(f"\n  >>> APPROVAL NEEDED: {req.tool} ({req.risk.name}) requested by {req.context.role}")
    if "code" in req.args:
        print("  " + "\n  ".join(req.args["code"].splitlines()))
    else:
        print("  " + json.dumps(req.args))
    return input("  Allow? [y/N] ").strip().lower() in {"y", "yes"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent", choices=sorted(SPECIALISTS))
    ap.add_argument("task", nargs="?", help="what to do (omit with --resume)")
    ap.add_argument("--thread", help="conversation id to continue (saved in data/foreman.db)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run of --thread")
    ap.add_argument("--checkpoint", help="time travel: fork --thread from this checkpoint id (see threads.py history)")
    args = ap.parse_args()
    if args.checkpoint and not args.thread:
        ap.error("--checkpoint needs --thread")
    if args.resume and not args.thread:
        ap.error("--resume needs --thread")
    if not args.resume and not args.task:
        ap.error("give a task (or --thread NAME --resume)")
    try:
        thread_id = validate_thread_id(args.thread or f"cli-{time.strftime('%Y%m%d-%H%M%S')}")
    except ThreadIdError as exc:
        ap.error(str(exc))

    s = load_settings()
    # Surface the provider SDK's own retry messages (e.g. "Retrying request in 7s" on a 429),
    # which otherwise look like an unexplained freeze.
    logging.basicConfig(format="  [log] %(message)s")  # SDK retries and fallback reasons
    for name in ("groq._base_client", "openai._base_client", "anthropic._base_client"):
        logging.getLogger(name).setLevel(logging.INFO)
    print(f"agent={args.agent}  provider={s.llm_provider}  model={s.llm_model}  "
          f"fallback={s.llm_fallback_model or 'none'}  workspace={s.workspace_dir}")
    runtime = build_default_runtime()
    with open_checkpointer(s.data_dir / "foreman.db") as saver, open_store(s.data_dir / "memory.db") as store:
        try:
            graph = build_specialist(args.agent, runtime, model_factory=lambda tools: get_agent_model(tools, s),
                                     approver=ask_human, thread_id=thread_id, checkpointer=saver,
                                     summarizer=get_chat_model(s), store=store)
        except LLMConfigError as exc:
            print(f"Config error: {exc}")
            return 1
        config = thread_config(thread_id)
        if args.checkpoint:
            # Time travel: load the state as it was at that checkpoint. Running from here writes NEW
            # checkpoints on a branch; the original history stays intact (it's a fork, not an undo).
            config["configurable"]["checkpoint_id"] = args.checkpoint
        prior = graph.get_state(config)
        if args.checkpoint and prior.created_at is None:
            print(f"No checkpoint {args.checkpoint!r} in thread {thread_id!r} (see: scripts/threads.py history {thread_id})")
            return 1
        if args.checkpoint and not prior.values.get("messages"):
            print("Note: this checkpoint is the EMPTY start of the thread: the agent will see no earlier turns, "
                  "so words like 'those' or 'it' have nothing to refer to.")
        if args.resume:
            if not prior.next:
                print(f"Thread {thread_id!r} has nothing to resume (last run finished).")
                return 1
            print(f"resuming thread {thread_id!r} at node {prior.next}")
            graph_input = None  # None = continue from the last checkpoint
        elif prior.values.get("owner") not in (None, SPECIALISTS[args.agent].role):
            print(f"Thread {thread_id!r} belongs to {prior.values['owner']}; use that agent or a new thread.")
            return 1
        else:
            turns = sum(1 for m in prior.values.get("messages", []) if isinstance(m, HumanMessage))
            print(f"thread={thread_id} ({'new' if not prior.values else f'continuing, {turns} earlier turn(s)'})")
            graph_input = {"messages": [HumanMessage(args.task)]}
        return _run(graph, graph_input, config, s, thread_id)


def _run(graph, graph_input, config, s, thread_id: str) -> int:
    t0 = time.perf_counter()
    state: dict = {}
    try:
        _stream(graph, graph_input, config, state, s.llm_model)
    except KeyboardInterrupt:
        print(f"\nStopped by user. Progress is saved: continue with --thread {thread_id} --resume")
        return 130
    except Exception as exc:  # provider/network errors: explain instead of a traceback
        name = type(exc).__name__
        hint = {
            "AuthenticationError": "GROQ_API_KEY is wrong or revoked: create a new key at console.groq.com.",
            "RateLimitError": "Free-tier limit reached: wait a minute, or set FOREMAN_LLM_FALLBACK_MODEL=qwen3.5:4b.",
            "APIConnectionError": "Can't reach the provider: check your internet, or use the Ollama fallback.",
            "NotFoundError": "Model id not found: check FOREMAN_LLM_MODEL against the provider's model list.",
        }.get(name, "See the message above; run with a smaller task or check .env.")
        print(f"\nLLM call failed: {name}: {redact_text(str(exc))[:300]}\nHint: {hint}")
        print(f"Progress is saved: retry with --thread {thread_id} --resume")
        return 1
    answer = final_answer(graph.get_state(thread_config(thread_id)).values)  # latest, even after a fork
    print("\n" + "=" * 70 + "\n" + (answer or "(no answer)") + "\n" + "=" * 70)
    print(f"time {time.perf_counter() - t0:.1f}s, tokens ~{state.get('tokens', 0)}, thread={thread_id} "
          f"(continue with --thread {thread_id})")
    return 0


def _stream(graph, graph_input, config, state: dict, primary_model: str) -> None:
    t_last = time.perf_counter()
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        now = time.perf_counter()
        took, t_last = now - t_last, now
        for node, delta in update.items():
            if not isinstance(delta, dict):
                continue
            if delta.get("summary"):
                print(f"  [{node}] folded older turns into notes ({len(delta['summary'])} chars)")
            for m in delta.get("messages", []):
                if not isinstance(m, (AIMessage, ToolMessage)):
                    continue
                if isinstance(m, AIMessage):
                    tok = (m.usage_metadata or {}).get("total_tokens", 0)
                    state["tokens"] = state.get("tokens", 0) + tok
                    meta = m.response_metadata or {}
                    served_by = meta.get("model_name") or meta.get("model")
                    if served_by is None:  # written by our code (e.g. step-limit note), not by a model
                        print(f"  [{node}] (no model call)")
                    else:
                        flag = "" if primary_model in served_by else "  <-- FALLBACK"
                        print(f"  [{node}] model={served_by} {took:.1f}s {tok} tokens{flag}")
                    for c in m.tool_calls:
                        print(f"  [{node}] -> {c['name']}({json.dumps(redact_obj(c['args']))[:160]})")
                elif isinstance(m, ToolMessage):
                    text = str(m.content)
                    st = _STATUS.search(text)
                    label = "duplicate, reused" if text.startswith("[duplicate call") else (st.group(1) if st else "not run")
                    print(f"  [{node}] <- {m.name}: {label} ({len(text)} chars, {took:.1f}s)")


if __name__ == "__main__":
    raise SystemExit(main())
