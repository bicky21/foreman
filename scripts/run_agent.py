"""Run one Foreman specialist agent on a task, with live progress and approval prompts.

    python scripts/run_agent.py security "Review workspace/exec_demo for security problems"
    python scripts/run_agent.py support  "My laptop feels slow, what's wrong?"
    python scripts/run_agent.py research "How does the tool runtime handle timeouts?"
    python scripts/run_agent.py coding   "Lint exec_demo/vuln_app.py and explain the worst issue"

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
from app.config import load_settings  # noqa: E402
from app.security.redaction import redact_obj, redact_text  # noqa: E402
from app.services.llm import LLMConfigError, get_agent_model  # noqa: E402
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
    ap.add_argument("task")
    args = ap.parse_args()

    s = load_settings()
    # Surface the provider SDK's own retry messages (e.g. "Retrying request in 7s" on a 429),
    # which otherwise look like an unexplained freeze.
    logging.basicConfig(format="  [sdk] %(message)s")
    for name in ("groq._base_client", "openai._base_client", "anthropic._base_client"):
        logging.getLogger(name).setLevel(logging.INFO)
    print(f"agent={args.agent}  provider={s.llm_provider}  model={s.llm_model}  "
          f"fallback={s.llm_fallback_model or 'none'}  workspace={s.workspace_dir}")
    runtime = build_default_runtime()
    try:
        graph = build_specialist(args.agent, runtime, model_factory=lambda tools: get_agent_model(tools, s),
                                 approver=ask_human, thread_id=f"cli-{int(time.time())}")
    except LLMConfigError as exc:
        print(f"Config error: {exc}")
        return 1

    t0 = time.perf_counter()
    state: dict = {"messages": [HumanMessage(args.task)]}
    try:
        _stream(graph, state, s.llm_model)
    except KeyboardInterrupt:
        print("\nStopped by user.")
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
        return 1
    answer = final_answer({"messages": state.get("all", [])})
    print("\n" + "=" * 70 + "\n" + (answer or "(no answer)") + "\n" + "=" * 70)
    print(f"time {time.perf_counter() - t0:.1f}s, tokens ~{state.get('tokens', 0)}, "
          f"audit: {s.data_dir / 'audit' / 'tool_calls.jsonl'}")
    return 0


def _stream(graph, state: dict, primary_model: str) -> None:
    t_last = time.perf_counter()
    for update in graph.stream({"messages": state["messages"]}, stream_mode="updates"):
        now = time.perf_counter()
        took, t_last = now - t_last, now
        for node, delta in update.items():
            for m in delta.get("messages", []):
                state.setdefault("all", []).append(m)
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
