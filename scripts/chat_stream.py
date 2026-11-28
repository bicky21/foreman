"""Phase 3 demo: stream a reply from the configured LLM, token by token.

    python scripts/chat_stream.py "Explain a LangGraph reducer in 3 sentences"
    python scripts/chat_stream.py --model bonsai-2:4b --think "Why is the sky blue?"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.services.llm import LLMConfigError, get_chat_model, ollama_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="In two sentences, what is LangGraph?")
    parser.add_argument("--model", help="override FOREMAN_LLM_MODEL")
    parser.add_argument("--think", action="store_true", help="enable reasoning mode and show it")
    args = parser.parse_args()

    settings = load_settings()
    try:
        installed = ollama_models(settings.ollama_base_url)
    except LLMConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    model_name = args.model or settings.llm_model
    if model_name not in installed:
        print(f"ERROR: {model_name} is not pulled. Installed: {', '.join(installed) or 'none'}")
        return 1

    model = get_chat_model(settings, model=model_name, reasoning=True if args.think else False)
    messages = [SystemMessage("You are a concise technical assistant."), HumanMessage(args.prompt)]

    print(f"[{model_name}] ", end="", flush=True)
    started = time.perf_counter()
    first_token_at = None
    shown_thinking_header = False
    for chunk in model.stream(messages):
        thinking = chunk.additional_kwargs.get("reasoning_content")
        if thinking:
            if not shown_thinking_header:
                print("\n--- thinking ---")
                shown_thinking_header = True
            print(thinking, end="", flush=True)
        if chunk.content:
            if first_token_at is None:
                first_token_at = time.perf_counter()
                if shown_thinking_header:
                    print("\n--- answer ---")
            print(chunk.content, end="", flush=True)

    total = time.perf_counter() - started
    ttft = (first_token_at - started) if first_token_at else total
    print(f"\n\n(time to first token {ttft:.1f}s, total {total:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
