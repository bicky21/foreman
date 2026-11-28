"""LLM provider factory.

The rest of Foreman asks for "a chat model" and never imports a vendor SDK.
Switching Ollama -> Claude -> OpenAI -> Gemini is a .env change.

Only langchain-ollama is a hard dependency. Paid providers are imported
lazily, so their packages are needed only if you actually select them:
    anthropic -> pip install langchain-anthropic
    openai    -> pip install langchain-openai
    gemini    -> pip install langchain-google-genai
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings, load_settings

SUPPORTED_PROVIDERS = ("ollama", "anthropic", "openai", "gemini")


class LLMConfigError(RuntimeError):
    """The requested provider can't be built (missing package, key or model)."""


def get_chat_model(settings: Settings | None = None, **overrides: Any) -> BaseChatModel:
    """Build the configured chat model. `overrides` win over settings (e.g. model=...)."""
    s = settings or load_settings()
    provider = overrides.pop("provider", s.llm_provider)
    model = overrides.pop("model", s.llm_model)
    temperature = overrides.pop("temperature", s.llm_temperature)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        params: dict[str, Any] = {
            "model": model,
            "base_url": s.ollama_base_url,
            "temperature": temperature,
            "reasoning": s.llm_reasoning,
            "num_ctx": s.llm_num_ctx,
            "client_kwargs": {"timeout": s.llm_timeout_s},
        }
        params.update(overrides)
        return ChatOllama(**params)

    if provider == "anthropic":
        _require_key(s.anthropic_api_key, "ANTHROPIC_API_KEY")
        ChatAnthropic = _import("langchain_anthropic", "ChatAnthropic", "langchain-anthropic")
        return ChatAnthropic(model=model, temperature=temperature, api_key=s.anthropic_api_key, **overrides)

    if provider == "openai":
        _require_key(s.openai_api_key, "OPENAI_API_KEY")
        ChatOpenAI = _import("langchain_openai", "ChatOpenAI", "langchain-openai")
        return ChatOpenAI(model=model, temperature=temperature, api_key=s.openai_api_key, **overrides)

    if provider == "gemini":
        _require_key(s.google_api_key, "GOOGLE_API_KEY")
        ChatGoogle = _import("langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai")
        return ChatGoogle(model=model, temperature=temperature, google_api_key=s.google_api_key, **overrides)

    raise LLMConfigError(f"Unknown provider {provider!r}. Choose one of: {', '.join(SUPPORTED_PROVIDERS)}")


def _require_key(value: str, name: str) -> None:
    if not value:
        raise LLMConfigError(f"{name} is not set. Add it to .env or pick FOREMAN_LLM_PROVIDER=ollama.")


def _import(module: str, attr: str, package: str) -> Any:
    try:
        mod = __import__(module, fromlist=[attr])
    except ImportError as exc:
        raise LLMConfigError(f"Provider package missing. Run: pip install {package}") from exc
    return getattr(mod, attr)


# --- Ollama helpers (stdlib only, no extra dependency) ----------------------


def _http_base(base_url: str) -> str:
    """urlopen also accepts file:// and ftp://; a bad OLLAMA_BASE_URL must not read local files."""
    url = base_url.rstrip("/")
    if urllib.parse.urlsplit(url).scheme not in {"http", "https"}:
        raise LLMConfigError(f"OLLAMA_BASE_URL must be http(s)://, got {base_url!r}")
    return url


def ollama_models(base_url: str = "http://localhost:11434", timeout: float = 3.0) -> list[str]:
    """Names of locally installed models. Raises LLMConfigError if Ollama is unreachable."""
    try:
        with urllib.request.urlopen(f"{_http_base(base_url)}/api/tags", timeout=timeout) as resp:  # nosec B310 - scheme checked
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMConfigError(f"Ollama is not reachable at {base_url}. Is it running?") from exc
    return [m["name"] for m in data.get("models", [])]


def ollama_available(base_url: str = "http://localhost:11434") -> bool:
    try:
        ollama_models(base_url)
    except LLMConfigError:
        return False
    return True


def unload_ollama_model(model: str, base_url: str = "http://localhost:11434") -> None:
    """Ask Ollama to free a model's RAM now (keep_alive=0). Best effort."""
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    try:
        req = urllib.request.Request(
            f"{_http_base(base_url)}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=30).read()  # nosec B310 - scheme checked
    except (LLMConfigError, urllib.error.URLError, TimeoutError, OSError):
        pass  # best effort by design
