"""LLM provider factory.

The rest of Foreman asks for "a chat model" and never imports a vendor SDK.
Switching Ollama -> Claude -> OpenAI -> Gemini is a .env change.

Only langchain-ollama is a hard dependency. Cloud providers are imported
lazily, so their packages are needed only if you actually select them:
    groq      -> pip install langchain-groq   (free tier, in requirements.txt)
    anthropic -> pip install langchain-anthropic
    openai    -> pip install langchain-openai
    gemini    -> pip install langchain-google-genai
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import Settings, load_settings

log = logging.getLogger("foreman.llm")

SUPPORTED_PROVIDERS = ("ollama", "groq", "anthropic", "openai", "gemini")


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

    if provider == "groq":
        _require_key(s.groq_api_key, "GROQ_API_KEY")
        ChatGroq = _import("langchain_groq", "ChatGroq", "langchain-groq")
        params = {"model": model, "temperature": temperature, "api_key": s.groq_api_key,
                  "timeout": s.llm_timeout_s, "max_retries": s.llm_max_retries}
        params.update(overrides)
        return ChatGroq(**params)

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


class LoggedFallback(Runnable[Any, Any]):
    """Try the primary model; on ANY error, log WHY, then ask the fallback.

    LangChain's `with_fallbacks` does the same switch but silently: in a live run the agent
    fell back to a weak CPU model and nothing said why (it was a request larger than the
    provider's per-minute token limit, which no amount of waiting fixes).
    """

    def __init__(self, primary: Runnable[Any, Any], fallback: Runnable[Any, Any], name: str = "primary") -> None:
        self.primary = primary
        self.fallbacks = [fallback]
        self.primary_name = name
        self.last_error: str | None = None

    def _note(self, exc: Exception) -> None:
        from app.security.redaction import redact_text

        self.last_error = f"{type(exc).__name__}: {redact_text(str(exc))[:300]}"
        log.warning("primary model %s failed, using fallback: %s", self.primary_name, self.last_error)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: A002 - Runnable API name
        try:
            return self.primary.invoke(input, config, **kwargs)
        except Exception as exc:
            self._note(exc)
            return self.fallbacks[0].invoke(input, config, **kwargs)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # noqa: A002
        try:
            return await self.primary.ainvoke(input, config, **kwargs)
        except Exception as exc:
            self._note(exc)
            return await self.fallbacks[0].ainvoke(input, config, **kwargs)


def get_agent_model(tools: list[Any], settings: Settings | None = None) -> Runnable[Any, Any]:
    """Primary model with tools bound, falling back to local Ollama if the primary fails.

    Free cloud tiers return 429 when you hit the per-minute cap, and networks fail.
    The fallback gets the SAME messages, so the agent keeps working (slower, on your
    laptop) instead of crashing mid-task, and the reason is logged.
    """
    s = settings or load_settings()
    primary = get_chat_model(s).bind_tools(tools)
    if s.llm_provider == "ollama" or not s.llm_fallback_model:
        return primary
    # A short rate limit (429 + Retry-After) is retried by the cloud SDK first (llm_max_retries):
    # waiting 30 s for the strong model beats a weaker CPU model answering a long thread.
    fallback = get_chat_model(
        s, provider="ollama", model=s.llm_fallback_model,
        num_ctx=s.fallback_num_ctx, client_kwargs={"timeout": s.fallback_timeout_s},
    ).bind_tools(tools)
    return LoggedFallback(primary, fallback, name=f"{s.llm_provider}:{s.llm_model}")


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
        # B310 is handled: _http_base() only allows http(s) URLs.
        with urllib.request.urlopen(f"{_http_base(base_url)}/api/tags", timeout=timeout) as resp:  # nosec B310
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
        urllib.request.urlopen(req, timeout=30).read()  # nosec B310
    except (LLMConfigError, urllib.error.URLError, TimeoutError, OSError):
        pass  # best effort by design
