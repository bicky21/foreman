"""Central configuration.

All settings come from environment variables (optionally loaded from .env).
Secrets are stored but never shown: repr() and safe_dict() mask them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SECRET_FIELDS = {"anthropic_api_key", "openai_api_key", "google_api_key", "groq_api_key"}


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_bool_or_none(name: str) -> bool | None:
    """'true'/'false' -> bool, empty/unset -> None (use the model's default)."""
    raw = _env(name).lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


@dataclass(frozen=True)
class Settings:
    env: str = "dev"
    log_level: str = "INFO"
    data_dir: Path = PROJECT_ROOT / "data"
    workspace_dir: Path = PROJECT_ROOT / "workspace"  # the only folder tools may read
    sandbox_image: str = "python:3.12-slim"
    sandbox_memory_mb: int = 256

    # LLM
    llm_provider: str = "ollama"
    llm_model: str = "lfm3:1.7b"
    llm_temperature: float = 0.0
    llm_reasoning: bool | None = False
    llm_num_ctx: int = 4096
    llm_timeout_s: float = 120.0
    ollama_base_url: str = "http://localhost:11434"
    llm_fallback_model: str = ""  # Ollama model used when the cloud provider fails; empty = no fallback
    # The fallback receives whole agent threads, far more than the 4K classifier default. Ollama
    # silently DROPS the start of a prompt that exceeds num_ctx, so this must be large enough.
    fallback_num_ctx: int = 16384
    fallback_timeout_s: float = 300.0  # CPU inference on a long prompt is slow
    llm_max_retries: int = 4  # cloud SDK retries (honours Retry-After) before using the fallback
    embed_model: str = "nomic-embed-text"  # Ollama embedding model for semantic search; "" = keyword only
    # Vector search always returns the k NEAREST chunks, even unrelated ones; drop hits farther than
    # this cosine distance. Model-specific: calibrated for nomic-embed-text on this project's docs
    # (real matches 0.40-0.44, unrelated probes 0.475-0.52). Re-check with index_docs.py --calibrate.
    semantic_max_distance: float = 0.46

    # Secrets (optional paid providers)
    anthropic_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    google_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)

    def safe_dict(self) -> dict[str, str]:
        """Settings as a dict with secrets masked - safe to log."""
        out: dict[str, str] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in _SECRET_FIELDS:
                out[f.name] = "set" if value else "not set"
            else:
                out[f.name] = str(value)
        return out


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings from the environment, loading .env first if it exists."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    data_dir = Path(_env("FOREMAN_DATA_DIR", "./data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    workspace_dir = Path(_env("FOREMAN_WORKSPACE_DIR", "./workspace")).expanduser()
    if not workspace_dir.is_absolute():
        workspace_dir = PROJECT_ROOT / workspace_dir
    reasoning = _env_bool_or_none("FOREMAN_LLM_REASONING") if _env("FOREMAN_LLM_REASONING") else False
    return Settings(
        env=_env("FOREMAN_ENV", "dev"),
        log_level=_env("FOREMAN_LOG_LEVEL", "INFO").upper(),
        data_dir=data_dir,
        workspace_dir=workspace_dir,
        sandbox_image=_env("FOREMAN_SANDBOX_IMAGE", "python:3.12-slim"),
        sandbox_memory_mb=int(_env("FOREMAN_SANDBOX_MEMORY_MB", "256") or 256),
        llm_provider=_env("FOREMAN_LLM_PROVIDER", "ollama").lower(),
        llm_model=_env("FOREMAN_LLM_MODEL", "lfm3:1.7b"),
        llm_temperature=float(_env("FOREMAN_LLM_TEMPERATURE", "0") or 0),
        llm_reasoning=reasoning,
        llm_num_ctx=int(_env("FOREMAN_LLM_NUM_CTX", "4096") or 4096),
        llm_timeout_s=float(_env("FOREMAN_LLM_TIMEOUT_S", "120") or 120),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_fallback_model=_env("FOREMAN_LLM_FALLBACK_MODEL"),
        fallback_num_ctx=int(_env("FOREMAN_FALLBACK_NUM_CTX", "16384") or 16384),
        fallback_timeout_s=float(_env("FOREMAN_FALLBACK_TIMEOUT_S", "300") or 300),
        llm_max_retries=int(_env("FOREMAN_LLM_MAX_RETRIES", "4") or 4),
        embed_model=_env("FOREMAN_EMBED_MODEL", "nomic-embed-text"),
        semantic_max_distance=float(_env("FOREMAN_SEMANTIC_MAX_DISTANCE", "0.46") or 0.46),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        openai_api_key=_env("OPENAI_API_KEY"),
        google_api_key=_env("GOOGLE_API_KEY"),
        groq_api_key=_env("GROQ_API_KEY"),
    )
