"""Builds the runtime with every built-in tool registered."""
from __future__ import annotations

from pathlib import Path

from app.observability.audit import AuditSink, JsonlAuditLog
from app.security.policy import DEFAULT_POLICY, ToolPolicy
from app.tools.deps_scan import make_scan_dependencies
from app.tools.diagnostics import make_system_diagnostics, make_system_logs
from app.tools.files import make_list_files, make_read_file
from app.tools.lint import make_lint_python
from app.tools.runtime import ToolRuntime
from app.tools.sandbox import SandboxConfig, make_run_python
from app.tools.search import make_search_docs
from app.tools.secrets_scan import make_scan_secrets
from app.tools.workspace import Workspace


def default_vector_index(s):
    """Semantic index in data/index.db, or None when no embedding model is configured."""
    if not s.embed_model:
        return None
    from app.memory.vector_index import OllamaEmbedder, VectorIndex

    return VectorIndex(s.data_dir / "index.db", OllamaEmbedder(s.embed_model, s.ollama_base_url))


def build_default_runtime(
    workspace_dir: Path | None = None,
    audit: AuditSink | None = None,
    policy: ToolPolicy = DEFAULT_POLICY,
) -> ToolRuntime:
    """Runtime with every built-in tool, using settings for paths when not given."""
    from app.config import load_settings

    s = load_settings()
    ws = Workspace(workspace_dir or s.workspace_dir).ensure()
    runtime = ToolRuntime(policy=policy, audit=audit or JsonlAuditLog(s.data_dir / "audit" / "tool_calls.jsonl"))
    for make in (make_list_files, make_read_file, make_scan_secrets, make_lint_python):
        runtime.register(make(ws))
    runtime.register(make_search_docs(ws, vector_factory=lambda: default_vector_index(s),
                                      max_distance=s.semantic_max_distance))
    runtime.register(make_scan_dependencies(ws, cache_dir=s.data_dir / "cache" / "osv"))
    runtime.register(make_run_python(ws, SandboxConfig(image=s.sandbox_image, memory_mb=s.sandbox_memory_mb)))
    runtime.register(make_system_diagnostics())
    runtime.register(make_system_logs())
    return runtime


