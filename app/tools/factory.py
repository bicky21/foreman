"""Builds the runtime with every built-in tool registered."""
from __future__ import annotations

from pathlib import Path

from app.observability.audit import AuditSink, JsonlAuditLog
from app.security.policy import DEFAULT_POLICY, ToolPolicy
from app.tools.files import make_list_files, make_read_file
from app.tools.runtime import ToolRuntime
from app.tools.secrets_scan import make_scan_secrets
from app.tools.workspace import Workspace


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
    for make in (make_list_files, make_read_file, make_scan_secrets):
        runtime.register(make(ws))
    return runtime


