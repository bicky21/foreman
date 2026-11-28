"""scan_secrets: find leaked credentials in workspace files (like gitleaks / trufflehog).

Two detectors:
  1. Known formats   - provider key shapes (AWS, GitHub, Groq, OpenAI, PEM...)
  2. High entropy    - long random-looking strings assigned to key-like names

Findings never contain the secret itself, only a masked preview, so the scan
report is safe to show to the model, the user and the audit log.
Unlike read_file, this tool DOES open .env and key files: auditing them is its job.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from app.security.redaction import find_secrets, is_placeholder, mask, shannon_entropy
from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.files import looks_binary
from app.tools.workspace import SKIP_DIRS, Workspace

MAX_FILE_BYTES = 1 * 1024 * 1024
MAX_FILES = 5000
_ENTROPY_CANDIDATE = re.compile(
    r"""(?i)\b([\w.\-]*(?:key|secret|token|passw|pwd|credential|auth)[\w.\-]*)\s*[:=]\s*["']?([A-Za-z0-9+/=_\-]{20,})["']?"""
)
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
Severity = Literal["critical", "high", "medium", "low"]


class ScanSecretsInput(ToolInput):
    path: str = Field(".", description="File or folder relative to the workspace root.")
    include: str = Field("*", description="Glob on file names to scan, e.g. '*.py'.")
    min_severity: Severity = Field("medium", description="Ignore findings below this level.")
    max_findings: int = Field(100, ge=1, le=500)


class SecretFinding(ToolOutput):
    file: str
    line: int
    rule: str
    description: str
    severity: Severity
    preview: str  # masked, e.g. "gsk_****(56)"


class ScanSecretsOutput(ToolOutput):
    files_scanned: int
    files_skipped: int
    findings: list[SecretFinding]
    counts_by_severity: dict[str, int]
    limited: bool


def scan_text(text: str, rel_path: str) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "foreman:allow-secret" in line:  # explicit, reviewable suppression comment
            continue
        known = find_secrets(line)
        for m in known:
            findings.append(
                SecretFinding(
                    file=rel_path, line=lineno, rule=m.rule.id, description=m.rule.description,
                    severity=m.rule.severity, preview=mask(m.value),  # type: ignore[arg-type]
                )
            )
        covered = [(m.start, m.end) for m in known]
        for c in _ENTROPY_CANDIDATE.finditer(line):
            s, e = c.span(2)
            value = c.group(2)
            if any(a < e and s < b for a, b in covered) or is_placeholder(value):
                continue
            if shannon_entropy(value) >= 4.0:
                findings.append(
                    SecretFinding(
                        file=rel_path, line=lineno, rule="high-entropy",
                        description=f"Random-looking value assigned to {c.group(1)!r}",
                        severity="low" if value.isdigit() else "medium", preview=mask(value),
                    )
                )
    return findings


def make_scan_secrets(ws: Workspace) -> ToolSpec[ScanSecretsInput, ScanSecretsOutput]:
    def scan_secrets(inp: ScanSecretsInput) -> ScanSecretsOutput:
        target = _resolve_allowing_secret_files(ws, inp.path)
        floor = _SEVERITY_RANK[inp.min_severity]
        files = [target] if target.is_file() else list(_walk(target))
        scanned = skipped = 0
        all_findings: list[SecretFinding] = []
        for f in files[:MAX_FILES]:
            if not fnmatch.fnmatch(f.name, inp.include):
                continue
            try:
                if f.stat().st_size > MAX_FILE_BYTES or looks_binary(f):
                    skipped += 1
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                skipped += 1
                continue
            scanned += 1
            all_findings += [x for x in scan_text(text, ws.rel(f)) if _SEVERITY_RANK[x.severity] <= floor]

        all_findings.sort(key=lambda x: (_SEVERITY_RANK[x.severity], x.file, x.line))
        counts: dict[str, int] = {}
        for x in all_findings:
            counts[x.severity] = counts.get(x.severity, 0) + 1
        return ScanSecretsOutput(
            files_scanned=scanned,
            files_skipped=skipped + max(0, len(files) - MAX_FILES),
            findings=all_findings[: inp.max_findings],
            counts_by_severity=counts,
            limited=len(all_findings) > inp.max_findings,
        )

    return ToolSpec(
        name="scan_secrets",
        description="Scan workspace files for leaked credentials (API keys, tokens, private keys, passwords). "
        "Returns file, line, rule and severity with the secret masked. Read-only.",
        input_model=ScanSecretsInput,
        output_model=ScanSecretsOutput,
        func=scan_secrets,
        risk=Risk.READ_ONLY,
        timeout_s=60,
        max_output_chars=30_000,
    )


def _resolve_allowing_secret_files(ws: Workspace, user_path: str) -> Path:
    """Same jail as Workspace.resolve, minus the secrets-file block (scanning them is the point)."""
    try:
        return ws.resolve(user_path)
    except ToolFailure as exc:
        if exc.code != "sensitive_file":
            raise
    candidate = (ws.root / user_path.strip().replace("\\", "/")).resolve()
    if not candidate.is_relative_to(ws.root):  # defensive: resolve() already checked this
        raise ToolFailure("path_outside_workspace", f"{user_path!r} resolves outside the workspace.")
    return candidate


def _walk(base: Path):
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                yield p
