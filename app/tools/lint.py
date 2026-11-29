"""lint_python: static analysis with ruff (bugs, style) and bandit (security), like a CI gate.

Static analysis never executes the code, so it is READ_ONLY and needs no
approval. It runs as a subprocess with a fixed argv (no shell), over either a
workspace path or an inline snippet written to a private temp folder.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.sandbox import CommandRunner, subprocess_runner
from app.tools.workspace import Workspace

# Pyflakes + real-error pycodestyle + bugbear + pyupgrade + simplify. Opinionated style rules stay off.
RUFF_RULES = "E4,E7,E9,F,B,UP,SIM,PLE"
Severity = Literal["high", "medium", "low"]
_SEV_RANK = {"high": 0, "medium": 1, "low": 2}


class LintInput(ToolInput):
    path: str | None = Field(None, description="Workspace file or folder to analyse.")
    code: str | None = Field(None, description="Inline Python source to analyse instead of a path.")
    checks: list[Literal["ruff", "bandit"]] = Field(default_factory=lambda: ["ruff", "bandit"])
    max_findings: int = Field(150, ge=1, le=500)

    @model_validator(mode="after")
    def exactly_one_source(self) -> LintInput:
        if (self.path is None) == (self.code is None):
            raise ValueError("give exactly one of 'path' or 'code'")
        if self.code is not None and len(self.code) > 200_000:
            raise ValueError("code is longer than 200000 characters")
        return self


class LintFinding(ToolOutput):
    tool: Literal["ruff", "bandit"]
    file: str
    line: int
    rule: str
    message: str
    severity: Severity
    cwe: str | None = None
    help_url: str | None = None
    # The real source line, read from the file. Give the model the evidence so it never
    # has to reconstruct it: in a live run it invented plausible-looking code instead.
    code: str | None = None


def attach_code(findings: list[LintFinding], base: Path) -> None:
    cache: dict[str, list[str]] = {}
    for f in findings:
        if f.file not in cache:
            try:
                cache[f.file] = (base / f.file).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                cache[f.file] = []
        lines = cache[f.file]
        if 1 <= f.line <= len(lines):
            f.code = lines[f.line - 1].strip()[:240]


class LintOutput(ToolOutput):
    files_analysed: str
    findings: list[LintFinding]
    counts: dict[str, int]  # e.g. {"ruff": 3, "bandit:high": 1}
    limited: bool


def _ruff(runner: CommandRunner, target: Path, base: Path) -> list[LintFinding]:
    argv = [sys.executable, "-m", "ruff", "check", "--isolated", "--no-cache", "--exit-zero",
            "--output-format", "json", "--select", RUFF_RULES, str(target)]
    res = runner(argv, "", 60)
    if res.returncode != 0:
        raise ToolFailure("linter_failed", f"ruff failed: {res.stderr.strip()[:400]}")
    out: list[LintFinding] = []
    for item in json.loads(res.stdout or "[]"):
        code = item.get("code") or "syntax"
        out.append(LintFinding(
            tool="ruff", file=_rel(item["filename"], base), line=item["location"]["row"], rule=code,
            message=item["message"],
            # Pyflakes/syntax/pylint-error findings are likely real bugs; the rest are code smells.
            severity="medium" if code.startswith(("F", "E9", "PLE", "syntax")) else "low",
            help_url=item.get("url"),
        ))
    return out


def _bandit(runner: CommandRunner, target: Path, base: Path) -> list[LintFinding]:
    argv = [sys.executable, "-m", "bandit", "-q", "-f", "json", "-r", str(target)]
    res = runner(argv, "", 120)
    if res.returncode not in (0, 1):  # 1 = issues found
        raise ToolFailure("linter_failed", f"bandit failed: {res.stderr.strip()[:400]}")
    data = json.loads(res.stdout or "{}")
    out: list[LintFinding] = []
    for r in data.get("results", []):
        sev = str(r.get("issue_severity", "LOW")).lower()
        cwe = r.get("issue_cwe") or {}
        out.append(LintFinding(
            tool="bandit", file=_rel(r["filename"], base), line=r["line_number"], rule=r["test_id"],
            message=f"{r['issue_text']} (confidence: {r.get('issue_confidence', '?').lower()})",
            severity=sev if sev in _SEV_RANK else "low",  # type: ignore[arg-type]
            cwe=f"CWE-{cwe['id']}" if cwe.get("id") else None,
            help_url=r.get("more_info"),
        ))
    return out


def _rel(filename: str, base: Path) -> str:
    p = Path(filename).resolve()
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.name


def make_lint_python(ws: Workspace, runner: CommandRunner = subprocess_runner) -> ToolSpec[LintInput, LintOutput]:
    def lint_python(inp: LintInput) -> LintOutput:
        with tempfile.TemporaryDirectory(prefix="foreman-lint-") as tmp:
            if inp.code is not None:
                base = Path(tmp).resolve()
                target = base / "snippet.py"
                target.write_text(inp.code, encoding="utf-8")
                label = "snippet.py"
            else:
                target = ws.resolve(inp.path or ".")
                base = ws.root
                label = ws.rel(target)
            findings: list[LintFinding] = []
            if "ruff" in inp.checks:
                findings += _ruff(runner, target, base)
            if "bandit" in inp.checks:
                findings += _bandit(runner, target, base)
            attach_code(findings, base)  # inside the with: the snippet file still exists

        findings.sort(key=lambda f: (_SEV_RANK[f.severity], f.file, f.line))
        counts: dict[str, int] = {}
        for f in findings:
            key = f.tool if f.tool == "ruff" else f"bandit:{f.severity}"
            counts[key] = counts.get(key, 0) + 1
        return LintOutput(
            files_analysed=label, findings=findings[: inp.max_findings], counts=counts,
            limited=len(findings) > inp.max_findings,
        )

    return ToolSpec(
        name="lint_python",
        description="Static analysis of Python code (never executes it): ruff for bugs and bad patterns, "
        "bandit for security issues (injection, unsafe deserialisation, weak crypto, hard-coded passwords). "
        "Pass a workspace 'path' or inline 'code'. Returns findings with line, the exact source line ('code'), "
        "rule, severity and CWE. Quote 'code' as evidence; never rewrite it from memory.",
        input_model=LintInput,
        output_model=LintOutput,
        func=lint_python,
        risk=Risk.READ_ONLY,
        timeout_s=150,
        max_output_chars=30_000,
    )
