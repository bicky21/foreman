"""Phase 4.1: workspace jail, file tools and the secret scanner."""

from __future__ import annotations

import os

import pytest

from app.observability.audit import MemoryAuditLog
from app.security.policy import DEFAULT_POLICY
from app.security.redaction import redact_text, shannon_entropy
from app.tools.factory import build_default_runtime
from app.tools.base import Status, ToolContext

# Fake credentials, assembled at runtime so the repo never contains a literal key.
AWS = "AKIA" + "IOSFODNN7EXAMPL" + "Q"
GHP = "ghp_" + "x9Y8w7V6u5T4" * 3
GROQ = "gsk_" + "Zq1Wx2Ec3Rv4" * 4
PEM = "-----BEGIN RSA " + "PRIVATE KEY-----"

SEC = ToolContext(role="security_agent")
RES = ToolContext(role="research_agent")


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("import os\n" + "\n".join(f"x{i} = {i}" for i in range(1, 300)) + "\n")
    (root / "src" / "config.py").write_text(
        f'AWS_KEY = "{AWS}"\nGITHUB = "{GHP}"\npassword = "changeme"\nDB = "postgres://admin:S3cr3tPw0rd@db:5432/app"\n'
        f'session_secret = "q8Zr2LmX9vT4kP7wN3bY6cD1"\nsafe = "{GROQ}"  # foreman:allow-secret\n'
    )
    (root / ".env").write_text(f"GROQ_API_KEY={GROQ}\n")
    (root / "id_rsa").write_text(PEM + "\nabc\n")
    (root / "notes.md").write_text("hello\n")
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text(f"token={GHP}\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("top secret outside\n")
    return root


@pytest.fixture
def rt(ws, tmp_path):
    return build_default_runtime(workspace_dir=ws, audit=MemoryAuditLog(), policy=DEFAULT_POLICY)


# --- jail -------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,code",
    [
        ("../outside.txt", "path_outside_workspace"),
        ("src/../../outside.txt", "path_outside_workspace"),
        ("/etc/passwd", "path_outside_workspace"),
        ("C:/Windows/win.ini", "path_outside_workspace"),
        (".env", "sensitive_file"),
        ("id_rsa", "sensitive_file"),
        ("missing.txt", "not_found"),
        ("logo.png", "binary_file"),
        ("src", "is_a_directory"),
    ],
)
def test_read_file_blocks(rt, path, code) -> None:
    r = rt.execute("read_file", {"path": path}, RES)
    assert r.status is Status.ERROR and r.error_code == code


def test_symlink_escape_is_blocked(rt, ws, tmp_path) -> None:
    os.symlink(tmp_path / "outside.txt", ws / "sneaky.txt")
    r = rt.execute("read_file", {"path": "sneaky.txt"}, RES)
    assert r.error_code == "path_outside_workspace"


def test_read_file_pages_with_line_numbers(rt) -> None:
    r = rt.execute("read_file", {"path": "src/app.py", "start_line": 10, "max_lines": 5}, RES)
    assert r.ok
    d = r.data
    assert (d["start_line"], d["end_line"], d["total_lines"], d["has_more"]) == (10, 14, 300, True)
    assert d["content"].splitlines()[0] == "10| x9 = 9"


def test_read_file_redacts_secrets_in_content(rt) -> None:
    r = rt.execute("read_file", {"path": "src/config.py"}, RES)
    assert r.ok and AWS not in r.data["content"] and "[REDACTED:aws-access-key]" in r.data["content"]
    assert "S3cr3tPw0rd" not in r.data["content"]


def test_list_files_hides_secrets_and_noise(rt) -> None:
    r = rt.execute("list_files", {"path": "."}, RES)
    paths = {e["path"] for e in r.data["entries"]}
    assert {"src/app.py", "src/config.py", "notes.md"} <= paths
    assert not paths & {".env", "id_rsa", ".git/config"}


def test_list_files_pattern_and_limit(rt) -> None:
    r = rt.execute("list_files", {"pattern": "*.py", "max_entries": 1}, RES)
    assert r.data["total_seen"] == 2 and len(r.data["entries"]) == 1 and r.data["limited"]


def test_list_files_non_recursive_shows_dirs(rt) -> None:
    r = rt.execute("list_files", {"recursive": False}, RES)
    types = {e["path"]: e["type"] for e in r.data["entries"]}
    assert types["src"] == "dir" and "src/app.py" not in types


# --- secret scanner ---------------------------------------------------------


def test_scan_finds_known_formats_and_masks_them(rt) -> None:
    r = rt.execute("scan_secrets", {"path": "."}, SEC)
    assert r.ok, r.error
    rules = {(f["file"], f["rule"]) for f in r.data["findings"]}
    assert ("src/config.py", "aws-access-key") in rules
    assert ("src/config.py", "github-token") in rules
    assert ("src/config.py", "url-credentials") in rules
    assert (".env", "groq-key") in rules  # scanner may open .env; read_file may not
    assert ("id_rsa", "private-key") in rules
    blob = str(r.data)
    for secret in (AWS, GHP, GROQ, "S3cr3tPw0rd"):
        assert secret not in blob


def test_scan_skips_placeholders_suppressions_git_and_binary(rt) -> None:
    r = rt.execute("scan_secrets", {"path": "."}, SEC)
    findings = r.data["findings"]
    assert not any(f["file"].startswith(".git/") for f in findings)
    assert not any(f["file"] == "src/config.py" and f["line"] in (3, 6) for f in findings)  # changeme / allow-secret
    assert r.data["files_skipped"] >= 1  # logo.png


def test_scan_detects_high_entropy_values(rt) -> None:
    r = rt.execute("scan_secrets", {"path": "src/config.py"}, SEC)
    lines = {f["line"]: f["rule"] for f in r.data["findings"]}
    assert lines.get(5) in {"generic-assignment", "high-entropy"}


def test_scan_severity_floor_and_sorting(rt) -> None:
    r = rt.execute("scan_secrets", {"path": ".", "min_severity": "critical"}, SEC)
    sev = [f["severity"] for f in r.data["findings"]]
    assert sev and set(sev) == {"critical"}


def test_scan_is_jailed_too(rt) -> None:
    r = rt.execute("scan_secrets", {"path": "../"}, SEC)
    assert r.error_code == "path_outside_workspace"


def test_research_agent_cannot_scan(rt) -> None:
    assert rt.execute("scan_secrets", {"path": "."}, RES).status is Status.DENIED


# --- redaction helpers ------------------------------------------------------


def test_redact_text_and_entropy() -> None:
    assert redact_text(f"key={GROQ} ok") == "key=[REDACTED:groq-key] ok"
    assert redact_text("nothing to see") == "nothing to see"
    assert shannon_entropy("aaaaaaaa") == 0.0
    assert shannon_entropy("q8Zr2LmX9vT4kP7wN3bY6cD1") > 4.0
