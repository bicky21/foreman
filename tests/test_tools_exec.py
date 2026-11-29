"""Phase 4.2: Docker sandbox, static analysis and dependency scanning.

Unit tests use fakes (no Docker / network needed). Live tests are opt-in:
    FOREMAN_DOCKER_TESTS=1  -> really runs containers (needs: docker pull python:3.12-slim)
    FOREMAN_NET_TESTS=1     -> really queries api.osv.dev
"""

from __future__ import annotations

import os

import httpx
import pytest

from app.observability.audit import MemoryAuditLog
from app.security.policy import DEFAULT_POLICY
from app.tools.base import Status, ToolContext
from app.tools.deps_scan import make_scan_dependencies, normalize, parse_requirements
from app.tools.lint import make_lint_python
from app.tools.runtime import ToolRuntime
from app.tools.sandbox import CmdResult, SandboxConfig, build_docker_argv, make_run_python, subprocess_runner
from app.tools.workspace import Workspace

CODER = ToolContext(role="coding_agent", approver=lambda req: True)
SEC = ToolContext(role="security_agent")


@pytest.fixture
def ws(tmp_path) -> Workspace:
    root = tmp_path / "workspace"
    root.mkdir()
    return Workspace(root)


class FakeDocker:
    """Records every docker command; returns scripted results for `run`."""

    def __init__(self, run_result: CmdResult, image_ok: bool = True) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.run_result = run_result
        self.image_ok = image_ok

    def __call__(self, argv, stdin, timeout):
        self.calls.append((list(argv), stdin))
        if argv[1:3] == ["image", "inspect"]:
            return CmdResult(0 if self.image_ok else 1, "sha256:abc", "")
        if argv[1] == "kill":
            return CmdResult(0, "", "")
        return self.run_result


def sandbox_rt(ws: Workspace, fake: FakeDocker) -> ToolRuntime:
    return ToolRuntime([make_run_python(ws, SandboxConfig(), runner=fake)], policy=DEFAULT_POLICY, audit=MemoryAuditLog())


# --- run_python -------------------------------------------------------------


def test_docker_argv_has_every_hardening_flag(ws) -> None:
    argv = build_docker_argv(SandboxConfig(memory_mb=128), "foreman-sbx-x", ws.root)
    joined = " ".join(argv)
    for flag in ("--rm", "--network none", "--read-only", "--memory 128m", "--memory-swap 128m",
                 "--pids-limit 64", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--user 65534:65534", f"{ws.root}:/workspace:ro"):
        assert flag in joined, flag
    assert argv[-3:] == ["python", "-I", "-"]  # code comes over stdin, never as a shell string


def test_run_python_success_passes_code_on_stdin(ws) -> None:
    fake = FakeDocker(CmdResult(0, "4\n", ""))
    r = sandbox_rt(ws, fake).execute("run_python", {"code": "print(2+2)"}, CODER)
    assert r.ok and r.data["stdout"] == "4\n" and r.data["exit_code"] == 0
    run_argv, stdin = fake.calls[-1]
    assert "run" in run_argv and stdin == "print(2+2)"


def test_run_python_needs_approval_by_default(ws) -> None:
    fake = FakeDocker(CmdResult(0, "", ""))
    r = sandbox_rt(ws, fake).execute("run_python", {"code": "print(1)"}, ToolContext(role="coding_agent"))
    assert r.status is Status.APPROVAL_REQUIRED and fake.calls == []  # docker never touched


def test_run_python_not_offered_to_research_agent(ws) -> None:
    rt = sandbox_rt(ws, FakeDocker(CmdResult(0, "", "")))
    assert rt.execute("run_python", {"code": "1"}, ToolContext("research_agent", approver=lambda r: True)).status is Status.DENIED


def test_timeout_kills_the_container(ws) -> None:
    fake = FakeDocker(CmdResult(-1, "partial", "", timed_out=True))
    r = sandbox_rt(ws, fake).execute("run_python", {"code": "while True: pass", "timeout_s": 2}, CODER)
    assert r.ok and r.data["timed_out"]
    kill = [a for a, _ in fake.calls if a[1] == "kill"]
    name = next(a[a.index("--name") + 1] for a, _ in fake.calls if a[1] == "run")
    assert kill == [["docker", "kill", name]]


def test_oom_and_docker_failure_are_reported(ws) -> None:
    oom = sandbox_rt(ws, FakeDocker(CmdResult(137, "", "Killed"))).execute("run_python", {"code": "x"}, CODER)
    assert oom.data["oom_killed"]
    down = sandbox_rt(ws, FakeDocker(CmdResult(125, "", "Cannot connect to the Docker daemon"))).execute(
        "run_python", {"code": "x"}, CODER)
    assert down.error_code == "sandbox_unavailable"


def test_missing_image_gives_a_fix(ws) -> None:
    r = sandbox_rt(ws, FakeDocker(CmdResult(0, "", ""), image_ok=False)).execute("run_python", {"code": "x"}, CODER)
    assert r.error_code == "sandbox_image_missing" and "docker pull" in r.error


def test_huge_output_is_capped(ws) -> None:
    r = sandbox_rt(ws, FakeDocker(CmdResult(0, "A" * 50_000, ""))).execute("run_python", {"code": "x"}, CODER)
    assert r.data["stdout_truncated"] and len(r.data["stdout"]) < 9_000


# --- lint_python (real ruff + bandit, no network) ---------------------------

BAD_CODE = '''import os
import pickle
import subprocess

def run(cmd, blob):
    try:
        subprocess.call(cmd, shell=True)
    except:
        pass
    password = "hunter2hunter2"
    return pickle.loads(blob), eval(cmd)
'''


@pytest.fixture
def lint_rt(ws) -> ToolRuntime:
    return ToolRuntime([make_lint_python(ws)], policy=DEFAULT_POLICY, audit=MemoryAuditLog())


def test_lint_inline_code_finds_bugs_and_security_issues(lint_rt) -> None:
    r = lint_rt.execute("lint_python", {"code": BAD_CODE}, SEC)
    assert r.ok, r.error
    rules = {(f["tool"], f["rule"]) for f in r.data["findings"]}
    assert ("ruff", "F401") in rules  # unused import os
    assert ("ruff", "E722") in rules  # bare except
    assert {("bandit", "B602"), ("bandit", "B301"), ("bandit", "B307")} <= rules  # shell=True, pickle, eval
    b602 = next(f for f in r.data["findings"] if f["rule"] == "B602")
    assert b602["severity"] == "high" and b602["cwe"] == "CWE-78" and b602["line"] == 7
    # The real line is attached, so the model never has to reconstruct (and invent) the code.
    assert b602["code"] == "subprocess.call(cmd, shell=True)"
    assert next(f for f in r.data["findings"] if f["rule"] == "F401")["code"] == "import os"
    assert r.data["findings"][0]["severity"] == "high"  # sorted worst first


def test_lint_workspace_path_and_clean_code(lint_rt, ws) -> None:
    (ws.root / "pkg").mkdir()
    (ws.root / "pkg" / "ok.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    r = lint_rt.execute("lint_python", {"path": "pkg"}, SEC)
    assert r.ok and r.data["findings"] == [] and r.data["files_analysed"] == "pkg"


def test_lint_needs_exactly_one_source(lint_rt) -> None:
    assert lint_rt.execute("lint_python", {}, SEC).status is Status.INVALID_INPUT
    assert lint_rt.execute("lint_python", {"code": "x=1", "path": "."}, SEC).status is Status.INVALID_INPUT


def test_lint_path_is_jailed(lint_rt) -> None:
    assert lint_rt.execute("lint_python", {"path": "../"}, SEC).error_code == "path_outside_workspace"


# --- scan_dependencies (fake OSV) -------------------------------------------

REQS = """\
# app deps
Jinja2==2.4.1          # old, vulnerable
requests[socks]==2.31.0 ; python_version >= "3.8"
langgraph>=1.2,<2
-r other.txt
git+https://github.com/x/y.git
safe_pkg==1.0.0
"""

JINJA_VULN = {
    "id": "GHSA-462w-v97r-4m45",
    "summary": "Jinja2 sandbox escape via string formatting",
    "aliases": ["CVE-2019-10906", "PYSEC-2019-217"],  # as real OSV data has it
    "database_specific": {"severity": "HIGH"},
    "affected": [{"package": {"name": "jinja2", "ecosystem": "PyPI"},
                  "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.10.1"}]}]}],
}


class FakeOsv:
    def __init__(self, fail_first: int = 0) -> None:
        self.fail_first = fail_first
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_first:
            self.fail_first -= 1
            return httpx.Response(429, headers={"retry-after": "1"})
        if request.url.path == "/v1/querybatch":
            import json

            queries = json.loads(request.content)["queries"]
            results = [{"vulns": [{"id": JINJA_VULN["id"]}]} if normalize(q["package"]["name"]) == "jinja2" else {}
                       for q in queries]
            return httpx.Response(200, json={"results": results})
        if request.url.path == f"/v1/vulns/{JINJA_VULN['id']}":
            return httpx.Response(200, json=JINJA_VULN)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(base_url="https://api.osv.dev", transport=httpx.MockTransport(self.handler))


def deps_rt(ws, osv: FakeOsv, cache=None) -> ToolRuntime:
    spec = make_scan_dependencies(ws, cache_dir=cache, client_factory=osv.client, sleep=lambda s: None)
    return ToolRuntime([spec], policy=DEFAULT_POLICY, audit=MemoryAuditLog())


def test_parse_requirements() -> None:
    pinned, unpinned, where = parse_requirements(REQS)
    assert where["jinja2"] == (2, "Jinja2==2.4.1") and where["langgraph"][0] == 4
    assert [(p.name, p.version) for p in pinned] == [("Jinja2", "2.4.1"), ("requests", "2.31.0"), ("safe_pkg", "1.0.0")]
    assert unpinned == ["langgraph"]


def test_scan_dependencies_reports_advisory_with_fix(ws) -> None:
    (ws.root / "requirements.txt").write_text(REQS)
    osv = FakeOsv()
    r = deps_rt(ws, osv).execute("scan_dependencies", {"path": "requirements.txt"}, SEC)
    assert r.ok, r.error
    d = r.data
    assert d["packages_checked"] == 3 and d["unpinned"] == ["langgraph"]
    [vp] = d["vulnerable"]
    assert (vp["name"], vp["version"]) == ("Jinja2", "2.4.1")
    assert vp["evidence"] == "requirements.txt:2: Jinja2==2.4.1"
    assert d["unpinned_evidence"] == ["requirements.txt:4: langgraph>=1.2,<2"]
    adv = vp["advisories"][0]
    assert adv["aliases"] == ["CVE-2019-10906", "PYSEC-2019-217"] and adv["severity"] == "high" and adv["fixed_in"] == ["2.10.1"]
    assert d["counts_by_severity"] == {"high": 1}
    assert sum(1 for q in osv.requests if q.url.path == "/v1/querybatch") == 1  # one batched call, not N


def test_scan_dependencies_retries_on_429(ws) -> None:
    osv = FakeOsv(fail_first=2)
    r = deps_rt(ws, osv).execute("scan_dependencies", {"packages": [{"name": "jinja2", "version": "2.4.1"}]}, SEC)
    assert r.ok and r.data["vulnerable"]


def test_scan_dependencies_caches_advisories(ws, tmp_path) -> None:
    osv = FakeOsv()
    rt = deps_rt(ws, osv, cache=tmp_path / "cache")
    args = {"packages": [{"name": "jinja2", "version": "2.4.1"}]}
    rt.execute("scan_dependencies", args, SEC)
    rt.execute("scan_dependencies", args, SEC)
    assert sum(1 for q in osv.requests if q.url.path.startswith("/v1/vulns/")) == 1


def test_scan_dependencies_unreachable(ws) -> None:
    def boom(request):
        raise httpx.ConnectError("no route")

    spec = make_scan_dependencies(
        ws, client_factory=lambda: httpx.Client(base_url="https://api.osv.dev", transport=httpx.MockTransport(boom)),
        sleep=lambda s: None)
    r = ToolRuntime([spec], policy=DEFAULT_POLICY).execute(
        "scan_dependencies", {"packages": [{"name": "x", "version": "1"}]}, SEC)
    assert r.error_code == "osv_unreachable"


# --- live tests (opt in) ----------------------------------------------------

docker_live = pytest.mark.skipif(os.getenv("FOREMAN_DOCKER_TESTS") != "1", reason="set FOREMAN_DOCKER_TESTS=1 to run")
net_live = pytest.mark.skipif(os.getenv("FOREMAN_NET_TESTS") != "1", reason="set FOREMAN_NET_TESTS=1 to run")


@pytest.fixture
def live_sandbox(ws) -> ToolRuntime:
    (ws.root / "data.txt").write_text("hello from the workspace\n")
    return ToolRuntime([make_run_python(ws, SandboxConfig(), runner=subprocess_runner)], policy=DEFAULT_POLICY)


@docker_live
def test_live_sandbox_runs_and_reads_workspace(live_sandbox) -> None:
    r = live_sandbox.execute("run_python", {"code": "import os\nprint(os.getuid(), open('/workspace/data.txt').read().strip())"}, CODER)
    assert r.ok and r.data["exit_code"] == 0, r
    assert r.data["stdout"].strip() == "65534 hello from the workspace"


@docker_live
def test_live_sandbox_blocks_network_and_writes(live_sandbox) -> None:
    code = (
        "import socket\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=2); print('NET OPEN')\n"
        "except OSError: print('net blocked')\n"
        "for p in ('/workspace/x', '/usr/x'):\n"
        "    try:\n        open(p, 'w'); print('WROTE', p)\n"
        "    except OSError: print('write blocked', p)\n"
    )
    r = live_sandbox.execute("run_python", {"code": code}, CODER)
    assert r.data["stdout"].split("\n")[:3] == ["net blocked", "write blocked /workspace/x", "write blocked /usr/x"], r


@docker_live
def test_live_sandbox_timeout_and_memory(live_sandbox) -> None:
    t = live_sandbox.execute("run_python", {"code": "while True: pass", "timeout_s": 2}, CODER)
    assert t.data["timed_out"]
    m = live_sandbox.execute("run_python", {"code": "x = bytearray(600 * 1024 * 1024)"}, CODER)
    assert m.data["exit_code"] != 0  # 600 MB > 256 MB cap


@net_live
def test_live_osv_finds_known_jinja2_cve(ws) -> None:
    rt = ToolRuntime([make_scan_dependencies(ws)], policy=DEFAULT_POLICY)
    r = rt.execute("scan_dependencies", {"packages": [{"name": "jinja2", "version": "2.4.1"}]}, SEC)
    assert r.ok and r.data["vulnerable"], r
    assert any(a["fixed_in"] for a in r.data["vulnerable"][0]["advisories"])


def test_same_vulnerability_from_two_databases_is_reported_once(ws) -> None:
    pysec = {"id": "PYSEC-2019-217", "summary": "dup", "aliases": ["CVE-2019-10906", "GHSA-462w-v97r-4m45"]}

    class TwoNames(FakeOsv):
        def handler(self, request):
            if request.url.path == "/v1/querybatch":
                self.requests.append(request)
                return httpx.Response(200, json={"results": [{"vulns": [{"id": "PYSEC-2019-217"}, {"id": JINJA_VULN["id"]}]}]})
            if request.url.path.endswith("PYSEC-2019-217"):
                self.requests.append(request)
                return httpx.Response(200, json=pysec)
            return super().handler(request)

    osv = TwoNames()
    r = deps_rt(ws, osv).execute("scan_dependencies", {"packages": [{"name": "jinja2", "version": "2.4.1"}]}, SEC)
    [adv] = r.data["vulnerable"][0]["advisories"]
    assert adv["id"] == JINJA_VULN["id"]  # GHSA preferred: it has the severity
    assert not any(q.url.path.endswith("PYSEC-2019-217") for q in osv.requests)  # duplicate never even fetched


# --- safe upgrade version (deterministic, not left to the LLM) -------------

from app.tools.deps_scan import Advisory, affected_intervals, safe_upgrade  # noqa: E402


def _adv(vid: str, events: list[dict], pkg: str = "jinja2") -> tuple:
    raw = {"id": vid, "affected": [{"package": {"name": pkg, "ecosystem": "PyPI"},
                                     "ranges": [{"type": "ECOSYSTEM", "events": events}]}]}
    fixed = [e["fixed"] for e in events if "fixed" in e]
    adv = Advisory(id=vid, aliases=[], summary="", severity="medium", fixed_in=fixed, url="")
    return (adv, *affected_intervals(raw, pkg))


def test_safe_version_covers_all_advisories_like_the_real_jinja2_case() -> None:
    """The live run: the LLM said 'upgrade to 2.10.1' although one CVE is only fixed in 3.1.6."""
    advs = [_adv(f"A{i}", [{"introduced": "0"}, {"fixed": f}])
            for i, f in enumerate(["2.10.1", "2.11.3", "3.1.3", "3.1.4", "3.1.5", "3.1.6"])]
    assert safe_upgrade("2.10", advs) == ("3.1.6", [])


def test_safe_version_handles_backport_branches() -> None:
    # A: fixed on two branches (1.2.5 and 2.0.3). B: fixed only in 2.0.1.
    a = _adv("A", [{"introduced": "0"}, {"fixed": "1.2.5"}, {"introduced": "2.0.0"}, {"fixed": "2.0.3"}])
    b = _adv("B", [{"introduced": "0"}, {"fixed": "2.0.1"}])
    # 1.2.5 is still hit by B; 2.0.1 is still hit by A's 2.x range: the answer is 2.0.3.
    assert safe_upgrade("1.2.0", [a, b]) == ("2.0.3", [])


def test_safe_version_reports_unfixed_and_last_affected() -> None:
    nofix = _adv("N", [{"introduced": "0"}])
    assert safe_upgrade("1.0", [nofix]) == (None, ["N"])
    la = _adv("L", [{"introduced": "0"}, {"last_affected": "1.4"}])
    fix = _adv("F", [{"introduced": "0"}, {"fixed": "1.5"}])
    assert safe_upgrade("1.0", [la, fix]) == ("1.5", [])  # 1.5 is past L's last_affected: L is fixed too
    assert safe_upgrade("1.0", [la]) == (">1.4", [])  # only a bound is known
    # One advisory with no fix must not block the upgrade that fixes the rest.
    assert safe_upgrade("1.0", [nofix, fix]) == ("1.5", ["N"])


def test_scan_output_includes_safe_version(ws) -> None:
    r = deps_rt(ws, FakeOsv()).execute("scan_dependencies", {"packages": [{"name": "jinja2", "version": "2.4.1"}]}, SEC)
    vp = r.data["vulnerable"][0]
    assert vp["safe_version"] == "2.10.1" and vp["unfixed"] == []
