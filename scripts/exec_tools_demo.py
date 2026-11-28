"""Phase 4.2 demo: static analysis, dependency CVE scan, and sandboxed code with human approval.

    docker pull python:3.12-slim      # once
    python scripts/exec_tools_demo.py

You will be ASKED before any code runs. That prompt is the approval hook
(ToolContext.approver); Phase 7 turns it into a LangGraph interrupt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.tools.base import ToolCallRequest, ToolContext  # noqa: E402
from app.tools.factory import build_default_runtime  # noqa: E402

VULN_APP = '''import pickle, subprocess, hashlib

def handler(request):
    subprocess.run("ping -c 1 " + request["host"], shell=True)   # command injection
    user = pickle.loads(request["session"])                       # unsafe deserialisation
    token = hashlib.md5(request["email"].encode()).hexdigest()    # weak hash
    return eval(request["expr"])                                   # arbitrary code
'''

OLD_REQUIREMENTS = "jinja2==2.10\nrequests==2.19.0\npyyaml==5.3\nlanggraph>=1.2\n"

SANDBOX_PROBE = """import os, socket
print("uid:", os.getuid())
print("workspace files:", sorted(os.listdir('/workspace/exec_demo')))
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2); print("network: OPEN (bad)")
except OSError as e:
    print("network: blocked ->", type(e).__name__)
try:
    open("/workspace/exec_demo/hacked.txt", "w"); print("workspace write: ALLOWED (bad)")
except OSError as e:
    print("workspace write: blocked ->", type(e).__name__)
print("sum of squares:", sum(i * i for i in range(1, 1001)))
"""


def ask_human(req: ToolCallRequest) -> bool:
    print(f"\n>>> APPROVAL NEEDED: {req.context.role} wants to call {req.tool} ({req.risk.name})")
    print("--- code ---------------------------------------------")
    print(req.args.get("code", json.dumps(req.args, indent=2)))
    print("------------------------------------------------------")
    return input("Run it? [y/N] ").strip().lower() in {"y", "yes"}


def show(title: str, result, limit: int = 2500) -> None:
    print(f"\n=== {title}")
    print(json.dumps(result.model_dump(mode="json", exclude_none=True), indent=2)[:limit])


def main() -> None:
    s = load_settings()
    rt = build_default_runtime()
    demo = s.workspace_dir / "exec_demo"
    demo.mkdir(parents=True, exist_ok=True)
    (demo / "vuln_app.py").write_text(VULN_APP)
    (demo / "requirements.txt").write_text(OLD_REQUIREMENTS)

    sec = ToolContext(role="security_agent", thread_id="exec-demo")
    coder = ToolContext(role="coding_agent", thread_id="exec-demo", approver=ask_human)

    show("lint_python on a vulnerable handler", rt.execute("lint_python", {"path": "exec_demo/vuln_app.py"}, sec))
    show("scan_dependencies against OSV.dev (needs internet)",
         rt.execute("scan_dependencies", {"path": "exec_demo/requirements.txt"}, sec), limit=4000)
    show("run_python in the Docker sandbox (you decide)", rt.execute("run_python", {"code": SANDBOX_PROBE}, coder))
    print(f"\nAudit trail: {s.data_dir / 'audit' / 'tool_calls.jsonl'}")


if __name__ == "__main__":
    main()
