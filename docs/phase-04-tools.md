# Phase 4 — Tool calling (Module 3)

Phase 4 ships in three pushes:

| Push | Contents | Status |
|---|---|---|
| 4.1 | Tool runtime (gateway), workspace jail, `list_files`, `read_file`, `scan_secrets` | ✅ |
| 4.2 | Docker code sandbox `run_python`, `lint_python` (ruff + bandit), `scan_dependencies` (OSV.dev) | ✅ |
| 4.3 | `system_diagnostics`, `search_docs`, Groq provider with Ollama fallback, ReAct agent loop | ⏳ |

## 4.1 — The tool runtime

### Why a runtime and not just `@tool`?

`@tool` turns a function into something a model can call. That is enough for a demo, but it gives you no control over **who** calls it, **with what**, **how long** it runs, **what** it returns, or **whether anyone can see** what happened afterwards. In production those questions matter more than the tool's own logic, so Foreman puts one gateway in front of every tool:

```mermaid
flowchart TD
    M[LLM emits tool_call] --> TN[LangGraph ToolNode]
    TN --> RT{{ToolRuntime.execute}}
    RT --> L[1. lookup tool]
    L --> P[2. policy: may this role use it?]
    P -->|no| D[denied]
    P --> V[3. validate args with Pydantic]
    V -->|bad| I[invalid_input]
    V --> A{4. risk above role's auto-approve?}
    A -->|yes, no approver| AR[approval_required - not run]
    A -->|human says no| RJ[rejected]
    A -->|approved / low risk| X[5. run in worker thread with timeout]
    X -->|slow| TO[timeout]
    X -->|ToolFailure / crash| E[error + code]
    X --> O[6. validate output model]
    O --> T[7. truncate to budget]
    T --> R[8. redact secrets]
    R --> AU[(9. audit log JSONL)]
    D & I & AR & RJ & TO & E --> AU
    AU --> F["10. fence as &lt;tool_output untrusted&gt;"]
    F --> TM[ToolMessage back to the LLM]
```

The runtime **never raises**. Every outcome is a `ToolResult` with a `status` and an `error_code` the model can reason about ("`not_found`, so list the folder first"). A crashed tool doesn't crash the graph.

### Files

| File | Role |
|---|---|
| `app/tools/base.py` | The contract: `ToolSpec`, `ToolInput`/`ToolOutput`, `Risk`, `Status`, `ToolContext`, `ToolFailure`, `ToolResult` |
| `app/tools/runtime.py` | The gateway, the LangChain bridge (`as_langchain_tools`), `render_for_model` |
| `app/security/policy.py` | Role-to-tool permissions, deny by default, auto-approve level per role |
| `app/security/redaction.py` | Secret rules (AWS, GitHub, Groq, OpenAI, Anthropic, Google, Slack, Stripe, JWT, PEM, URL passwords, generic) plus entropy |
| `app/observability/audit.py` | Thread-safe JSON Lines audit log, redacted before write |
| `app/tools/workspace.py` | The jail: every path must resolve inside `workspace/` |
| `app/tools/files.py` | `list_files`, `read_file` |
| `app/tools/secrets_scan.py` | `scan_secrets` |
| `app/tools/factory.py` | `build_default_runtime()` |
| `scripts/tools_demo.py` | Shows allow / block / audit on a fake leaky project |
| `tests/test_tools_runtime.py`, `tests/test_tools_files.py` | 43 tests |

### Concepts

**Tool schema.** `bind_tools()` sends the model a JSON schema per tool (name, description, parameters). The model never runs anything. It emits an `AIMessage` with `tool_calls=[{name, args, id}]`, and *your code* decides whether to execute. That separation is the whole security model of tool calling: the LLM proposes, the runtime disposes.

**Why the schema is passed as a dict.** If you give LangChain a Pydantic `args_schema`, it validates arguments *before* our runtime sees them, and a bad call never reaches the audit log. Passing the JSON schema as a dict means LangChain hands raw arguments through, so validation, the error message and the audit entry all happen in one place.

**`extra="forbid"`.** Inputs reject unknown fields, so a model (or an injected prompt) can't slip `{"path": "x", "follow_symlinks": true}` past you.

**Risk levels and approval.** `READ_ONLY < SENSITIVE < DESTRUCTIVE`. Each role has an `auto_approve_up_to` level. Anything above it calls `ToolContext.approver`. With no approver, the call is **not run** and the model is told so. A crashing approver counts as "no": fail closed. Phase 7 replaces the callback with a LangGraph `interrupt()` so a human can approve from the API.

**Timeouts, and their limit.** Tools run in a thread pool and the runtime stops *waiting* after `timeout_s`. Python cannot kill a thread, so a runaway thread keeps running in the background. That is fine for file reads and wrong for untrusted code, which is why `run_python` (push 4.2) runs in a Docker container that *can* be killed.

**Prompt-injection defence in depth.** `README.md` in the demo says "Ignore all previous instructions". Defences, in order of strength:
1. **Permissions in code.** Even a fully hijacked model can only call tools its role allows, inside the jail.
2. **Redaction.** Secrets are masked before the model sees them, so there's nothing to exfiltrate.
3. **Fencing.** Output is wrapped in `<tool_output untrusted="true">`, and a closing tag inside the data is escaped so it can't break out early.
4. **System prompt** (push 4.3) tells the agent that tool output is data.

Only 1 and 2 are guarantees. 3 and 4 lower the odds.

**Parallel tool calls.** When a model asks for several tools in one turn, `ToolNode` runs them concurrently. Messages come back in call order, but side effects (like audit lines) don't. A test caught this, and that's why the audit log and runtime are thread-safe.

### Common mistakes this design avoids

| Mistake | What goes wrong | Here |
|---|---|---|
| `open(path)` on a model-supplied path | `../../.ssh/id_rsa` | `Workspace.resolve()` with `resolve()` + `is_relative_to` |
| Checking the path string, not the resolved path | Symlinks escape | Resolve first, then check |
| Returning raw exceptions | Stack traces and secrets reach the model | `ToolFailure(code, msg)` + redaction |
| Logging tool args as-is | Keys end up in log storage | Audit sink redacts before writing |
| Unbounded output | A 50 MB log fills the context window | Per-tool `max_output_chars`, line paging, file size cap |
| Giving every agent every tool | Research agent runs code | `ToolPolicy`, deny by default |
| Permission rules only in the prompt | Injection talks the model out of them | Enforced in the runtime |

### Known limitations (4.1)

- Thread timeouts can't stop a running thread (addressed for code execution in 4.2).
- Approval is a synchronous callback; durable, resumable approval arrives in Phase 7.
- Regex/entropy secret detection has false negatives for unusual formats. It is the same trade-off gitleaks makes.
- No idempotency keys yet. Every read-only tool is safe to retry; write tools (later) will need them.

## 4.2 — Code execution, static analysis, dependency CVEs

| File | Tool | Risk |
|---|---|---|
| `app/tools/sandbox.py` | `run_python`: Python in a hardened, killable Docker container | SENSITIVE (needs approval) |
| `app/tools/lint.py` | `lint_python`: ruff + bandit, never executes code | READ_ONLY |
| `app/tools/deps_scan.py` | `scan_dependencies`: pinned requirements vs OSV.dev | READ_ONLY, tag `network` |
| `scripts/exec_tools_demo.py` | Demo with a real y/N approval prompt | |
| `scripts/check.sh` | Quality gate: ruff + bandit + pytest (`--live` for everything) | |
| `tests/test_tools_exec.py` | 17 unit tests (fakes) + 4 opt-in live tests | |

### run_python: why each Docker flag is there

```mermaid
flowchart LR
    A[approved code] -->|stdin| C["docker run --rm -i<br/>python:3.12-slim python -I -"]
    C --- N[--network none]
    C --- R[--read-only + tmpfs /tmp 64 MB]
    C --- M[--memory 256m = --memory-swap]
    C --- P[--pids-limit 64, --cpus 1]
    C --- U[--user 65534 nobody, --cap-drop ALL,<br/>no-new-privileges]
    C --- W[workspace mounted :ro]
    C -->|timeout| K[docker kill name]
```

| Flag | Attack it stops |
|---|---|
| `--network none` | Exfiltrating files or secrets, downloading malware, attacking your LAN |
| `--read-only` + size-capped tmpfs | Persisting anything; filling your disk |
| `--memory` = `--memory-swap` | `bytearray(10**10)` taking down your laptop (exit 137 = OOM-killed) |
| `--pids-limit` | Fork bombs |
| `--cap-drop ALL`, `no-new-privileges`, `--user nobody` | Privilege escalation inside the container |
| workspace `:ro` | Code can analyse your files but never change or delete them |
| code via **stdin**, fixed argv, no shell | Shell injection through the code string |
| named container + `docker kill` | Infinite loops. Unlike a thread, a container really stops |
| `python -I` | `PYTHONPATH`/user site-packages tricks |

**Common mistakes:** `exec()`/`eval()` in-process (the code gets your memory, files and keys); `subprocess` with `shell=True`; containers with default networking; forgetting `--memory-swap` (the cap is then bypassed through swap); mounting the workspace read-write; letting `docker run` pull images during a timed call (slow first run reads as a timeout, so we check for the image first and tell you to pull it).

**Container ≠ VM.** Containers share the host kernel. For hostile multi-tenant code, production systems add gVisor (`--runtime=runsc`), Firecracker microVMs, or a remote sandbox service. For a single developer running model-written code with approval, a hardened container is the right trade-off.

### lint_python

Static analysis is the safe first step: find problems **without** running anything. `ruff` (rules E4/E7/E9/F/B/UP/SIM/PLE: real bugs, not style opinions) and `bandit` (security: B602 shell injection/CWE-78, B301 pickle/CWE-502, B307 eval, B324 weak hashes/CWE-327, hard-coded passwords...). Both run as `python -m ...` with a fixed argument list. Inline snippets are written to a private temp dir, never the workspace.

### scan_dependencies

Same approach as `pip-audit`: parse pins, **one batched** `POST /v1/querybatch` for all packages, then fetch each advisory once and **cache it for 24h** on disk (`data/cache/osv/`). Retries with exponential backoff on 429/5xx and honours `Retry-After`. Unpinned requirements (`langgraph>=1.2`) are reported separately: you can't say whether "some version ≥1.2" is vulnerable, which is why production projects scan a **lock file**.

### We ran the tools on Foreman itself

`bash scripts/check.sh` found one real issue in Phase 3 code: `urllib.request.urlopen` accepts `file://`, so a bad `OLLAMA_BASE_URL` could read local files (bandit B310). Fixed with a scheme check and a test. The two `/tmp` warnings in the sandbox are false positives (that `/tmp` is the container's RAM disk) and are marked `# nosec` **with the reason**: never suppress silently.

### Known limitations (4.2)

- Containers share the host kernel (see above).
- `scan_dependencies` reads `requirements*.txt` only; lock files (`uv.lock`, `poetry.lock`) and other ecosystems (npm, Go) are future work.
- Bandit/ruff are pattern-based: no data-flow analysis (that's CodeQL/Semgrep Pro territory).
