# Phase 4 — Tool calling (Module 3)

Phase 4 ships in three pushes:

| Push | Contents | Status |
|---|---|---|
| 4.1 | Tool runtime (gateway), workspace jail, `list_files`, `read_file`, `scan_secrets` | ✅ |
| 4.2 | Docker code sandbox `run_python`, `lint_python` (ruff + bandit), `scan_dependencies` (OSV.dev) | ✅ |
| 4.3 | `system_diagnostics`, `system_logs`, `search_docs`, Groq provider with Ollama fallback, ReAct agent loop | ✅ |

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

## 4.3 — The agent loop, diagnostics, docs search, Groq

| File | Role |
|---|---|
| `app/agents/tool_agent.py` | ReAct agent as an explicit `StateGraph`: step budget, context budget, clean termination |
| `app/agents/specialists.py` | research / coding / security / support: same engine, different role, prompt, budget |
| `app/services/llm.py` | `groq` provider; `get_agent_model()` = tools bound + Ollama fallback |
| `app/tools/diagnostics.py` | `system_diagnostics` (psutil, READ_ONLY), `system_logs` (journal, SENSITIVE) |
| `app/tools/search.py` | `search_docs`: BM25 over workspace files, heading-aware chunks, `file:line` citations |
| `scripts/run_agent.py` | Run any specialist with live tool trace and approval prompts |
| `tests/test_agent.py` | 16 tests with a scripted model + 1 live Groq test |

### The graph

```mermaid
flowchart LR
    S([START]) --> A[agent<br/>system prompt + compacted history<br/>model.bind_tools]
    A -->|no tool calls| E([END])
    A -->|tool calls, steps &lt; max| T[tools<br/>ToolNode -> ToolRuntime]
    A -->|tool calls, steps = max| L[limit<br/>answer pending calls, explain]
    T --> A
    L --> E
```

**ReAct, concretely.** The model never runs anything. It returns an `AIMessage` whose `tool_calls` list says "call `scan_secrets` with `{path: "."}`". The conditional edge reads that list: calls → `tools` node, none → `END`. `ToolNode` runs the calls (in parallel), appends one `ToolMessage` per call id, and the edge `tools → agent` gives the model the results. `add_messages` is the reducer that appends instead of overwriting.

**Why build it by hand?** Prebuilt helpers hide the decisions you need to own in production:

| Concern | What we do | Why |
|---|---|---|
| Runaway loops | `max_steps` per specialist, then a `limit` node | A confused model can call tools forever and burn the daily quota |
| Context and token budget | `compact_history`: latest tool results up to 6,000 chars, older ones 700 | Groq free tier = **8K tokens/minute**; one big file would exhaust it. State keeps the full text, only the prompt is compacted |
| Dangling tool calls | `limit` answers every pending call with a ToolMessage | Providers reject histories where a tool call has no result. It also keeps resumable threads (Phase 5) valid |
| Forbidden tools | Model is offered only its role's tools; the executor knows all tools | A prompt-injected call to `run_python` from the research agent reaches the runtime, is **denied and audited**. With the default wiring, ToolNode rejects it silently and the attempt never reaches the audit log. A test caught this. |
| Provider failure | `primary.with_fallbacks([ollama])` | 429 or a network drop: the same messages go to your local model |

**Groq.** `FOREMAN_LLM_PROVIDER=groq`, `FOREMAN_LLM_MODEL=openai/gpt-oss-120b`. Free tier is about 30 requests/min, 1K/day, 8K tokens/min (check console.groq.com → Limits for your account). `max_retries=2` lets the client retry 429s itself before the Ollama fallback takes over.

**Diagnostics without a shell.** The model picks checks from an **enum** (`cpu`, `memory`, `disk`...). It can never supply a command. `system_logs` runs exactly two fixed argv lists (`systemctl --failed`, `journalctl --priority=err`) and needs approval, because logs can contain personal data. Process **command lines are never collected**: they often contain tokens.

**BM25 in 30 lines.** `score = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·len/avglen))`. Rare words count more (idf), repeats have diminishing returns (k1 = 1.5), long chunks don't win just by being long (b = 0.75). Markdown is chunked per heading so a hit lands on a section, not a random window. The index is rebuilt only when a file's mtime or size changes.

### Known limitations (Phase 4)

- The router (Phase 2) and the specialists aren't connected yet: Phase 6 makes the orchestrator delegate to them.
- No memory between runs: each `run_agent.py` call starts fresh (Phase 5 adds checkpointers and thread IDs).
- Approval is a terminal prompt, synchronous, and lost if the process dies (Phase 7: `interrupt()` + resume).
- BM25 matches words, not meaning ("RAM" won't match "memory"); vector search arrives in Phase 5.
- Prompt-injection defences reduce the risk but don't eliminate it. The hard guarantees are permissions, the jail, the sandbox and approval.

## 4.4 — Fixes from the first live run on Groq

The first real run (all four agents, `openai/gpt-oss-120b`) worked end to end. Reading the output critically found four problems:

| Seen in the live run | Root cause | Fix |
|---|---|---|
| Security report: "CVE-2025-27516 covered by upgrading jinja2 to ≥ 2.10.1". It is fixed only in **3.1.6**. Following the advice leaves 6 CVEs open | The LLM merged fix versions across advisories itself, and got it wrong | `scan_dependencies` now returns `safe_version`, computed from OSV affected **ranges**. The prompt says to recommend exactly that |
| 86–170 s per agent run, no way to tell why | No per-step observability: Groq 429 retries, or a silent fallback to Qwen on CPU? | `run_agent.py` prints the serving model, latency and tokens per step, flags `FALLBACK`, and shows SDK retry messages |
| 4 Ollama live tests skipped ("openai/gpt-oss-120b not pulled") | Tests assumed the main provider is Ollama | They now test the configured fallback model |
| Coding agent printed the exploit output twice, in different orders | The model restated tool output instead of quoting it | Not fixed yet: Phase 10 adds an output-grounding check |

**The principle: don't ask the model for what code can compute.** Version-range arithmetic, counts and dates are deterministic. Put them in the tool's output, and let the model explain and prioritise. The safe-version logic handles backports: if advisory A is fixed in 1.2.5 **and** 2.0.3, and advisory B only in 2.0.1, then 2.0.1 is *not* safe, because it's still inside A's 2.x range. The answer is 2.0.3. An advisory with no fix at all is reported in `unfixed` and doesn't block the upgrade that fixes the rest.

## 4.5 — The context budget caused the loop it was meant to prevent

Second live run (trace from `run_agent.py`): every step ran on Groq, so no fallback. The waits were Groq's rate limiter (`Retrying request ... in 14/17/27/33 seconds`). But the security agent called `scan_dependencies` **4 times** and `lint_python` twice with identical arguments, hit its 10-step limit and gave no answer.

**Root cause:** `compact_history` (4.3) shrank *every* older tool result to 700 chars and ended with "call the tool again if needed". After the next tool call, the agent could see only 700 of the 4,105 chars of its dependency report, so it ran the scan again, as told. Each repeat added tokens and triggered more 429s: a feedback loop.

| Fix | How |
|---|---|
| Budget, not blanket shrinking | Total budget for tool results per prompt (`FOREMAN_AGENT_CONTEXT_CHARS`, default 12,000 ≈ 3K tokens). Newest results are kept whole; only when the budget is exceeded do the **oldest** shrink, with a note saying *don't* call the tool again |
| Duplicate-call guard | An exact repeat (same tool, same arguments) returns the earlier result and doesn't run. Errors and timeouts may be transient, so those do re-run. A repeated *rejected* `run_python` doesn't ask you twice |
| Graceful step limit | Out of steps → pending calls are closed, then **one tool-free call** turns the partial results into an answer |
| Trace labels | `(no model call)` for messages our code writes; `duplicate, reused` for guarded calls |

Each fix has a test that was checked to **fail with the fix removed**. Lesson: an optimisation that hides information from the model changes its behaviour. Measure the effect on real runs, not just token counts.

## 4.6 — Evidence comes from tools, not from the model's memory

Third live run: 29 s (was 140 s), 13K tokens (was 29K), each tool called once, the tool-computed safe versions used. But comparing the report with the real file showed **made-up evidence**: the report quoted `subprocess.Popen(cmd, shell=True)` and `pickle.loads(user_input)`, while the file says `subprocess.run("ping -c 1 " + request["host"], shell=True)` and `pickle.loads(request["session"])`. The agent had line numbers from bandit, never called `read_file`, and wrote plausible code from memory.

It also recommended `subprocess.run(["/bin/sh", "-c", cmd], shell=False)` as a fix for command injection. That is still command injection.

| Fix | Where |
|---|---|
| Every `lint_python` finding carries the exact source line (`code`) | `app/tools/lint.py` |
| Every vulnerable or unpinned package carries its exact requirements line (`evidence`) | `app/tools/deps_scan.py` |
| Rule: quote code only from tool output | `BASE_RULES`, security prompt |
| Rule: command-injection fixes use an argument list with no shell (`sh -c` is not a fix) | security prompt |

Same principle as 4.4: **if the model needs a fact to write the answer, put the fact in the tool result.** Prompt rules lower the error rate; data in the tool output removes the reason to guess. Still missing: an automatic check that every quoted line really exists at the cited `file:line` (a *grounding check*), and a reviewer step that catches unsafe advice. Both are planned (Phase 6 reflection, Phase 10 hardening).
