# Phase 6 — Multi-agent orchestration (Module 4)

| Push | Contents | Status |
|---|---|---|
| 6.1–6.3, 6.5 | Supervisor planner, specialists as subgraphs, parallel execution with `Send`, `scripts/foreman.py` | ✅ |
| 6.4 | Reviewer agent (reflection loop) | ⏳ |

## The graph

```mermaid
flowchart LR
    S([START]) --> T[start_turn<br/>reset results]
    T --> P[plan<br/>supervisor LLM<br/>structured output]
    P -->|"Send × N (parallel)"| W1[worker: security<br/>specialist subgraph]
    P -->|Send| W2[worker: support<br/>specialist subgraph]
    P -->|no subtasks| F[fallback]
    W1 --> Y[synthesize<br/>waits for ALL workers]
    W2 --> Y
    F --> Y
    Y --> E([END])
```

## Concepts

**Supervisor / planner–executor.** `plan` makes one small structured-output call (`Plan` = up to 3 `Subtask(agent, instruction)`) and calls no tools. Deciding *who does what* is separated from *doing it*: cheap, visible in the trace, testable with a fake planner. On any LLM failure it falls back to the Phase 2 keyword classifier.

**Self-contained instructions.** A specialist sees only its instruction, not the conversation. The planner gets the recent user/assistant turns and must turn "fix those" into "fix the command injection in exec_demo/vuln_app.py line 4". The conversation is wrapped in `<conversation>`/`<request>` tags and treated as data.

**`Send` = map-reduce.** `fan_out` returns `[Send("worker", {...}), ...]`. LangGraph runs all those worker calls in **one super-step**, in parallel, each with its own input (not the parent state). Their updates are merged by the `results` reducer, and `synthesize` runs once, after **all** of them. `RunnableConfig["max_concurrency"]` caps parallelism: `--concurrency 1` runs one specialist at a time, which matters on Groq's 8K tokens/minute.

**Subgraphs and state mapping.** Each specialist is a compiled graph with its *own* schema (`messages`, `steps`, `summary`, `owner`). The worker node maps parent → child (instruction → `HumanMessage`) and child → parent (final answer, tool names, evidence). Compiled **without** a checkpointer, a child inherits the parent's: every child step is saved under its own namespace (`worker:<task id>`; tested), and the parent's store is shared, so `remember` works inside workers (tested).

**Per-turn reset in a persistent thread.** `results` and `trace` use a reducer that appends, but resets when it receives `None`; `start_turn` sends `None`. Without it, turn 2 would re-show turn 1's results.

**Deterministic synthesis.** With several workers, `synthesize` joins their answers under headings in **plan order** (not finish order) without another LLM call. A merging LLM would cost tokens and could add claims no specialist made; each section keeps its own agent's evidence.

**Failure isolation.** A specialist that crashes becomes "the support agent failed" in its section; the others still answer (tested).

**Serialised approvals.** Two parallel specialists could both ask "Allow run_python?". `foreman.py` holds a lock around the prompt.

## Files

| File | Role |
|---|---|
| `app/nodes/planner.py` | `Plan`/`Subtask` schema, LLM planner (dedupe, cap, keyword fallback) |
| `app/graphs/orchestrator.py` | The graph: `start_turn`, `plan`, `Send` fan-out, `worker`, `fallback`, `synthesize` |
| `scripts/foreman.py` | Entry point; streams with `subgraphs=True` and labels each line by agent |
| `tests/test_orchestrator.py` | 13 tests: routing, parallelism (timing + peak), `max_concurrency`, ordering, fallback, failure isolation, per-turn reset, history for the planner, real specialist subgraph with evidence + store |

## Common mistakes

| Mistake | Effect |
|---|---|
| Passing the whole parent state to a child | Child schema mismatch, or the child sees everything |
| `operator.add` results in a persistent thread | Results pile up across turns |
| Merging answers with another LLM call | More tokens, plus claims nobody's tools support |
| Sorting results by finish time | Output order changes run to run |
| Unlimited parallelism on a rate-limited API | Every worker hits 429 at once |
| Instructions that say "those" | The specialist has no idea what "those" are |
