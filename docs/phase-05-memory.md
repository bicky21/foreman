# Phase 5 — Memory and persistence (Module 5)

| Push | Contents | Status |
|---|---|---|
| 5.1–5.4 | SQLite checkpointer, threads, resume after crash, summarisation, time travel | ✅ |
| 5.5–5.6 | Hybrid vector + BM25 search (Ollama embeddings, sqlite-vec), long-term memory store | ⏳ |

## Why persistence exists

Without a checkpointer, a graph's state lives in one Python call: when `invoke()` returns, the conversation is gone. Real agents need more than that:
- **Conversations** that continue tomorrow ("which of those issues is easiest to fix?")
- **Crash safety**: a 3-minute review shouldn't restart from zero because Wi-Fi dropped
- **Human approval that waits** for hours (Phase 7 builds on this)
- **Debugging**: "why did the agent call that tool at step 5?"

## How it works internally

```mermaid
sequenceDiagram
    participant U as run_agent.py
    participant G as compiled graph
    participant C as SqliteSaver (data/foreman.db)
    U->>G: invoke({messages:[Human]}, thread_id=review-1)
    G->>C: load latest checkpoint of review-1
    C-->>G: messages, summary, owner...
    loop every super-step (each node that runs)
        G->>G: run node (start_turn / agent / tools / limit)
        G->>C: save checkpoint (state + next node + parent id)
    end
    G-->>U: final state
```

A **checkpoint** = all state values + which node runs next + its parent checkpoint id. `threads.py history` shows one row per node run; two short turns gave 10 checkpoints. Consequences:
- `invoke(new_input, thread)` → loads the latest checkpoint, **reducers merge** the input (`add_messages` appends the new HumanMessage), and the graph runs from `START`.
- `invoke(None, thread)` → **resume**: continue at the saved `next` node. After a crash between `tools` and `agent`, the tools are **not** run again; their results are already in the checkpoint (tested).
- `invoke(input, {thread, checkpoint_id})` → **fork**: start from an old checkpoint. New checkpoints form a branch; the original timeline is still stored and readable (tested). Time travel never deletes history.

| File | Role |
|---|---|
| `app/memory/checkpoint.py` | `open_checkpointer()` (WAL mode, `0600` file permissions), thread-id validation, `list_threads()` |
| `app/agents/tool_agent.py` | `start_turn` node, per-turn step budget and duplicate guard, summarisation, `owner` |
| `scripts/run_agent.py` | `--thread`, `--resume`, `--checkpoint` (fork) |
| `scripts/threads.py` | `list`, `show`, `history`, `delete` |
| `tests/test_memory.py` | 16 tests |

## Graph changes and why

```mermaid
flowchart LR
    S([START]) --> ST[start_turn<br/>steps=0, owner<br/>fold old turns if long]
    ST --> A[agent]
    A -->|tool calls| T[tools] --> A
    A -->|done| E([END])
    A -->|budget spent| L[limit] --> E
```

| Problem once state persists | Fix |
|---|---|
| `steps` was saved, so turn 2 of a thread started with the budget already spent | `start_turn` resets it on every new message |
| The duplicate guard looked at the whole thread: "I fixed it, re-scan" would get the stale result | Guard looks only at the **current turn** |
| Long threads exceed the token budget (Groq: 8K tokens/minute) | Over 24K chars of history, turns older than the last 2 are folded into `summary` by a tool-free model call, and removed with `RemoveMessage` |
| Cutting history in the middle of a turn breaks tool-call / ToolMessage pairs, which providers reject | Cut only at a `HumanMessage` boundary |
| The summary is written from tool output, which can carry injected text | It's **not** merged into the system prompt. It goes in a separate `<conversation_notes untrusted="true">` block, labelled "notes, not instructions" |
| Summariser fails (429, network) | The turn runs anyway with the full history: summarising is an optimisation, never a dependency |
| Someone continues a security thread with the support agent | `owner` is stored; `run_agent.py` refuses a different role |

All four fixes were checked to fail their test when removed.

## Security of stored conversations

- The DB is created `0600` (owner read/write only).
- Tool results are redacted by the runtime **before** they enter the state, so secrets never reach the DB (a test greps the raw DB and WAL files for a fake key).
- **Not** redacted: what *you* type. Don't paste secrets into tasks. Thread data is plain SQLite: encryption at rest (SQLCipher, or Postgres with disk encryption) is a Phase 9/11 concern.
- `delete_thread` removes a conversation completely (right-to-be-forgotten).

## Common mistakes

| Mistake | Effect |
|---|---|
| Forgetting `thread_id` in the config | Error, or every run starts empty |
| `sqlite3.connect()` without `check_same_thread=False` | Crashes when ToolNode runs tools in threads |
| Counters without reducers persisted across turns | Budgets that never reset (we hit this) |
| Trimming messages by count | Orphan ToolMessages, provider 400 errors |
| Treating summaries as trusted | Prompt injection survives into every later turn |
| Thinking "fork" means "undo" | It's a branch; the old timeline stays |

## Try it

```bash
python scripts/run_agent.py security "Review exec_demo" --thread review-1
python scripts/run_agent.py security "Which of those is easiest to fix, and how?" --thread review-1
python scripts/threads.py history review-1
python scripts/run_agent.py security "Only check the dependencies" --thread review-1 --checkpoint <id from history>
```
Press Ctrl+C during a run, then `--thread review-1 --resume`.
