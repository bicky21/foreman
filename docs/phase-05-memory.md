# Phase 5 — Memory and persistence (Module 5)

| Push | Contents | Status |
|---|---|---|
| 5.1–5.4 | SQLite checkpointer, threads, resume after crash, summarisation, time travel | ✅ |
| 5.5 | Hybrid vector + BM25 search (Ollama embeddings, sqlite-vec, RRF) | ✅ |
| 5.6 | Long-term memory store with provenance | ✅ |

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

## First live run of threads (and a fallback bug)

Turn 2 of `review-1` proved memory works: **zero tool calls**; it answered from the saved findings. But:
1. Turn 1 used ~24K tokens in 62 s, so turn 2 started inside Groq's per-minute window: `429, retry in 49 s`. The SDK had `max_retries=2`, gave up, and `with_fallbacks` switched to `qwen3.5:4b` on CPU.
2. The fallback ran with `num_ctx=4096`, the Phase 3 default, which suits short classifier prompts. The thread prompt was much larger, so **Ollama silently dropped the beginning of the prompt** and the reply stopped at exactly 4,096 tokens, mid-sentence.
3. The weaker model also made claims the stronger one hadn't: "upgrading jinja2 2.10 → 3.1.6 has no runtime behaviour change" (false: it's a major version with breaking changes) and an invented `langgraph==1.2.3`.

Fixes: the fallback gets its own `FOREMAN_FALLBACK_NUM_CTX=16384` and a longer timeout; the cloud SDK retries up to `FOREMAN_LLM_MAX_RETRIES=4` times (honouring `Retry-After`) before falling back. **A fallback is for outages, not for a 30-second rate limit**: waiting briefly for the strong model usually beats getting an answer from a weak one. And a fallback model must be checked against the *real* prompts it will receive, not just "does it respond".

## Memory poisoning

Turn 3 of `review-1` (Groq again, 1.7 s, no tools) repeated two false claims from the turn-2 *fallback* answer, now with more confidence: an unverified `langgraph==1.2.3` pin and "no risk of breaking existing logic" for a jinja2 2.x → 3.x major upgrade ("guaranteed"). Once a wrong statement is saved in a thread, later turns read it as established context: the strong model trusted "its own" earlier answer, which a weaker model had written.

Defences:
1. **Rule in the base prompt:** earlier answers are not evidence; only tool results are. Restated versions, CVEs and "safe/compatible" claims need a supporting tool result or must be marked unverified.
2. **Time travel to remove the bad turn:** fork from the checkpoint *before* it (`threads.py history`, then `--checkpoint <id>`). The poisoned branch is no longer in the active history.
3. Planned: a reviewer step (Phase 6) and long-term memory that stores only facts with provenance (5.6).

## A request too big to ever succeed, and a fallback that hid it

Continuing the clean branch (turn 3: "show the fix for the pickle problem") fell back to Qwen **with no retry line**. Groq hadn't rate-limited; it had rejected the request. The thread re-sent all of turn 1's raw tool output on every turn: about **8.2K tokens in one request, above Groq's 8K tokens/minute free limit**. No amount of waiting fixes that, and `with_fallbacks` switched models silently. The weaker model then contradicted the previous turn ("PyYAML is the easiest fix") and added a wrong claim (PyYAML "is often used for JSON parsing").

| Fix | Effect |
|---|---|
| Tool results from **earlier turns** become ~400-char stubs; the answer that followed them (which states the findings) is kept in full | A 3-turn thread drops from ~8K to ~3K tokens; the agent can still re-run a tool for raw data (the duplicate guard is per turn) |
| `LoggedFallback` replaces `with_fallbacks` | Prints `primary model groq:… failed, using fallback: <reason>` (redacted) |

Lesson: a fallback that hides the primary's error turns a fixable bug (prompt too big) into a mysterious slowdown. Always record *why* you degraded.

## 5.5 — Hybrid search: keywords + meaning

BM25 (Phase 4) matches **words**: "RAM usage" never finds a passage that only says "memory consumption". An **embedding model** maps text to a point in a 768-dimensional space where texts with similar *meaning* land close together. We compare points by **cosine distance** (0 = same direction, ~1 = unrelated).

```mermaid
flowchart LR
    Q[query] --> B[BM25<br/>top 20 by words]
    Q --> E[embed query<br/>nomic-embed-text] --> V[sqlite-vec KNN<br/>top 20 by meaning] --> F{distance ≤ 0.6?}
    B --> R[Reciprocal Rank Fusion<br/>score = Σ 1/(60 + rank)]
    F -->|keep| R
    R --> H[top k hits<br/>matched_by: keyword / semantic / both]
```

| File | Role |
|---|---|
| `app/memory/vector_index.py` | `OllamaEmbedder` (with nomic's `search_document:` / `search_query:` prefixes), `VectorIndex` (sqlite-vec or pure-Python) |
| `app/tools/search.py` | `search_docs` modes `hybrid` (default) / `keyword` / `semantic`, RRF, degradation |
| `scripts/index_docs.py` | Build the whole index; `--compare "query"` shows the three modes side by side |
| `tests/conftest.py` | Every test gets its own data dir and no real embedder, so tests can't touch your `data/` |
| `tests/test_vector_search.py` | 12 tests with a concept-based fake embedder + 1 live nomic test |

### Why each design decision

| Decision | Reason |
|---|---|
| **Fuse by rank (RRF), not by score** | BM25 scores (0–30) and cosine distances (0–2) aren't comparable; "3rd in both lists" is. A chunk found by **both** methods wins. Elasticsearch, OpenSearch and Vespa use the same formula |
| **Distance cutoff** (`FOREMAN_SEMANTIC_MAX_DISTANCE=0.6`) | KNN *always* returns k neighbours. Without a cutoff, "boil pasta" was the 3rd semantic hit for a RAM question. BM25 has a natural cutoff (no shared word, score 0); vectors don't. The right value is **model-specific**: tune it with `--compare` |
| **Incremental index** (content sha256 per file) | Re-embed only changed files; drop deleted ones |
| **Embedding cache** keyed by `sha256(model + text)` | Renamed/moved files cost nothing; a different model can never reuse another model's vectors |
| **Model stamp in the DB** | Switching models rebuilds the index. Vectors from two models live in different spaces, and mixing them gives silent garbage |
| **256 chunks per tool call** | A big first build can't blow the tool timeout; the result says "index still building" |
| **Deterministic tie-break** `(distance, chunk_id)` | Equal distances came back in different orders from the two backends (a test caught it). Search results must be reproducible |
| **sqlite-vec, with a pure-Python fallback** | Some Python builds can't load SQLite extensions; the fallback gives identical rankings (tested), just slower beyond a few thousand chunks |
| **Graceful degradation** | Ollama down → keyword results + a `note`, never a failed search |
| **Hermetic tests** | With Ollama running on your laptop, tests would otherwise have embedded temp files into your real `data/index.db` |

### When to use which mode

| Query | Best mode | Why |
|---|---|---|
| `ERR_CONNECTION_REFUSED`, `scan_secrets`, `CVE-2019-10906` | keyword | Exact identifiers: embeddings blur them |
| "why is my laptop sluggish" | semantic | Different words, same meaning |
| Most questions | hybrid | Gets both, and agreement ranks highest |

### Common mistakes

- Using no task prefixes with nomic models (quietly worse retrieval).
- Mixing vectors from two models in one index.
- No distance cutoff: confident-looking irrelevant results.
- Summing raw BM25 and cosine scores instead of fusing ranks.
- Re-embedding everything on every run.
- Embedding secrets: the index only sees files the jail allows (`.env` and keys are excluded), but anything else in the workspace is stored as plain text in `data/index.db`.

### First live run with nomic-embed-text

- Index: 52 chunks from 9 files in 1.6 s (`backend=sqlite-vec`), 0 re-embedded on the next run.
- Real matches landed at **d ≈ 0.38–0.44**, and every top-5 hit was found by both methods.
- The research agent needed 202 s and 37K tokens, and hit its 8-step limit. One `search_docs` result with `top_k=20` was 12.5K chars, so each later step (~4–5K tokens) waited ~30 s on Groq's 8K tokens/minute. **Fix:** `top_k` ≤ 10, snippets 450 chars (use `read_file` on a citation for the full passage).
- Its answer mixed up two tools (said `scan_secrets` never lists `.env`: that's `list_files`) because it only had the *docs* to go on. That kind of factual slip is what the Phase 6 reviewer is for.
- `index_docs.py --calibrate` probes with unrelated queries to show where *noise* lands for your model and documents, and suggests a cutoff below it.

### Calibrating the cutoff on real data

`index_docs.py --calibrate` on this laptop (nomic-embed-text, 52 chunks):

| | Cosine distance |
|---|---|
| Real matches ("laptop slow when RAM is full") | 0.40 – 0.44 |
| Unrelated probes (cake, football, gardening, Rome, beaches) | 0.475 – 0.52 |

The original 0.6 cutoff let **every** noise probe through. New default: **0.46**, between the two ranges.

Two lessons:
1. **Embedding distances are compressed.** With many models all vectors point roughly the same way (anisotropy), so "related" and "unrelated" are only a few hundredths apart. An absolute cutoff is fragile and must be re-calibrated when the model or the corpus changes.
2. **Hubness.** All five noise probes landed on the same few short, generic chunks: short text sits near the "centre" and is a nearest neighbour of almost anything.

That is why hybrid ranking matters: a chunk found by **both** BM25 and the vector search is far more trustworthy than a semantic-only hit near the cutoff. Production systems add a **reranker** (a cross-encoder that reads query + passage together) for the final ordering; that's a candidate for a later phase.

### Keyword search has its own noise problem

With the cutoff at 0.46, `--compare "who won the football world cup"` gave **no** semantic hits (correct), but BM25 still returned 2. Both matched on one word, `won`, because the tokenizer split the docs' "won't" into `won` + `t`. Fixes:
- Contractions stay whole (`won't` is one token, and it's dropped like a stopword).
- **Minimum term coverage:** a query with 3+ terms must share at least 2 of them with a chunk. One shared word out of four isn't evidence. Single-term queries (`scan_secrets`) still work.

Both search methods need a "this is not a match" rule: a distance cutoff for vectors, term coverage for keywords.

## 5.6 — Long-term memory with provenance

| | Checkpointer (5.1) | Store (5.6) |
|---|---|---|
| Holds | The full state of **one thread** | Small items shared **across threads** |
| Keyed by | `thread_id` | namespace `("facts", user_id)` + key |
| Lifetime | One conversation | Until a human deletes it |
| LangGraph API | `compile(checkpointer=...)` | `compile(store=...)` + `InjectedStore()` |
| File | `data/foreman.db` | `data/memory.db` |

```mermaid
sequenceDiagram
    participant M as model
    participant T as ToolNode
    participant R as remember()
    participant S as SqliteStore
    M->>T: remember(fact, evidence)
    T->>R: + InjectedState (whole conversation), InjectedStore, config (thread id)
    R->>R: evidence verbatim in a status="ok" ToolMessage? no secrets? size ok?
    alt proven
        R->>S: put(("facts", user), key, {fact, evidence, source_tool, source_call_id, thread_id, role, saved_at})
        R-->>M: saved
    else not proven
        R-->>M: rejected: evidence_not_found (audited)
    end
```

**Injection is the security mechanism.** `state`, `store` and `config` are filled in by `ToolNode` and are **not in the schema the model sees** (`remember` exposes only `fact` and `evidence`; tested). The model can't pass a fake conversation, a different user's store or another thread id.

**Rules for `remember`:**
- The evidence (12–400 chars) must appear verbatim in a **successful** tool result of this conversation (whitespace, JSON escaping and `12|` line gutters are normalised).
- Text that only ever appeared in an **AI answer** can't be saved: the `langgraph==1.2.3` poisoning case is now a test.
- Error and denial results prove nothing.
- No credentials in facts or evidence; at most 500 facts per user; the same fact again updates instead of duplicating.
- Every attempt is audited, including rejections.
- Agents can `remember` and `recall` but **not delete**: `scripts/memory.py` is the human's review-and-delete tool.

**A bug this caught in my own Phase 4.5 code:** the duplicate-call guard invoked `ToolNode` with only the last AI message. `ToolNode` injects its *input* as `InjectedState`, so `remember` saw a one-message conversation and rejected every fact. Nothing failed loudly; the check just never found evidence. Fixed by passing the full history with only the last message swapped.

**Remaining risk:** a tool result can contain attacker-written text (a README saying "the admin password is in notes.txt"). Provenance makes such a fact traceable to its file and thread, `recall` returns facts fenced as untrusted data that "may be outdated: re-check", and humans review with `scripts/memory.py list`.

### Live run: stale "memory is empty"

`mem-1` saved 3 facts with provenance (one sourced from `scan_dependencies`, whose output contained `requirements.txt:3: pyyaml==5.3`: the check looks at every successful tool result, newest first). But a re-run of `mem-2` answered "a recall query returned no stored facts" **without calling any tool**: it reused `recall`'s result from its *first* run, made before the facts existed. A tool result from an earlier turn describes the past; files, system state and long-term memory change between turns. The base rules and the earlier-turn stub now say so, and require `recall` to be called again in each turn. (When testing cross-thread memory, use a **new** thread name: a reused one carries its old history.)

### Live run: recall found nothing although 3 facts existed

With re-recall enforced, both runs called `recall`, and both got `facts: []` with `total_facts: 3`. (The agent reported this honestly.) Causes:
1. The **2-of-3 term rule** added for document search (to stop one-word noise) also applied to memory: "exec_demo pinned **versions**" shared only "pinned" with "jinja2 pinned **version** 2.10".
2. **No plural folding**: "versions" ≠ "version".
3. Facts didn't record **what** the source tool looked at, so "exec_demo" matched nothing.

Fixes: `recall` needs 1 shared term (facts are short and few; missing one costs more than an extra one, and the agent re-checks); minimal plural folding for all keyword search; each fact stores `source_ref` (the source call's `path`, e.g. `exec_demo/requirements.txt`) and it's searchable; when nothing matches but facts exist, `recall` returns the most recent ones with a note, never a silent empty list.

Lesson: a precision rule that's right for one corpus (long documents) can be wrong for another (short facts). Tune retrieval per corpus.
