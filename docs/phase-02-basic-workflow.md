# Phase 2 — Basic LangGraph workflow (Module 1: Fundamentals)

## What we built

A task router: the skeleton of the Foreman orchestrator. No LLM yet.

```mermaid
flowchart TD
    S([START]) --> C[classify]
    C -.research.-> R[research_agent]
    C -.coding.-> K[coding_agent]
    C -.security.-> SE[security_agent]
    C -.support.-> SU[support_agent]
    C -.unknown.-> F[fallback]
    R & K & SE & SU & F --> Z[finalize]
    Z --> E([END])
```

| File | Role |
|---|---|
| `app/schemas/state.py` | `ForemanState`, the shared state |
| `app/nodes/classify.py` | Keyword classifier (pure function + node) |
| `app/nodes/agents.py` | Placeholder agents, fallback, finalize |
| `app/graphs/router.py` | Builds and compiles the graph |
| `tests/test_router.py` | 18 tests |
| `scripts/run_router.py` | Demo: streams each step and prints the Mermaid diagram |

## Core concepts

### 1. What LangGraph is, and why it exists
An LLM call is stateless: text in, text out. Real agents need **loops** (try → check → retry), **branches** (pick a specialist), **pauses** (wait for human approval) and **memory** (resume tomorrow). LangChain chains are mostly straight lines. LangGraph models your agent as a **state machine**: a graph of steps that share one state object.

- **LangChain** = building blocks (model wrappers, prompts, tools).
- **LangGraph** = control flow, state, persistence, human-in-the-loop.

You can use LangGraph with no LangChain at all, as this phase does.

### 2. State
`ForemanState` is a `TypedDict`: a dict with declared keys. Every node receives the **whole state** and returns a **partial update** (only the keys it changes).

### 3. Reducers: how updates are merged
By default a key is **overwritten** by the latest update. With `Annotated[list[str], operator.add]` LangGraph instead does `old + new`, so `trace` **accumulates** across nodes. `test_trace_reducer_appends_in_order` proves this.

### 4. Nodes and edges
- **Node** = a function `state -> dict`.
- **Normal edge** `add_edge(a, b)`: always go from a to b.
- **Conditional edge** `add_conditional_edges("classify", route_by_category, [...targets])`: after `classify`, call the routing function and go to the node whose name it returns.
- **`START` / `END`**: special entry and exit points.

### 5. Compile and invoke
`builder.compile()` validates the graph (unknown nodes, dangling edges) and returns a runnable. Then:
- `graph.invoke(input)` → the final state.
- `graph.stream(input, stream_mode="updates")` → one `{node: update}` per step (used by the demo, and later by the API to show live progress).

### 6. How it works internally (simplified)
LangGraph runs in **super-steps** (the Pregel / BSP model):
1. Find the nodes that are triggered.
2. Run them (nodes in the same step can run in parallel).
3. Merge all their updates into the state through the reducers.
4. Follow the edges to find the next nodes. Repeat until `END`.

Each state key is stored in a **channel**. The reducer is the channel's merge rule. This is why nodes return updates rather than mutating state: two parallel nodes would otherwise overwrite each other's changes.

## Common mistakes
1. **Mutating state** (`state["trace"].append(...)`) instead of returning an update. It may seem to work, but it breaks reducers, parallelism and checkpoints.
2. **Forgetting a reducer on a list.** Without `operator.add`, each node's list *replaces* the previous one.
3. **Side effects in the routing function.** It must only read state and return a name.
4. **Not listing the conditional targets.** Diagrams then show wrong branches, and typos are caught later.
5. **Substring keyword matching** ("unicode" → coding). We match whole words.

## Production notes
- The router pattern = a "supervisor" that picks a specialist. In Phase 6 each agent becomes a subgraph.
- Rule-based routing is still used in production as a **cheap first pass** before calling an LLM.

## Known limitations
- The keyword classifier is crude: ties and unseen wording give `unknown`.
- The agents are placeholders; real LLM calls arrive in Phase 3.
