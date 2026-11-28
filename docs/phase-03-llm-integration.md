# Phase 3 — LLM integration (Module 2)

## What changed

```mermaid
flowchart LR
    T[task] --> P[ChatPromptTemplate<br/>system rules + task in tags]
    P --> M[ChatOllama<br/>.with_structured_output]
    M -->|valid JSON| V[Pydantic<br/>TaskClassification]
    M -->|error / timeout| K[keyword classifier<br/>fallback]
    V --> S[(graph state)]
    K --> S
```

| File | Role |
|---|---|
| `app/services/llm.py` | Provider factory: `get_chat_model()`; Ollama helpers |
| `app/schemas/classification.py` | `TaskClassification`, the structured output schema |
| `app/nodes/llm_classify.py` | LLM classify node with keyword fallback |
| `app/graphs/router.py` | `build_router_graph(classifier=...)` accepts any classifier |
| `app/config.py` | New LLM settings (model, temperature, reasoning, context, timeout) |
| `tests/test_llm.py` | 10 unit tests with a fake model (no Ollama needed) |
| `tests/test_llm_live.py` | 4 opt-in tests against real Ollama |
| `scripts/chat_stream.py` | Streaming demo, optional reasoning display |
| `scripts/compare_models.py` | Accuracy and latency benchmark across local models |

## Concepts

### Chat models
LangChain wraps every provider behind one interface (`BaseChatModel`): `invoke`, `stream`, `batch`, `with_structured_output`, `bind_tools`. That's why `get_chat_model()` is the **only** place that knows about vendors. Paid providers are imported lazily, so their packages are needed only if selected.

### Prompt templates
`ChatPromptTemplate` builds a list of messages (system + human) from variables. Keeping the rules in the **system** message and the user's text in the **human** message, wrapped in `<task>` tags, is the first line of prompt-injection defence: the model is told the task is data. Small models can still be fooled, which is why the benchmark includes an injection case.

### Structured output
`model.with_structured_output(TaskClassification)` converts the Pydantic model to a JSON schema. With Ollama (method `json_schema`, the default) the schema is passed as `format`, and generation is **constrained** to valid JSON of that shape. Pydantic then validates the values (`confidence` must be 0–1, `category` one of five). You get a typed object, not a string to parse.

### Model configuration
- `temperature=0`: routing should be repeatable, not creative.
- `reasoning=False`: turns off "Thinking...". For a 5-way choice it adds seconds and little accuracy on small models. You can turn it on per call (`chat_stream.py --think`).
- `num_ctx=4096`: the context window. A bigger one uses more RAM, the scarce resource on this laptop.
- `timeout`: a hung model must not freeze the graph.

### Streaming
`model.stream(messages)` yields `AIMessageChunk`s as tokens arrive. Time-to-first-token is what a user feels. In Phase 8 the API will forward these chunks to the client.

### Graceful degradation
Any exception from the LLM falls back to the keyword classifier, and the trace records why. The graph never crashes because Ollama is down.

## Common mistakes
1. Importing `ChatOllama` all over the codebase, which makes switching providers a refactor.
2. Parsing free text with regex instead of using structured output.
3. Putting user text in the system prompt, which gives it the authority of your own rules.
4. Leaving thinking on for simple routing, which makes it 3–10× slower on CPU.
5. Unit tests that call a real model: slow, flaky, and they fail when Ollama is off. Use fakes for logic; keep live tests opt-in.
6. Loading two models at once on a 16 GB machine. The benchmark unloads each model (`keep_alive=0`) when it finishes.

## Known limitations
- 1.7B–4B models misclassify ambiguous tasks; the benchmark tells us how often.
- The injection defence is basic. Phase 10 adds real input/output guards.
- The agents are still placeholders; real LLM work starts in Phase 4 with tools.
