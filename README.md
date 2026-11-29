# Foreman — Stateful Multi-Agent Runtime

A LangGraph-based multi-agent platform built in small, tested phases.

## Status

| Phase | Topic | Status |
|---|---|---|
| 1 | Environment and installation | ✅ done |
| 2 | Basic LangGraph workflow | ✅ done |
| 3 | LLM integration (Ollama first) | ✅ done |
| 4 | Tool calling: runtime, 9 tools, ReAct agents, Groq | ✅ done |
| 5 | Memory: threads, resume, summaries, time travel, hybrid search, long-term memory | ✅ done |
| 6 | Multi-agent: supervisor, parallel specialists (Send), subgraphs, reviewer loop | ✅ done |
| 7 | Human-in-the-loop approval | ⏳ |
| 8 | FastAPI backend | ⏳ |
| 9 | PostgreSQL and JWT auth | ⏳ |
| 10 | Testing, hardening, observability | ⏳ |
| 11 | Docker and deployment docs | ⏳ |

## Quick start (Ubuntu, from GitHub)

```bash
git clone https://github.com/bicky21/foreman.git ~/foreman
cd ~/foreman
bash scripts/diagnose.sh      # read-only environment report
bash scripts/setup.sh         # creates .venv, installs deps, runs tests
source .venv/bin/activate
python -m pytest -v
FOREMAN_LIVE_TESTS=1 python -m pytest -v   # also runs live Ollama tests
```

## Quick start (Windows 11, PowerShell)

```powershell
cd D:\foreman
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
python -m pytest -v
```

Requires Python 3.12 (`py -3.12`). Do not use the system default `python`.

## Quick start (Ubuntu)

```bash
cd ~/foreman
bash scripts/setup.sh
source .venv/bin/activate
python -m pytest -v
```

See `docs/setup-ubuntu.md` for Python and Ollama on Linux.

## Layout

```
app/          application code (agents, graphs, nodes, tools, memory, api, ...)
tests/        pytest suite
scripts/      setup and helper scripts
docs/         phase reports and design notes
```

See `docs/phase-01-environment.md` for the environment report.
