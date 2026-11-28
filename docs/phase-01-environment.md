# Phase 1 — Environment report and setup

Inspected: 2026-11-27 on the CDAC Windows 11 machine.

## Diagnostic report

| Area | Finding | Impact / action |
|---|---|---|
| OS | Windows 11 Pro, build 26200, 64-bit | OK |
| PowerShell | 5.1 (Desktop) | OK. Scripts are written for 5.1 |
| Execution policy | CurrentUser = RemoteSigned | `.venv\Scripts\Activate.ps1` works. Downloaded scripts need `Unblock-File` |
| Long paths | Disabled | Low risk: the project lives at the short path `D:\foreman` |
| Python | 3.15 (default), 3.14, 3.12 installed | **Default `python` is 3.15 — too new for some AI packages.** We always use `py -3.12` |
| pip | 26.2.2 (global, 3.15) | Global pip is never used. Each venv has its own |
| uv | Not installed | Not needed |
| Git | 2.55, `user.name` not set | Must set name/email before the first commit |
| VS Code | 1.148 | OK |
| CPU / GPU | i5-1235U (10 cores), Intel UHD iGPU only | Local LLMs run **on CPU only**: use small models (≤3B) |
| RAM | 15.6 GB total, **1.9 GB free** at inspection | Main bottleneck for Ollama. Close browsers/apps before running models |
| Disk | C: 39.8 GB free, D: 186.8 GB free | Project **and Ollama models** go on D: |
| Ollama | Not installed | Needed in Phase 3 |
| Docker / WSL | Not installed, no WSL distro | Needed only in Phase 11 |
| PostgreSQL | Not installed | Needed in Phase 9 |
| SQLite CLI | Not installed | Not needed — Python's built-in `sqlite3` module is enough |
| API keys | None set | Ollama is the default provider. Paid providers stay optional |
| Existing folders | `Desktop\nexora-system-monitor`, `Documents\nexora_agent` (your other Nexora project) | Left untouched. The new project lives in `D:\foreman` |

## Decisions

1. **Python 3.12 in a dedicated `.venv`.** LangGraph 1.2 supports 3.10–3.13, and the brief targets 3.11/3.12. 3.15 is newer than many wheels (compiled packages) support, which causes slow source builds or install failures.
2. **Call the venv's python directly** (`.venv\Scripts\python.exe`) in scripts. This avoids "which python did I just run?" mistakes on a machine with three Pythons.
3. **Minimal dependencies per phase.** Phase 1 installs only `langgraph`, `python-dotenv`, `pytest`.
4. **Config never prints secrets.** `Settings.safe_dict()` masks keys, and a test enforces it.

## Known limitations

- Only 1.9 GB of free RAM at inspection; a 3B model needs ~2–3 GB.
- CPU-only inference: expect a few tokens per second.
