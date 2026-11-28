# Running Foreman on Ubuntu

Foreman runs on both Windows 11 and Ubuntu. Code, tests and `.env` settings are identical;
only the setup script and Ollama installation differ.

| | Windows | Ubuntu |
|---|---|---|
| Setup script | `scripts\setup.ps1` | `scripts/setup.sh` |
| Activate venv | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| Set env var for one command | `$env:FOREMAN_LIVE_TESTS = "1"` | `export FOREMAN_LIVE_TESTS=1` |
| Ollama | Desktop app / `ollama serve` | systemd service (starts at boot) |
| Model storage | `D:\Ollama\models` | `/usr/share/ollama/.ollama/models` (default) |

## Python
- **Ubuntu 24.04** ships Python 3.12: `sudo apt install python3.12-venv` if the venv step fails.
- **Ubuntu 22.04** ships 3.10, which is too old for the project's 3.11/3.12 target. Use `uv`
  (no sudo, installs into your home folder):
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv python install 3.12
  FOREMAN_PYTHON="$(uv python find 3.12)" bash scripts/setup.sh
  ```

## Ollama
```bash
curl -fsSL https://ollama.com/install.sh | sh     # needs sudo; installs a systemd service
ollama pull lfm3:1.7b                              # Foreman default (won the Phase 3 benchmark)
systemctl status ollama                            # should be "active (running)"
```
Unlike Windows, there is no need for `ollama serve` in a separate window: the service runs in the background.

### AMD Radeon GPUs
Ollama may or may not use an AMD laptop GPU (e.g. RX 6500M, 4 GB). Check after the first model run:
```bash
ollama ps          # PROCESSOR column: "100% GPU", "100% CPU" or a split
```
CPU-only works fine for `lfm3:1.7b`. Don't spend time forcing GPU support on a 4 GB card at this stage.
