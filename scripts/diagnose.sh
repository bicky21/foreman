#!/usr/bin/env bash
# =====================================================================
#  Foreman - read-only environment diagnostics for Ubuntu
#  Changes nothing. No sudo. Paste the output back to Claude.
#  Usage:  bash scripts/diagnose.sh
# =====================================================================
set -uo pipefail

row() { printf '%-14s %s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "=== Foreman environment report ($(date '+%Y-%m-%d %H:%M')) ==="
row "OS"        "$( . /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -sr)"
row "Kernel"    "$(uname -r)"
row "Session"   "${XDG_SESSION_TYPE:-unknown} / ${XDG_CURRENT_DESKTOP:-unknown}"
row "CPU"       "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs) ($(nproc) threads)"
row "RAM"       "$(free -h | awk '/^Mem:/ {print $2 " total, " $7 " available"}')"
row "Disk (~)"  "$(df -h "$HOME" | awk 'NR==2 {print $4 " free of " $2 " on " $6}')"
if have lspci; then
    row "GPU(s)" "$(lspci | grep -Ei 'vga|3d|display' | cut -d: -f3 | xargs | sed 's/ Advanced/; Advanced/2g')"
fi
echo
echo "--- Python ---"
row "python3"   "$(python3 --version 2>&1) ($(command -v python3))"
for v in 3.12 3.11; do
    if have "python$v"; then
        venv_ok="venv OK"; "python$v" -c 'import ensurepip' 2>/dev/null || venv_ok="venv MISSING (sudo apt install python$v-venv)"
        row "python$v" "$("python$v" --version 2>&1) - $venv_ok"
    else
        row "python$v" "not installed"
    fi
done
row "pip"       "$(python3 -m pip --version 2>/dev/null | cut -d' ' -f1-2 || echo 'not available for system python (fine - we use a venv)')"
row "uv"        "$(uv --version 2>/dev/null || echo 'not installed (optional)')"
echo
echo "--- Tools ---"
row "git"       "$(git --version 2>/dev/null || echo 'not installed')"
row "git user"  "$(git config --global user.name 2>/dev/null || echo 'not set') <$(git config --global user.email 2>/dev/null || echo 'not set')>"
row "VS Code"   "$(code --version 2>/dev/null | head -1 || echo 'not on PATH')"
row "Docker"    "$(docker --version 2>/dev/null || echo 'not installed (optional, Phase 11)')"
if have docker; then row "Docker run" "$(docker info >/dev/null 2>&1 && echo 'daemon reachable' || echo 'daemon not reachable / no permission')"; fi
row "PostgreSQL" "$(psql --version 2>/dev/null || echo 'not installed (optional, Phase 9)')"
row "SQLite"    "$(python3 -c 'import sqlite3; print(sqlite3.sqlite_version)' 2>/dev/null)"
echo
echo "--- Ollama ---"
if have ollama; then
    row "version" "$(ollama --version 2>/dev/null | tail -1)"
    if curl -s --max-time 3 http://localhost:11434/api/version >/dev/null; then
        row "server" "running on :11434"
        echo "models:"; ollama list 2>/dev/null | sed 's/^/  /'
    else
        row "server" "NOT running (start with: ollama serve  or  systemctl start ollama)"
    fi
    row "OLLAMA_MODELS" "${OLLAMA_MODELS:-default}"
else
    row "ollama" "not installed (install: curl -fsSL https://ollama.com/install.sh | sh)"
fi
echo
echo "--- API keys (presence only, values never printed) ---"
for k in ANTHROPIC_API_KEY OPENAI_API_KEY GOOGLE_API_KEY GROQ_API_KEY; do
    row "$k" "$([[ -n "${!k:-}" ]] && echo set || echo 'not set')"
done
echo
echo "--- Existing project folders ---"
for d in "$HOME/foreman" "$HOME/nexora" "$HOME/projects" "$HOME/code"; do
    [[ -e "$d" ]] && row "$d" "exists ($(ls -A "$d" | wc -l) entries)"
done
ls -d "$HOME"/*foreman* "$HOME"/*nexora* 2>/dev/null | sed 's/^/  found: /'
echo
echo "=== end of report ==="
