#!/usr/bin/env bash
# =====================================================================
#  Foreman - setup for Linux (Ubuntu)
#  Creates .venv with Python 3.12 (or 3.11), installs requirements, runs pytest.
#  Touches nothing outside this project folder. Never uses sudo.
#
#  From the project root:   bash scripts/setup.sh
#  Force a specific Python: FOREMAN_PYTHON=/path/to/python3.12 bash scripts/setup.sh
# =====================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() { printf '\n==> %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

pick_python() {
    if [[ -n "${FOREMAN_PYTHON:-}" ]]; then echo "$FOREMAN_PYTHON"; return 0; fi
    for candidate in python3.12 python3.11; do
        if command -v "$candidate" >/dev/null 2>&1; then echo "$candidate"; return 0; fi
    done
    return 1
}

step "Project root: $ROOT"

PY="$(pick_python)" || fail "Python 3.12 or 3.11 not found.
  Ubuntu 24.04:  sudo apt install python3.12 python3.12-venv
  Ubuntu 22.04:  install uv (no sudo):  curl -LsSf https://astral.sh/uv/install.sh | sh
                 then:                  uv python install 3.12
                 and re-run with:       FOREMAN_PYTHON=\"\$(uv python find 3.12)\" bash scripts/setup.sh"
step "Using $("$PY" --version) ($PY)"

if [[ -x .venv/bin/python ]]; then
    step ".venv already exists - reusing it"
else
    step "Creating .venv"
    if ! "$PY" -m venv .venv; then
        rm -rf .venv
        fail "Could not create the venv. On Ubuntu run:  sudo apt install ${PY##*/}-venv   then run this script again."
    fi
fi
VPY="$ROOT/.venv/bin/python"

step "Upgrading pip inside .venv"
"$VPY" -m pip install --upgrade pip --disable-pip-version-check -q

step "Installing requirements.txt"
"$VPY" -m pip install -r requirements.txt --disable-pip-version-check

step "Recording exact versions in requirements-lock.txt"
"$VPY" -m pip freeze > requirements-lock.txt

if [[ ! -f .env ]]; then
    step "Creating .env from .env.example (it is git-ignored)"
    cp .env.example .env
fi

step "Running pytest"
"$VPY" -m pytest -v

if [[ ! -d .git ]]; then
    if command -v git >/dev/null 2>&1; then
        step "Initialising git repository"
        git init -q -b main && echo "git repository created"
    else
        step "git not installed - skipping (sudo apt install git)"
    fi
fi

printf '\nSetup complete.\nActivate the venv with:  source .venv/bin/activate\n'
