#!/usr/bin/env bash
# Quality gate: the same checks a CI pipeline would run. Exit code != 0 means "don't merge".
#   bash scripts/check.sh            # lint + security + unit tests
#   bash scripts/check.sh --live     # also Ollama, Docker and OSV live tests
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venv/bin/python
[[ -x $PY ]] || { echo "No .venv - run: bash scripts/setup.sh"; exit 1; }

echo "==> ruff (bugs and bad patterns)"
$PY -m ruff check --isolated --select E4,E7,E9,F,B,UP,SIM,PLE app scripts tests

echo "==> bandit (security, medium+ severity)"
$PY -m bandit -q -r app -ll

echo "==> pytest"
if [[ "${1:-}" == "--live" ]]; then
    FOREMAN_LIVE_TESTS=1 FOREMAN_DOCKER_TESTS=1 FOREMAN_NET_TESTS=1 $PY -m pytest -q
else
    $PY -m pytest -q
fi
echo "==> all checks passed"
