#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  exec "$ROOT/.venv/bin/python" -m agent.colab_train "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run python -m agent.colab_train "$@"
else
  exec python3 -m agent.colab_train "$@"
fi
