#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[check] Running ruff lint..."
if ! uv run --locked --group dev ruff check .; then
  echo "[check] FAIL: ruff lint reported violations." >&2
  exit 1
fi

echo "[check] Running unittest suite..."
if ! uv run --locked python -m unittest discover -s tests; then
  echo "[check] FAIL: unittest suite failed." >&2
  exit 1
fi

echo "[check] PASS: lint and tests succeeded."
