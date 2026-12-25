# AGENTS.md

## Verification

- **Full check (lint + tests, matches CI)**: `./scripts/check.sh`
- **Targeted tests**: `uv run python -m unittest tests/<test_file.py>`
- **Local pre-commit hook (one-time per clone)**: `git config core.hooksPath .githooks`

## Workflow & Docs

- **Issue tracker**: GitHub (`#<number>`, default PR base `main`). See `docs/agents/issue-tracker.md`.
- **Triage labels**: Five canonical state labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.
- **Domain docs**: Single-context layout (`GLOSSARY.md` / `docs/adr/`). See `docs/agents/domain.md`.
- **Review standards**: Hard Violations, regression hotspots, and review caps for `$code-review`. See `CODING_STANDARDS.md`.
