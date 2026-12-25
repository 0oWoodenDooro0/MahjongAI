# AGENTS.md

## Verification

- **Targeted tests**: `uv run python -m unittest tests/<test_file.py>`
- **Full test suite (Pre-PR)**: `uv run python -m unittest discover -s tests` _(no linter, typechecker, or CI workflow is configured yet)_

## Workflow & Docs

- **Issue tracker**: GitHub (`#<number>`, default PR base `main`). See `docs/agents/issue-tracker.md`.
- **Triage labels**: Five canonical state labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.
- **Domain docs**: Single-context layout (`GLOSSARY.md` / `docs/adr/`). See `docs/agents/domain.md`.
- **Review standards**: Hard Violations & review rules for `$code-review`. See `CODING_STANDARDS.md`.
