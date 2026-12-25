# Coding Standards

Review standards for this repository (Python 3.10+, `uv`, Mahjong rules engine + PettingZoo/Gymnasium RL environment & agents). Read during `$code-review` (base-locked against the target branch) and localized self-checks in `default-coding-loop.md`—not loaded during normal implementation.

Keep this file concise and judgement-focused. If a rule can be enforced mechanically by a linter, typechecker, pre-commit hook, or CI check, put it there instead of here.

## Hard Violations (Blocking)

- **Security & access boundaries**: leaked secrets/credentials, unsafe deserialization (`pickle` / untrusted model loading on external input), or unvalidated trust-boundary input.
- **Game & environment state corruption**: silent state corruption in `mahjong/` or `env/` (e.g. broken tile conservation, illegal action-mask / observation-space mismatches, unguarded mutable aliasing across players/turns, or swallowed errors on game-loop and training paths).
- **Gate & test integrity**: unauthorized test skips (`@unittest.skip`, `skipTest`, `@pytest.mark.skip`), weakened assertions on existing tests, newly added linter/type suppressions (`# noqa`, `# type: ignore`) without justification, or unrequested weakening of CI/hook/linter configs.
- _(Add repo-specific non-mechanical invariants here only as real bugs or `$retro` findings warrant them.)_

## Judgement Calls (Non-Blocking)

- Cap low-severity Judgement Calls / nits at **5 per review**; bound remediation rounds at **2**.
- Back every behavioral claim with `file:line` evidence and flag systemic patterns once rather than repeating per line.
- Skip lockfiles (`uv.lock`), generated artifacts, formatting, and anything automated linters, typecheckers, or CI already enforce.

## Regression Hotspots

_(Add coupling notes uncovered by bugs or `$retro`, e.g. "When `mahjong/` action encoding changes, verify `env/mahjong/mahjong.py` action masks and `agent/` policy mappings".)_
