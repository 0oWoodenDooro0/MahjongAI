# Coding Standards

Review standards for `$code-review` (base-locked against the target branch) and localized self-checks. Keep mechanical checks in `ruff`, `scripts/check.sh`, and CI rather than here.

## Hard Violations (Blocking)

- **Security & access boundaries**: leaked secrets/credentials, unsafe deserialization (`pickle` or untrusted model loading on external input), or unvalidated trust-boundary input.
- **Game & environment state corruption**: silent state corruption in `mahjong/` or `env/` (broken 136-tile conservation, illegal `action_mask` or observation-space mismatches, unguarded mutable aliasing across players/turns, or swallowed errors on game-loop and training paths).
- **Gate & test integrity**: unauthorized test skips (`@unittest.skip`, `skipTest`, `@pytest.mark.skip`), weakened assertions on existing tests, unjustified linter/type suppressions (`# noqa`, `# type: ignore`), or unrequested weakening of CI/hook/linter configs.

## Judgement Calls (Non-Blocking)

- Cap low-severity Judgement Calls / nits at **5 per review**; bound remediation rounds at **2**.
- Back every behavioral claim with `file:line` evidence and flag systemic patterns once.
- Skip lockfiles (`uv.lock`), generated artifacts, formatting, and anything `scripts/check.sh` (`ruff` + tests) or CI already enforces.

## Regression Hotspots

- When `mahjong/` meld/tile contracts (`Tile`, `Meld.tiles`, `Declaration.add_kong`, `Player.can_add_kong`) change, verify 136-tile conservation in `tests/test_invariants.py` and meld/player tests.
- When `mahjong/game.py` step/turn transitions or `Action` encoding change, verify `env/mahjong/mahjong.py` observation shapes, `action_mask` semantics (`Box(0, 1, (39,), int8)` unified mask across `player_0..player_3`), and `agent/` policy mappings.
