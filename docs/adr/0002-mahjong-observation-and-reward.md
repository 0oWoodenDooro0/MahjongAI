---
status: accepted
---

# Use (26, 34) seat-relative observation planes with candidate offer encoding and sparse terminal rewards

Supersedes the `(20, 34)` observation layout clause in `ADR-0001`. The previous `(20, 34)` tensor omitted the acting player's own declared melds, stacked opponent declarations in absolute seat order (`0..3`), and gave policies no visibility into which tile or meld option was being offered on non-discard calls (`CHOW`, `PONG`, `KONG`, `CLOSEDKONG`, `ADDKONG`, `WIN`). We change `MahjongEnv`'s `observation` space to `Box(0, 1, (26, 34), int8)` and keep sparse terminal rewards (`+1.0` for the winner, `-1.0` for the other three players, `0.0` on wall draws and all non-terminal steps).

## Observation Layout `(26, 34)`

- `[0:4]`: acting player's concealed hand (`4`-plane tile-count thermometer).
- `[4:8]`: acting player's declared melds (`4`-plane tile-count thermometer).
- `[8:12]`: downstream opponent `(seat + 1) % 4` declared melds.
- `[12:16]`: across opponent `(seat + 2) % 4` declared melds.
- `[16:20]`: upstream opponent `(seat + 3) % 4` declared melds.
- `[20:24]`: shared discard river (`4`-plane tile-count thermometer).
- `[24]`: candidate trigger tile (`1`-hot plane for the acting player on non-discard actions: last discarded tile on `CHOW`/`PONG`/`KONG`/discard-`WIN`, added tile on `ADDKONG`, kong tile on `CLOSEDKONG`, last drawn tile on self-draw `WIN`; all zeros on `DISCARD`, non-acting agents, or terminal states).
- `[25]`: candidate meld mask (binary plane marking distinct tiles in the offered meld for `CHOW`/`PONG`/`KONG`/`CLOSEDKONG`/`ADDKONG`; all zeros on `DISCARD`, `WIN`, non-acting agents, or terminal states).

## Considered Options

- **`(29, 34)` with 4-plane candidate meld thermometer**: Rejected because `action_mask` already disambiguates meld type (`CHOW`/`PONG`/`KONG`), making the extra three thermometer rows redundant sparse zeros.
- **`(28, 34)` with 4-plane candidate meld only (no trigger tile plane)**: Rejected because when a player already holds all three tiles of an offered `CHOW` meld, knowing the meld without the claimed discard tile does not uniquely identify which two tiles leave the hand.
- **Potential-based shanten-delta reward shaping or deal-in-only penalty**: Deferred to avoid shaping bias against defensive or high-value lines; sparse terminal rewards provide an unbiased baseline.

## Consequences

- `env/mahjong_v0.py` exports `OBSERVATION_CHANNELS`, `OBSERVATION_SHAPE`, and slice/plane index constants; `agent/agent.py` and `agent/algorithmAgent.py` consume `OBSERVATION_SHAPE` instead of hardcoding channel counts, while contract tests lock the literal `(26, 34)` shape.
- Any external `.keras` checkpoints or `.npy` datasets generated under the old `(20, 34)` layout are incompatible and must be regenerated.
