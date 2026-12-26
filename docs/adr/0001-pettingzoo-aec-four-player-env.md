---
status: accepted
---

# Use PettingZoo AECEnv with four player agents and unified Discrete(39) actions

Mahjong is strictly turn-based with one player decision per step, and the previous `ParallelEnv` with five dynamically swapped action-role agents (`discard`/`chow`/`pong`/`kong`/`win`) violated PettingZoo's live-agent and non-revival contracts. We migrate `env/mahjong/mahjong.py` (`env/mahjong_v0.py`) to a native PettingZoo `AECEnv` (`env()` / `raw_env()`) with four fixed seat agents (`player_0` through `player_3`), a shared `Dict` observation space (`observation`: `Box(0, 1, (20, 34), int8)`, `action_mask`: `Box(0, 1, (39,), int8)`), and a unified `Discrete(39)` action space (`0..33` tile discards, `34` pass, `35` chow, `36` pong, `37` kong, `38` win).

## Considered Options

- **Keep `ParallelEnv` with fixed agents**: Rejected because turn-based decisions would force three or four idle agents to submit dummy no-op actions every step and `parallel_api_test` performs weaker space/dtype checks than `api_test`.
- **`AECEnv` with five action-role agents**: Rejected because rewards could not be attributed per player and heterogeneous action/observation spaces plus non-`player_N` names diverge from standard PettingZoo multi-agent conventions.

## Consequences

- `env/mahjong_v0.py` exposes `env()` and `raw_env()` instead of `parallel_env()`; callers (`agent/agent.py`, `agent/algorithmAgent.py`, tests) iterate via `env.agent_iter()` / `env.last()` and consume the 39-element `action_mask`.
- Observations keep the `(20, 34)` `int8` tensor layout so existing Keras discard-model inputs remain compatible.
