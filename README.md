# MahjongAI

A reinforcement-learning research environment for **16-tile Taiwanese Mahjong**, built as a native
[PettingZoo](https://pettingzoo.farama.org/) `AECEnv`. The repository contains three layers:

- `mahjong/` — the pure game logic (tiles, hands, melds, declarations, board, game state machine).
- `env/` — the PettingZoo environment wrapper exposing seat-relative observations, action masks, and sparse rewards.
- `agent/` — baseline policies (`RandomAgent`, `AlgorithmAgent`) and an optional neural discard model (`ModelAgent`) with a Keras/TensorFlow training pipeline.

The goal is a faithful, deterministic, and contract-tested simulation of the variant that API-style
policy learning can be measured against, following the design decisions recorded in
[`docs/adr/`](docs/adr/).

## Mahjong variant implemented

- **Tile set**: 136 tiles — 34 distinct tile types × 4 copies each, no flower tiles:
  - Characters (萬) `C1`–`C9`
  - Dots (筒) `D1`–`D9`
  - Bamboo (條) `B1`–`B9`
  - Winds (風) `W1`–`W4` (East, South, West, North)
  - Dragons (箭) `Dragon1`–`Dragon3` (White, Green, Red)
- **Hands**: 4 seats, each dealt 16 tiles; the first turn player then draws one extra tile (holding 17) and must discard, after which play proceeds turn-by-turn.
- **Dead wall**: the last 16 tiles of the wall are reserved as the dead wall. When only the 16
  dead-wall tiles remain (`len(wall) <= 16`), the next draw ends the hand immediately in a draw.
- **Kong replacement draws**: kong declarations (`KONG`, `CLOSEDKONG`, `ADDKONG`) draw a replacement
  tile from the front of the wall (still respecting the dead wall); exhausting it ends the hand in a draw.
- **Calls on discards**: chow / pong / kong / win offers are offered to opponents in priority order
  after each discard, and self-draw wins are checked after every draw.

## Environment contract (PettingZoo AEC)

`env/mahjong_v0.py` exposes `env()` (with assertion/order-enforcing wrappers) and `raw_env()`:

- **Agents**: four fixed seats, `player_0` … `player_3`, driven in turn-based order via
  `agent_iter()` / `last()` / `step()`.
- **Observation** (`Dict` space per agent):
  - `observation`: `Box(0, 1, (26, 34), int8)` — seat-relative planes
    (own concealed hand, own melds, downstream/across/upstream opponents' declared melds, shared
    river as 4-plane tile-count thermometers, plus a candidate trigger-tile plane and a candidate
    meld-mask plane for non-discard offers). See
    [ADR-0002](docs/adr/0002-mahjong-observation-and-reward.md).
  - `action_mask`: `Box(0, 1, (39,), int8)` — unified legal-action mask shared across all seats.
- **Action space**: unified `Discrete(39)` for every seat:
  | Action range | Meaning |
  |---|---|
  | `0..33` | Discard tile id (`Tile` enum index) |
  | `34` | Pass (decline an offered call) |
  | `35` | Chow |
  | `36` | Pong |
  | `37` | Kong (open / closed / added) |
  | `38` | Win |
- **Rewards**: sparse terminal rewards only — `+1.0` for the winner, `-1.0` for the other three
  players on a win; `0.0` on wall draws and every non-terminal step. See
  [ADR-0001](docs/adr/0001-pettingzoo-aec-four-player-env.md) and
  [ADR-0002](docs/adr/0002-mahjong-observation-and-reward.md).

## Repository layout

```
mahjong/                    # Pure game logic: Tile, Hand, Meld, Declaration, Board, Game
env/                        # PettingZoo AECEnv: env/mahjong_v0.py (+ env/mahjong/mahjong.py)
agent/                      # Policies: RandomAgent, AlgorithmAgent, ModelAgent, training pipeline
tests/                      # unittest suite (game invariants, env contract, packaging)
docs/adr/                   # Architecture decision records
scripts/check.sh            # Canonical lint + test entry point (used by CI)
scripts/train.py            # End-to-end retraining CLI (local and Google Colab)
scripts/train_colab.sh      # One-command Google Colab CLI (`colab`) GPU trainer
scripts/evaluate.py         # Model evaluation & seat-rotated head-to-head report CLI
```

## Development setup

Requires Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # core dependencies (gymnasium, numpy, pettingzoo)
uv sync --group dev          # + ruff (lint/dev tooling)
uv sync --extra ml           # + optional TensorFlow/Keras for ModelAgent & training
git config core.hooksPath .githooks   # one-time: enable local pre-commit hook
./scripts/check.sh           # canonical check: ruff lint + full unittest suite
```

Run a single test file:

```bash
uv run python -m unittest tests/test_packaging.py
```

The ML stack is optional: everything except `ModelAgent` and the `train` pipeline runs on core
dependencies only. Missing-ML usage raises an `ImportError` telling you to run `uv sync --extra ml`.

## Usage

### Playing a seeded episode

```python
from agent import RandomAgent, run_in_agent
from env.mahjong_v0 import env

# Convenience: play a full episode and collect the final game state
state = run_in_agent(RandomAgent(), seed=0)
print(state["win"], state["move_count"])

# Or drive the PettingZoo AEC environment directly
mahjong_env = env()
mahjong_env.reset(seed=42)
for agent in mahjong_env.agent_iter():
    observation, reward, termination, truncation, info = mahjong_env.last()
    if termination or truncation:
        mahjong_env.step(None)
        continue
    action = mahjong_env.action_space(agent).sample(observation["action_mask"])
    mahjong_env.step(action)
mahjong_env.close()
```

### Training and evaluating a discard model (`ModelAgent`)

Data generation runs on the core install; training and neural inference need the `[ml]` extra.

```bash
uv sync --extra ml
```

```python
from agent import (
    AlgorithmAgent, ModelAgent, make_train_data, run_agent_in_times, train,
)

# 1. Generate discard demonstrations with a non-ML policy (no [ml] extra needed)
make_train_data(
    AlgorithmAgent(),
    data_path="data/discard_data.npy",
    labels_path="data/discard_labels.npy",
    times=100,
)

# 2. Train the discard model (needs keras/tensorflow from the [ml] extra)
#    Paths default under data/ and create parent directories automatically.
train(
    data_path="data/discard_data.npy",
    labels_path="data/discard_labels.npy",
    model_path="data/discard_model.keras",
    log_dir="data/logs",
    lr=0.001,
    epochs=1,
    batch_size=32,
)

# 3. Evaluate the trained model over episodes
run_agent_in_times(ModelAgent(discard_path="data/discard_model.keras"), times=10)
```

You can also run the module CLI directly from the repository root (`uv run python -m agent.agent --help`).

`run_agent_in_times` prints win counts and average move counts (winning vs. non-winning episodes);
`get_train_data_info` summarizes the label distribution of a generated dataset.

### Retraining with `scripts/train.py` and Google Colab

For full end-to-end retraining (fresh `(26, 34)` dataset generation → label summary → Keras model
training with best-checkpoint saving → `ModelAgent` vs. teacher evaluation on disjoint seeds), use
`scripts/train_colab.sh` via the [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)
(`colab`) CLI or run `scripts/train.py` locally.

#### Google Colab CLI (recommended)

Requires [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (`uv tool install google-colab-cli`):

```bash
# Default GPU is L4 with automatic downgrade along H100 -> A100 -> L4 -> T4 if unavailable
uv run mahjong-train-colab --episodes 2000 --epochs 50 --batch-size 64

# Or pick a preferred GPU / custom fallback chain / disable fallback
uv run mahjong-train-colab --gpu A100                  # tries A100 -> L4 -> T4
uv run mahjong-train-colab --gpu L4 --gpu-fallbacks T4,CPU
uv run mahjong-train-colab --gpu T4 --no-gpu-fallback

# Resume after an interruption (uploads saved data + checkpoint from --output-dir)
uv run mahjong-train-colab --output-dir data --seed 42 --reuse-data --resume

# Or attach to an existing live session kept via --keep-session
uv run mahjong-train-colab --attach --session <session-name> --reuse-data --resume
```

You can also invoke `./scripts/train_colab.sh` directly with the same flags. After every epoch,
training writes `last_checkpoint.keras` and `training_state.json` alongside the best
`discard_model.keras` so `--resume` continues from the exact next epoch with preserved Adam
optimizer state, learning rate, and callback thresholds (without overwriting an earlier best model).
If training is interrupted (`Ctrl+C`) or fails mid-run, the runner automatically rescues saved
checkpoints, training state, and dataset files into `--output-dir` before stopping the remote VM
(unless `--keep-session` is set). It installs only core environment packages plus `--no-deps -e .`
so Colab's preinstalled CUDA-enabled TensorFlow/Keras stays intact.

#### Local training

```bash
# Local end-to-end retrain (requires the [ml] extra; also available as scripts/train.py)
uv run --extra ml mahjong-train \
  --output-dir data/run1 \
  --episodes 2000 \
  --epochs 50 \
  --batch-size 64 \
  --mixed-precision

# Resume after an interruption using saved data and checkpoint
uv run --extra ml mahjong-train \
  --output-dir data/run1 \
  --reuse-data \
  --resume
```

#### Model Evaluation & Head-to-Head Report

Generate an offline test-split accuracy summary (Raw & Masked Top-1/Top-3 + Legal-Tile Mass) and
seat-rotated 4-player head-to-head benchmarks (`ModelAgent` vs `RandomAgent` and `AlgorithmAgent`),
saved as `data/eval/eval_report.md` and `data/eval/eval_report.json`:

```bash
uv run --extra ml mahjong-eval --output-dir data --episodes 40 --seed 5000
```
