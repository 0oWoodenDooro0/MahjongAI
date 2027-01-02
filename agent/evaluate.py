"""Model evaluation and seat-rotated head-to-head benchmark CLI for MahjongAI.

Produces both a Markdown summary table (``eval_report.md``) and machine-readable
JSON report (``eval_report.json``) covering:
1. Saved training metadata (``training_state.json`` when present).
2. Unseen test-split offline accuracy (Raw & Masked Top-1/Top-3 + Legal-Tile Mass).
3. Seat-rotated 4-player head-to-head matchups with parity-baseline,
   parity-delta, and deal-in-share diagnostics.
   - ``1 ModelAgent vs 3 RandomAgent``
   - ``1 ModelAgent vs 3 AlgorithmAgent``
   - ``1 AlgorithmAgent vs 3 RandomAgent`` (teacher reference)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import dataclasses
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from agent import Agent, AlgorithmAgent, ModelAgent, RandomAgent, ShantenAgent
from agent.agent import (
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_SEED,
    SUPPORTED_MODEL_OUTPUT_DIMS,
    get_training_state_path,
    load_action_masks,
    load_episode_ids,
    load_training_state,
    split_indices,
)
from agent.train_pipeline import DEFAULT_TEST_RATE, DEFAULT_VALIDATION_RATE
from env import mahjong_v0
from mahjong import Action

DEFAULT_EVAL_EPISODES = 200
DEFAULT_EVAL_OPPONENTS = "random,algorithm,shanten"
DEFAULT_EVAL_SEED = 5000
DEFAULT_OFFLINE_BATCH_SIZE = 32
_OPPONENT_LABELS = {"random", "algorithm", "shanten"}
_SELF_DRAW_HAND_SIZES = frozenset((2, 5, 8, 11, 14, 17))
_WILSON_Z_95 = 1.959963984540054


@dataclasses.dataclass(frozen=True)
class MatchResult:
    winner_seat: int | None
    deal_in_seat: int | None
    self_draw: bool
    move_count: int
    rewards: tuple[float, float, float, float]
    inference_ms_by_seat: tuple[float, float, float, float]


@dataclasses.dataclass(frozen=True)
class MatchupSummary:
    label: str
    candidate: str
    opponent: str
    episodes: int
    seed: int
    rotate_seats: bool
    wins: int
    self_draw_wins: int
    discard_wins: int
    deal_ins: int
    draws: int
    win_rate: float
    win_rate_ci_low: float
    win_rate_ci_high: float
    deal_in_rate: float
    draw_rate: float
    mean_reward: float
    avg_win_moves: float
    avg_inference_ms: float
    opponent_wins: int
    parity_win_rate: float
    win_rate_delta_vs_parity: float
    parity_mean_reward: float
    mean_reward_delta_vs_parity: float
    deal_in_share_of_opp_wins: float


@dataclasses.dataclass(frozen=True)
class OfflineMetrics:
    samples: int
    raw_top1: float
    raw_top3: float
    masked_top1: float
    masked_top3: float
    legal_tile_mass: float
    discard_samples: int = 0
    discard_masked_top1: float | None = None
    discard_masked_top3: float | None = None
    call_samples: int = 0
    call_masked_top1: float | None = None
    call_masked_top3: float | None = None


def wilson_interval(successes: int, total: int, z: float = _WILSON_Z_95) -> tuple[float, float]:
    """Return the Wilson score confidence interval ``(low, high)`` in ``[0, 1]``."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def play_match(seat_agents: Sequence[Agent], *, seed: int | None = None) -> MatchResult:
    """Play one 4-player game with distinct policies assigned to ``player_0..player_3``."""
    if len(seat_agents) != 4:
        raise ValueError(f"Expected 4 seat agents, got {len(seat_agents)}")

    env = mahjong_v0.env(render_mode=None)
    env.reset(seed=seed)

    seat_index = {f"player_{idx}": idx for idx in range(4)}
    final_rewards = [0.0, 0.0, 0.0, 0.0]
    inference_times: list[list[float]] = [[], [], [], []]
    last_discarder: int | None = None
    winner_seat: int | None = None
    deal_in_seat: int | None = None
    self_draw = False

    try:
        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            seat = seat_index[agent_id]
            if termination or truncation:
                final_rewards[seat] = float(reward)
                env.step(None)
                continue

            t0 = time.perf_counter()
            action_predict = seat_agents[seat].action(
                agent=agent_id,
                action_space=env.action_space(agent_id),
                observation_space=observation,
                info=info,
            )
            inference_times[seat].append((time.perf_counter() - t0) * 1000.0)

            action = env.action_space(agent_id).sample(action_predict)
            action_type = info.get("action_type")
            if action_type == Action.DISCARD:
                last_discarder = seat
            elif action_type == Action.WIN and action != mahjong_v0.PASS_ACTION:
                winner_seat = seat
                hand_len = len(info.get("hand", ()))
                if hand_len in _SELF_DRAW_HAND_SIZES:
                    self_draw = True
                    deal_in_seat = None
                else:
                    self_draw = False
                    deal_in_seat = last_discarder

            env.step(action)

        move_count = int(env.unwrapped.game.state.get("move_count", 0))
    finally:
        env.close()

    avg_ms = tuple(
        (sum(times) / len(times)) if times else 0.0
        for times in inference_times
    )
    return MatchResult(
        winner_seat=winner_seat,
        deal_in_seat=deal_in_seat,
        self_draw=self_draw,
        move_count=move_count,
        rewards=(final_rewards[0], final_rewards[1], final_rewards[2], final_rewards[3]),
        inference_ms_by_seat=(avg_ms[0], avg_ms[1], avg_ms[2], avg_ms[3]),
    )


def evaluate_matchup(
    *,
    candidate_name: str,
    candidate_agent: Agent,
    opponent_name: str,
    opponent_agent: Agent,
    episodes: int,
    seed: int = DEFAULT_EVAL_SEED,
    rotate_seats: bool = True,
) -> MatchupSummary:
    """Evaluate 1 candidate vs 3 opponents over ``episodes`` games with optional seat rotation."""
    if episodes <= 0:
        raise ValueError(f"episodes must be > 0, got {episodes}")

    label = f"{candidate_name} vs 3 {opponent_name}"
    wins = 0
    self_draw_wins = 0
    discard_wins = 0
    deal_ins = 0
    draws = 0
    reward_sum = 0.0
    win_moves: list[int] = []
    candidate_ms: list[float] = []

    progress_interval = max(1, min(10, episodes // 4 or 1))
    print(f"[eval] Running {label} ({episodes} episodes, seed={seed})...", flush=True)

    for idx in range(episodes):
        candidate_seat = idx % 4 if rotate_seats else 0
        seats = [opponent_agent] * 4
        seats[candidate_seat] = candidate_agent
        result = play_match(seats, seed=seed + idx)

        reward_sum += result.rewards[candidate_seat]
        candidate_ms.append(result.inference_ms_by_seat[candidate_seat])
        if result.winner_seat is None:
            draws += 1
        elif result.winner_seat == candidate_seat:
            wins += 1
            win_moves.append(result.move_count)
            if result.self_draw:
                self_draw_wins += 1
            else:
                discard_wins += 1
        elif result.deal_in_seat == candidate_seat:
            deal_ins += 1

        completed = idx + 1
        if completed % progress_interval == 0 or completed == episodes:
            print(
                f"[eval]   {label}: {completed}/{episodes} "
                f"(wins={wins}, deal_ins={deal_ins}, draws={draws})",
                flush=True,
            )

    win_rate = wins / episodes
    ci_low, ci_high = wilson_interval(wins, episodes)
    draw_rate = draws / episodes
    mean_reward = reward_sum / episodes
    opponent_wins = episodes - wins - draws
    # Parity baselines for four equal random seats: one winner among four
    # per non-draw game, and one +1 / three -1 reward split per non-draw game.
    parity_win_rate = (1.0 - draw_rate) / 4.0
    parity_mean_reward = -0.5 * (1.0 - draw_rate)
    return MatchupSummary(
        label=label,
        candidate=candidate_name,
        opponent=opponent_name,
        episodes=episodes,
        seed=seed,
        rotate_seats=rotate_seats,
        wins=wins,
        self_draw_wins=self_draw_wins,
        discard_wins=discard_wins,
        deal_ins=deal_ins,
        draws=draws,
        win_rate=win_rate,
        win_rate_ci_low=ci_low,
        win_rate_ci_high=ci_high,
        deal_in_rate=deal_ins / episodes,
        draw_rate=draw_rate,
        mean_reward=mean_reward,
        avg_win_moves=(sum(win_moves) / len(win_moves)) if win_moves else 0.0,
        avg_inference_ms=(sum(candidate_ms) / len(candidate_ms)) if candidate_ms else 0.0,
        opponent_wins=opponent_wins,
        parity_win_rate=parity_win_rate,
        win_rate_delta_vs_parity=win_rate - parity_win_rate,
        parity_mean_reward=parity_mean_reward,
        mean_reward_delta_vs_parity=mean_reward - parity_mean_reward,
        deal_in_share_of_opp_wins=(deal_ins / opponent_wins) if opponent_wins > 0 else 0.0,
    )


def select_test_split(
    data: np.ndarray,
    labels: np.ndarray,
    *,
    test_rate: float = DEFAULT_TEST_RATE,
    validation_rate: float = DEFAULT_VALIDATION_RATE,
    seed: int = DEFAULT_SPLIT_SEED,
    episode_ids: np.ndarray | Sequence[int] | None = None,
    action_masks: np.ndarray | None = None,
):
    """Slice the exact deterministic test partition used by ``agent.agent.split_data``."""
    data_arr = np.asarray(data)
    labels_arr = np.asarray(labels)
    if len(data_arr) != len(labels_arr):
        raise ValueError(
            f"data and labels must have the same length, got {len(data_arr)} and {len(labels_arr)}"
        )
    if action_masks is not None:
        masks_arr = np.asarray(action_masks)
        if len(masks_arr) != len(labels_arr):
            raise ValueError(
                f"action_masks and labels must have the same length, got "
                f"{len(masks_arr)} and {len(labels_arr)}"
            )
    if not math.isfinite(test_rate) or test_rate <= 0:
        raise ValueError(f"test_rate must be finite and > 0, got {test_rate}")

    _train_idx, _val_idx, test_idx = split_indices(
        len(labels_arr),
        test_rate=test_rate,
        validation_rate=validation_rate,
        seed=seed,
        episode_ids=episode_ids,
    )
    if action_masks is not None:
        return data_arr[test_idx], labels_arr[test_idx], masks_arr[test_idx]
    return data_arr[test_idx], labels_arr[test_idx]


def _scores_to_probabilities(preds: np.ndarray) -> np.ndarray:
    """Convert raw logits to probabilities via row-wise softmax; pass through valid prob rows."""
    finite_preds = np.where(np.isfinite(preds), preds, 0.0)
    row_sums = np.sum(finite_preds, axis=1)
    if np.all(finite_preds >= 0.0) and np.all(
        (row_sums == 0.0) | np.isclose(row_sums, 1.0, atol=1e-3)
    ):
        return np.clip(finite_preds, 0.0, None)
    shifted = np.where(np.isfinite(preds), preds, -np.inf)
    row_max = np.max(shifted, axis=1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exp_scores = np.exp(shifted - row_max)
    exp_scores = np.where(np.isfinite(preds), exp_scores, 0.0)
    denom = np.sum(exp_scores, axis=1, keepdims=True)
    return np.divide(exp_scores, denom, out=np.zeros_like(exp_scores), where=denom > 0)


def evaluate_offline_predictions(
    model: Any,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    batch_size: int = DEFAULT_OFFLINE_BATCH_SIZE,
    action_masks: np.ndarray | None = None,
) -> OfflineMetrics:
    """Compute Raw/Masked Top-1 & Top-3 accuracy, legal mass, and discard/call breakdown."""
    if len(test_x) == 0 or len(test_y) == 0:
        raise ValueError("Test split is empty; cannot compute offline accuracy.")
    if len(test_x) != len(test_y):
        raise ValueError(f"Mismatched test_x ({len(test_x)}) and test_y ({len(test_y)})")
    if test_x.ndim != 3 or test_x.shape[1:] != mahjong_v0.OBSERVATION_SHAPE:
        raise ValueError(
            f"Expected test_x shape (N, {mahjong_v0.OBSERVATION_SHAPE[0]}, "
            f"{mahjong_v0.OBSERVATION_SHAPE[1]}), got {test_x.shape}"
        )
    if test_y.ndim != 2 or test_y.shape[0] != len(test_x) or test_y.shape[1] not in SUPPORTED_MODEL_OUTPUT_DIMS:
        raise ValueError(
            f"Expected test_y shape ({len(test_x)}, dim) with dim in {SUPPORTED_MODEL_OUTPUT_DIMS}, "
            f"got {test_y.shape}"
        )
    action_dim = int(test_y.shape[1])

    if action_masks is not None:
        masks_arr = np.asarray(action_masks)
        if masks_arr.shape != (len(test_x), action_dim):
            raise ValueError(
                f"Expected action_masks shape ({len(test_x)}, {action_dim}), got {masks_arr.shape}"
            )
        legal_mask = masks_arr > 0
    elif action_dim == mahjong_v0.NUM_TILE_ACTIONS:
        # First plane of the own concealed hand slice is the presence indicator (ADR-0002).
        legal_mask = np.asarray(test_x[:, mahjong_v0.OBS_OWN_HAND_SLICE.start, :]) > 0
    else:
        raise ValueError(
            f"action_masks is required for offline evaluation of {action_dim}-action datasets."
        )

    preds = np.asarray(
        model.predict(np.asarray(test_x, dtype=np.float32), batch_size=batch_size, verbose=0),
        dtype=np.float64,
    )
    if preds.shape != (len(test_x), action_dim):
        raise ValueError(
            f"Expected prediction shape ({len(test_x)}, {action_dim}), got {preds.shape}"
        )

    true_actions = np.argmax(test_y, axis=1)
    raw_order = np.argsort(-preds, axis=1)
    raw_top1 = float(np.mean(raw_order[:, 0] == true_actions))
    raw_top3 = float(np.mean(np.any(raw_order[:, :3] == true_actions[:, None], axis=1)))

    masked_scores = np.where(legal_mask & np.isfinite(preds), preds, -np.inf)
    masked_order = np.argsort(-masked_scores, axis=1)
    hit_top1 = masked_order[:, 0] == true_actions
    hit_top3 = np.any(masked_order[:, :3] == true_actions[:, None], axis=1)
    masked_top1 = float(np.mean(hit_top1))
    masked_top3 = float(np.mean(hit_top3))

    probs = _scores_to_probabilities(preds)
    legal_mass = np.sum(np.where(legal_mask, probs, 0.0), axis=1)
    total_mass = np.sum(probs, axis=1)
    legal_ratio = np.divide(
        legal_mass,
        total_mass,
        out=np.zeros_like(legal_mass, dtype=np.float64),
        where=total_mass > 0,
    )

    is_discard = true_actions < mahjong_v0.NUM_TILE_ACTIONS
    is_call = ~is_discard
    discard_samples = int(np.sum(is_discard))
    call_samples = int(np.sum(is_call))

    return OfflineMetrics(
        samples=int(len(test_x)),
        raw_top1=raw_top1,
        raw_top3=raw_top3,
        masked_top1=masked_top1,
        masked_top3=masked_top3,
        legal_tile_mass=float(np.mean(legal_ratio)),
        discard_samples=discard_samples,
        discard_masked_top1=float(np.mean(hit_top1[is_discard])) if discard_samples > 0 else None,
        discard_masked_top3=float(np.mean(hit_top3[is_discard])) if discard_samples > 0 else None,
        call_samples=call_samples,
        call_masked_top1=float(np.mean(hit_top1[is_call])) if call_samples > 0 else None,
        call_masked_top3=float(np.mean(hit_top3[is_call])) if call_samples > 0 else None,
    )


def render_markdown_report(
    *,
    model_path: Path,
    training_state: dict[str, Any],
    offline: OfflineMetrics | None,
    matchups: Sequence[MatchupSummary],
    generated_at: str,
) -> str:
    """Format evaluation metrics into a copy-ready Markdown report."""
    lines = [
        "# MahjongAI Model Evaluation Report",
        "",
        f"- **Model**: `{model_path}`",
        f"- **Generated (UTC)**: `{generated_at}`",
    ]
    if training_state:
        completed_epoch = training_state.get("completed_epoch")
        best_val = training_state.get("best_val_categorical_accuracy")
        best_epoch = training_state.get("best_epoch")
        lr = training_state.get("learning_rate")
        best_val_str = f"{best_val:.2%}" if isinstance(best_val, (int, float)) else "n/a"
        lr_str = f"{lr:.6g}" if isinstance(lr, (int, float)) else "n/a"
        lines.append(
            f"- **Training State**: epoch `{completed_epoch}`, best val accuracy `{best_val_str}` "
            f"(epoch `{best_epoch}`), lr `{lr_str}`"
        )
    lines.append("")

    if offline is not None:
        offline_rows = [
            f"| Test Samples | {offline.samples:,} |",
            f"| Raw Top-1 Accuracy | {offline.raw_top1:.2%} |",
            f"| Raw Top-3 Accuracy | {offline.raw_top3:.2%} |",
            f"| **Masked Top-1 Accuracy (Legal Actions)** | **{offline.masked_top1:.2%}** |",
            f"| Masked Top-3 Accuracy (Legal Actions) | {offline.masked_top3:.2%} |",
            f"| Legal-Action Probability Mass | {offline.legal_tile_mass:.2%} |",
        ]
        if offline.discard_samples > 0 and offline.discard_masked_top1 is not None:
            offline_rows.append(
                f"| Discard Masked Top-1 (n={offline.discard_samples:,}) | {offline.discard_masked_top1:.2%} |"
            )
            if offline.discard_masked_top3 is not None:
                offline_rows.append(
                    f"| Discard Masked Top-3 (n={offline.discard_samples:,}) | {offline.discard_masked_top3:.2%} |"
                )
        if offline.call_samples > 0 and offline.call_masked_top1 is not None:
            offline_rows.append(
                f"| Call/Pass Masked Top-1 (n={offline.call_samples:,}) | {offline.call_masked_top1:.2%} |"
            )
            if offline.call_masked_top3 is not None:
                offline_rows.append(
                    f"| Call/Pass Masked Top-3 (n={offline.call_samples:,}) | {offline.call_masked_top3:.2%} |"
                )
        lines.extend(
            [
                "## Offline Test-Split Accuracy (vs. Teacher Labels)",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                *offline_rows,
                "",
            ]
        )

    lines.extend(
        [
            "## Head-to-Head Arena (Seat-Rotated 1 vs 3)",
            "",
            "| Matchup | Episodes | Win Rate (95% CI) | Self-Draw / Discard | Deal-In Rate | Draw Rate | Mean Reward | Avg Win Moves | Avg Step Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in matchups:
        win_str = f"{m.win_rate:.1%} ({m.win_rate_ci_low:.1%}–{m.win_rate_ci_high:.1%})"
        split_str = f"{m.self_draw_wins} / {m.discard_wins}"
        moves_str = f"{m.avg_win_moves:.1f}" if m.wins > 0 else "—"
        lines.append(
            f"| {m.label} | {m.episodes} | {win_str} | {split_str} | "
            f"{m.deal_in_rate:.1%} | {m.draw_rate:.1%} | {m.mean_reward:+.3f} | "
            f"{moves_str} | {m.avg_inference_ms:.2f} ms |"
        )
    lines.append("")
    lines.append("## Parity-Delta & Deal-In Diagnostics")
    lines.append("")
    lines.append(
        "| Matchup | Parity Win Rate | Win Δ vs Parity | Parity Mean Reward | "
        "Reward Δ vs Parity | Opp Wins | Deal-Ins | Deal-In Share of Opp Wins |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in matchups:
        lines.append(
            f"| {m.label} | {m.parity_win_rate:.1%} | {m.win_rate_delta_vs_parity:+.1%} | "
            f"{m.parity_mean_reward:+.3f} | {m.mean_reward_delta_vs_parity:+.3f} | "
            f"{m.opponent_wins} | {m.deal_ins} | {m.deal_in_share_of_opp_wins:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_name(f".{path.name}.part")
    part_path.write_text(content, encoding="utf-8")
    part_path.replace(path)


def _parse_opponents(value: str) -> tuple[str, ...]:
    """Parse a comma-separated ``--opponents`` value into validated names."""
    names = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not names:
        raise ValueError(
            f"--opponents must list at least one of {', '.join(sorted(_OPPONENT_LABELS))}, got {value!r}"
        )
    unknown = [name for name in names if name not in _OPPONENT_LABELS]
    if unknown:
        raise ValueError(
            f"Unknown opponent(s) {unknown}; choose from {', '.join(sorted(_OPPONENT_LABELS))}"
        )
    return names


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained MahjongAI discard model with offline Masked Top-K accuracy "
            "and seat-rotated 4-player head-to-head matchups."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing discard_model.keras, dataset .npy files, and training_state.json (default: data).",
    )
    parser.add_argument("--model-path", type=Path, default=None, help="Override path to discard_model.keras.")
    parser.add_argument("--data-path", type=Path, default=None, help="Override path to discard_data.npy.")
    parser.add_argument("--labels-path", type=Path, default=None, help="Override path to discard_labels.npy.")
    parser.add_argument(
        "--episodes-path",
        type=Path,
        default=None,
        help="Override path to discard_episodes.npy (default: sibling of --data-path).",
    )
    parser.add_argument(
        "--masks-path",
        type=Path,
        default=None,
        help="Override path to action_masks.npy (default: sibling of --data-path).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Directory to write eval_report.md and eval_report.json (default: <output-dir>/eval).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EVAL_EPISODES,
        help=f"Episodes per head-to-head matchup (default: {DEFAULT_EVAL_EPISODES}; multiples of 4 balance seats).",
    )
    parser.add_argument(
        "--opponents",
        type=str,
        default=DEFAULT_EVAL_OPPONENTS,
        help=(
            "Comma-separated head-to-head opponents for ModelAgent: "
            f"random, algorithm, shanten (default: {DEFAULT_EVAL_OPPONENTS})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_EVAL_SEED,
        help=f"Base random seed for head-to-head evaluation games (default: {DEFAULT_EVAL_SEED}).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Dataset split seed matching training (default: {DEFAULT_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--test-rate",
        type=float,
        default=DEFAULT_TEST_RATE,
        help=f"Test split fraction matching training (default: {DEFAULT_TEST_RATE}).",
    )
    parser.add_argument(
        "--validation-rate",
        type=float,
        default=DEFAULT_VALIDATION_RATE,
        help=f"Validation split fraction matching training (default: {DEFAULT_VALIDATION_RATE}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_OFFLINE_BATCH_SIZE,
        help=f"Batch size for offline test-split prediction (default: {DEFAULT_OFFLINE_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--skip-offline",
        action="store_true",
        help="Skip offline test-split accuracy even if dataset files exist.",
    )
    parser.add_argument(
        "--no-seat-rotation",
        action="store_true",
        help="Keep candidate fixed at player_0 instead of rotating across seats 0..3.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.episodes <= 0:
        raise ValueError(f"--episodes must be > 0, got {args.episodes}")
    _parse_opponents(args.opponents)
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")
    if (
        not math.isfinite(args.test_rate)
        or not math.isfinite(args.validation_rate)
        or args.test_rate <= 0
        or args.validation_rate < 0
        or args.test_rate + args.validation_rate > 1
    ):
        raise ValueError(
            f"Invalid split rates: --test-rate={args.test_rate}, "
            f"--validation-rate={args.validation_rate}"
        )


def _configure_gpu_memory_growth() -> None:
    """Enable TensorFlow GPU memory growth when TF/GPUs are available."""
    try:
        import tensorflow as tf
    except ImportError:
        return
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            print(
                f"[eval] Warning: could not enable GPU memory growth for {gpu}: {exc}",
                file=sys.stderr,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    output_dir: Path = args.output_dir
    model_path: Path = args.model_path or (output_dir / "discard_model.keras")
    data_path: Path = args.data_path or (output_dir / "discard_data.npy")
    labels_path: Path = args.labels_path or (output_dir / "discard_labels.npy")
    report_dir: Path = args.report_dir or (output_dir / "eval")

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Pass --model-path or --output-dir."
        )

    _configure_gpu_memory_growth()
    training_state = load_training_state(get_training_state_path(model_path))
    print(f"[eval] Loading ModelAgent from {model_path}...", flush=True)
    model_agent = ModelAgent(discard_path=str(model_path))

    offline: OfflineMetrics | None = None
    if not args.skip_offline and data_path.is_file() and labels_path.is_file():
        print(f"[eval] Computing offline test-split metrics from {data_path}...", flush=True)
        raw_x = np.load(data_path, mmap_mode="r")
        raw_y = np.load(labels_path, mmap_mode="r")
        if (
            raw_x.ndim == 3
            and raw_x.shape[1:] == mahjong_v0.OBSERVATION_SHAPE
            and raw_y.ndim == 2
            and raw_y.shape[0] == len(raw_x)
            and raw_y.shape[1] in SUPPORTED_MODEL_OUTPUT_DIMS
            and len(raw_x) > 0
        ):
            action_dim = int(raw_y.shape[1])
            action_masks = load_action_masks(
                data_path=data_path,
                masks_path=args.masks_path,
                expected_length=len(raw_x),
                action_dim=action_dim,
                warning_prefix="[eval]",
            )
            episode_ids = load_episode_ids(
                data_path=data_path,
                episodes_path=args.episodes_path,
                expected_length=len(raw_x),
                warning_prefix="[eval]",
            )
            if action_masks is not None:
                test_x, test_y, test_masks = select_test_split(
                    raw_x,
                    raw_y,
                    test_rate=args.test_rate,
                    validation_rate=args.validation_rate,
                    seed=args.split_seed,
                    episode_ids=episode_ids,
                    action_masks=action_masks,
                )
            else:
                test_x, test_y = select_test_split(
                    raw_x,
                    raw_y,
                    test_rate=args.test_rate,
                    validation_rate=args.validation_rate,
                    seed=args.split_seed,
                    episode_ids=episode_ids,
                )
                test_masks = None
            if len(test_x) > 0:
                offline = evaluate_offline_predictions(
                    model_agent.discard_model,
                    test_x,
                    test_y,
                    batch_size=args.batch_size,
                    action_masks=test_masks,
                )
        else:
            print(
                f"[eval] Skipping offline metrics: unexpected dataset shapes "
                f"data={raw_x.shape}, labels={raw_y.shape} under {data_path.parent}.",
                flush=True,
            )
    elif not args.skip_offline:
        print(
            f"[eval] Skipping offline metrics (dataset files not found under {data_path.parent}).",
            flush=True,
        )

    rotate_seats = not args.no_seat_rotation
    opponent_names = _parse_opponents(args.opponents)
    algo_agent = AlgorithmAgent()
    random_agent = RandomAgent()
    shanten_agent = ShantenAgent()
    opponent_instances = {
        "random": ("RandomAgent", random_agent),
        "algorithm": ("AlgorithmAgent", algo_agent),
        "shanten": ("ShantenAgent", shanten_agent),
    }

    matchups = []
    for opponent_key in opponent_names:
        opponent_name, opponent_instance = opponent_instances[opponent_key]
        matchups.append(
            evaluate_matchup(
                candidate_name="ModelAgent",
                candidate_agent=model_agent,
                opponent_name=opponent_name,
                opponent_agent=opponent_instance,
                episodes=args.episodes,
                seed=args.seed,
                rotate_seats=rotate_seats,
            )
        )
    matchups.append(
        evaluate_matchup(
            candidate_name="AlgorithmAgent",
            candidate_agent=algo_agent,
            opponent_name="RandomAgent",
            opponent_agent=random_agent,
            episodes=args.episodes,
            seed=args.seed,
            rotate_seats=rotate_seats,
        )
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    md_report = render_markdown_report(
        model_path=model_path,
        training_state=training_state,
        offline=offline,
        matchups=matchups,
        generated_at=generated_at,
    )
    json_payload = {
        "model_path": str(model_path),
        "generated_at": generated_at,
        "training_state": training_state,
        "offline": dataclasses.asdict(offline) if offline is not None else None,
        "matchups": [dataclasses.asdict(m) for m in matchups],
    }

    md_path = report_dir / "eval_report.md"
    json_path = report_dir / "eval_report.json"
    _write_atomic(md_path, md_report)
    _write_atomic(json_path, json.dumps(json_payload, indent=2) + "\n")

    print("\n" + md_report, flush=True)
    print(f"[eval] Saved Markdown report -> {md_path}", flush=True)
    print(f"[eval] Saved JSON report     -> {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
