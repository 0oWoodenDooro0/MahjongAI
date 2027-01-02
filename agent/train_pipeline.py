"""End-to-end MahjongAI discard model training pipeline (local and Google Colab).

Runs four stages under a single configurable output directory:
1. Generate fresh ``(26, 34)`` discard demonstrations from a teacher policy
   (or reuse an existing dataset with ``--reuse-data`` / ``--skip-generate``).
2. Print dataset label distribution summary.
3. Train the Keras discard model (fresh by default, or ``--resume`` to continue
   from an existing checkpoint, with optional GPU ``--mixed-precision``).
4. Evaluate the trained ``ModelAgent`` alongside the teacher baseline on
   disjoint episode seeds.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import sys

import numpy as np

from agent import (
    Agent,
    AlgorithmAgent,
    ModelAgent,
    RandomAgent,
    ShantenAgent,
    get_train_data_info,
    load_np_data,
    make_train_data,
    run_agent_in_times,
    train,
)
from agent.agent import (
    DEFAULT_DATA_DIR,
    DEFAULT_SPLIT_SEED,
    SUPPORTED_MODEL_OUTPUT_DIMS,
    get_last_checkpoint_path,
    load_action_masks,
    load_episode_ids,
)
from env import mahjong_v0

DEFAULT_EPISODES = 2000
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 0.001
DEFAULT_EVAL_EPISODES = 50
DEFAULT_TEST_RATE = 0.2
DEFAULT_VALIDATION_RATE = 0.1


def _configure_runtime(*, mixed_precision: bool) -> None:
    """Inspect TensorFlow hardware devices and optionally enable mixed precision."""
    import keras
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"[train] Detected {len(gpus)} GPU(s): {gpus}")
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                print(
                    f"[train] Warning: could not enable GPU memory growth for {gpu}: {exc}",
                    file=sys.stderr,
                )
        if mixed_precision:
            keras.mixed_precision.set_global_policy("mixed_float16")
            print("[train] Enabled Keras mixed_float16 precision policy.")
    else:
        print("[train] No GPU detected; training on CPU.")
        if mixed_precision:
            print("[train] Skipping --mixed-precision on CPU (keeping float32).")


def _build_teacher(agent_name: str) -> Agent:
    if agent_name == "algorithm":
        return AlgorithmAgent()
    if agent_name == "random":
        return RandomAgent()
    if agent_name == "shanten":
        return ShantenAgent()
    raise ValueError(f"Unsupported teacher agent: {agent_name!r}")


def _validate_dataset_files(
    data_path: Path,
    labels_path: Path,
    episodes_path: Path | None = None,
    masks_path: Path | None = None,
) -> int:
    missing = [str(p) for p in (data_path, labels_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Required dataset file(s) not found: {', '.join(missing)}")

    data = np.load(data_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")
    if data.ndim != 3 or data.shape[1:] != mahjong_v0.OBSERVATION_SHAPE:
        raise ValueError(
            f"Dataset observation shape mismatch at {data_path}: expected "
            f"(N, {mahjong_v0.OBSERVATION_SHAPE[0]}, {mahjong_v0.OBSERVATION_SHAPE[1]}), "
            f"got {data.shape}. Regenerate data without --reuse-data/--skip-generate."
        )
    if (
        labels.ndim != 2
        or labels.shape[0] != len(data)
        or labels.shape[1] not in SUPPORTED_MODEL_OUTPUT_DIMS
    ):
        raise ValueError(
            f"Dataset labels shape mismatch at {labels_path}: expected "
            f"({len(data)}, dim) with dim in {SUPPORTED_MODEL_OUTPUT_DIMS}, got {labels.shape}."
        )
    if len(data) == 0:
        raise ValueError(f"Dataset at {data_path} is empty (0 samples).")
    label_dim = int(labels.shape[1])
    load_action_masks(
        data_path=data_path,
        masks_path=masks_path,
        expected_length=len(data),
        action_dim=label_dim,
        warning_prefix="[train]",
    )
    load_episode_ids(
        data_path=data_path,
        episodes_path=episodes_path,
        expected_length=len(data),
        warning_prefix="[train]",
    )
    return label_dim


def add_shared_training_args(
    parser: argparse.ArgumentParser,
    *,
    output_dir_help: str | None = None,
) -> argparse.ArgumentParser:
    """Register the training flags shared by the local and Colab CLIs."""
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=output_dir_help
        or "Base directory for generated datasets, saved model, and TensorBoard logs (default: data).",
    )
    parser.add_argument(
        "--agent",
        choices=("algorithm", "random", "shanten"),
        default="algorithm",
        help="Teacher policy for generating discard demonstrations (default: algorithm).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help=f"Number of self-play episodes to generate (default: {DEFAULT_EPISODES}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Maximum training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Mini-batch size (default: {DEFAULT_BATCH_SIZE}; 32-64 recommended for Colab T4).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"Initial Adam learning rate (default: {DEFAULT_LR}).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=DEFAULT_EVAL_EPISODES,
        help=f"Number of episodes to evaluate trained ModelAgent (0 to skip; default: {DEFAULT_EVAL_EPISODES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Base random seed for generation and split (default: {DEFAULT_SPLIT_SEED}).",
    )
    return parser


def validate_shared_training_args(
    args: argparse.Namespace,
    *,
    allow_zero_episodes: bool = False,
) -> None:
    """Validate the numeric flags registered by :func:`add_shared_training_args`."""
    if args.episodes < 0:
        raise ValueError(f"--episodes must be >= 0, got {args.episodes}")
    if not allow_zero_episodes and args.episodes <= 0:
        raise ValueError(f"--episodes must be > 0 when generating data, got {args.episodes}")
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be > 0, got {args.epochs}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
    if args.eval_episodes < 0:
        raise ValueError(f"--eval-episodes must be >= 0, got {args.eval_episodes}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end MahjongAI discard model retraining script (local and Colab)."
    )
    add_shared_training_args(parser)

    parser.add_argument("--data-path", type=Path, default=None, help="Override path for discard_data.npy.")
    parser.add_argument("--labels-path", type=Path, default=None, help="Override path for discard_labels.npy.")
    parser.add_argument(
        "--episodes-path",
        type=Path,
        default=None,
        help="Override path for discard_episodes.npy (default: sibling of --data-path).",
    )
    parser.add_argument(
        "--masks-path",
        type=Path,
        default=None,
        help="Override path for action_masks.npy (default: sibling of --data-path).",
    )
    parser.add_argument("--model-path", type=Path, default=None, help="Override path for discard_model.keras.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Override directory for TensorBoard logs.")

    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help="Reuse existing dataset files if present instead of regenerating.",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Skip data generation and require existing dataset files.",
    )

    parser.add_argument(
        "--test-rate",
        type=float,
        default=DEFAULT_TEST_RATE,
        help=f"Fraction of samples reserved for test split (default: {DEFAULT_TEST_RATE}).",
    )
    parser.add_argument(
        "--validation-rate",
        type=float,
        default=DEFAULT_VALIDATION_RATE,
        help=f"Fraction of samples reserved for validation split (default: {DEFAULT_VALIDATION_RATE}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from an existing --model-path instead of starting from a fresh model.",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable Keras mixed_float16 policy when a GPU is available.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Stop after dataset generation and summary (no TensorFlow/Keras required).",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help="Base seed for evaluation episodes (default: seed + episodes to avoid overlap).",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    validate_shared_training_args(args, allow_zero_episodes=bool(args.skip_generate or args.reuse_data))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    output_dir: Path = args.output_dir
    data_path: Path = args.data_path or (output_dir / "discard_data.npy")
    labels_path: Path = args.labels_path or (output_dir / "discard_labels.npy")
    episodes_path: Path | None = args.episodes_path
    masks_path: Path | None = args.masks_path
    model_path: Path = args.model_path or (output_dir / "discard_model.keras")
    log_dir: Path = args.log_dir or (output_dir / "logs")

    teacher = _build_teacher(args.agent)

    # Stage 1: Generate or reuse dataset
    if args.skip_generate:
        print(f"[train] Stage 1/4: Skipping generation; using existing dataset at {data_path}")
    elif args.reuse_data and data_path.exists() and labels_path.exists():
        print(f"[train] Stage 1/4: Reusing existing dataset at {data_path}")
    else:
        if args.episodes <= 0:
            raise ValueError(f"--episodes must be > 0 when generating data, got {args.episodes}")
        print(
            f"[train] Stage 1/4: Generating {args.episodes} episodes with {args.agent} teacher "
            f"(seed={args.seed}) -> {data_path}"
        )
        make_train_data(
            teacher,
            data_path=data_path,
            labels_path=labels_path,
            episodes_path=episodes_path,
            masks_path=masks_path,
            times=args.episodes,
            seed=args.seed,
        )
    label_dim = _validate_dataset_files(
        data_path,
        labels_path,
        episodes_path=episodes_path,
        masks_path=masks_path,
    )

    # Stage 2: Dataset label summary
    print("[train] Stage 2/4: Dataset label distribution summary")
    get_train_data_info(load_np_data(labels_path, (0, label_dim)))

    if args.skip_train:
        print("[train] --skip-train set; stopping before model training.")
        return 0

    # Stage 3: Train discard model
    fresh = not args.resume
    mode_label = "fresh" if fresh else "resume"
    print(
        f"[train] Stage 3/4: Training discard model ({mode_label}, epochs={args.epochs}, "
        f"batch_size={args.batch_size}, lr={args.lr}) -> {model_path}"
    )
    _configure_runtime(mixed_precision=args.mixed_precision)
    train(
        data_path=data_path,
        labels_path=labels_path,
        episodes_path=episodes_path,
        masks_path=masks_path,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_path=model_path,
        log_dir=log_dir,
        seed=args.seed,
        test_rate=args.test_rate,
        validation_rate=args.validation_rate,
        fresh=fresh,
    )

    # Stage 4: Evaluate trained model alongside teacher baseline on disjoint seeds
    if args.eval_episodes > 0:
        eval_seed = args.eval_seed if args.eval_seed is not None else args.seed + args.episodes
        last_checkpoint_path = get_last_checkpoint_path(model_path)
        eval_model_path = (
            model_path if model_path.exists() or not last_checkpoint_path.exists() else last_checkpoint_path
        )
        print(
            f"[train] Stage 4/4: Evaluating ModelAgent vs {args.agent} baseline "
            f"over {args.eval_episodes} episodes (seed={eval_seed}, model={eval_model_path.name})"
        )
        print("[train] --- ModelAgent ---")
        run_agent_in_times(ModelAgent(discard_path=str(eval_model_path)), times=args.eval_episodes, seed=eval_seed)
        print(f"[train] --- {type(teacher).__name__} baseline ---")
        run_agent_in_times(teacher, times=args.eval_episodes, seed=eval_seed)
    else:
        print("[train] Stage 4/4: Skipping evaluation (--eval-episodes 0).")

    saved_path = model_path if model_path.exists() else get_last_checkpoint_path(model_path)
    print(f"[train] Done. Model saved to {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
