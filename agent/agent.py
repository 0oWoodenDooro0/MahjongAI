import argparse
import dataclasses
import os
from pathlib import Path
from typing import Any, Dict, Sequence, SupportsIndex

import numpy as np

from .algorithmAgent import Agent, AlgorithmAgent, ModelAgent, RandomAgent, _require_ml
from env import mahjong_v0
from mahjong import Action

DEFAULT_DATA_DIR = Path("data")
DEFAULT_DATA_PATH = DEFAULT_DATA_DIR / "discard_data.npy"
DEFAULT_LABELS_PATH = DEFAULT_DATA_DIR / "discard_labels.npy"
DEFAULT_MODEL_PATH = DEFAULT_DATA_DIR / "discard_model.keras"
DEFAULT_LOG_DIR = DEFAULT_DATA_DIR / "logs"
DEFAULT_BATCH_SIZE = 32
DEFAULT_SPLIT_SEED = 42


def _ensure_parent_dir(path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def create_discard_model():
    keras, _dataset = _require_ml()
    layers = keras.layers
    Model = keras.Model
    inputs = layers.Input(shape=mahjong_v0.OBSERVATION_SHAPE)
    reshape = layers.Reshape((*mahjong_v0.OBSERVATION_SHAPE, 1))(inputs)
    conv2d_1 = layers.Conv2D(256, (4, 1))(reshape)
    state = conv2d_1
    for _ in range(50):
        conv2d_2 = layers.Conv2D(256, (3, 1), strides=1, padding="same")(state)
        batch_norm_1 = layers.BatchNormalization()(conv2d_2)
        activation = layers.ReLU()(batch_norm_1)
        conv2d_3 = layers.Conv2D(256, (3, 1), padding="same")(activation)
        batch_norm_2 = layers.BatchNormalization()(conv2d_3)
        state = layers.add([state, batch_norm_2])
        state = layers.ReLU()(state)
    conv2d_4 = layers.Conv2D(1, (1, 1))(state)
    flatten = layers.Flatten()(conv2d_4)
    dropout = layers.Dropout(0.2)(flatten)
    dense = layers.Dense(mahjong_v0.NUM_TILE_ACTIONS)(dropout)
    outputs = layers.Softmax(dtype="float32")(dense)
    model = Model(inputs=inputs, outputs=outputs)
    return model


def load_model(path: str | os.PathLike[str] = DEFAULT_MODEL_PATH):
    keras, _dataset = _require_ml()
    target = Path(path)
    if target.exists():
        return keras.saving.load_model(str(target))
    return create_discard_model()


def run_in_agent(_agent: Agent, render_mode=None, seed=None) -> Dict[str, Any]:
    env = mahjong_v0.env(render_mode=render_mode)
    env.reset(seed=seed)
    discard_input = []
    discard_output = []
    for agent in env.agent_iter():
        observation, _, termination, truncation, info = env.last()
        if termination or truncation:
            env.step(None)
            continue
        action_predict = _agent.action(
            agent=agent,
            action_space=env.action_space(agent),
            observation_space=observation,
            info=info,
        )
        action = env.action_space(agent).sample(action_predict)
        if info.get("action_type") == Action.DISCARD:
            discard_input.append(observation["observation"])
            discard_output.append(action_predict[: mahjong_v0.NUM_TILE_ACTIONS])
        env.step(action)
    state = env.unwrapped.game.state
    state["discard_input"] = discard_input
    state["discard_output"] = discard_output
    env.close()
    return state


def average(values):
    if len(values) == 0:
        return 0
    return sum(values) / len(values)


def load_np_data(path: str | os.PathLike[str], shape: SupportsIndex | Sequence[SupportsIndex]):
    target = Path(path)
    if target.exists():
        return np.load(file=target)
    return np.empty(shape=shape)


@dataclasses.dataclass
class _EpisodeSummary:
    win_times: int = 0
    win_steps: list = dataclasses.field(default_factory=list)
    none_win_steps: list = dataclasses.field(default_factory=list)


def _run_episodes(
    agent: Agent,
    times: int,
    seed: int | None = None,
    on_episode=None,
) -> _EpisodeSummary:
    """Run `times` episodes, tracking win counts and per-episode move counts.

    `on_episode` receives each episode's state before win accounting and may
    raise to abort the run, e.g. to validate discard data.
    """
    summary = _EpisodeSummary()
    for episode_idx in range(times):
        episode_seed = None if seed is None else seed + episode_idx
        state = run_in_agent(agent, seed=episode_seed)
        if on_episode is not None:
            on_episode(state)
        if state["win"]:
            summary.win_times += 1
            summary.win_steps.append(state["move_count"])
        else:
            summary.none_win_steps.append(state["move_count"])
    return summary


def _print_episode_summary(summary: _EpisodeSummary):
    print(f"win_times={summary.win_times}")
    print(f"average(win_steps)={average(summary.win_steps)}")
    print(f"average(none_win_steps)={average(summary.none_win_steps)}")


def make_train_data(
    agent: Agent,
    data_path: str | os.PathLike[str] = DEFAULT_DATA_PATH,
    labels_path: str | os.PathLike[str] = DEFAULT_LABELS_PATH,
    times: int = 1,
    seed: int | None = None,
):
    discard_inputs: list[np.ndarray] = []
    discard_outputs: list[np.ndarray] = []

    def _collect_discards(state):
        episode_inputs = state["discard_input"]
        episode_outputs = state["discard_output"]
        if len(episode_inputs) != len(episode_outputs):
            raise ValueError(
                f"Episode discard inputs ({len(episode_inputs)}) and outputs ({len(episode_outputs)}) must have equal length"
            )
        discard_inputs.extend(episode_inputs)
        discard_outputs.extend(episode_outputs)

    summary = _run_episodes(agent, times, seed=seed, on_episode=_collect_discards)

    if discard_inputs:
        discard_data = np.asarray(discard_inputs)
        discard_labels = np.asarray(discard_outputs)
    else:
        discard_data = np.empty((0, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
        discard_labels = np.empty((0, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)

    data_target = _ensure_parent_dir(data_path)
    labels_target = _ensure_parent_dir(labels_path)
    np.save(data_target, discard_data)
    np.save(labels_target, discard_labels)

    _print_episode_summary(summary)
    print(f"{len(discard_data)=}")


def run_agent_in_times(agent: Agent, times: int = 1000, seed: int | None = None):
    summary = _run_episodes(agent, times, seed=seed)
    _print_episode_summary(summary)


def train(
    data_path: str | os.PathLike[str] = DEFAULT_DATA_PATH,
    labels_path: str | os.PathLike[str] = DEFAULT_LABELS_PATH,
    lr: float = 0.001,
    epochs: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
    log_dir: str | os.PathLike[str] = DEFAULT_LOG_DIR,
    seed: int | None = DEFAULT_SPLIT_SEED,
    test_rate: float = 0.2,
    validation_rate: float = 0.1,
    fresh: bool = False,
):
    keras, _dataset = _require_ml()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    callbacks = keras.callbacks
    optimizers = keras.optimizers
    losses = keras.losses
    metrics = keras.metrics
    discard_input_data = load_np_data(data_path, (0, *mahjong_v0.OBSERVATION_SHAPE))
    discard_output_data = load_np_data(labels_path, (0, mahjong_v0.NUM_TILE_ACTIONS))
    if len(discard_input_data) == 0 or len(discard_output_data) == 0:
        raise ValueError(
            f"Training dataset is empty (data_path={data_path}, labels_path={labels_path})"
        )

    discard_input_data = np.asarray(discard_input_data, dtype=np.float32)
    discard_output_data = np.asarray(discard_output_data, dtype=np.float32)

    train_discard_dataset, validation_discard_dataset, test_discard_dataset = split_data(
        discard_input_data,
        discard_output_data,
        test_rate=test_rate,
        validation_rate=validation_rate,
        seed=seed,
    )

    train_discard_dataset = train_discard_dataset.shuffle(buffer_size=1024, seed=seed).batch(batch_size)
    validation_discard_dataset = validation_discard_dataset.batch(batch_size)
    test_discard_dataset = test_discard_dataset.batch(batch_size)

    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    tensorboard_callback = callbacks.TensorBoard(log_dir=str(log_dir_path))

    model_target = _ensure_parent_dir(model_path)
    discard_model = create_discard_model() if fresh else load_model(model_target)
    optimizer = optimizers.Adam(learning_rate=lr)
    discard_model.compile(
        optimizer=optimizer,
        loss=losses.CategoricalCrossentropy(),
        metrics=[metrics.CategoricalAccuracy()],
    )
    checkpoint_callback = callbacks.ModelCheckpoint(
        filepath=str(model_target),
        monitor="val_categorical_accuracy",
        mode="max",
        save_best_only=True,
    )
    early_stopping = callbacks.EarlyStopping(
        monitor="val_categorical_accuracy",
        mode="max",
        patience=10,
        restore_best_weights=True,
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_categorical_accuracy",
        mode="max",
        factor=0.1,
        patience=5,
        min_lr=1e-6,
    )
    discard_model.fit(
        train_discard_dataset,
        epochs=epochs,
        validation_data=validation_discard_dataset,
        callbacks=[tensorboard_callback, checkpoint_callback, early_stopping, reduce_lr],
    )
    discard_model.save(str(model_target))
    loss, accuracy = discard_model.evaluate(test_discard_dataset)
    print(f"{loss=}")
    print(f"{accuracy=}")
    return loss, accuracy


def split_data(
    data: np.ndarray,
    labels: np.ndarray,
    test_rate: float = 0.2,
    validation_rate: float = 0.1,
    seed: int | None = DEFAULT_SPLIT_SEED,
):
    _keras, Dataset = _require_ml()
    data_arr = np.asarray(data)
    labels_arr = np.asarray(labels)
    if len(data_arr) != len(labels_arr):
        raise ValueError(
            f"data and labels must have the same length, got {len(data_arr)} and {len(labels_arr)}"
        )
    if (
        not np.isfinite(test_rate)
        or not np.isfinite(validation_rate)
        or test_rate < 0
        or validation_rate < 0
        or test_rate + validation_rate > 1
    ):
        raise ValueError(
            f"test_rate and validation_rate must be non-negative and sum to <= 1, "
            f"got test_rate={test_rate}, validation_rate={validation_rate}"
        )

    dataset_size = len(labels_arr)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(dataset_size)

    test_size = int(dataset_size * test_rate)
    validation_size = int(dataset_size * validation_rate)
    train_size = dataset_size - test_size - validation_size

    train_idx = permutation[:train_size]
    validation_idx = permutation[train_size : train_size + validation_size]
    test_idx = permutation[train_size + validation_size :]

    train_dataset = Dataset.from_tensor_slices((data_arr[train_idx], labels_arr[train_idx]))
    validation_dataset = Dataset.from_tensor_slices((data_arr[validation_idx], labels_arr[validation_idx]))
    test_dataset = Dataset.from_tensor_slices((data_arr[test_idx], labels_arr[test_idx]))

    return train_dataset, validation_dataset, test_dataset


def get_train_data_info(discard_output_data):
    ones_indices = np.argmax(discard_output_data, axis=1)
    unique_indices, counts = np.unique(ones_indices, return_counts=True)

    all_counts = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=int)
    all_counts[unique_indices] = counts
    print(all_counts)
    print(len(discard_output_data))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MahjongAI discard data generation, training, and evaluation CLI.")
    subparsers = parser.add_subparsers(dest="command")

    gen_parser = subparsers.add_parser("generate", help="Generate discard training data from an agent.")
    gen_parser.add_argument("--agent", choices=("algorithm", "random"), default="algorithm")
    gen_parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    gen_parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    gen_parser.add_argument("--times", type=int, default=1)
    gen_parser.add_argument("--seed", type=int, default=None)

    train_parser = subparsers.add_parser("train", help="Train the discard model (requires [ml] extra).")
    train_parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    train_parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    train_parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    train_parser.add_argument("--test-rate", type=float, default=0.2)
    train_parser.add_argument("--validation-rate", type=float, default=0.1)
    train_parser.add_argument(
        "--fresh",
        action="store_true",
        help="Train a newly initialized model instead of resuming from an existing --model-path.",
    )

    eval_parser = subparsers.add_parser("eval", help="Evaluate an agent over multiple episodes.")
    eval_parser.add_argument("--agent", choices=("algorithm", "random", "model"), default="algorithm")
    eval_parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    eval_parser.add_argument("--times", type=int, default=10)
    eval_parser.add_argument("--seed", type=int, default=None)

    info_parser = subparsers.add_parser("info", help="Print label distribution summary for a dataset.")
    info_parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "generate":
        policy: Agent = AlgorithmAgent() if args.agent == "algorithm" else RandomAgent()
        make_train_data(
            policy,
            data_path=args.data_path,
            labels_path=args.labels_path,
            times=args.times,
            seed=args.seed,
        )
        return 0
    if args.command == "train":
        train(
            data_path=args.data_path,
            labels_path=args.labels_path,
            lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            model_path=args.model_path,
            log_dir=args.log_dir,
            seed=args.seed,
            test_rate=args.test_rate,
            validation_rate=args.validation_rate,
            fresh=args.fresh,
        )
        return 0
    if args.command == "eval":
        if args.agent == "algorithm":
            policy = AlgorithmAgent()
        elif args.agent == "random":
            policy = RandomAgent()
        else:
            policy = ModelAgent(discard_path=str(args.model_path))
        run_agent_in_times(policy, times=args.times, seed=args.seed)
        return 0
    if args.command == "info":
        get_train_data_info(load_np_data(args.labels_path, (0, mahjong_v0.NUM_TILE_ACTIONS)))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
