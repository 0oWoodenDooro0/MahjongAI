import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Sequence, SupportsIndex

import numpy as np

from .algorithmAgent import (
    Agent,
    AlgorithmAgent,
    ModelAgent,
    RandomAgent,
    SUPPORTED_MODEL_OUTPUT_DIMS,
    _load_keras_model_with_fallback,
    _require_ml,
    validate_model_output_shape,
)
from .shanten_agent import ShantenAgent
from env import mahjong_v0

DEFAULT_DATA_DIR = Path("data")
DEFAULT_DATA_PATH = DEFAULT_DATA_DIR / "discard_data.npy"
DEFAULT_LABELS_PATH = DEFAULT_DATA_DIR / "discard_labels.npy"
MASKS_FILENAME = "action_masks.npy"
DEFAULT_MASKS_PATH = DEFAULT_DATA_DIR / MASKS_FILENAME
EPISODES_FILENAME = "discard_episodes.npy"
DEFAULT_EPISODES_PATH = DEFAULT_DATA_DIR / EPISODES_FILENAME
DEFAULT_MODEL_PATH = DEFAULT_DATA_DIR / "discard_model.keras"
DEFAULT_LOG_DIR = DEFAULT_DATA_DIR / "logs"
DEFAULT_BATCH_SIZE = 32
DEFAULT_SPLIT_SEED = 42
LAST_CHECKPOINT_FILENAME = "last_checkpoint.keras"
TRAINING_STATE_FILENAME = "training_state.json"


def get_masks_path(data_path: str | os.PathLike[str] = DEFAULT_DATA_PATH) -> Path:
    return Path(data_path).with_name(MASKS_FILENAME)


def get_episodes_path(data_path: str | os.PathLike[str] = DEFAULT_DATA_PATH) -> Path:
    return Path(data_path).with_name(EPISODES_FILENAME)


def get_last_checkpoint_path(model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH) -> Path:
    return Path(model_path).with_name(LAST_CHECKPOINT_FILENAME)


def get_training_state_path(model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH) -> Path:
    return Path(model_path).with_name(TRAINING_STATE_FILENAME)


def load_training_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training state at {state_path} must be a JSON object")

    state: dict[str, Any] = {}
    for int_key in ("completed_epoch", "best_epoch", "early_stopping_wait", "reduce_lr_wait"):
        if int_key in raw and raw[int_key] is not None:
            value = raw[int_key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid {int_key!r} in {state_path}: {value!r}")
            state[int_key] = value

    best_val = raw.get("best_val_categorical_accuracy")
    if best_val is not None:
        if isinstance(best_val, bool) or not isinstance(best_val, (int, float)) or not math.isfinite(best_val):
            raise ValueError(f"Invalid 'best_val_categorical_accuracy' in {state_path}: {best_val!r}")
        state["best_val_categorical_accuracy"] = float(best_val)

    lr_val = raw.get("learning_rate")
    if lr_val is not None:
        if isinstance(lr_val, bool) or not isinstance(lr_val, (int, float)) or not math.isfinite(lr_val):
            raise ValueError(f"Invalid 'learning_rate' in {state_path}: {lr_val!r}")
        state["learning_rate"] = float(lr_val)

    return state


def _write_training_state(state_path: Path, state: dict[str, Any]) -> None:
    part_path = state_path.with_name(f".{state_path.name}.part")
    part_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    part_path.replace(state_path)


def _extract_learning_rate(model: Any) -> float | None:
    optimizer = getattr(model, "optimizer", None)
    if optimizer is None:
        return None
    lr_attr = getattr(optimizer, "learning_rate", None)
    if lr_attr is None:
        return None
    try:
        value = float(lr_attr)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _build_training_state_callback(
    *,
    callbacks_module: Any,
    last_checkpoint_path: Path,
    state_path: Path,
    early_stopping: Any = None,
    reduce_lr: Any = None,
    resumed_state: dict[str, Any],
):
    base_cls = getattr(callbacks_module, "Callback", object)

    class _TrainingStateCallback(base_cls):
        def __init__(self):
            if base_cls is not object:
                super().__init__()
            self.best_val_acc: float | None = resumed_state.get("best_val_categorical_accuracy")
            self.best_epoch: int = int(resumed_state.get("best_epoch", 0))
            self.improved_this_run: bool = False
            self._restored_es_wait: int = int(resumed_state.get("early_stopping_wait", 0))
            self._restored_rlr_wait: int = int(resumed_state.get("reduce_lr_wait", 0))

        def on_train_begin(self, logs=None):
            if self.best_val_acc is None:
                return
            if hasattr(early_stopping, "best"):
                early_stopping.best = self.best_val_acc
            if hasattr(early_stopping, "wait"):
                early_stopping.wait = self._restored_es_wait
            if hasattr(early_stopping, "best_epoch"):
                early_stopping.best_epoch = self.best_epoch
            if hasattr(reduce_lr, "best"):
                reduce_lr.best = self.best_val_acc
            if hasattr(reduce_lr, "wait"):
                reduce_lr.wait = self._restored_rlr_wait

        def on_epoch_end(self, epoch, logs=None):
            val_acc = (logs or {}).get("val_categorical_accuracy")
            if val_acc is not None:
                val_float = float(val_acc)
                if math.isfinite(val_float) and (self.best_val_acc is None or val_float > self.best_val_acc):
                    self.best_val_acc = val_float
                    self.best_epoch = int(epoch)
                    self.improved_this_run = True

            model = getattr(self, "model", None)
            if model is not None:
                tmp_ckpt = last_checkpoint_path.with_name(f".{last_checkpoint_path.stem}.tmp{last_checkpoint_path.suffix}")
                try:
                    model.save(str(tmp_ckpt))
                    tmp_ckpt.replace(last_checkpoint_path)
                except Exception:
                    tmp_ckpt.unlink(missing_ok=True)
                    raise

            es_wait = int(getattr(early_stopping, "wait", 0) or 0)
            rlr_wait = int(getattr(reduce_lr, "wait", 0) or 0)
            state_payload = {
                "completed_epoch": int(epoch) + 1,
                "best_val_categorical_accuracy": self.best_val_acc,
                "best_epoch": int(self.best_epoch),
                "early_stopping_wait": es_wait,
                "reduce_lr_wait": rlr_wait,
                "learning_rate": _extract_learning_rate(model),
            }
            _write_training_state(state_path, state_payload)

    return _TrainingStateCallback()


def _ensure_parent_dir(path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


# Tile-axis backbone geometry (issue #88). Keep ``_TILE_AXIS_CHANNELS`` and
# ``_TILE_AXIS_BLOCKS`` in sync with ``tile_axis_model_param_count`` below.
_TILE_AXIS_CHANNELS = 128
_TILE_AXIS_BLOCKS = 8
_MASK_NEG_INF = -1e9
_CUSTOM_OBJECTS_ATTR = "_mahjongai_masked_custom_objects"


def _get_masked_custom_objects(keras_module: Any) -> dict[str, Any]:
    """Build and register backend-agnostic masked softmax CE loss and accuracy metric.

    Expects ``y_true`` packed as ``[one_hot_target (K), action_mask (K)]`` and
    ``y_pred`` as raw logits of shape ``(batch, K)``. Masking logits with
    ``-1e9`` before ``log_softmax`` gives illegal actions exact zero probability
    and zero gradient while keeping standard Keras ``.keras`` serialization
    (no Python ``Lambda`` layers).
    """
    cached = getattr(keras_module, _CUSTOM_OBJECTS_ATTR, None)
    if cached is not None:
        return cached

    saving = getattr(keras_module, "saving", None)
    register = getattr(saving, "register_keras_serializable", None)

    def _register(name: str):
        if callable(register):
            return register(package="mahjongai", name=name)
        return lambda fn: fn

    @_register("masked_softmax_crossentropy")
    def masked_softmax_crossentropy(y_true, y_pred):
        ops = keras_module.ops
        num_actions = ops.shape(y_pred)[-1]
        targets = ops.cast(y_true[:, :num_actions], "float32")
        mask = ops.cast(y_true[:, num_actions:], "float32")
        logits = ops.cast(y_pred, "float32")
        masked_logits = ops.where(mask > 0, logits, ops.cast(_MASK_NEG_INF, "float32"))
        log_probs = ops.log_softmax(masked_logits, axis=-1)
        return -ops.sum(targets * log_probs, axis=-1)

    @_register("categorical_accuracy")
    def categorical_accuracy(y_true, y_pred):
        ops = keras_module.ops
        num_actions = ops.shape(y_pred)[-1]
        targets = ops.cast(y_true[:, :num_actions], "float32")
        mask = ops.cast(y_true[:, num_actions:], "float32")
        logits = ops.cast(y_pred, "float32")
        masked_logits = ops.where(mask > 0, logits, ops.cast(_MASK_NEG_INF, "float32"))
        pred_idx = ops.argmax(masked_logits, axis=-1)
        true_idx = ops.argmax(targets, axis=-1)
        return ops.cast(ops.equal(pred_idx, true_idx), "float32")

    objects = {
        "masked_softmax_crossentropy": masked_softmax_crossentropy,
        "categorical_accuracy": categorical_accuracy,
    }
    try:
        setattr(keras_module, _CUSTOM_OBJECTS_ATTR, objects)
    except (AttributeError, TypeError):
        pass
    return objects


def tile_axis_model_param_count(output_dim: int = mahjong_v0.ACTION_SPACE_SIZE) -> int:
    """Analytic trainable-parameter count of :func:`create_discard_model`.

    Mirrors the tile-axis architecture (stem Conv1D, residual blocks, global
    context fusion, per-tile projection, output dense) so the < 1.5M budget can
    be asserted without importing TensorFlow/Keras.
    """
    channels = _TILE_AXIS_CHANNELS
    input_planes = mahjong_v0.OBSERVATION_SHAPE[0]
    tile_axis_len = mahjong_v0.OBSERVATION_SHAPE[1]

    def conv1d(fan_in: int, fan_out: int, kernel: int) -> int:
        return kernel * fan_in * fan_out + fan_out  # weights + bias

    def batchnorm(fan: int) -> int:
        return 2 * fan  # gamma + beta

    params = conv1d(input_planes, channels, 3)  # stem Conv1D (no BatchNorm)
    block = 2 * conv1d(channels, channels, 3) + 2 * batchnorm(channels)
    params += _TILE_AXIS_BLOCKS * block
    params += conv1d(2 * channels, channels, 1)  # context fusion
    params += conv1d(channels, 1, 1)  # per-tile projection
    params += output_dim * tile_axis_len + output_dim  # output dense
    return params


def create_discard_model(output_dim: int = mahjong_v0.ACTION_SPACE_SIZE):
    """Lightweight tile-axis unified policy model (issues #88 and #91).

    Transposes the ``(26, 34)`` seat-relative observation onto the tile axis and
    runs suit-agnostic ``Conv1D`` residual blocks with global context fusion,
    projecting float32 logits for all ``output_dim`` actions (default ``39``:
    34 discards + ``PASS``/``CHOW``/``PONG``/``KONG``/``WIN``). Uses only
    standard Keras layers so the saved ``.keras`` archive stays deserializable
    across versions.
    """
    if output_dim not in SUPPORTED_MODEL_OUTPUT_DIMS:
        raise ValueError(
            f"Unsupported output_dim {output_dim!r}; expected one of {SUPPORTED_MODEL_OUTPUT_DIMS}."
        )
    keras, _dataset = _require_ml()
    layers = keras.layers
    Model = keras.Model
    channels = _TILE_AXIS_CHANNELS
    inputs = layers.Input(shape=mahjong_v0.OBSERVATION_SHAPE)
    state = layers.Permute((2, 1))(inputs)  # (34, 26): tile-axis sequences
    state = layers.Conv1D(channels, 3, padding="same", activation="relu")(state)
    for _ in range(_TILE_AXIS_BLOCKS):
        skip = state
        hidden = layers.Conv1D(channels, 3, padding="same")(state)
        hidden = layers.BatchNormalization()(hidden)
        hidden = layers.ReLU()(hidden)
        hidden = layers.Conv1D(channels, 3, padding="same")(hidden)
        hidden = layers.BatchNormalization()(hidden)
        state = layers.add([skip, hidden])
        state = layers.ReLU()(state)
    # Global context fusion: broadcast the mean tile-axis state back onto every
    # tile position so local convolutions can condition on hand-wide context.
    context = layers.GlobalAveragePooling1D()(state)
    context = layers.RepeatVector(mahjong_v0.OBSERVATION_SHAPE[1])(context)
    state = layers.Concatenate()([state, context])
    state = layers.Conv1D(channels, 1, activation="relu")(state)
    # Per-tile projection -> one score per tile -> unified action logits.
    state = layers.Conv1D(1, 1)(state)
    flatten = layers.Flatten()(state)
    dropout = layers.Dropout(0.2)(flatten)
    dense = layers.Dense(output_dim)(dropout)
    outputs = layers.Activation("linear", dtype="float32")(dense)
    model = Model(inputs=inputs, outputs=outputs)
    return model


def _is_softmax_output_layer(layer: Any) -> bool:
    if type(layer).__name__.lower() == "softmax":
        return True
    activation = getattr(layer, "activation", None)
    if activation == "softmax" or getattr(activation, "__name__", None) == "softmax":
        return True
    get_config = getattr(layer, "get_config", None)
    if callable(get_config):
        try:
            cfg = get_config()
        except (TypeError, ValueError, AttributeError):
            cfg = None
        if isinstance(cfg, dict) and cfg.get("activation") == "softmax":
            return True
    return False


def _extract_loss_name(loss: Any) -> str | None:
    if loss is None:
        return None
    if isinstance(loss, (list, tuple)) and len(loss) == 1:
        loss = loss[0]
    elif isinstance(loss, dict) and len(loss) == 1:
        loss = next(iter(loss.values()))
    if isinstance(loss, str):
        return loss
    return getattr(loss, "__name__", None) or getattr(loss, "name", None) or type(loss).__name__


def _validate_resumed_model_contract(model: Any, source_path: Path) -> None:
    """Reject resuming legacy Softmax / unmasked-loss checkpoints under masked-logits training."""
    layers = getattr(model, "layers", None)
    if isinstance(layers, Sequence) and len(layers) > 0 and _is_softmax_output_layer(layers[-1]):
        raise ValueError(
            f"Model at {source_path} ends with a legacy Softmax output layer, which is "
            "incompatible with masked-logits training (issue #91). Pass --fresh to train a "
            "new linear-logits policy checkpoint from scratch."
        )
    loss_name = _extract_loss_name(getattr(model, "loss", None))
    if loss_name is not None and not (
        loss_name == "masked_softmax_crossentropy"
        or loss_name.endswith(">masked_softmax_crossentropy")
    ):
        raise ValueError(
            f"Model at {source_path} was compiled with incompatible legacy loss {loss_name!r}; "
            "masked-logits training expects 'masked_softmax_crossentropy' with packed "
            "[target, action_mask] targets. Pass --fresh to train a new checkpoint from scratch."
        )


def _validate_model_input_shape(model: Any, source_path: Path) -> None:
    input_shape = getattr(model, "input_shape", None)
    valid = (
        isinstance(input_shape, tuple)
        and len(input_shape) == len(mahjong_v0.OBSERVATION_SHAPE) + 1
        and tuple(input_shape[1:]) == mahjong_v0.OBSERVATION_SHAPE
    )
    if not valid:
        expected = (None, *mahjong_v0.OBSERVATION_SHAPE)
        raise ValueError(
            f"Model at {source_path} has incompatible input_shape {input_shape!r}; expected "
            f"{expected} (observation planes {mahjong_v0.OBSERVATION_SHAPE} per ADR-0002). "
            "Legacy (20, 34) checkpoints cannot be resumed: retrain from scratch "
            "without --resume (or pass --fresh)."
        )


def load_model(path: str | os.PathLike[str] = DEFAULT_MODEL_PATH):
    keras, _dataset = _require_ml()
    _get_masked_custom_objects(keras)
    target = Path(path)
    if target.exists():
        model = _load_keras_model_with_fallback(target, keras)
        _validate_model_input_shape(model, target)
        validate_model_output_shape(model, source=target)
        return model
    return create_discard_model()


def run_in_agent(_agent: Agent, render_mode=None, seed=None) -> Dict[str, Any]:
    env = mahjong_v0.env(render_mode=render_mode)
    env.reset(seed=seed)
    discard_input = []
    discard_output = []
    action_masks = []
    for agent in env.agent_iter():
        observation, _, termination, truncation, info = env.last()
        if termination or truncation:
            env.step(None)
            continue
        action_mask = np.asarray(observation["action_mask"], dtype=np.int8).copy()
        action_predict = _agent.action(
            agent=agent,
            action_space=env.action_space(agent),
            observation_space=observation,
            info=info,
        )
        action = int(env.action_space(agent).sample(action_predict))
        if np.any(action_mask):
            label = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
            label[action] = 1
            discard_input.append(observation["observation"])
            discard_output.append(label)
            action_masks.append(action_mask)
        env.step(action)
    state = env.unwrapped.game.state
    state["discard_input"] = discard_input
    state["discard_output"] = discard_output
    state["action_masks"] = action_masks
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


def load_action_masks(
    *,
    data_path: str | os.PathLike[str],
    masks_path: str | os.PathLike[str] | None,
    expected_length: int,
    action_dim: int,
    warning_prefix: str = "[train]",
) -> np.ndarray | None:
    """Load and validate per-sample ``(N, action_dim)`` action masks.

    For legacy 34-class discard datasets without an action-mask file, warns on
    stderr and returns ``None`` so callers can derive legal discard bits from
    observation plane 0. For 39-action datasets (or when ``masks_path`` is
    explicitly passed), raises :class:`FileNotFoundError` when missing.
    """
    if masks_path is not None:
        target = Path(masks_path)
        if not target.exists():
            raise FileNotFoundError(f"Action masks file not found: {target}")
    else:
        target = get_masks_path(data_path)
        if not target.exists():
            if action_dim == mahjong_v0.NUM_TILE_ACTIONS:
                print(
                    f"{warning_prefix} Warning: action masks file not found at {target}; "
                    "using observation plane 0 as legal discard mask (legacy 34-class dataset).",
                    file=sys.stderr,
                )
                return None
            raise FileNotFoundError(
                f"Action masks file not found at {target} (required for {action_dim}-action dataset)."
            )

    masks = np.load(file=target)
    if masks.ndim != 2 or masks.shape != (expected_length, action_dim):
        raise ValueError(
            f"Action masks shape mismatch at {target}: expected ({expected_length}, {action_dim}), "
            f"got {masks.shape}."
        )
    return masks


def load_episode_ids(
    *,
    data_path: str | os.PathLike[str],
    episodes_path: str | os.PathLike[str] | None,
    expected_length: int,
    warning_prefix: str = "[train]",
) -> np.ndarray | None:
    """Load and validate per-sample episode IDs, or warn and return None for legacy datasets."""
    if episodes_path is not None:
        target = Path(episodes_path)
        if not target.exists():
            raise FileNotFoundError(f"Episode IDs file not found: {target}")
    else:
        target = get_episodes_path(data_path)
        if not target.exists():
            print(
                f"{warning_prefix} Warning: episode IDs file not found at {target}; "
                "falling back to sample-level splitting (legacy dataset).",
                file=sys.stderr,
            )
            return None

    episode_ids = np.load(file=target)
    if episode_ids.ndim != 1 or len(episode_ids) != expected_length:
        raise ValueError(
            f"Episode IDs shape mismatch at {target}: expected ({expected_length},), "
            f"got {episode_ids.shape}."
        )
    return episode_ids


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
    episodes_path: str | os.PathLike[str] | None = None,
    masks_path: str | os.PathLike[str] | None = None,
):
    discard_inputs: list[np.ndarray] = []
    discard_outputs: list[np.ndarray] = []
    action_masks_list: list[np.ndarray] = []
    episode_ids_list: list[int] = []
    next_episode_id = 0

    def _collect_discards(state):
        nonlocal next_episode_id
        episode_inputs = state["discard_input"]
        episode_outputs = state["discard_output"]
        episode_masks = state["action_masks"]
        if len(episode_inputs) != len(episode_outputs) or len(episode_inputs) != len(episode_masks):
            raise ValueError(
                f"Episode inputs ({len(episode_inputs)}), outputs ({len(episode_outputs)}), "
                f"and action masks ({len(episode_masks)}) must have equal length"
            )
        discard_inputs.extend(episode_inputs)
        discard_outputs.extend(episode_outputs)
        action_masks_list.extend(episode_masks)
        episode_ids_list.extend([next_episode_id] * len(episode_inputs))
        next_episode_id += 1

    summary = _run_episodes(agent, times, seed=seed, on_episode=_collect_discards)

    if discard_inputs:
        discard_data = np.asarray(discard_inputs)
        discard_labels = np.asarray(discard_outputs, dtype=np.int8)
        action_masks = np.asarray(action_masks_list, dtype=np.int8)
        discard_episodes = np.asarray(episode_ids_list, dtype=np.int32)
    else:
        discard_data = np.empty((0, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
        discard_labels = np.empty((0, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
        action_masks = np.empty((0, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
        discard_episodes = np.empty((0,), dtype=np.int32)

    data_target = _ensure_parent_dir(data_path)
    labels_target = _ensure_parent_dir(labels_path)
    masks_target = _ensure_parent_dir(get_masks_path(data_path) if masks_path is None else masks_path)
    episodes_target = _ensure_parent_dir(
        get_episodes_path(data_path) if episodes_path is None else episodes_path
    )
    np.save(data_target, discard_data)
    np.save(labels_target, discard_labels)
    np.save(masks_target, action_masks)
    np.save(episodes_target, discard_episodes)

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
    episodes_path: str | os.PathLike[str] | None = None,
    masks_path: str | os.PathLike[str] | None = None,
):
    keras, dataset_cls = _require_ml()
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    callbacks = keras.callbacks
    optimizers = keras.optimizers
    discard_input_data = load_np_data(data_path, (0, *mahjong_v0.OBSERVATION_SHAPE))
    discard_output_data = load_np_data(labels_path, (0, mahjong_v0.ACTION_SPACE_SIZE))
    if len(discard_input_data) == 0 or len(discard_output_data) == 0:
        raise ValueError(
            f"Training dataset is empty (data_path={data_path}, labels_path={labels_path})"
        )

    discard_input_data = np.asarray(discard_input_data, dtype=np.float32)
    discard_output_data = np.asarray(discard_output_data, dtype=np.float32)
    if len(discard_input_data) != len(discard_output_data):
        raise ValueError(
            f"data and labels must have the same length, got "
            f"{len(discard_input_data)} and {len(discard_output_data)}"
        )
    if discard_output_data.ndim != 2 or discard_output_data.shape[1] not in SUPPORTED_MODEL_OUTPUT_DIMS:
        raise ValueError(
            f"labels must have shape (N, dim) with dim in {SUPPORTED_MODEL_OUTPUT_DIMS}, "
            f"got {discard_output_data.shape}."
        )
    label_dim = int(discard_output_data.shape[1])

    action_masks = load_action_masks(
        data_path=data_path,
        masks_path=masks_path,
        expected_length=len(discard_output_data),
        action_dim=label_dim,
        warning_prefix="[train]",
    )
    if action_masks is None:
        # Legacy 34-class dataset: derive legal discard bits from ADR-0002 plane 0.
        derived_masks = (discard_input_data[:, mahjong_v0.OBS_OWN_HAND_SLICE.start, :] > 0).astype(
            np.float32
        )
        empty_rows = ~np.any(derived_masks > 0, axis=1)
        if np.any(empty_rows):
            derived_masks[empty_rows] = 1.0
        action_masks_f32 = derived_masks
    else:
        action_masks_f32 = np.asarray(action_masks, dtype=np.float32)

    packed_targets = np.concatenate([discard_output_data, action_masks_f32], axis=1)

    episode_ids = load_episode_ids(
        data_path=data_path,
        episodes_path=episodes_path,
        expected_length=len(discard_output_data),
        warning_prefix="[train]",
    )

    train_idx, validation_idx, test_idx = split_indices(
        len(discard_output_data),
        test_rate=test_rate,
        validation_rate=validation_rate,
        seed=seed,
        episode_ids=episode_ids,
    )
    train_discard_dataset = dataset_cls.from_tensor_slices(
        (discard_input_data[train_idx], packed_targets[train_idx])
    )
    validation_discard_dataset = dataset_cls.from_tensor_slices(
        (discard_input_data[validation_idx], packed_targets[validation_idx])
    )
    test_discard_dataset = dataset_cls.from_tensor_slices(
        (discard_input_data[test_idx], packed_targets[test_idx])
    )

    train_discard_dataset = train_discard_dataset.shuffle(buffer_size=1024, seed=seed).batch(batch_size)
    validation_discard_dataset = validation_discard_dataset.batch(batch_size)
    test_discard_dataset = test_discard_dataset.batch(batch_size)

    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    tensorboard_callback = callbacks.TensorBoard(log_dir=str(log_dir_path))

    model_target = _ensure_parent_dir(model_path)
    last_checkpoint_path = get_last_checkpoint_path(model_target)
    state_path = get_training_state_path(model_target)

    if fresh:
        last_checkpoint_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        resumed_state: dict[str, Any] = {}
        discard_model = create_discard_model(output_dim=label_dim)
    else:
        resumed_state = load_training_state(state_path)
        load_source = last_checkpoint_path if last_checkpoint_path.exists() else model_target
        if load_source.exists():
            discard_model = load_model(load_source)
            output_shape = getattr(discard_model, "output_shape", None)
            loaded_out_dim = int(output_shape[1]) if output_shape is not None else None
            if loaded_out_dim is not None and loaded_out_dim != label_dim:
                raise ValueError(
                    f"Model at {load_source} has output_dim={loaded_out_dim}, which does not match "
                    f"dataset label_dim={label_dim}. Pass --fresh to train a new {label_dim}-action model."
                )
            _validate_resumed_model_contract(discard_model, load_source)
        else:
            discard_model = create_discard_model(output_dim=label_dim)

    should_compile = fresh or getattr(discard_model, "optimizer", None) is None
    if should_compile:
        custom_objects = _get_masked_custom_objects(keras)
        optimizer = optimizers.Adam(learning_rate=lr)
        discard_model.compile(
            optimizer=optimizer,
            loss=custom_objects["masked_softmax_crossentropy"],
            metrics=[custom_objects["categorical_accuracy"]],
        )
    else:
        preserved_lr = _extract_learning_rate(discard_model)
        print(f"[train] Preserving loaded optimizer state (lr={preserved_lr}).")

    initial_epoch = int(resumed_state.get("completed_epoch", 0))
    restored_best = resumed_state.get("best_val_categorical_accuracy")
    # Check the actual validation split size (episode-grouped splits can yield
    # 0 validation episodes even when int(num_samples * validation_rate) > 0).
    has_validation = len(validation_idx) > 0
    if has_validation:
        checkpoint_kwargs: dict[str, Any] = {
            "filepath": str(model_target),
            "monitor": "val_categorical_accuracy",
            "mode": "max",
            "save_best_only": True,
        }
        if restored_best is not None:
            checkpoint_kwargs["initial_value_threshold"] = restored_best
        checkpoint_callback = callbacks.ModelCheckpoint(**checkpoint_kwargs)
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
    else:
        checkpoint_callback = None
        early_stopping = None
        reduce_lr = None
    state_callback = _build_training_state_callback(
        callbacks_module=callbacks,
        last_checkpoint_path=last_checkpoint_path,
        state_path=state_path,
        early_stopping=early_stopping,
        reduce_lr=reduce_lr,
        resumed_state=resumed_state,
    )

    if initial_epoch >= epochs:
        print(
            f"[train] Checkpoint already completed epoch {initial_epoch}/{epochs}; "
            "skipping fit (pass a larger --epochs to continue)."
        )
    else:
        if has_validation:
            fit_kwargs: dict[str, Any] = {
                "epochs": epochs,
                "validation_data": validation_discard_dataset,
                "callbacks": [tensorboard_callback, checkpoint_callback, early_stopping, reduce_lr, state_callback],
            }
        else:
            fit_kwargs = {
                "epochs": epochs,
                "callbacks": [tensorboard_callback, state_callback],
            }
        if initial_epoch > 0:
            fit_kwargs["initial_epoch"] = initial_epoch
        discard_model.fit(train_discard_dataset, **fit_kwargs)

        if has_validation:
            if fresh and not state_callback.improved_this_run:
                discard_model.save(str(model_target))
            elif not fresh and not model_target.exists() and restored_best is None:
                discard_model.save(str(model_target))
        else:
            # No ModelCheckpoint attached, so persist the final weights ourselves.
            discard_model.save(str(model_target))

    eval_model = discard_model
    if (
        has_validation
        and not fresh
        and not state_callback.improved_this_run
        and model_target.exists()
        and last_checkpoint_path.exists()
    ):
        eval_model = load_model(model_target)
    loss, accuracy = eval_model.evaluate(test_discard_dataset)
    print(f"{loss=}")
    print(f"{accuracy=}")
    return loss, accuracy


def split_indices(
    dataset_size: int,
    *,
    test_rate: float = 0.2,
    validation_rate: float = 0.1,
    seed: int | None = DEFAULT_SPLIT_SEED,
    episode_ids: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic disjoint ``(train_idx, validation_idx, test_idx)`` arrays.

    When ``episode_ids`` is provided, whole episodes are partitioned deterministically
    so train, validation, and test share zero episode IDs.
    """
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

    rng = np.random.default_rng(seed)

    if episode_ids is not None:
        ep_arr = np.asarray(episode_ids)
        if ep_arr.ndim != 1 or len(ep_arr) != dataset_size:
            raise ValueError(
                f"episode_ids must be a 1D array matching dataset_size ({dataset_size}), "
                f"got shape {ep_arr.shape}"
            )
        if dataset_size == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty.copy(), empty.copy()

        unique_episodes = np.unique(ep_arr)
        shuffled_episodes = rng.permutation(unique_episodes)
        num_episodes = len(shuffled_episodes)

        n_test = int(num_episodes * test_rate)
        n_val = int(num_episodes * validation_rate)
        if test_rate > 0 and n_test == 0 and num_episodes >= 2:
            n_test = 1
        if validation_rate > 0 and n_val == 0 and (num_episodes - n_test) >= 2:
            n_val = 1
        n_train = num_episodes - n_test - n_val
        if n_train == 0 and (test_rate + validation_rate < 1 or num_episodes == 1):
            if n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            n_train = num_episodes - n_test - n_val

        train_eps = shuffled_episodes[:n_train]
        val_eps = shuffled_episodes[n_train : n_train + n_val]
        test_eps = shuffled_episodes[n_train + n_val :]

        train_idx = rng.permutation(np.flatnonzero(np.isin(ep_arr, train_eps)))
        validation_idx = np.flatnonzero(np.isin(ep_arr, val_eps))
        test_idx = np.flatnonzero(np.isin(ep_arr, test_eps))
        return train_idx, validation_idx, test_idx

    permutation = rng.permutation(dataset_size)

    test_size = int(dataset_size * test_rate)
    validation_size = int(dataset_size * validation_rate)
    train_size = dataset_size - test_size - validation_size

    train_idx = permutation[:train_size]
    validation_idx = permutation[train_size : train_size + validation_size]
    test_idx = permutation[train_size + validation_size :]
    return train_idx, validation_idx, test_idx


def split_data(
    data: np.ndarray,
    labels: np.ndarray,
    test_rate: float = 0.2,
    validation_rate: float = 0.1,
    seed: int | None = DEFAULT_SPLIT_SEED,
    episode_ids: np.ndarray | Sequence[int] | None = None,
):
    _keras, Dataset = _require_ml()
    data_arr = np.asarray(data)
    labels_arr = np.asarray(labels)
    if len(data_arr) != len(labels_arr):
        raise ValueError(
            f"data and labels must have the same length, got {len(data_arr)} and {len(labels_arr)}"
        )

    train_idx, validation_idx, test_idx = split_indices(
        len(labels_arr),
        test_rate=test_rate,
        validation_rate=validation_rate,
        seed=seed,
        episode_ids=episode_ids,
    )

    train_dataset = Dataset.from_tensor_slices((data_arr[train_idx], labels_arr[train_idx]))
    validation_dataset = Dataset.from_tensor_slices((data_arr[validation_idx], labels_arr[validation_idx]))
    test_dataset = Dataset.from_tensor_slices((data_arr[test_idx], labels_arr[test_idx]))

    return train_dataset, validation_dataset, test_dataset


def get_train_data_info(discard_output_data):
    num_classes = (
        int(discard_output_data.shape[1])
        if discard_output_data.ndim == 2 and discard_output_data.shape[1] > 0
        else mahjong_v0.ACTION_SPACE_SIZE
    )
    all_counts = np.zeros(num_classes, dtype=int)
    if len(discard_output_data) > 0:
        ones_indices = np.argmax(discard_output_data, axis=1)
        unique_indices, counts = np.unique(ones_indices, return_counts=True)
        all_counts[unique_indices] = counts
    print(all_counts)
    print(len(discard_output_data))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MahjongAI discard data generation, training, and evaluation CLI.")
    subparsers = parser.add_subparsers(dest="command")

    gen_parser = subparsers.add_parser("generate", help="Generate discard training data from an agent.")
    gen_parser.add_argument("--agent", choices=("algorithm", "random", "shanten"), default="algorithm")
    gen_parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    gen_parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    gen_parser.add_argument(
        "--episodes-path",
        type=Path,
        default=None,
        help="Override path for discard_episodes.npy (default: sibling of --data-path).",
    )
    gen_parser.add_argument(
        "--masks-path",
        type=Path,
        default=None,
        help="Override path for action_masks.npy (default: sibling of --data-path).",
    )
    gen_parser.add_argument("--times", type=int, default=1)
    gen_parser.add_argument("--seed", type=int, default=None)

    train_parser = subparsers.add_parser("train", help="Train the discard model (requires [ml] extra).")
    train_parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    train_parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    train_parser.add_argument(
        "--episodes-path",
        type=Path,
        default=None,
        help="Override path for discard_episodes.npy (default: sibling of --data-path).",
    )
    train_parser.add_argument(
        "--masks-path",
        type=Path,
        default=None,
        help="Override path for action_masks.npy (default: sibling of --data-path).",
    )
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
    eval_parser.add_argument("--agent", choices=("algorithm", "random", "shanten", "model"), default="algorithm")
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
        if args.agent == "algorithm":
            policy: Agent = AlgorithmAgent()
        elif args.agent == "shanten":
            policy = ShantenAgent()
        else:
            policy = RandomAgent()
        make_train_data(
            policy,
            data_path=args.data_path,
            labels_path=args.labels_path,
            episodes_path=args.episodes_path,
            masks_path=args.masks_path,
            times=args.times,
            seed=args.seed,
        )
        return 0
    if args.command == "train":
        train(
            data_path=args.data_path,
            labels_path=args.labels_path,
            episodes_path=args.episodes_path,
            masks_path=args.masks_path,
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
        elif args.agent == "shanten":
            policy = ShantenAgent()
        else:
            policy = ModelAgent(discard_path=str(args.model_path))
        run_agent_in_times(policy, times=args.times, seed=args.seed)
        return 0
    if args.command == "info":
        get_train_data_info(load_np_data(args.labels_path, (0, mahjong_v0.ACTION_SPACE_SIZE)))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
