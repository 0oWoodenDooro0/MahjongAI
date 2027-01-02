from abc import ABC, abstractmethod
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Dict, Any, List, Sequence
import zipfile

import numpy as np
from gymnasium.spaces import Discrete

from env.mahjong_v0 import (
    ACTION_SPACE_SIZE,
    NUM_TILE_ACTIONS,
    OBSERVATION_SHAPE,
    PASS_ACTION,
    WIN_ACTION,
)
from mahjong import Hand, Tile

_ML_INSTALL_HINT = (
    "keras and tensorflow are optional ML dependencies required for ModelAgent "
    "and the training pipeline. They are not part of the core install; add them "
    "with the ml extra: uv sync --extra ml"
)


def _require_ml():
    """Lazily import the optional ML stack and return ``(keras, Dataset)``.

    ``keras`` and ``tensorflow.data.Dataset`` come from the optional ``[ml]``
    extra. Raises :class:`ImportError` (chained from the underlying
    :class:`ModuleNotFoundError`) with an install hint when either package is
    missing.
    """
    try:
        import keras
        from tensorflow.data import Dataset
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing in ("keras", "tensorflow") or missing.startswith(("keras.", "tensorflow.")):
            raise ImportError(_ML_INSTALL_HINT) from exc
        raise
    return keras, Dataset


def _accept_mask(mask: np.ndarray) -> np.ndarray:
    accept_mask = mask.copy()
    accept_mask[PASS_ACTION] = 0
    return accept_mask


class Agent(ABC):
    @abstractmethod
    def action(self, agent: str, action_space: Discrete, observation_space: Dict[str, Any],
               info: Dict[str, Hand | Any]) -> Sequence:
        raise NotImplementedError()


class AlgorithmAgent(Agent):
    def __init__(self):
        self.transfer_score = {
            0: 11,
            1: 12,
            2: 13,
            3: 14,
            4: 15,
            5: 16,
            6: 17,
            7: 18,
            8: 19,
            9: 31,
            10: 32,
            11: 33,
            12: 34,
            13: 35,
            14: 36,
            15: 37,
            16: 38,
            17: 39,
            18: 51,
            19: 52,
            20: 53,
            21: 54,
            22: 55,
            23: 56,
            24: 57,
            25: 58,
            26: 59,
            27: 71,
            28: 81,
            29: 91,
            30: 101,
            31: 111,
            32: 121,
            33: 131,
        }

    def action(self, agent: str, observation_space: Dict[str, Any], info: Dict[str, Hand | Any], **kwargs):
        mask = observation_space["action_mask"]
        if np.any(mask[:NUM_TILE_ACTIONS]):
            result = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
            result[:NUM_TILE_ACTIONS] = self.tile_score(info["hand"], info["dark"])
            return result
        return _accept_mask(mask)

    def tile_score(self, tiles: List[Tile], dark: List[Tile]) -> Sequence[int]:
        parameter = [10, 5, 1]
        scale = 50
        scores = []
        for tile in tiles:
            score = 0
            for tile2 in tiles:
                gap = abs(self.transfer_score[tile2] - self.transfer_score[tile])
                if gap < 3:
                    score += parameter[gap] * scale

            for tile2 in dark:
                gap = abs(self.transfer_score[tile2] - self.transfer_score[tile])
                if gap < 3:
                    score += parameter[gap]

            scores.append(score)

        min_index = scores.index(min(scores))
        result = np.zeros(34)
        result[tiles[min_index]] = 1
        return result.astype(np.int8)


class RandomAgent(Agent):
    def action(self, observation_space: Dict[str, Any], action_space: Discrete, **kwargs):
        return observation_space['action_mask']


SUPPORTED_MODEL_OUTPUT_DIMS = (NUM_TILE_ACTIONS, ACTION_SPACE_SIZE)


def validate_model_output_shape(
    model: Any, source: str | os.PathLike[str] = "model"
) -> int | None:
    """Validate optional ``model.output_shape`` and return ``34`` or ``39`` (or ``None`` if absent)."""
    output_shape = getattr(model, "output_shape", None)
    if output_shape is None:
        return None
    valid = (
        isinstance(output_shape, tuple)
        and len(output_shape) == 2
        and output_shape[1] in SUPPORTED_MODEL_OUTPUT_DIMS
    )
    if not valid:
        raise ValueError(
            f"Unsupported output_shape {output_shape!r} for {source}; "
            f"expected (None, dim) with dim in {SUPPORTED_MODEL_OUTPUT_DIMS} "
            "(legacy 34-action discard or unified 39-action policy per ADR-0001)."
        )
    return int(output_shape[1])


def _accepts_training_kwarg(model: Any) -> bool:
    """Return True if ``model`` can be invoked with a ``training`` keyword argument."""
    try:
        sig = inspect.signature(model)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "training" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _infer_archive_output_dim(zf: zipfile.ZipFile) -> int:
    """Inspect ``config.json`` in a ``.keras`` archive to preserve 34 vs 39 output units."""
    if "config.json" not in zf.namelist():
        return ACTION_SPACE_SIZE
    try:
        config = json.loads(zf.read("config.json").decode("utf-8"))
        layers = config.get("config", {}).get("layers", [])
        for layer in reversed(layers):
            if layer.get("class_name") == "Dense":
                units = layer.get("config", {}).get("units")
                if units in SUPPORTED_MODEL_OUTPUT_DIMS:
                    return int(units)
                break
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return ACTION_SPACE_SIZE


def _load_keras_model_with_fallback(path: str | os.PathLike[str], keras_module: Any):
    """Load a ``.keras`` checkpoint, falling back to canonical architecture + ``model.weights.h5``.

    Handles cross-version Keras 3 archives (e.g. saved on Colab Keras 3.15+ with newer
    initializer/layer config keys and loaded locally on Keras 3.7–3.12).
    """
    from .agent import _get_masked_custom_objects, create_discard_model

    _get_masked_custom_objects(keras_module)
    path_str = str(path)
    try:
        return keras_module.saving.load_model(path_str)
    except (TypeError, ValueError):
        target = Path(path_str)
        if not target.is_file() or not zipfile.is_zipfile(target):
            raise
        with zipfile.ZipFile(target, "r") as zf:
            if "model.weights.h5" not in zf.namelist():
                raise
            output_dim = _infer_archive_output_dim(zf)
            with tempfile.TemporaryDirectory() as tmp_dir:
                weights_path = Path(tmp_dir) / "model.weights.h5"
                with zf.open("model.weights.h5", "r") as src_fh, weights_path.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
                model = create_discard_model(output_dim=output_dim)
                model.load_weights(str(weights_path))
                print(
                    f"[agent] Loaded weights from {target} via architecture fallback "
                    f"(output_dim={output_dim}, cross-version Keras checkpoint).",
                    flush=True,
                )
                return model


class ModelAgent(Agent):
    def __init__(self, discard_path: str):
        keras, _dataset = _require_ml()
        self.discard_model = _load_keras_model_with_fallback(discard_path, keras)
        validate_model_output_shape(self.discard_model, source=discard_path)
        self._inference_fn = None

    def _build_inference_fn(self):
        """Pick the fastest inference callable the policy model supports.

        Prefers a compiled ``@tf.function`` direct call (``model(x,
        training=False)``) when TensorFlow is available, then a direct call
        preserving ``training=False`` when supported, and finally falls back to
        ``model.predict`` for test doubles and legacy mocks that only expose
        ``.predict`` (issue #88).
        """
        model = self.discard_model
        if callable(model):
            try:
                import tensorflow as tf
            except ImportError:
                tf = None

            if tf is not None:
                probe = np.zeros((1, *OBSERVATION_SHAPE), dtype=np.int8)

                @tf.function
                def _forward(x):
                    return model(x, training=False)

                try:
                    _forward(probe)
                    return _forward
                except TypeError:
                    pass

            if _accepts_training_kwarg(model):
                return lambda x: model(x, training=False)
            return lambda x: model(x)
        predict = getattr(model, "predict", None)
        if callable(predict):
            return lambda x: predict(x, verbose=0)
        raise TypeError(
            f"Discard model {type(model).__name__} supports neither __call__ nor predict."
        )

    def _get_inference_fn(self):
        # Agents wired via ModelAgent.__new__ in tests may skip __init__.
        fn = getattr(self, "_inference_fn", None)
        if fn is None:
            fn = self._build_inference_fn()
            self._inference_fn = fn
        return fn

    def _get_output_dim(self) -> int | None:
        return validate_model_output_shape(self.discard_model)

    @staticmethod
    def _select_masked_action(scores: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
        valid_legal = legal_mask & np.isfinite(scores)
        if not np.any(valid_legal) or not np.any(scores[valid_legal]):
            fallback = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
            fallback[: len(legal_mask)] = legal_mask.astype(np.int8)
            return fallback
        masked_scores = np.where(valid_legal, scores, -np.inf)
        max_index = int(np.argmax(masked_scores, axis=-1))
        result = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        result[max_index] = 1
        return result

    def action(self, agent: str, observation_space: Dict[str, Any], **kwargs):
        mask = np.asarray(observation_space["action_mask"], dtype=np.int8)
        # Never pass on a legal winning offer.
        if mask[WIN_ACTION] == 1:
            result = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
            result[WIN_ACTION] = 1
            return result

        declared_dim = self._get_output_dim()
        tile_mask = np.asarray(mask[:NUM_TILE_ACTIONS], dtype=bool)
        if declared_dim == NUM_TILE_ACTIONS and not np.any(tile_mask):
            # Legacy 34-output discard-only checkpoint fallback.
            return _accept_mask(mask)

        x = observation_space["observation"].reshape((1, *OBSERVATION_SHAPE))
        predict = np.asarray(self._get_inference_fn()(x)).reshape(-1)
        pred_dim = int(predict.size)
        if pred_dim not in SUPPORTED_MODEL_OUTPUT_DIMS:
            raise ValueError(
                f"Model returned {pred_dim} outputs; expected one of {SUPPORTED_MODEL_OUTPUT_DIMS}."
            )
        if declared_dim is not None and pred_dim != declared_dim:
            raise ValueError(
                f"Model output size mismatch: declared output_shape expects {declared_dim}, "
                f"got {pred_dim}."
            )

        if pred_dim == ACTION_SPACE_SIZE:
            # Unified 39-action policy handles both discards and call/pass offers.
            return self._select_masked_action(predict, mask > 0)

        # Legacy 34-output model: discard logits on tile turns, _accept_mask on call offers.
        if np.any(tile_mask):
            return self._select_masked_action(predict, tile_mask)
        return _accept_mask(mask)
