"""Shared lightweight test doubles for agent unit tests (issue #70).

Nothing here imports TensorFlow/Keras: ``FakeDataset`` stands in for
``tensorflow.data.Dataset`` inside the ``split_data``/``train`` mocks, while
``StubModel`` and the observation builders drive ``ModelAgent`` through its
discard-masking and fallback paths without touching real ML backends.
"""

from collections.abc import Sequence

import numpy as np

from agent import ModelAgent
from env import mahjong_v0
from mahjong import Tile


class FakeDataset:
    """Minimal stand-in for ``tensorflow.data.Dataset`` used by pipeline tests."""

    def __init__(self, data, labels, *, was_shuffled: bool = False, batch_sizes: list[int] | None = None):
        self.data = np.asarray(data)
        self.labels = np.asarray(labels)
        self.was_shuffled = was_shuffled
        self.batch_sizes = list(batch_sizes or [])

    @classmethod
    def from_tensor_slices(cls, pair):
        data, labels = pair
        return cls(data, labels)

    def take(self, count: int):
        return FakeDataset(
            self.data[:count],
            self.labels[:count],
            was_shuffled=self.was_shuffled,
            batch_sizes=self.batch_sizes,
        )

    def skip(self, count: int):
        return FakeDataset(
            self.data[count:],
            self.labels[count:],
            was_shuffled=self.was_shuffled,
            batch_sizes=self.batch_sizes,
        )

    def shuffle(self, buffer_size: int, seed=None, reshuffle_each_iteration=None):
        if buffer_size <= 0:
            raise ValueError("buffer_size must be > 0")
        return FakeDataset(
            self.data,
            self.labels,
            was_shuffled=True,
            batch_sizes=self.batch_sizes,
        )

    def batch(self, batch_size: int):
        if batch_size is None:
            raise TypeError("batch_size must not be None")
        return FakeDataset(
            self.data,
            self.labels,
            was_shuffled=self.was_shuffled,
            batch_sizes=[*self.batch_sizes, batch_size],
        )


class StubModel:
    """Deterministic replacement for a Keras model exposing ``predict``."""

    def __init__(self, outputs, *, cycle: bool = False):
        self._outputs = list(outputs)
        self._cycle = cycle
        self.calls = 0

    def predict(self, x, verbose=0):
        if self._cycle:
            idx = self.calls % len(self._outputs)
        else:
            idx = min(self.calls, len(self._outputs) - 1)
        self.calls += 1
        return np.asarray(self._outputs[idx], dtype=np.float32).reshape(
            (1, mahjong_v0.NUM_TILE_ACTIONS)
        )


class CallableStubModel:
    """Model double exposing ``__call__`` (and optionally ``predict``).

    Exercises ModelAgent's direct-inference path without TensorFlow (issue #88).
    """

    def __init__(self, outputs, *, cycle: bool = False, with_predict: bool = False):
        self._outputs = list(outputs)
        self._cycle = cycle
        self.with_predict = with_predict
        self.calls = 0
        self.predict_calls = 0

    def __call__(self, x, training=None):
        self.calls += 1
        return self._next_output()

    def predict(self, x, verbose=0):
        self.predict_calls += 1
        return self._next_output()

    def _next_output(self):
        if self._cycle:
            idx = self.calls % len(self._outputs)
        else:
            idx = min(self.calls - 1, len(self._outputs) - 1)
        return np.asarray(self._outputs[idx], dtype=np.float32).reshape(
            (1, mahjong_v0.NUM_TILE_ACTIONS)
        )


def make_model_agent(*outputs, cycle: bool = False) -> tuple[ModelAgent, StubModel]:
    """Build a ModelAgent wired to a StubModel, bypassing Keras construction."""
    stub = StubModel(outputs, cycle=cycle)
    policy = ModelAgent.__new__(ModelAgent)
    policy.discard_model = stub
    return policy, stub


def make_action_mask(*actions: int | Tile) -> np.ndarray:
    """All-zero int8 action mask with exactly the given actions enabled."""
    mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
    for action in actions:
        mask[int(action)] = 1
    return mask


def make_discard_obs(
    legal_tiles: Sequence[Tile], *, obs_plane0_tiles: Sequence[Tile] | None = None
) -> dict[str, np.ndarray]:
    """Discard-phase observation whose plane 0 may deliberately disagree with the mask."""
    observation = np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)
    plane0 = legal_tiles if obs_plane0_tiles is None else obs_plane0_tiles
    for tile in plane0:
        observation[0, int(tile)] = 1

    action_mask = make_action_mask(*legal_tiles)
    return {"observation": observation, "action_mask": action_mask}


def make_call_obs(*actions: int | Tile) -> dict[str, np.ndarray]:
    """Call-phase observation with an empty plane 0 and the given actions legal."""
    return {
        "observation": np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8),
        "action_mask": make_action_mask(*actions),
    }
