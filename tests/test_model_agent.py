"""Unit tests for ModelAgent discard masking and fallback behavior (issue #54)."""

import unittest
import warnings

import numpy as np

from agent import ModelAgent, run_in_agent
from env import mahjong_v0
from mahjong import Tile


class _StubModel:
    def __init__(self, outputs, *, cycle: bool = False):
        self._outputs = outputs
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


def _make_model_agent(*outputs, cycle: bool = False) -> tuple[ModelAgent, _StubModel]:
    stub = _StubModel(outputs, cycle=cycle)
    policy = ModelAgent.__new__(ModelAgent)
    policy.discard_model = stub
    return policy, stub


def _make_discard_obs(
    legal_tiles: list[Tile], *, obs_plane0_tiles: list[Tile] | None = None
) -> dict[str, np.ndarray]:
    observation = np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)
    plane0 = legal_tiles if obs_plane0_tiles is None else obs_plane0_tiles
    for tile in plane0:
        observation[0, int(tile)] = 1

    action_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
    for tile in legal_tiles:
        action_mask[int(tile)] = 1

    return {"observation": observation, "action_mask": action_mask}


class TestModelAgentAction(unittest.TestCase):
    def test_selects_highest_legal_tile_using_action_mask_not_observation_plane(self):
        # Hand does not contain Tile.C1; observation row 0 deliberately disagrees
        # with action_mask to prove masking uses action_mask rather than plane 0.
        obs = _make_discard_obs(
            legal_tiles=[Tile.C2, Tile.C5, Tile.D3],
            obs_plane0_tiles=[Tile.C1, Tile.C2],
        )
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.C1)] = 0.99  # illegal highest
        scores[int(Tile.C2)] = 0.20
        scores[int(Tile.C5)] = 0.75  # legal highest
        scores[int(Tile.D3)] = 0.10

        policy, _ = _make_model_agent(scores)
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(result.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        self.assertEqual(obs["action_mask"][int(np.argmax(result))], 1)

    def test_all_zero_predictions_on_legal_tiles_fall_back_to_legal_mask(self):
        obs = _make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        all_zero = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        illegal_only = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        illegal_only[int(Tile.C1)] = 1.0  # illegal Tile.C1 only

        for scores in (all_zero, illegal_only):
            with self.subTest(illegal_c1_score=float(scores[int(Tile.C1)])):
                policy, _ = _make_model_agent(scores)
                result = policy.action(agent="player_0", observation_space=obs)

                self.assertEqual(result.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
                self.assertEqual(result.dtype, np.int8)
                np.testing.assert_array_equal(result, obs["action_mask"])
                self.assertEqual(result[int(Tile.C1)], 0)
                # Ensure fallback does not alias the caller's action_mask buffer.
                self.assertIsNot(result, obs["action_mask"])

    def test_negative_scores_select_highest_legal_tile_without_picking_illegal_c1(self):
        obs = _make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        scores = np.full(mahjong_v0.NUM_TILE_ACTIONS, -5.0, dtype=np.float32)
        scores[int(Tile.C1)] = 10.0  # illegal
        scores[int(Tile.C2)] = -3.0
        scores[int(Tile.C5)] = -0.25  # highest legal negative logit
        scores[int(Tile.D3)] = -1.5

        policy, _ = _make_model_agent(scores)
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        self.assertEqual(result[int(Tile.C1)], 0)

    def test_all_non_finite_predictions_fall_back_to_legal_mask_without_warnings(self):
        obs = _make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        cases = {
            "all_nan": np.full(mahjong_v0.NUM_TILE_ACTIONS, np.nan, dtype=np.float32),
            "all_neg_inf": np.full(mahjong_v0.NUM_TILE_ACTIONS, -np.inf, dtype=np.float32),
            "all_pos_inf": np.full(mahjong_v0.NUM_TILE_ACTIONS, np.inf, dtype=np.float32),
        }

        for name, scores in cases.items():
            with self.subTest(case=name):
                policy, _ = _make_model_agent(scores)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = policy.action(agent="player_0", observation_space=obs)

                self.assertEqual(caught, [])
                np.testing.assert_array_equal(result, obs["action_mask"])
                self.assertEqual(result[int(Tile.C1)], 0)

    def test_non_finite_on_illegal_or_subset_legal_tiles_never_selects_illegal_or_nan(self):
        obs = _make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])

        # NaN / +Inf on illegal Tile.C1 must not leak via 0 * nan / 0 * inf.
        for bad_val in (np.nan, np.inf, -np.inf):
            with self.subTest(illegal_c1=bad_val):
                scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
                scores[int(Tile.C1)] = bad_val
                scores[int(Tile.C2)] = 0.2
                scores[int(Tile.D3)] = 0.6
                policy, _ = _make_model_agent(scores)

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = policy.action(agent="player_0", observation_space=obs)

                self.assertEqual(caught, [])
                self.assertEqual(int(result.sum()), 1)
                self.assertEqual(int(np.argmax(result)), int(Tile.D3))

        # NaN on one legal tile with a valid score on another legal tile picks the valid one.
        partial_nan = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        partial_nan[int(Tile.C2)] = np.nan
        partial_nan[int(Tile.C5)] = 0.4
        policy, _ = _make_model_agent(partial_nan)
        result = policy.action(agent="player_0", observation_space=obs)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))

        # NaN on one legal tile with zeros on remaining legal tiles falls back to legal mask.
        nan_and_zero = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        nan_and_zero[int(Tile.C2)] = np.nan
        policy, _ = _make_model_agent(nan_and_zero)
        result = policy.action(agent="player_0", observation_space=obs)
        np.testing.assert_array_equal(result, obs["action_mask"])

    def test_non_discard_turn_accepts_call_without_calling_discard_model(self):
        observation = np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)
        action_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        action_mask[mahjong_v0.PASS_ACTION] = 1
        action_mask[mahjong_v0.PONG_ACTION] = 1
        obs = {"observation": observation, "action_mask": action_mask}

        policy, stub = _make_model_agent(np.zeros(mahjong_v0.NUM_TILE_ACTIONS))
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(stub.calls, 0)
        self.assertEqual(result[mahjong_v0.PASS_ACTION], 0)
        self.assertEqual(result[mahjong_v0.PONG_ACTION], 1)

    def test_full_episode_with_degenerate_predictions_never_emits_illegal_discard(self):
        # Cycle through all-zero, all-NaN, negative logits, and illegal-C1 NaN/Inf
        # across an entire seeded game to prove env.step / Player.discard never crash.
        degenerate_outputs = [
            np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32),
            np.full(mahjong_v0.NUM_TILE_ACTIONS, np.nan, dtype=np.float32),
            np.full(mahjong_v0.NUM_TILE_ACTIONS, -1.0, dtype=np.float32),
            np.array(
                [np.nan] + [0.0] * (mahjong_v0.NUM_TILE_ACTIONS - 1), dtype=np.float32
            ),
            np.array(
                [np.inf] + [0.0] * (mahjong_v0.NUM_TILE_ACTIONS - 1), dtype=np.float32
            ),
        ]

        policy, stub = _make_model_agent(*degenerate_outputs, cycle=True)

        state = run_in_agent(policy, seed=0)
        self.assertGreater(state["move_count"], 0)
        self.assertGreater(stub.calls, len(degenerate_outputs))


if __name__ == "__main__":
    unittest.main()
