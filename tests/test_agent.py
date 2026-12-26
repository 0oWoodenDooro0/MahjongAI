"""Unit tests for agent/algorithmAgent.py and agent/agent.py surfaces (issue #56).

Covers the Agent ABC, AlgorithmAgent scoring/action mapping, RandomAgent,
ModelAgent construction/action with stub models, the lazy ``_require_ml``
guard, and the helper/CLI utilities in agent/agent.py. No real TensorFlow or
Keras import happens here: every ML entry point is exercised through stubs or
mocks.
"""

import contextlib
import io
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from gymnasium.spaces import Discrete

from agent import (
    Agent,
    AlgorithmAgent,
    ModelAgent,
    RandomAgent,
    agent as agent_module,
    average,
    get_train_data_info,
    load_np_data,
    run_agent_in_times,
    split_data,
)
from agent.agent import main
from agent.algorithmAgent import _accept_mask, _require_ml
from env import mahjong_v0
from mahjong import Tile


class _FakeDataset:
    """Minimal stand-in for ``tensorflow.data.Dataset`` used by split_data."""

    def __init__(self, data, labels):
        self.data = np.asarray(data)
        self.labels = np.asarray(labels)

    @classmethod
    def from_tensor_slices(cls, pair):
        data, labels = pair
        return cls(data, labels)

    def __len__(self):
        return len(self.data)


class _RecordingAgent(Agent):
    def action(self, agent, action_space, observation_space, info):  # noqa: ARG002
        return ("recorded", agent)


class _IncompleteAgent(Agent):
    pass


class AgentAbcTest(unittest.TestCase):
    def test_abstract_agent_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            Agent()
        with self.assertRaises(TypeError):
            _IncompleteAgent()

    def test_concrete_subclass_can_be_instantiated_and_called(self):
        policy = _RecordingAgent()
        result = policy.action(agent="player_0", action_space=None, observation_space={}, info={})
        self.assertEqual(result, ("recorded", "player_0"))


class AcceptMaskTest(unittest.TestCase):
    def test_copies_without_mutating_zeroes_pass_and_preserves_call_bits(self):
        mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        mask[mahjong_v0.PASS_ACTION] = 1
        mask[mahjong_v0.PONG_ACTION] = 1
        mask[mahjong_v0.WIN_ACTION] = 1
        expected_copy = mask.copy()

        result = _accept_mask(mask)

        np.testing.assert_array_equal(mask, expected_copy)
        self.assertIsNot(result, mask)
        self.assertEqual(result[mahjong_v0.PASS_ACTION], 0)
        self.assertEqual(result[mahjong_v0.PONG_ACTION], 1)
        self.assertEqual(result[mahjong_v0.WIN_ACTION], 1)
        np.testing.assert_array_equal(result[: mahjong_v0.NUM_TILE_ACTIONS], np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8))


class TileScoreTest(unittest.TestCase):
    def setUp(self):
        self.policy = AlgorithmAgent()

    def _assert_one_hot_over_tiles(self, result, tiles):
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (mahjong_v0.NUM_TILE_ACTIONS,))
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(int(result.sum()), 1)
        self.assertIn(int(np.argmax(result)), [int(tile) for tile in tiles])

    def test_returns_one_hot_int8_vector_selecting_a_hand_tile(self):
        tiles = [Tile.C1, Tile.C9, Tile.Dragon2]
        result = self.policy.tile_score(tiles, [Tile.W1])
        self._assert_one_hot_over_tiles(result, tiles)

    def test_isolated_honor_is_discarded_over_connected_suited_sequence(self):
        # Dragon1 has no neighbor within transfer_score gap < 3, while C2/C3
        # boost each other, so the isolated honor holds the minimum score.
        tiles = [Tile.Dragon1, Tile.C2, Tile.C3]
        result = self.policy.tile_score(tiles, [])
        self._assert_one_hot_over_tiles(result, tiles)
        self.assertEqual(int(np.argmax(result)), int(Tile.Dragon1))

    def test_cross_suit_transfer_score_gaps_do_not_boost_each_other(self):
        # C1/C2 boost each other; D1 (different suit, gap >= 3) stays at zero
        # and must be the discard even though it appears last in the hand.
        tiles = [Tile.C1, Tile.C2, Tile.D1]
        result = self.policy.tile_score(tiles, [])
        self._assert_one_hot_over_tiles(result, tiles)
        self.assertEqual(int(np.argmax(result)), int(Tile.D1))

    def test_honor_and_wind_gaps_never_boost_each_other(self):
        # Winds/dragons are mutually isolated (gaps >= 10); only the suited
        # pair scores, so the first isolated honor (W1) wins the tie-break.
        tiles = [Tile.W1, Tile.W2, Tile.Dragon1, Tile.Dragon2, Tile.C4, Tile.C5]
        result = self.policy.tile_score(tiles, [])
        self._assert_one_hot_over_tiles(result, tiles)
        self.assertEqual(int(np.argmax(result)), int(Tile.W1))

    def test_dark_tiles_act_as_secondary_weight_and_break_hand_ties(self):
        # C4/C6 tie on the hand term (gap 2 each). A dark neighbor of C4 keeps
        # C4 and discards C6; moving the dark neighbor to C6's side flips it.
        tied_pair = [Tile.C4, Tile.C6]

        result = self.policy.tile_score(tied_pair, [Tile.C3])
        self._assert_one_hot_over_tiles(result, tied_pair)
        self.assertEqual(int(np.argmax(result)), int(Tile.C6))

        result = self.policy.tile_score(tied_pair, [Tile.C2])
        self._assert_one_hot_over_tiles(result, tied_pair)
        self.assertEqual(int(np.argmax(result)), int(Tile.C6))

        result = self.policy.tile_score(tied_pair, [Tile.C7])
        self._assert_one_hot_over_tiles(result, tied_pair)
        self.assertEqual(int(np.argmax(result)), int(Tile.C4))

    def test_duplicate_tiles_score_higher_than_singletons(self):
        # The lone C5 earns nothing while each duplicated C2 earns the
        # gap-0 pair bonus, so the singleton is discarded over the pair.
        for tiles in ([Tile.C2, Tile.C2, Tile.C5], [Tile.C5, Tile.C2, Tile.C2]):
            with self.subTest(tiles=tiles):
                result = self.policy.tile_score(tiles, [])
                self._assert_one_hot_over_tiles(result, tiles)
                self.assertEqual(int(np.argmax(result)), int(Tile.C5))

        # Triplet duplicates beat any singleton too.
        tiles = [Tile.B4, Tile.B4, Tile.B4, Tile.W3]
        result = self.policy.tile_score(tiles, [])
        self._assert_one_hot_over_tiles(result, tiles)
        self.assertEqual(int(np.argmax(result)), int(Tile.W3))

    def test_tie_break_selects_first_tile_with_minimum_score(self):
        # C9 and C5 are isolated from each other (gap 4); the earliest tile
        # in the list wins the tie, in either ordering.
        for tiles, expected in (([Tile.C9, Tile.C5], Tile.C9), ([Tile.C5, Tile.C9], Tile.C5)):
            with self.subTest(tiles=tiles):
                result = self.policy.tile_score(tiles, [])
                self._assert_one_hot_over_tiles(result, tiles)
                self.assertEqual(int(np.argmax(result)), int(expected))


class AlgorithmAgentActionTest(unittest.TestCase):
    def setUp(self):
        self.policy = AlgorithmAgent()

    def test_discard_phase_returns_one_hot_over_tile_actions_without_mutating_mask(self):
        hand = [Tile.C2, Tile.C5, Tile.Dragon3]
        dark = [Tile.W1]
        mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        mask[int(Tile.C2)] = 1
        mask[int(Tile.C5)] = 1
        mask[int(Tile.Dragon3)] = 1
        original_mask = mask.copy()

        result = self.policy.action(
            agent="player_0",
            observation_space={"action_mask": mask},
            info={"hand": hand, "dark": dark},
        )

        self.assertEqual(result.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertEqual(result.dtype, np.int8)
        np.testing.assert_array_equal(result[: mahjong_v0.NUM_TILE_ACTIONS], self.policy.tile_score(hand, dark))
        np.testing.assert_array_equal(result[mahjong_v0.NUM_TILE_ACTIONS :], np.zeros(mahjong_v0.ACTION_SPACE_SIZE - mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8))
        np.testing.assert_array_equal(mask, original_mask)

    def test_call_phases_clear_pass_and_keep_call_bits_without_mutating_mask(self):
        for call_action in (
            mahjong_v0.CHOW_ACTION,
            mahjong_v0.PONG_ACTION,
            mahjong_v0.KONG_ACTION,
            mahjong_v0.WIN_ACTION,
        ):
            with self.subTest(call_action=call_action):
                mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
                mask[call_action] = 1
                mask[mahjong_v0.PASS_ACTION] = 1
                original_mask = mask.copy()

                result = self.policy.action(
                    agent="player_1",
                    observation_space={"action_mask": mask},
                    info={"hand": [], "dark": []},
                )

                np.testing.assert_array_equal(mask, original_mask)
                self.assertIsNot(result, mask)
                self.assertEqual(result[call_action], 1)
                self.assertEqual(result[mahjong_v0.PASS_ACTION], 0)
                np.testing.assert_array_equal(
                    result[: mahjong_v0.NUM_TILE_ACTIONS], np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)
                )


class RandomAgentTest(unittest.TestCase):
    def setUp(self):
        self.policy = RandomAgent()

    def test_returns_observation_action_mask_for_discard_and_call_phases(self):
        discard_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        discard_mask[int(Tile.C1)] = 1
        call_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        call_mask[mahjong_v0.PONG_ACTION] = 1
        call_mask[mahjong_v0.PASS_ACTION] = 1

        for mask in (discard_mask, call_mask):
            with self.subTest(mask=int(mask.sum())):
                result = self.policy.action(
                    observation_space={"action_mask": mask},
                    action_space=Discrete(mahjong_v0.ACTION_SPACE_SIZE),
                )
                np.testing.assert_array_equal(result, mask)

    def test_sample_with_returned_mask_always_produces_a_legal_action(self):
        space = Discrete(mahjong_v0.ACTION_SPACE_SIZE)
        space.seed(0)

        discard_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        discard_mask[[int(Tile.C1), int(Tile.C9), mahjong_v0.PASS_ACTION]] = 1
        call_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        call_mask[mahjong_v0.KONG_ACTION] = 1
        call_mask[mahjong_v0.PASS_ACTION] = 1

        for mask in (discard_mask, call_mask):
            returned = self.policy.action(
                observation_space={"action_mask": mask}, action_space=space
            )
            for _ in range(20):
                sampled = int(space.sample(returned))
                self.assertEqual(returned[sampled], 1)


class _StubModel:
    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.calls = 0

    def predict(self, x, verbose=0):  # noqa: ARG002
        idx = min(self.calls, len(self._outputs) - 1)
        self.calls += 1
        return np.asarray(self._outputs[idx], dtype=np.float32).reshape((1, mahjong_v0.NUM_TILE_ACTIONS))


def _make_stub_model_agent(outputs) -> tuple[ModelAgent, _StubModel]:
    stub = _StubModel(outputs)
    policy = ModelAgent.__new__(ModelAgent)
    policy.discard_model = stub
    return policy, stub


def _make_discard_observation(legal_tiles: list[Tile]) -> dict[str, np.ndarray]:
    observation = np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)
    action_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
    for tile in legal_tiles:
        observation[0, int(tile)] = 1
        action_mask[int(tile)] = 1
    return {"observation": observation, "action_mask": action_mask}


class ModelAgentTest(unittest.TestCase):
    def test_init_loads_model_through_require_ml(self):
        sentinel_model = object()
        fake_keras = mock.Mock()
        fake_keras.saving.load_model.return_value = sentinel_model

        with mock.patch(
            "agent.algorithmAgent._require_ml", return_value=(fake_keras, object())
        ):
            policy = ModelAgent("checkpoints/discard.keras")

        fake_keras.saving.load_model.assert_called_once_with("checkpoints/discard.keras")
        self.assertIs(policy.discard_model, sentinel_model)

    def test_action_selects_highest_scoring_legal_tile(self):
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.C1)] = 0.99  # illegal highest
        scores[int(Tile.C5)] = 0.75  # legal highest
        scores[int(Tile.D3)] = 0.10
        policy, stub = _make_stub_model_agent([scores])

        obs = _make_discard_observation([Tile.C2, Tile.C5, Tile.D3])
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(stub.calls, 1)
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        self.assertEqual(obs["action_mask"][int(Tile.C5)], 1)

    def test_action_falls_back_to_legal_mask_for_zero_or_non_finite_scores(self):
        obs = _make_discard_observation([Tile.C2, Tile.C5, Tile.D3])
        cases = {
            "all_zero": np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32),
            "all_nan": np.full(mahjong_v0.NUM_TILE_ACTIONS, np.nan, dtype=np.float32),
            "all_neg_inf": np.full(mahjong_v0.NUM_TILE_ACTIONS, -np.inf, dtype=np.float32),
        }
        for name, scores in cases.items():
            with self.subTest(case=name):
                policy, _ = _make_stub_model_agent([scores])
                result = policy.action(agent="player_0", observation_space=obs)
                np.testing.assert_array_equal(result[: mahjong_v0.NUM_TILE_ACTIONS], obs["action_mask"][: mahjong_v0.NUM_TILE_ACTIONS])
                np.testing.assert_array_equal(result[mahjong_v0.NUM_TILE_ACTIONS :], np.zeros(mahjong_v0.ACTION_SPACE_SIZE - mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8))

    def test_action_accepts_call_without_invoking_predict(self):
        mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        mask[mahjong_v0.PONG_ACTION] = 1
        mask[mahjong_v0.PASS_ACTION] = 1
        policy, stub = _make_stub_model_agent([np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)])

        result = policy.action(agent="player_1", observation_space={"action_mask": mask, "observation": np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)})

        self.assertEqual(stub.calls, 0)
        self.assertEqual(result[mahjong_v0.PONG_ACTION], 1)
        self.assertEqual(result[mahjong_v0.PASS_ACTION], 0)


class RequireMlTest(unittest.TestCase):
    def test_missing_keras_raises_import_error_with_install_hint(self):
        def _fake_import(name, *args, **kwargs):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

        with mock.patch("builtins.__import__", side_effect=_fake_import):
            with self.assertRaises(ImportError) as ctx:
                _require_ml()

        self.assertIn("uv sync --extra ml", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ModuleNotFoundError)
        self.assertEqual(ctx.exception.__cause__.name, "keras")

    def test_missing_tensorflow_raises_import_error_with_install_hint(self):
        def _fake_import(name, *args, **kwargs):
            if name == "keras":
                return types.SimpleNamespace()
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

        with mock.patch("builtins.__import__", side_effect=_fake_import):
            with self.assertRaises(ImportError) as ctx:
                _require_ml()

        self.assertIn("uv sync --extra ml", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ModuleNotFoundError)
        self.assertTrue(str(ctx.exception.__cause__.name).startswith("tensorflow"))

    def test_unrelated_module_error_propagates_unchanged(self):
        original = ModuleNotFoundError("No module named 'pandas'", name="pandas")

        def _fake_import(name, *args, **kwargs):
            raise original

        with mock.patch("builtins.__import__", side_effect=_fake_import):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                _require_ml()

        self.assertIs(ctx.exception, original)
        self.assertNotIn("uv sync", str(ctx.exception))

    def test_returns_keras_and_dataset_when_both_importable(self):
        sentinel_keras = object()
        sentinel_dataset = object()

        def _fake_import(name, *args, **kwargs):
            if name == "keras":
                return sentinel_keras
            return types.SimpleNamespace(Dataset=sentinel_dataset)

        with mock.patch("builtins.__import__", side_effect=_fake_import):
            keras_out, dataset_out = _require_ml()

        self.assertIs(keras_out, sentinel_keras)
        self.assertIs(dataset_out, sentinel_dataset)


class AverageTest(unittest.TestCase):
    def test_average_covers_empty_single_and_multiple_values(self):
        self.assertEqual(average([]), 0)
        self.assertEqual(average([7]), 7)
        self.assertEqual(average([1, 2, 3]), 2.0)
        self.assertEqual(average([0.5, 1.5, 3.0]), 5.0 / 3.0)
        self.assertEqual(average([2, 4.5]), 3.25)


class LoadNpDataTest(unittest.TestCase):
    def test_missing_file_returns_empty_array_with_exact_shape(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "absent.npy"
            result = load_np_data(missing, (2, 3))
            self.assertEqual(result.shape, (2, 3))

            result = load_np_data(str(missing), (0, mahjong_v0.NUM_TILE_ACTIONS))
            self.assertEqual(result.shape, (0, mahjong_v0.NUM_TILE_ACTIONS))

    def test_existing_file_round_trips_values_and_dtype(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "present.npy"
            saved = np.arange(6, dtype=np.int8).reshape(2, 3)
            np.save(target, saved)

            for path in (str(target), target):
                with self.subTest(path_type=type(path).__name__):
                    loaded = load_np_data(path, (0,))
                    np.testing.assert_array_equal(loaded, saved)
                    self.assertEqual(loaded.dtype, np.int8)


class SplitDataHelperTest(unittest.TestCase):
    def test_deterministic_seeded_disjoint_partitions_preserve_pairing(self):
        n = 20
        data = np.arange(n, dtype=np.int32).reshape(n, 1)
        labels = data * 10

        def _split(seed):
            with mock.patch.object(agent_module, "_require_ml", return_value=(None, _FakeDataset)):
                return split_data(data, labels, test_rate=0.2, validation_rate=0.1, seed=seed)

        train_a, val_a, test_a = _split(3)
        train_b, val_b, test_b = _split(3)
        train_c, _, _ = _split(99)

        self.assertEqual((len(train_a), len(val_a), len(test_a)), (14, 2, 4))
        np.testing.assert_array_equal(train_a.data, train_b.data)
        np.testing.assert_array_equal(val_a.data, val_b.data)
        np.testing.assert_array_equal(test_a.data, test_b.data)
        self.assertFalse(np.array_equal(train_a.data, train_c.data))

        all_ids = np.concatenate([ds.data[:, 0] for ds in (train_a, val_a, test_a)])
        self.assertEqual(len(all_ids), n)
        self.assertEqual(set(all_ids.tolist()), set(range(n)))
        for ds in (train_a, val_a, test_a):
            np.testing.assert_array_equal(ds.labels, ds.data * 10)

    def test_rejects_length_mismatch_and_invalid_rates(self):
        with mock.patch.object(agent_module, "_require_ml", return_value=(None, _FakeDataset)):
            with self.assertRaises(ValueError):
                split_data(np.zeros((3, 2)), np.zeros((2, 2)))
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=0.7, validation_rate=0.5)
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=-0.1, validation_rate=0.1)
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=float("nan"), validation_rate=0.1)


class GetTrainDataInfoTest(unittest.TestCase):
    def test_prints_per_tile_counts_and_total(self):
        labels = np.zeros((4, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
        labels[0, int(Tile.C1)] = 1
        labels[1, int(Tile.C1)] = 1
        labels[2, int(Tile.D9)] = 1
        labels[3, int(Tile.D9)] = 1

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            get_train_data_info(labels)

        tokens = [int(token) for token in re.findall(r"\d+", buffer.getvalue())]
        self.assertEqual(len(tokens), mahjong_v0.NUM_TILE_ACTIONS + 1)
        counts = tokens[: mahjong_v0.NUM_TILE_ACTIONS]
        self.assertEqual(counts[int(Tile.C1)], 2)
        self.assertEqual(counts[int(Tile.D9)], 2)
        self.assertEqual(sum(counts), 4)
        self.assertEqual(tokens[-1], 4)


class RunAgentInTimesTest(unittest.TestCase):
    def test_seed_progresses_per_episode_and_summaries_are_printed(self):
        states = [
            {"win": True, "move_count": 2},
            {"win": False, "move_count": 9},
            {"win": True, "move_count": 6},
        ]
        recorded_seeds: list[int | None] = []

        def _fake_run(_agent, render_mode=None, seed=None):  # noqa: ARG001
            recorded_seeds.append(seed)
            return states[len(recorded_seeds) - 1]

        buffer = io.StringIO()
        with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_run):
            with contextlib.redirect_stdout(buffer):
                run_agent_in_times(AlgorithmAgent(), times=3, seed=10)

        self.assertEqual(recorded_seeds, [10, 11, 12])
        output = buffer.getvalue()
        self.assertIn("win_times=2", output)
        self.assertIn("average(win_steps)=4.0", output)
        self.assertIn("average(none_win_steps)=9.0", output)

    def test_loss_only_episode_and_none_seed(self):
        states = [{"win": False, "move_count": 5}, {"win": False, "move_count": 7}]
        recorded_seeds: list[int | None] = []

        def _fake_run(_agent, render_mode=None, seed=None):  # noqa: ARG001
            recorded_seeds.append(seed)
            return states[len(recorded_seeds) - 1]

        buffer = io.StringIO()
        with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_run):
            with contextlib.redirect_stdout(buffer):
                run_agent_in_times(RandomAgent(), times=2)

        self.assertEqual(recorded_seeds, [None, None])
        output = buffer.getvalue()
        self.assertIn("win_times=0", output)
        self.assertIn("average(win_steps)=0", output)
        self.assertIn("average(none_win_steps)=6.0", output)


class MainCliTest(unittest.TestCase):
    def test_info_command_prints_label_distribution(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            labels_path = Path(tmp_dir) / "labels.npy"
            labels = np.zeros((4, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            labels[0, int(Tile.C1)] = 1
            labels[1, int(Tile.C1)] = 1
            labels[2, int(Tile.D9)] = 1
            labels[3, int(Tile.D9)] = 1
            np.save(labels_path, labels)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exit_code = main(["info", "--labels-path", str(labels_path)])

            self.assertEqual(exit_code, 0)
            tokens = [int(token) for token in re.findall(r"\d+", buffer.getvalue())]
            self.assertEqual(tokens[mahjong_v0.NUM_TILE_ACTIONS], 4)
            self.assertEqual(tokens[int(Tile.C1)], 2)
            self.assertEqual(tokens[int(Tile.D9)], 2)

    def test_eval_command_delegates_to_run_agent_in_times(self):
        for agent_name, policy_type in (("random", RandomAgent), ("algorithm", AlgorithmAgent)):
            with self.subTest(agent=agent_name):
                with mock.patch.object(agent_module, "run_agent_in_times") as mocked:
                    exit_code = main(["eval", "--agent", agent_name, "--times", "3", "--seed", "5"])

                self.assertEqual(exit_code, 0)
                mocked.assert_called_once()
                args, kwargs = mocked.call_args
                self.assertIsInstance(args[0], policy_type)
                self.assertEqual(kwargs, {"times": 3, "seed": 5})


if __name__ == "__main__":
    unittest.main()