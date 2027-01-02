"""Unit tests for ModelAgent initialization, discard masking, and fallback behavior.

Covers construction through the lazy ``_require_ml`` guard and prediction
masking/fallback across degenerate score vectors, all without importing real
TensorFlow or Keras (issues #54 and #70).
"""

import unittest
import warnings
from unittest import mock

import numpy as np

from agent import ModelAgent, run_in_agent
from env import mahjong_v0
from mahjong import Tile
from tests._agent_fakes import CallableStubModel, make_call_obs, make_discard_obs, make_model_agent


class TestModelAgentInit(unittest.TestCase):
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

    def test_init_rejects_invalid_model_output_shape(self):
        for bad_shape in ((None, 10), (None, 42), (None, 39, 1)):
            with self.subTest(output_shape=bad_shape):
                bad_model = mock.Mock(output_shape=bad_shape)
                fake_keras = mock.Mock()
                fake_keras.saving.load_model.return_value = bad_model
                with mock.patch(
                    "agent.algorithmAgent._require_ml", return_value=(fake_keras, object())
                ):
                    with self.assertRaises(ValueError):
                        ModelAgent("checkpoints/bad.keras")

    def test_init_falls_back_to_weights_archive_on_cross_version_deserialization_error(self):
        import contextlib
        import io
        import tempfile
        import zipfile
        from pathlib import Path

        fake_keras = mock.Mock()
        fake_keras.saving.load_model.side_effect = TypeError(
            "GlorotUniform.__init__() got an unexpected keyword argument 'input_axes'"
        )
        loaded_weights_bytes: list[bytes] = []
        fallback_model = mock.Mock(output_shape=(None, mahjong_v0.ACTION_SPACE_SIZE))
        fallback_model.load_weights.side_effect = lambda p: loaded_weights_bytes.append(Path(p).read_bytes())

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "discard_model.keras"
            with zipfile.ZipFile(ckpt, "w") as zf:
                zf.writestr("metadata.json", '{"keras_version": "3.15.1"}')
                zf.writestr("model.weights.h5", b"fake-hdf5-weights")

            with (
                mock.patch("agent.algorithmAgent._require_ml", return_value=(fake_keras, object())),
                mock.patch("agent.agent.create_discard_model", return_value=fallback_model) as mock_create,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                policy = ModelAgent(str(ckpt))

            self.assertIs(policy.discard_model, fallback_model)
            self.assertEqual(loaded_weights_bytes, [b"fake-hdf5-weights"])
            mock_create.assert_called_once_with(output_dim=mahjong_v0.ACTION_SPACE_SIZE)

            # Legacy 34-output archive config.json preserves output_dim=34 on fallback.
            legacy_ckpt = Path(tmp_dir) / "legacy34.keras"
            legacy_model = mock.Mock(output_shape=(None, mahjong_v0.NUM_TILE_ACTIONS))
            with zipfile.ZipFile(legacy_ckpt, "w") as zf:
                zf.writestr(
                    "config.json",
                    '{"config": {"layers": [{"class_name": "Dense", "config": {"units": 34}}]}}',
                )
                zf.writestr("model.weights.h5", b"legacy-weights")
            with (
                mock.patch("agent.algorithmAgent._require_ml", return_value=(fake_keras, object())),
                mock.patch("agent.agent.create_discard_model", return_value=legacy_model) as mock_create_legacy,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ModelAgent(str(legacy_ckpt))
            mock_create_legacy.assert_called_once_with(output_dim=mahjong_v0.NUM_TILE_ACTIONS)

            # Non-zip or missing weights file must still propagate the original deserialization error.
            bad_ckpt = Path(tmp_dir) / "corrupt.keras"
            bad_ckpt.write_text("not-a-zip", encoding="utf-8")
            with mock.patch("agent.algorithmAgent._require_ml", return_value=(fake_keras, object())):
                with self.assertRaises(TypeError):
                    ModelAgent(str(bad_ckpt))


class TestModelAgentAction(unittest.TestCase):
    def test_selects_highest_legal_tile_using_action_mask_not_observation_plane(self):
        # Hand does not contain Tile.C1; observation row 0 deliberately disagrees
        # with action_mask to prove masking uses action_mask rather than plane 0.
        obs = make_discard_obs(
            legal_tiles=[Tile.C2, Tile.C5, Tile.D3],
            obs_plane0_tiles=[Tile.C1, Tile.C2],
        )
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.C1)] = 0.99  # illegal highest
        scores[int(Tile.C2)] = 0.20
        scores[int(Tile.C5)] = 0.75  # legal highest
        scores[int(Tile.D3)] = 0.10

        policy, stub = make_model_agent(scores)
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(stub.calls, 1)
        self.assertEqual(result.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        self.assertEqual(obs["action_mask"][int(np.argmax(result))], 1)

    def test_all_zero_predictions_on_legal_tiles_fall_back_to_legal_mask(self):
        obs = make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        all_zero = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        illegal_only = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        illegal_only[int(Tile.C1)] = 1.0  # illegal Tile.C1 only

        for scores in (all_zero, illegal_only):
            with self.subTest(illegal_c1_score=float(scores[int(Tile.C1)])):
                policy, _ = make_model_agent(scores)
                result = policy.action(agent="player_0", observation_space=obs)

                self.assertEqual(result.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
                self.assertEqual(result.dtype, np.int8)
                np.testing.assert_array_equal(result, obs["action_mask"])
                self.assertEqual(result[int(Tile.C1)], 0)
                # Ensure fallback does not alias the caller's action_mask buffer.
                self.assertIsNot(result, obs["action_mask"])

    def test_negative_scores_select_highest_legal_tile_without_picking_illegal_c1(self):
        obs = make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        scores = np.full(mahjong_v0.NUM_TILE_ACTIONS, -5.0, dtype=np.float32)
        scores[int(Tile.C1)] = 10.0  # illegal
        scores[int(Tile.C2)] = -3.0
        scores[int(Tile.C5)] = -0.25  # highest legal negative logit
        scores[int(Tile.D3)] = -1.5

        policy, _ = make_model_agent(scores)
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        self.assertEqual(result[int(Tile.C1)], 0)

    def test_all_non_finite_predictions_fall_back_to_legal_mask_without_warnings(self):
        obs = make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])
        cases = {
            "all_nan": np.full(mahjong_v0.NUM_TILE_ACTIONS, np.nan, dtype=np.float32),
            "all_neg_inf": np.full(mahjong_v0.NUM_TILE_ACTIONS, -np.inf, dtype=np.float32),
            "all_pos_inf": np.full(mahjong_v0.NUM_TILE_ACTIONS, np.inf, dtype=np.float32),
        }

        for name, scores in cases.items():
            with self.subTest(case=name):
                policy, _ = make_model_agent(scores)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = policy.action(agent="player_0", observation_space=obs)

                self.assertEqual(caught, [])
                self.assertEqual(result.dtype, np.int8)
                np.testing.assert_array_equal(result, obs["action_mask"])
                self.assertEqual(result[int(Tile.C1)], 0)

    def test_non_finite_on_illegal_or_subset_legal_tiles_never_selects_illegal_or_nan(self):
        obs = make_discard_obs(legal_tiles=[Tile.C2, Tile.C5, Tile.D3])

        # NaN / +Inf on illegal Tile.C1 must not leak via 0 * nan / 0 * inf.
        for bad_val in (np.nan, np.inf, -np.inf):
            with self.subTest(illegal_c1=bad_val):
                scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
                scores[int(Tile.C1)] = bad_val
                scores[int(Tile.C2)] = 0.2
                scores[int(Tile.D3)] = 0.6
                policy, _ = make_model_agent(scores)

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
        policy, _ = make_model_agent(partial_nan)
        result = policy.action(agent="player_0", observation_space=obs)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))

        # NaN on one legal tile with zeros on remaining legal tiles falls back to legal mask.
        nan_and_zero = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        nan_and_zero[int(Tile.C2)] = np.nan
        policy, _ = make_model_agent(nan_and_zero)
        result = policy.action(agent="player_0", observation_space=obs)
        np.testing.assert_array_equal(result, obs["action_mask"])

    def test_non_discard_turn_accepts_call_without_calling_discard_model(self):
        obs = make_call_obs(mahjong_v0.PASS_ACTION, mahjong_v0.PONG_ACTION)

        policy, stub = make_model_agent(np.zeros(mahjong_v0.NUM_TILE_ACTIONS))
        policy.discard_model.output_shape = (None, mahjong_v0.NUM_TILE_ACTIONS)
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(stub.calls, 0)
        self.assertEqual(result[mahjong_v0.PASS_ACTION], 0)
        self.assertEqual(result[mahjong_v0.PONG_ACTION], 1)

    def test_unified_39_action_model_queries_neural_policy_for_call_or_pass_and_discards(self):
        # Offer PASS vs PONG; model prefers PASS over PONG -> must return PASS (not _accept_mask).
        obs_pass = make_call_obs(mahjong_v0.PASS_ACTION, mahjong_v0.PONG_ACTION)
        pass_logits = np.full(mahjong_v0.ACTION_SPACE_SIZE, -5.0, dtype=np.float32)
        pass_logits[int(Tile.C1)] = 99.0  # illegal discard logit must be ignored
        pass_logits[mahjong_v0.PASS_ACTION] = 2.0
        pass_logits[mahjong_v0.PONG_ACTION] = 0.5
        pass_logits[mahjong_v0.CHOW_ACTION] = 10.0  # illegal call logit must be ignored

        policy, stub = make_model_agent(pass_logits)
        policy.discard_model.output_shape = (None, mahjong_v0.ACTION_SPACE_SIZE)
        result = policy.action(agent="player_0", observation_space=obs_pass)
        self.assertEqual(stub.calls, 1)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(int(np.argmax(result)), mahjong_v0.PASS_ACTION)

        # Offer PASS vs CHOW; model prefers CHOW -> must return CHOW.
        obs_chow = make_call_obs(mahjong_v0.PASS_ACTION, mahjong_v0.CHOW_ACTION)
        chow_logits = np.full(mahjong_v0.ACTION_SPACE_SIZE, -5.0, dtype=np.float32)
        chow_logits[mahjong_v0.PASS_ACTION] = -1.0
        chow_logits[mahjong_v0.CHOW_ACTION] = 3.0
        policy_chow, stub_chow = make_model_agent(chow_logits)
        policy_chow.discard_model.output_shape = (None, mahjong_v0.ACTION_SPACE_SIZE)
        result_chow = policy_chow.action(agent="player_1", observation_space=obs_chow)
        self.assertEqual(stub_chow.calls, 1)
        self.assertEqual(int(np.argmax(result_chow)), mahjong_v0.CHOW_ACTION)

        # Discard turn on 39-action model masks out call bits (34..38) even if higher.
        obs_disc = make_discard_obs(legal_tiles=[Tile.C2, Tile.D4])
        disc_logits = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.float32)
        disc_logits[mahjong_v0.PONG_ACTION] = 50.0  # illegal call
        disc_logits[int(Tile.C2)] = 1.0
        disc_logits[int(Tile.D4)] = 2.5
        policy_disc, _ = make_model_agent(disc_logits)
        policy_disc.discard_model.output_shape = (None, mahjong_v0.ACTION_SPACE_SIZE)
        result_disc = policy_disc.action(agent="player_2", observation_space=obs_disc)
        self.assertEqual(int(result_disc.sum()), 1)
        self.assertEqual(int(np.argmax(result_disc)), int(Tile.D4))

    def test_win_offer_is_always_accepted_deterministically_for_39_and_34_models(self):
        obs_win = make_call_obs(mahjong_v0.PASS_ACTION, mahjong_v0.WIN_ACTION)
        pass_preferred = np.full(mahjong_v0.ACTION_SPACE_SIZE, -10.0, dtype=np.float32)
        pass_preferred[mahjong_v0.PASS_ACTION] = 100.0  # model tries to pass on WIN
        pass_preferred[mahjong_v0.WIN_ACTION] = -100.0

        for dim in (mahjong_v0.ACTION_SPACE_SIZE, mahjong_v0.NUM_TILE_ACTIONS):
            with self.subTest(output_dim=dim):
                policy, stub = make_model_agent(pass_preferred[:dim])
                policy.discard_model.output_shape = (None, dim)
                result = policy.action(agent="player_0", observation_space=obs_win)
                self.assertEqual(stub.calls, 0)
                self.assertEqual(int(result.sum()), 1)
                self.assertEqual(int(np.argmax(result)), mahjong_v0.WIN_ACTION)

    def test_invalid_prediction_vector_length_raises_value_error(self):
        obs = make_discard_obs(legal_tiles=[Tile.C2])
        policy, _ = make_model_agent(np.zeros(12, dtype=np.float32))
        with self.assertRaises(ValueError):
            policy.action(agent="player_0", observation_space=obs)

    def test_full_episode_with_unified_39_action_model(self):
        outputs = [
            np.linspace(-1.0, 1.0, mahjong_v0.ACTION_SPACE_SIZE, dtype=np.float32),
            np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.float32),
            np.full(mahjong_v0.ACTION_SPACE_SIZE, np.nan, dtype=np.float32),
        ]
        policy, stub = make_model_agent(*outputs, cycle=True)
        policy.discard_model.output_shape = (None, mahjong_v0.ACTION_SPACE_SIZE)
        state = run_in_agent(policy, seed=0)
        self.assertGreater(state["move_count"], 0)
        self.assertGreater(stub.calls, 0)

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

        policy, stub = make_model_agent(*degenerate_outputs, cycle=True)

        state = run_in_agent(policy, seed=0)
        self.assertGreater(state["move_count"], 0)
        self.assertGreater(stub.calls, len(degenerate_outputs))


class TestModelAgentInferencePath(unittest.TestCase):
    """Issue #88: fast direct inference with graceful predict fallback."""

    def test_callable_model_uses_direct_call_and_ignores_predict(self):
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.C5)] = 0.7
        model = CallableStubModel([scores], with_predict=True)
        policy = ModelAgent.__new__(ModelAgent)
        policy.discard_model = model

        obs = make_discard_obs(legal_tiles=[Tile.C5])
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(model.calls, 1)
        self.assertEqual(model.predict_calls, 0)
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))
        # The compiled callable is resolved once and reused across steps.
        self.assertIsNotNone(policy._inference_fn)
        policy.action(agent="player_0", observation_space=obs)
        self.assertEqual(model.calls, 2)

    def test_predict_only_model_falls_back_to_predict(self):
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.D3)] = 0.4
        policy, stub = make_model_agent(scores)

        obs = make_discard_obs(legal_tiles=[Tile.D3])
        result = policy.action(agent="player_0", observation_space=obs)

        self.assertEqual(stub.calls, 1)
        self.assertEqual(int(np.argmax(result)), int(Tile.D3))

    def test_model_without_call_or_predict_raises(self):
        policy = ModelAgent.__new__(ModelAgent)
        policy.discard_model = object()
        obs = make_discard_obs(legal_tiles=[Tile.C5])
        with self.assertRaises(TypeError):
            policy.action(agent="player_0", observation_space=obs)

    def test_callable_model_passes_training_false_when_supported(self):
        seen_training = []
        scores = np.zeros(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.float32)
        scores[int(Tile.C5)] = 0.7

        class _TrainingAwareModel:
            def __call__(self, x, training=None):
                seen_training.append(training)
                return scores.reshape((1, -1))

        policy = ModelAgent.__new__(ModelAgent)
        policy.discard_model = _TrainingAwareModel()
        obs = make_discard_obs(legal_tiles=[Tile.C5])
        result = policy.action(agent="player_0", observation_space=obs)
        self.assertEqual(seen_training, [False])
        self.assertEqual(int(np.argmax(result)), int(Tile.C5))

    def test_build_inference_fn_propagates_non_type_error_from_tf_probe(self):
        import sys
        import types

        fake_tf = types.ModuleType("tensorflow")
        fake_tf.function = lambda fn: fn

        class _BrokenShapeModel:
            def __call__(self, x, training=False):
                raise ValueError("incompatible input shape")

        policy = ModelAgent.__new__(ModelAgent)
        policy.discard_model = _BrokenShapeModel()
        with mock.patch.dict(sys.modules, {"tensorflow": fake_tf}):
            with self.assertRaisesRegex(ValueError, "incompatible input shape"):
                policy._build_inference_fn()


if __name__ == "__main__":
    unittest.main()
