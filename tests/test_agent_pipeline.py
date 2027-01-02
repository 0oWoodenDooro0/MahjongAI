"""Regression tests for agent/agent.py imports, paths, and training pipeline (issue #55)."""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent import (
    RandomAgent,
    agent as agent_module,
    create_discard_model,
    load_model,
    make_train_data,
    run_agent_in_times,
    split_data,
    train,
)
from env import mahjong_v0
from tests._agent_fakes import FakeDataset


class _TensorNode:
    def __init__(self, op: str, args: tuple, kwargs: dict, parents: list["_TensorNode"]):
        self.op = op
        self.args = args
        self.kwargs = kwargs
        self.parents = parents


def _collect_nodes(node, seen=None, visited=None) -> list:
    """Depth-first (topological) list of fake Keras graph nodes, Input first.

    Shared nodes (e.g. residual skip connections) are visited once.
    """
    if seen is None:
        seen = []
        visited = set()
    if id(node) in visited:
        return seen
    visited.add(id(node))
    for parent in node.parents:
        _collect_nodes(parent, seen, visited)
    seen.append(node)
    return seen


_UNSET_INPUT_SHAPE = object()


class _FakeModel:
    def __init__(self, inputs=None, outputs=None, input_shape=_UNSET_INPUT_SHAPE, output_shape=None):
        self.inputs = inputs
        self.outputs = outputs
        self.input_shape = (
            (None, *mahjong_v0.OBSERVATION_SHAPE) if input_shape is _UNSET_INPUT_SHAPE else input_shape
        )
        if output_shape is None and outputs is not None:
            # Infer output dim from Activation <- Dense node when constructed by create_discard_model.
            node = outputs
            while node is not None and node.op != "Dense" and node.parents:
                node = node.parents[0]
            out_dim = node.args[0] if node is not None and node.op == "Dense" else mahjong_v0.ACTION_SPACE_SIZE
            self.output_shape = (None, out_dim)
        else:
            self.output_shape = (None, mahjong_v0.ACTION_SPACE_SIZE) if output_shape is None else output_shape
        self.compiled = None
        self.fit_calls: list[dict] = []
        self.saved_paths: list[str] = []
        self.evaluated_datasets: list[FakeDataset] = []

    def compile(self, **kwargs):
        self.compiled = kwargs

    def fit(self, train_ds, epochs=1, validation_data=None, callbacks=None):
        self.fit_calls.append(
            {
                "train_ds": train_ds,
                "epochs": epochs,
                "validation_data": validation_data,
                "callbacks": list(callbacks or []),
            }
        )

    def save(self, path):
        Path(path).write_text("fake-model", encoding="utf-8")
        self.saved_paths.append(str(path))

    def evaluate(self, test_ds):
        self.evaluated_datasets.append(test_ds)
        return (0.25, 0.75)


def _make_fake_keras(loaded_input_shape=_UNSET_INPUT_SHAPE, loaded_output_shape=None):
    loaded_paths: list[str] = []
    tensorboard_log_dirs: list[str] = []
    checkpoint_configs: list[dict] = []
    created_models: list[_FakeModel] = []
    registered_objects: list[tuple[str | None, str]] = []

    def _layer_factory(op_name: str):
        def _build(*args, **kwargs):
            def _call(prev):
                parents = list(prev) if isinstance(prev, (list, tuple)) else [prev]
                return _TensorNode(op_name, args, kwargs, parents)

            return _call

        return _build

    class _Layers:
        @staticmethod
        def Input(*args, **kwargs):
            return _TensorNode("Input", args, kwargs, [])

        Reshape = staticmethod(_layer_factory("Reshape"))
        Permute = staticmethod(_layer_factory("Permute"))
        Conv1D = staticmethod(_layer_factory("Conv1D"))
        Conv2D = staticmethod(_layer_factory("Conv2D"))
        BatchNormalization = staticmethod(_layer_factory("BatchNormalization"))
        ReLU = staticmethod(_layer_factory("ReLU"))
        GlobalAveragePooling1D = staticmethod(_layer_factory("GlobalAveragePooling1D"))
        RepeatVector = staticmethod(_layer_factory("RepeatVector"))
        Concatenate = staticmethod(_layer_factory("Concatenate"))
        Flatten = staticmethod(_layer_factory("Flatten"))
        Dense = staticmethod(_layer_factory("Dense"))
        Dropout = staticmethod(_layer_factory("Dropout"))
        Activation = staticmethod(_layer_factory("Activation"))
        Softmax = staticmethod(_layer_factory("Softmax"))

        @staticmethod
        def add(tensors):
            return _TensorNode("add", (), {}, list(tensors))

    class _Saving:
        @staticmethod
        def register_keras_serializable(package=None, name=None):
            def _decorator(obj):
                registered_objects.append((package, name or obj.__name__))
                return obj

            return _decorator

        @staticmethod
        def load_model(path):
            loaded_paths.append(str(path))
            model = _FakeModel(input_shape=loaded_input_shape, output_shape=loaded_output_shape)
            created_models.append(model)
            return model

    class _Ops:
        @staticmethod
        def shape(x):
            return np.asarray(x).shape

        @staticmethod
        def cast(x, dtype):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def where(cond, a, b):
            return np.where(cond, a, b)

        @staticmethod
        def log_softmax(x, axis=-1):
            arr = np.asarray(x, dtype=np.float32)
            shifted = arr - np.max(arr, axis=axis, keepdims=True)
            return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))

        @staticmethod
        def sum(x, axis=-1):
            return np.sum(x, axis=axis)

        @staticmethod
        def argmax(x, axis=-1):
            return np.argmax(x, axis=axis)

        @staticmethod
        def equal(a, b):
            return np.equal(a, b)

    class _Callbacks:
        @staticmethod
        def TensorBoard(log_dir):
            tensorboard_log_dirs.append(str(log_dir))
            return ("TensorBoard", str(log_dir))

        @staticmethod
        def EarlyStopping(**kwargs):
            return ("EarlyStopping", kwargs)

        @staticmethod
        def ReduceLROnPlateau(**kwargs):
            return ("ReduceLROnPlateau", kwargs)

        @staticmethod
        def ModelCheckpoint(**kwargs):
            checkpoint_configs.append(kwargs)
            return ("ModelCheckpoint", kwargs)

    class _Optimizers:
        @staticmethod
        def Adam(**kwargs):
            return ("Adam", kwargs)

    class _Losses:
        @staticmethod
        def CategoricalCrossentropy():
            return "CategoricalCrossentropy"

    class _Metrics:
        @staticmethod
        def CategoricalAccuracy():
            return "CategoricalAccuracy"

    def _model_ctor(inputs, outputs):
        model = _FakeModel(inputs=inputs, outputs=outputs)
        created_models.append(model)
        return model

    fake_keras = type(
        "_FakeKeras",
        (),
        {
            "layers": _Layers,
            "Model": staticmethod(_model_ctor),
            "saving": _Saving,
            "callbacks": _Callbacks,
            "optimizers": _Optimizers,
            "losses": _Losses,
            "metrics": _Metrics,
            "ops": _Ops,
        },
    )()
    return fake_keras, {
        "loaded_paths": loaded_paths,
        "tensorboard_log_dirs": tensorboard_log_dirs,
        "checkpoint_configs": checkpoint_configs,
        "created_models": created_models,
        "registered_objects": registered_objects,
    }


class ModuleImportAndCliTest(unittest.TestCase):
    def test_module_runs_cleanly_from_repo_root_without_ml(self):
        repo_root = Path(__file__).resolve().parent.parent
        for args in ([], ["--help"]):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-m", "agent.agent", *args],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_cli_generate_subcommand_creates_nested_dataset_without_ml(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "nested" / "data" / "discard_data.npy"
            labels_path = Path(tmp_dir) / "nested" / "labels" / "discard_labels.npy"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "agent.agent",
                    "generate",
                    "--agent",
                    "random",
                    "--times",
                    "1",
                    "--seed",
                    "0",
                    "--data-path",
                    str(data_path),
                    "--labels-path",
                    str(labels_path),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(data_path.exists())
            self.assertTrue(labels_path.exists())
            data = np.load(data_path)
            labels = np.load(labels_path)
            self.assertEqual(data.ndim, 3)
            self.assertEqual(data.shape[1:], mahjong_v0.OBSERVATION_SHAPE)
            self.assertEqual(labels.shape, (len(data), mahjong_v0.ACTION_SPACE_SIZE))
            self.assertGreater(len(data), 0)
            masks_path = data_path.with_name("action_masks.npy")
            self.assertTrue(masks_path.exists())
            masks = np.load(masks_path)
            self.assertEqual(masks.shape, (len(data), mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.dtype, np.int8)
            # Every label must be a one-hot legal action under its mask.
            np.testing.assert_array_equal(labels.sum(axis=1), np.ones(len(data), dtype=np.int64))
            chosen = np.argmax(labels, axis=1)
            np.testing.assert_array_equal(masks[np.arange(len(data)), chosen], np.ones(len(data), dtype=np.int8))
            episodes_path = data_path.with_name("discard_episodes.npy")
            self.assertTrue(episodes_path.exists())
            episodes = np.load(episodes_path)
            self.assertEqual(episodes.shape, (len(data),))
            self.assertEqual(episodes.dtype, np.int32)
            self.assertTrue(np.all(episodes >= 0))

    def test_unused_rl_constants_removed(self):
        for name in (
            "SEED",
            "GAMMA",
            "EPSILON",
            "EPSILON_MIN",
            "EPSILON_MAX",
            "EPSILONl_INTERVAL",
            "BATCH_SIZE",
            "MAX_STEPS_PER_EPISODE",
            "MAX_EPISODES",
        ):
            self.assertFalse(hasattr(agent_module, name), f"Unused constant {name} should be removed")


class MakeTrainDataTest(unittest.TestCase):
    def test_handles_zero_discard_episode_and_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "deep" / "dir" / "discard_data.npy"
            labels_path = Path(tmp_dir) / "other" / "dir" / "discard_labels.npy"
            empty_state = {
                "win": True,
                "move_count": 0,
                "discard_input": [],
                "discard_output": [],
                "action_masks": [],
            }
            with mock.patch.object(agent_module, "run_in_agent", return_value=empty_state):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=1)

            output = buffer.getvalue()
            self.assertIn("win_times=1", output)
            self.assertIn("average(win_steps)=0", output)
            self.assertIn("average(none_win_steps)=0", output)
            self.assertIn("len(discard_data)=0", output)

            data = np.load(data_path)
            labels = np.load(labels_path)
            masks = np.load(data_path.with_name("action_masks.npy"))
            episodes = np.load(data_path.with_name("discard_episodes.npy"))
            self.assertEqual(data.shape, (0, *mahjong_v0.OBSERVATION_SHAPE))
            self.assertEqual(labels.shape, (0, mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.shape, (0, mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.dtype, np.int8)
            self.assertEqual(episodes.shape, (0,))
            self.assertEqual(episodes.dtype, np.int32)

    def test_accumulates_mixed_empty_and_non_empty_episodes(self):
        obs_a = np.full(mahjong_v0.OBSERVATION_SHAPE, 1, dtype=np.int8)
        obs_b = np.full(mahjong_v0.OBSERVATION_SHAPE, 2, dtype=np.int8)
        lbl_a = np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[3]
        lbl_b = np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[mahjong_v0.PONG_ACTION]
        mask_a = np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[3]
        mask_b = (
            np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[mahjong_v0.PASS_ACTION]
            + np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[mahjong_v0.PONG_ACTION]
        )
        episodes = [
            {"win": True, "move_count": 0, "discard_input": [], "discard_output": [], "action_masks": []},
            {
                "win": False,
                "move_count": 2,
                "discard_input": [obs_a, obs_b],
                "discard_output": [lbl_a, lbl_b],
                "action_masks": [mask_a, mask_b],
            },
            {"win": True, "move_count": 0, "discard_input": [], "discard_output": [], "action_masks": []},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "out" / "data.npy"
            labels_path = Path(tmp_dir) / "out" / "labels.npy"
            with mock.patch.object(agent_module, "run_in_agent", side_effect=episodes):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=3)

            output = buffer.getvalue()
            self.assertIn("win_times=2", output)
            self.assertIn("average(win_steps)=0", output)
            self.assertIn("average(none_win_steps)=2.0", output)
            self.assertIn("len(discard_data)=2", output)

            data = np.load(data_path)
            labels = np.load(labels_path)
            masks = np.load(data_path.with_name("action_masks.npy"))
            episodes = np.load(data_path.with_name("discard_episodes.npy"))
            self.assertEqual(data.shape, (2, *mahjong_v0.OBSERVATION_SHAPE))
            self.assertEqual(labels.shape, (2, mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.shape, (2, mahjong_v0.ACTION_SPACE_SIZE))
            np.testing.assert_array_equal(data[0], obs_a)
            np.testing.assert_array_equal(data[1], obs_b)
            np.testing.assert_array_equal(labels[0], lbl_a)
            np.testing.assert_array_equal(labels[1], lbl_b)
            np.testing.assert_array_equal(masks[0], mask_a)
            np.testing.assert_array_equal(masks[1], mask_b)
            np.testing.assert_array_equal(episodes, np.array([1, 1], dtype=np.int32))
            self.assertEqual(episodes.dtype, np.int32)

    def test_assigns_distinct_episode_ids_and_supports_custom_episodes_and_masks_path(self):
        obs = np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)
        lbl = np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[0]
        msk = lbl.copy()
        episodes_data = [
            {"win": False, "move_count": 2, "discard_input": [obs, obs], "discard_output": [lbl, lbl], "action_masks": [msk, msk]},
            {"win": True, "move_count": 1, "discard_input": [obs], "discard_output": [lbl], "action_masks": [msk]},
            {"win": False, "move_count": 3, "discard_input": [obs, obs, obs], "discard_output": [lbl, lbl, lbl], "action_masks": [msk, msk, msk]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "d" / "data.npy"
            labels_path = Path(tmp_dir) / "l" / "labels.npy"
            episodes_path = Path(tmp_dir) / "e" / "nested" / "ep.npy"
            masks_path = Path(tmp_dir) / "m" / "nested" / "masks.npy"
            with mock.patch.object(agent_module, "run_in_agent", side_effect=episodes_data):
                with contextlib.redirect_stdout(io.StringIO()):
                    make_train_data(
                        RandomAgent(),
                        data_path=data_path,
                        labels_path=labels_path,
                        episodes_path=episodes_path,
                        masks_path=masks_path,
                        times=3,
                    )
            loaded_eps = np.load(episodes_path)
            loaded_masks = np.load(masks_path)
            self.assertEqual(loaded_eps.dtype, np.int32)
            np.testing.assert_array_equal(loaded_eps, np.array([0, 0, 1, 2, 2, 2], dtype=np.int32))
            self.assertEqual(loaded_masks.shape, (6, mahjong_v0.ACTION_SPACE_SIZE))

    def test_run_in_agent_records_both_discard_and_call_offer_steps(self):
        from agent import ShantenAgent, run_in_agent

        saw_call_offer = False
        saw_discard = False
        for seed in range(15):
            state = run_in_agent(ShantenAgent(), seed=seed)
            masks = np.asarray(state["action_masks"], dtype=np.int8)
            labels = np.asarray(state["discard_output"], dtype=np.int8)
            inputs = np.asarray(state["discard_input"], dtype=np.int8)
            self.assertEqual(len(inputs), len(labels))
            self.assertEqual(len(inputs), len(masks))
            self.assertEqual(inputs.shape[1:], mahjong_v0.OBSERVATION_SHAPE)
            self.assertEqual(labels.shape[1:], (mahjong_v0.ACTION_SPACE_SIZE,))
            self.assertEqual(masks.shape[1:], (mahjong_v0.ACTION_SPACE_SIZE,))
            np.testing.assert_array_equal(labels.sum(axis=1), np.ones(len(labels), dtype=np.int64))
            chosen = np.argmax(labels, axis=1)
            np.testing.assert_array_equal(masks[np.arange(len(labels)), chosen], np.ones(len(labels), dtype=np.int8))
            if np.any(chosen < mahjong_v0.NUM_TILE_ACTIONS):
                saw_discard = True
            if np.any(chosen >= mahjong_v0.NUM_TILE_ACTIONS):
                saw_call_offer = True
            if saw_discard and saw_call_offer:
                break
        self.assertTrue(saw_discard, "Expected discard decisions in collected 39-action steps")
        self.assertTrue(saw_call_offer, "Expected call/pass decisions in collected 39-action steps")

    def test_seed_progresses_per_episode_and_none_seed_passes_none(self):
        def _episode(win: bool, move_count: int) -> dict:
            return {"win": win, "move_count": move_count, "discard_input": [], "discard_output": [], "action_masks": []}

        states = [_episode(True, 1), _episode(False, 3), _episode(True, 7)]
        recorded_seeds: list[int | None] = []

        def _fake_run(_agent, render_mode=None, seed=None):
            recorded_seeds.append(seed)
            return states[len(recorded_seeds) - 1]

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "out" / "data.npy"
            labels_path = Path(tmp_dir) / "out" / "labels.npy"
            with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_run):
                with contextlib.redirect_stdout(io.StringIO()):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=3, seed=5)
            self.assertEqual(recorded_seeds, [5, 6, 7])

            recorded_seeds.clear()
            with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_run):
                with contextlib.redirect_stdout(io.StringIO()):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=2)
            self.assertEqual(recorded_seeds, [None, None])

    def test_zero_times_saves_empty_datasets_without_running_episodes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "out" / "data.npy"
            labels_path = Path(tmp_dir) / "out" / "labels.npy"
            buffer = io.StringIO()
            with mock.patch.object(agent_module, "run_in_agent", side_effect=AssertionError("episodes must not run")):
                with contextlib.redirect_stdout(buffer):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=0)

            output = buffer.getvalue()
            self.assertIn("win_times=0", output)
            self.assertIn("average(win_steps)=0", output)
            self.assertIn("average(none_win_steps)=0", output)
            self.assertIn("len(discard_data)=0", output)

            data = np.load(data_path)
            labels = np.load(labels_path)
            masks = np.load(data_path.with_name("action_masks.npy"))
            episodes = np.load(data_path.with_name("discard_episodes.npy"))
            self.assertEqual(data.shape, (0, *mahjong_v0.OBSERVATION_SHAPE))
            self.assertEqual(labels.shape, (0, mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.shape, (0, mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(episodes.shape, (0,))
            self.assertEqual(episodes.dtype, np.int32)

    def test_raises_on_length_mismatch_before_saving_anything(self):
        bad_state = {
            "win": False,
            "move_count": 1,
            "discard_input": [np.zeros(mahjong_v0.OBSERVATION_SHAPE, dtype=np.int8)],
            "discard_output": [],
            "action_masks": [],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "out" / "data.npy"
            labels_path = Path(tmp_dir) / "out" / "labels.npy"
            with mock.patch.object(agent_module, "run_in_agent", return_value=bad_state):
                with self.assertRaises(ValueError):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=1)
            self.assertFalse(data_path.exists())
            self.assertFalse(labels_path.exists())
            self.assertFalse(data_path.with_name("action_masks.npy").exists())
            self.assertFalse(data_path.with_name("discard_episodes.npy").exists())

    def test_summary_lines_match_run_agent_in_times(self):
        base_states = [
            {"win": True, "move_count": 2},
            {"win": False, "move_count": 4},
            {"win": True, "move_count": 6},
        ]

        def _fake_runner(with_discards):
            def _fake_run(_agent, render_mode=None, seed=None):
                idx = len(_fake_run.recorded)
                _fake_run.recorded.append(idx)
                state = dict(base_states[idx])
                if with_discards:
                    state["discard_input"] = []
                    state["discard_output"] = []
                    state["action_masks"] = []
                return state

            _fake_run.recorded = []
            return _fake_run

        eval_buffer = io.StringIO()
        with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_runner(False)):
            with contextlib.redirect_stdout(eval_buffer):
                run_agent_in_times(RandomAgent(), times=3, seed=0)

        make_buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = Path(tmp_dir) / "data.npy"
            labels_path = Path(tmp_dir) / "labels.npy"
            with mock.patch.object(agent_module, "run_in_agent", side_effect=_fake_runner(True)):
                with contextlib.redirect_stdout(make_buffer):
                    make_train_data(RandomAgent(), data_path=data_path, labels_path=labels_path, times=3, seed=0)

        eval_lines = eval_buffer.getvalue().splitlines()
        make_lines = make_buffer.getvalue().splitlines()
        self.assertEqual(make_lines[: len(eval_lines)], eval_lines)
        self.assertEqual(len(eval_lines), 3)


class SplitDataTest(unittest.TestCase):
    def test_shuffles_deterministically_before_splitting_into_disjoint_partitions(self):
        n = 50
        data = np.arange(n, dtype=np.int32).reshape(n, 1, 1)
        labels = np.arange(n, dtype=np.int32).reshape(n, 1) * 10

        with mock.patch.object(agent_module, "_require_ml", return_value=(None, FakeDataset)):
            train_a, val_a, test_a = split_data(data, labels, test_rate=0.2, validation_rate=0.1, seed=7)
            train_b, val_b, test_b = split_data(data, labels, test_rate=0.2, validation_rate=0.1, seed=7)
            train_c, val_c, test_c = split_data(data, labels, test_rate=0.2, validation_rate=0.1, seed=99)

        self.assertEqual(len(train_a.data), 35)
        self.assertEqual(len(val_a.data), 5)
        self.assertEqual(len(test_a.data), 10)

        # Deterministic with identical seed.
        np.testing.assert_array_equal(train_a.data, train_b.data)
        np.testing.assert_array_equal(val_a.data, val_b.data)
        np.testing.assert_array_equal(test_a.data, test_b.data)

        # Different seed produces a different partition.
        self.assertFalse(np.array_equal(train_a.data, train_c.data))

        # Not sequential unshuffled slicing.
        all_ids = np.concatenate([train_a.data[:, 0, 0], val_a.data[:, 0, 0], test_a.data[:, 0, 0]])
        self.assertFalse(np.array_equal(all_ids, np.arange(n)))

        # Disjoint union with preserved (data, label) pairing.
        self.assertEqual(set(all_ids.tolist()), set(range(n)))
        self.assertEqual(len(all_ids), n)
        for ds in (train_a, val_a, test_a):
            np.testing.assert_array_equal(ds.labels[:, 0], ds.data[:, 0, 0] * 10)

    def test_handles_empty_dataset_and_validates_inputs(self):
        empty_x = np.empty((0, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
        empty_y = np.empty((0, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
        with mock.patch.object(agent_module, "_require_ml", return_value=(None, FakeDataset)):
            train_ds, val_ds, test_ds = split_data(empty_x, empty_y, seed=0)
            self.assertEqual(len(train_ds.data), 0)
            self.assertEqual(len(val_ds.data), 0)
            self.assertEqual(len(test_ds.data), 0)

            with self.assertRaises(ValueError):
                split_data(np.zeros((3, 2)), np.zeros((2, 2)))
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=0.7, validation_rate=0.5)
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=-0.1, validation_rate=0.1)
            with self.assertRaises(ValueError):
                split_data(np.zeros((10, 2)), np.zeros((10, 2)), test_rate=float("nan"), validation_rate=0.1)

    def test_episode_grouped_split_has_zero_overlap_and_is_deterministic(self):
        # 10 episodes with non-contiguous unsorted IDs and varying lengths.
        ep_ids_pattern = [42, 7, 100, 3, 55, 19, 88, 12, 64, 21]
        episode_ids = np.array(
            [ep for idx, ep in enumerate(ep_ids_pattern) for _ in range(3 + (idx % 4))],
            dtype=np.int32,
        )
        n = len(episode_ids)
        data = np.arange(n, dtype=np.int32).reshape(n, 1, 1)
        labels = episode_ids.reshape(n, 1)

        with mock.patch.object(agent_module, "_require_ml", return_value=(None, FakeDataset)):
            train_a, val_a, test_a = split_data(
                data, labels, test_rate=0.2, validation_rate=0.1, seed=11, episode_ids=episode_ids
            )
            train_b, val_b, test_b = split_data(
                data, labels, test_rate=0.2, validation_rate=0.1, seed=11, episode_ids=episode_ids
            )
            train_c, val_c, test_c = split_data(
                data, labels, test_rate=0.2, validation_rate=0.1, seed=99, episode_ids=episode_ids
            )

        # Deterministic with identical seed.
        np.testing.assert_array_equal(train_a.data, train_b.data)
        np.testing.assert_array_equal(val_a.data, val_b.data)
        np.testing.assert_array_equal(test_a.data, test_b.data)

        # Different seed changes the partition.
        self.assertFalse(np.array_equal(train_a.data, train_c.data))

        train_eps = set(train_a.labels[:, 0].tolist())
        val_eps = set(val_a.labels[:, 0].tolist())
        test_eps = set(test_a.labels[:, 0].tolist())

        # Exact episode counts: 10 * 0.2 = 2 test, 10 * 0.1 = 1 val, 7 train.
        self.assertEqual(len(test_eps), 2)
        self.assertEqual(len(val_eps), 1)
        self.assertEqual(len(train_eps), 7)

        # Zero episode overlap across all three splits.
        self.assertEqual(train_eps & val_eps, set())
        self.assertEqual(train_eps & test_eps, set())
        self.assertEqual(val_eps & test_eps, set())
        self.assertEqual(train_eps | val_eps | test_eps, set(ep_ids_pattern))

        # Every sample index appears exactly once and keeps (data, label) pairing.
        all_ids = np.concatenate([train_a.data[:, 0, 0], val_a.data[:, 0, 0], test_a.data[:, 0, 0]])
        self.assertEqual(sorted(all_ids.tolist()), list(range(n)))
        for ds in (train_a, val_a, test_a):
            np.testing.assert_array_equal(ds.labels[:, 0], episode_ids[ds.data[:, 0, 0]])

    def test_episode_grouped_split_handles_small_episode_counts_and_zero_rates(self):
        # 1 episode: all samples stay in train.
        ep1 = np.array([0, 0, 0, 0], dtype=np.int32)
        tr, va, te = agent_module.split_indices(len(ep1), test_rate=0.2, validation_rate=0.1, seed=0, episode_ids=ep1)
        self.assertEqual(sorted(tr.tolist()), [0, 1, 2, 3])
        self.assertEqual(len(va), 0)
        self.assertEqual(len(te), 0)

        # 2 episodes with positive test & val rates: 1 train, 1 test, 0 val.
        ep2 = np.array([0, 0, 1, 1, 1], dtype=np.int32)
        tr, va, te = agent_module.split_indices(len(ep2), test_rate=0.2, validation_rate=0.1, seed=0, episode_ids=ep2)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(te), 0)
        self.assertEqual(len(va), 0)
        self.assertEqual(set(ep2[tr].tolist()) & set(ep2[te].tolist()), set())

        # 2 episodes with test_rate=0, validation_rate=0.1: 1 train, 1 val, 0 test.
        tr, va, te = agent_module.split_indices(len(ep2), test_rate=0.0, validation_rate=0.1, seed=0, episode_ids=ep2)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertEqual(len(te), 0)
        self.assertEqual(set(ep2[tr].tolist()) & set(ep2[va].tolist()), set())

        # 3 episodes with test_rate=0.2, validation_rate=0.1: 1 episode in each split.
        ep3 = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        tr, va, te = agent_module.split_indices(len(ep3), test_rate=0.2, validation_rate=0.1, seed=0, episode_ids=ep3)
        self.assertEqual(len(set(ep3[tr].tolist())), 1)
        self.assertEqual(len(set(ep3[va].tolist())), 1)
        self.assertEqual(len(set(ep3[te].tolist())), 1)

        # Zero rates keep all episodes in train.
        ep10 = np.repeat(np.arange(10, dtype=np.int32), 2)
        tr, va, te = agent_module.split_indices(len(ep10), test_rate=0.0, validation_rate=0.0, seed=0, episode_ids=ep10)
        self.assertEqual(len(tr), len(ep10))
        self.assertEqual(len(va), 0)
        self.assertEqual(len(te), 0)

        # Empty dataset with empty episode_ids.
        tr, va, te = agent_module.split_indices(0, test_rate=0.2, validation_rate=0.1, seed=0, episode_ids=np.empty(0, dtype=np.int32))
        self.assertEqual((len(tr), len(va), len(te)), (0, 0, 0))

    def test_episode_grouped_split_validates_episode_ids_shape_and_length(self):
        with self.assertRaises(ValueError):
            agent_module.split_indices(5, episode_ids=np.array([0, 0, 1], dtype=np.int32))
        with self.assertRaises(ValueError):
            agent_module.split_indices(4, episode_ids=np.array([[0, 0], [1, 1]], dtype=np.int32))



class TrainPipelineTest(unittest.TestCase):
    def test_default_batch_size_configurable_paths_and_no_val_test_shuffle(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "inputs" / "data.npy"
            labels_path = root / "inputs" / "labels.npy"
            model_path = root / "checkpoints" / "nested" / "discard.keras"
            log_dir = root / "tb" / "run1"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    metrics_result = train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=model_path,
                        log_dir=log_dir,
                    )

            self.assertEqual(metrics_result, (0.25, 0.75))
            output = buffer.getvalue()
            self.assertIn("loss=0.25", output)
            self.assertIn("accuracy=0.75", output)

            self.assertTrue(log_dir.is_dir())
            self.assertEqual(tracker["tensorboard_log_dirs"], [str(log_dir)])
            self.assertEqual(len(tracker["checkpoint_configs"]), 1)
            self.assertEqual(tracker["checkpoint_configs"][0]["filepath"], str(model_path))
            self.assertEqual(tracker["checkpoint_configs"][0]["monitor"], "val_categorical_accuracy")
            self.assertTrue(tracker["checkpoint_configs"][0]["save_best_only"])
            self.assertTrue(model_path.exists())
            self.assertEqual(tracker["loaded_paths"], [])
            self.assertEqual(len(tracker["created_models"]), 1)

            model = tracker["created_models"][0]
            self.assertEqual(model.saved_paths, [str(model_path)])
            self.assertEqual(len(model.fit_calls), 1)
            fit_call = model.fit_calls[0]
            train_ds = fit_call["train_ds"]
            val_ds = fit_call["validation_data"]
            test_ds = model.evaluated_datasets[0]

            self.assertEqual(train_ds.data.dtype, np.float32)
            self.assertEqual(train_ds.labels.dtype, np.float32)
            self.assertEqual(train_ds.batch_sizes, [32])
            self.assertEqual(val_ds.batch_sizes, [32])
            self.assertEqual(test_ds.batch_sizes, [32])
            self.assertTrue(train_ds.was_shuffled)
            self.assertFalse(val_ds.was_shuffled)
            self.assertFalse(test_ds.was_shuffled)

    def test_fresh_true_creates_new_model_instead_of_loading_existing_checkpoint(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "existing.keras"
            model_path.write_text("stale-old-checkpoint", encoding="utf-8")
            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with contextlib.redirect_stdout(io.StringIO()):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=model_path,
                        log_dir=root / "logs",
                        fresh=True,
                    )

            self.assertEqual(tracker["loaded_paths"], [])
            self.assertEqual(len(tracker["created_models"]), 1)
            self.assertIsNotNone(tracker["created_models"][0].outputs)

    def test_cli_train_passes_fresh_and_split_rates(self):
        with mock.patch.object(agent_module, "train") as mock_train:
            rc = agent_module.main(
                [
                    "train",
                    "--fresh",
                    "--epochs",
                    "5",
                    "--batch-size",
                    "64",
                    "--test-rate",
                    "0.15",
                    "--validation-rate",
                    "0.15",
                ]
            )
        self.assertEqual(rc, 0)
        mock_train.assert_called_once()
        kwargs = mock_train.call_args.kwargs
        self.assertTrue(kwargs["fresh"])
        self.assertEqual(kwargs["epochs"], 5)
        self.assertEqual(kwargs["batch_size"], 64)
        self.assertAlmostEqual(kwargs["test_rate"], 0.15)
        self.assertAlmostEqual(kwargs["validation_rate"], 0.15)
        self.assertIsNone(kwargs["episodes_path"])

    def test_train_groups_splits_by_episode_when_episodes_file_present(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            episodes_path = root / "discard_episodes.npy"
            model_path = root / "discard.keras"

            # 10 episodes, 3 samples each; encode episode ID in observation[0, 0].
            episode_ids = np.repeat(np.arange(10, dtype=np.int32), 3)
            data = np.zeros((30, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            data[:, 0, 0] = episode_ids
            labels = np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[:30]
            masks = np.ones((30, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            np.save(data_path, data)
            np.save(labels_path, labels)
            np.save(root / "action_masks.npy", masks)
            np.save(episodes_path, episode_ids)

            stderr_buf = io.StringIO()
            with (
                mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_buf),
            ):
                train(
                    data_path=data_path,
                    labels_path=labels_path,
                    model_path=model_path,
                    log_dir=root / "logs",
                    seed=7,
                    test_rate=0.2,
                    validation_rate=0.1,
                    fresh=True,
                )

            self.assertEqual(stderr_buf.getvalue(), "")
            model = tracker["created_models"][0]
            fit_call = model.fit_calls[0]
            train_eps = set(fit_call["train_ds"].data[:, 0, 0].astype(int).tolist())
            val_eps = set(fit_call["validation_data"].data[:, 0, 0].astype(int).tolist())
            test_eps = set(model.evaluated_datasets[0].data[:, 0, 0].astype(int).tolist())
            self.assertEqual(len(train_eps), 7)
            self.assertEqual(len(val_eps), 1)
            self.assertEqual(len(test_eps), 2)
            self.assertEqual(train_eps & val_eps, set())
            self.assertEqual(train_eps & test_eps, set())
            self.assertEqual(val_eps & test_eps, set())

    def test_train_warns_and_falls_back_on_legacy_dataset_without_episodes_file(self):
        fake_keras, _tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])

            stderr_buf = io.StringIO()
            with (
                mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_buf),
            ):
                train(
                    data_path=data_path,
                    labels_path=labels_path,
                    model_path=root / "discard.keras",
                    log_dir=root / "logs",
                    fresh=True,
                )

            warning = stderr_buf.getvalue().lower()
            self.assertIn("warning", warning)
            self.assertIn("episode", warning)

    def test_train_rejects_missing_explicit_episodes_path_and_mismatched_length(self):
        fake_keras, _tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            np.save(data_path, np.zeros((10, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:10])

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with self.assertRaises(FileNotFoundError):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        episodes_path=root / "missing_episodes.npy",
                        model_path=root / "discard.keras",
                        log_dir=root / "logs",
                        fresh=True,
                    )

                bad_eps = root / "discard_episodes.npy"
                np.save(bad_eps, np.arange(5, dtype=np.int32))
                with self.assertRaises(ValueError):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=root / "discard.keras",
                        log_dir=root / "logs",
                        fresh=True,
                    )

    def test_cli_generate_and_train_forward_episodes_path(self):
        with mock.patch.object(agent_module, "make_train_data") as mock_gen:
            rc = agent_module.main(["generate", "--episodes-path", "custom/ep.npy"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_gen.call_args.kwargs["episodes_path"], Path("custom/ep.npy"))

        with mock.patch.object(agent_module, "train") as mock_train:
            rc = agent_module.main(["train", "--episodes-path", "custom/ep.npy"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_train.call_args.kwargs["episodes_path"], Path("custom/ep.npy"))

    def test_rejects_invalid_batch_size_or_empty_dataset(self):
        fake_keras, _ = _make_fake_keras()
        with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
            for bad_batch_size in (None, 0, -8, False):
                with self.subTest(batch_size=bad_batch_size):
                    with self.assertRaises(ValueError):
                        train("missing_x.npy", "missing_y.npy", batch_size=bad_batch_size)

            with tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                with self.assertRaises(ValueError):
                    train(root / "missing_x.npy", root / "missing_y.npy")

    def test_resume_loads_last_checkpoint_preserves_optimizer_and_restores_state(self):
        import json

        class _StatefulCallback:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.best = kwargs.get("initial_value_threshold")
                self.wait = 0
                self.best_epoch = 0

            def on_train_begin(self, logs=None):
                # Mirror Keras EarlyStopping / ReduceLROnPlateau reset behavior.
                self.best = None
                self.wait = 0
                self.best_epoch = 0

            def on_epoch_end(self, epoch, logs=None):
                val = (logs or {}).get("val_categorical_accuracy")
                if self.best is None or (val is not None and val > self.best):
                    self.best = val
                    self.wait = 0
                    self.best_epoch = epoch
                else:
                    self.wait += 1

        class _CheckpointCallback:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.best = kwargs.get("initial_value_threshold")

            def on_train_begin(self, logs=None):
                pass

            def on_epoch_end(self, epoch, logs=None):
                val = (logs or {}).get("val_categorical_accuracy")
                if self.best is None or (val is not None and val > self.best):
                    self.best = val
                    Path(self.kwargs["filepath"]).write_text(f"best-epoch-{epoch}", encoding="utf-8")

        class _BaseCallback:
            def __init__(self):
                self.model = None

            def set_model(self, model):
                self.model = model

        class _ResumableFakeModel:
            def __init__(self, input_shape=_UNSET_INPUT_SHAPE):
                self.input_shape = (
                    (None, *mahjong_v0.OBSERVATION_SHAPE) if input_shape is _UNSET_INPUT_SHAPE else input_shape
                )
                self.optimizer = type("_Opt", (), {"learning_rate": 0.0001})()
                self.compiled = None
                self.fit_calls: list[dict] = []
                self.saved_paths: list[str] = []
                self.evaluated_datasets: list[FakeDataset] = []
                self.observed_on_train_begin: dict = {}

            def compile(self, **kwargs):
                self.compiled = kwargs

            def fit(self, train_ds, epochs=1, validation_data=None, callbacks=None, initial_epoch=0):
                cb_list = list(callbacks or [])
                self.fit_calls.append(
                    {
                        "epochs": epochs,
                        "initial_epoch": initial_epoch,
                        "callbacks": cb_list,
                    }
                )
                for cb in cb_list:
                    if hasattr(cb, "set_model"):
                        cb.set_model(self)
                for cb in cb_list:
                    if hasattr(cb, "on_train_begin"):
                        cb.on_train_begin({})
                es_cb = next(cb for cb in cb_list if isinstance(cb, _StatefulCallback) and cb.kwargs.get("patience") == 10)
                rlr_cb = next(cb for cb in cb_list if isinstance(cb, _StatefulCallback) and cb.kwargs.get("patience") == 5)
                self.observed_on_train_begin = {
                    "es_best": es_cb.best,
                    "es_wait": es_cb.wait,
                    "es_best_epoch": es_cb.best_epoch,
                    "rlr_best": rlr_cb.best,
                    "rlr_wait": rlr_cb.wait,
                }
                # Simulate one epoch (epoch index = initial_epoch) with val_acc worse than 0.68.
                logs = {"val_categorical_accuracy": 0.60}
                for cb in cb_list:
                    if hasattr(cb, "on_epoch_end"):
                        cb.on_epoch_end(initial_epoch, logs)

            def save(self, path):
                Path(path).write_text("saved-weights", encoding="utf-8")
                self.saved_paths.append(str(path))

            def evaluate(self, test_ds):
                self.evaluated_datasets.append(test_ds)
                return (0.2, 0.8)

        loaded_paths: list[str] = []
        created_models: list[_ResumableFakeModel] = []
        checkpoint_cbs: list[_CheckpointCallback] = []

        class _Saving:
            @staticmethod
            def load_model(path):
                loaded_paths.append(str(path))
                m = _ResumableFakeModel()
                created_models.append(m)
                return m

        class _Callbacks:
            Callback = _BaseCallback

            @staticmethod
            def TensorBoard(log_dir):
                return ("TensorBoard", str(log_dir))

            @staticmethod
            def EarlyStopping(**kwargs):
                return _StatefulCallback(**kwargs)

            @staticmethod
            def ReduceLROnPlateau(**kwargs):
                return _StatefulCallback(**kwargs)

            @staticmethod
            def ModelCheckpoint(**kwargs):
                cb = _CheckpointCallback(**kwargs)
                checkpoint_cbs.append(cb)
                return cb

        fake_keras = type(
            "_FakeKeras",
            (),
            {
                "saving": _Saving,
                "callbacks": _Callbacks,
                "optimizers": type("_OptMod", (), {"Adam": staticmethod(lambda **kw: ("Adam", kw))}),
                "losses": type("_LossMod", (), {"CategoricalCrossentropy": staticmethod(lambda: "cc")}),
                "metrics": type("_MetMod", (), {"CategoricalAccuracy": staticmethod(lambda: "ca")}),
            },
        )()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "discard_model.keras"
            last_ckpt_path = root / "last_checkpoint.keras"
            state_path = root / "training_state.json"

            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])
            model_path.write_text("prior-best-0.68", encoding="utf-8")
            last_ckpt_path.write_text("prior-epoch-12", encoding="utf-8")
            state_path.write_text(
                json.dumps(
                    {
                        "completed_epoch": 12,
                        "best_val_categorical_accuracy": 0.68,
                        "best_epoch": 9,
                        "early_stopping_wait": 3,
                        "reduce_lr_wait": 1,
                        "learning_rate": 0.0001,
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with contextlib.redirect_stdout(io.StringIO()):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        lr=0.001,
                        epochs=20,
                        model_path=model_path,
                        log_dir=root / "logs",
                        fresh=False,
                    )

            # Loaded last_checkpoint.keras first (and best discard_model.keras for evaluation).
            self.assertEqual(loaded_paths[0], str(last_ckpt_path))
            resumed_model = created_models[0]
            self.assertIsNone(resumed_model.compiled)
            self.assertEqual(resumed_model.fit_calls[0]["initial_epoch"], 12)
            self.assertEqual(resumed_model.fit_calls[0]["epochs"], 20)
            self.assertEqual(checkpoint_cbs[0].kwargs.get("initial_value_threshold"), 0.68)
            self.assertEqual(
                resumed_model.observed_on_train_begin,
                {
                    "es_best": 0.68,
                    "es_wait": 3,
                    "es_best_epoch": 9,
                    "rlr_best": 0.68,
                    "rlr_wait": 1,
                },
            )
            # Prior best model must NOT be overwritten when resumed epoch (0.60) < 0.68.
            self.assertEqual(model_path.read_text(encoding="utf-8"), "prior-best-0.68")
            # Last checkpoint and training_state.json must be updated to epoch 13.
            self.assertEqual(last_ckpt_path.read_text(encoding="utf-8"), "saved-weights")
            new_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(new_state["completed_epoch"], 13)
            self.assertAlmostEqual(new_state["best_val_categorical_accuracy"], 0.68)
            self.assertEqual(new_state["best_epoch"], 9)
            self.assertEqual(new_state["early_stopping_wait"], 4)
            self.assertEqual(new_state["reduce_lr_wait"], 2)

    def test_fresh_run_clears_stale_training_state_and_last_checkpoint(self):
        import json

        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "discard_model.keras"
            last_ckpt_path = root / "last_checkpoint.keras"
            state_path = root / "training_state.json"

            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])
            last_ckpt_path.write_text("stale-last", encoding="utf-8")
            state_path.write_text(json.dumps({"completed_epoch": 15}), encoding="utf-8")

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with contextlib.redirect_stdout(io.StringIO()):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        epochs=5,
                        model_path=model_path,
                        log_dir=root / "logs",
                        fresh=True,
                    )

            self.assertFalse(state_path.exists())
            self.assertFalse(last_ckpt_path.exists())
            self.assertEqual(len(tracker["created_models"]), 1)
            self.assertIsNotNone(tracker["created_models"][0].compiled)

    def test_resume_skips_fit_when_completed_epoch_already_reached_target(self):
        import json

        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "discard_model.keras"
            last_ckpt_path = root / "last_checkpoint.keras"
            state_path = root / "training_state.json"

            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[:20])
            np.save(root / "action_masks.npy", np.ones((20, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8))
            last_ckpt_path.write_text("done-ckpt", encoding="utf-8")
            state_path.write_text(json.dumps({"completed_epoch": 10}), encoding="utf-8")

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        epochs=10,
                        model_path=model_path,
                        log_dir=root / "logs",
                        fresh=False,
                    )

            self.assertEqual(len(tracker["created_models"][0].fit_calls), 0)
            self.assertEqual(len(tracker["created_models"][0].evaluated_datasets), 1)
            self.assertIn("10/10", buf.getvalue())


class NoValidationSplitTest(unittest.TestCase):
    """validation_size == 0 (rate 0 or dataset too small) must skip val-dependent callbacks."""

    def _assert_no_validation_fit(self, model, model_path):
        self.assertEqual(len(model.fit_calls), 1)
        fit_call = model.fit_calls[0]
        self.assertIsNone(fit_call["validation_data"])
        kinds = [cb[0] if isinstance(cb, tuple) else type(cb).__name__ for cb in fit_call["callbacks"]]
        self.assertEqual(len(fit_call["callbacks"]), 2)
        self.assertEqual(kinds[0], "TensorBoard")
        for forbidden in ("ModelCheckpoint", "EarlyStopping", "ReduceLROnPlateau"):
            self.assertNotIn(forbidden, kinds)
        state_cb = fit_call["callbacks"][1]
        self.assertTrue(hasattr(state_cb, "improved_this_run"))
        # model_target saved exactly once after fit (ModelCheckpoint is not attached).
        self.assertEqual(model.saved_paths, [str(model_path)])
        self.assertEqual(Path(model_path).read_text(encoding="utf-8"), "fake-model")
        self.assertEqual(len(model.evaluated_datasets), 1)

    def test_zero_validation_rate_skips_val_callbacks_and_saves_once(self):
        for fresh in (True, False):
            with self.subTest(fresh=fresh):
                fake_keras, tracker = _make_fake_keras()
                with tempfile.TemporaryDirectory() as tmp_dir:
                    root = Path(tmp_dir)
                    data_path = root / "data.npy"
                    labels_path = root / "labels.npy"
                    model_path = root / "discard_model.keras"
                    last_ckpt_path = root / "last_checkpoint.keras"
                    np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
                    np.save(labels_path, np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[:20])
                    np.save(root / "action_masks.npy", np.ones((20, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8))
                    if not fresh:
                        model_path.write_text("prior-best", encoding="utf-8")
                        last_ckpt_path.write_text("prior-last", encoding="utf-8")

                    with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                        with contextlib.redirect_stdout(io.StringIO()):
                            train(
                                data_path=data_path,
                                labels_path=labels_path,
                                epochs=2,
                                model_path=model_path,
                                log_dir=root / "logs",
                                validation_rate=0.0,
                                fresh=fresh,
                            )

                    self.assertEqual(tracker["checkpoint_configs"], [])
                    model = tracker["created_models"][-1]
                    self._assert_no_validation_fit(model, model_path)
                    # Evaluation must use the in-memory discard_model, never a reload of model_target.
                    expected_loads = [] if fresh else [str(last_ckpt_path)]
                    self.assertEqual(tracker["loaded_paths"], expected_loads)

    def test_small_dataset_with_zero_validation_samples_behaves_like_zero_rate(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "discard_model.keras"
            np.save(data_path, np.zeros((5, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:5])

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with contextlib.redirect_stdout(io.StringIO()):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        epochs=2,
                        model_path=model_path,
                        log_dir=root / "logs",
                        validation_rate=0.1,
                        fresh=True,
                    )

            self.assertEqual(tracker["checkpoint_configs"], [])
            self._assert_no_validation_fit(tracker["created_models"][-1], model_path)

    def test_two_episodes_with_empty_grouped_val_split_skips_val_callbacks(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            episodes_path = root / "discard_episodes.npy"
            model_path = root / "discard_model.keras"
            # 20 samples across only 2 episodes: int(20 * 0.1) == 2, but grouped val split has 0 episodes.
            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])
            np.save(episodes_path, np.repeat(np.array([0, 1], dtype=np.int32), 10))

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with contextlib.redirect_stdout(io.StringIO()):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=model_path,
                        log_dir=root / "logs",
                        validation_rate=0.1,
                        test_rate=0.2,
                        fresh=True,
                    )

            self.assertEqual(tracker["checkpoint_configs"], [])
            self._assert_no_validation_fit(tracker["created_models"][-1], model_path)


class TrainCheckpointSavePolicyTest(unittest.TestCase):
    """With a non-empty validation split, ModelCheckpoint owns model_target saves."""

    class _PolicyModel:
        def __init__(self):
            self.input_shape = (None, *mahjong_v0.OBSERVATION_SHAPE)
            self.optimizer = type("_Opt", (), {"learning_rate": 0.0001})()
            self.compiled = None
            self.fit_calls: list[dict] = []
            self.saved_paths: list[str] = []
            self.evaluated_datasets: list = []

        def compile(self, **kwargs):
            self.compiled = kwargs

        def fit(self, train_ds, epochs=1, validation_data=None, callbacks=None, initial_epoch=0):
            cb_list = list(callbacks or [])
            self.fit_calls.append({"initial_epoch": initial_epoch, "validation_data": validation_data})
            for cb in cb_list:
                if hasattr(cb, "set_model"):
                    cb.set_model(self)
            for cb in cb_list:
                if hasattr(cb, "on_train_begin"):
                    cb.on_train_begin({})
            # Simulate one epoch improving on everything (val_acc=0.9).
            for cb in cb_list:
                if hasattr(cb, "on_epoch_end"):
                    cb.on_epoch_end(initial_epoch, {"val_categorical_accuracy": 0.9})

        def save(self, path):
            Path(path).write_text("saved-weights", encoding="utf-8")
            self.saved_paths.append(str(path))

        def evaluate(self, test_ds):
            self.evaluated_datasets.append(test_ds)
            return (0.2, 0.8)

    class _CheckpointCB:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.best = kwargs.get("initial_value_threshold")

        def on_epoch_end(self, epoch, logs=None):
            val = (logs or {}).get("val_categorical_accuracy")
            if self.best is None or (val is not None and val > self.best):
                self.best = val
                Path(self.kwargs["filepath"]).write_text(f"best-{epoch}", encoding="utf-8")

    class _StatefulCB:
        def __init__(self, **kwargs):
            self.best = kwargs.get("initial_value_threshold")
            self.wait = 0
            self.best_epoch = 0

    def _run(self, fresh):
        import json

        model = self._PolicyModel()
        loaded: list[str] = []

        def _load(path):
            loaded.append(str(path))
            return model

        class _Saving:
            load_model = staticmethod(_load)

        class _Callbacks:
            TensorBoard = staticmethod(lambda log_dir: ("TensorBoard", str(log_dir)))
            EarlyStopping = staticmethod(lambda **kw: TrainCheckpointSavePolicyTest._StatefulCB(**kw))
            ReduceLROnPlateau = staticmethod(lambda **kw: TrainCheckpointSavePolicyTest._StatefulCB(**kw))
            ModelCheckpoint = staticmethod(lambda **kw: TrainCheckpointSavePolicyTest._CheckpointCB(**kw))

        fake_keras = type(
            "_FakeKeras",
            (),
            {
                "saving": _Saving,
                "callbacks": _Callbacks,
                "optimizers": type("_OptMod", (), {"Adam": staticmethod(lambda **kw: ("Adam", kw))}),
                "losses": type("_LossMod", (), {"CategoricalCrossentropy": staticmethod(lambda: "cc")}),
                "metrics": type("_MetMod", (), {"CategoricalAccuracy": staticmethod(lambda: "ca")}),
            },
        )()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "data.npy"
            labels_path = root / "labels.npy"
            model_path = root / "discard_model.keras"
            last_ckpt_path = root / "last_checkpoint.keras"
            state_path = root / "training_state.json"
            np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])
            if not fresh:
                model_path.write_text("prior-best", encoding="utf-8")
                last_ckpt_path.write_text("prior-last", encoding="utf-8")
                state_path.write_text(
                    json.dumps({"completed_epoch": 1, "best_val_categorical_accuracy": 0.68}),
                    encoding="utf-8",
                )

            with (
                mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)),
                mock.patch.object(agent_module, "create_discard_model", return_value=model),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(
                    data_path=data_path,
                    labels_path=labels_path,
                    epochs=2,
                    model_path=model_path,
                    log_dir=root / "logs",
                    fresh=fresh,
                )

            self.assertEqual(len(model.fit_calls), 1)
            self.assertIsNotNone(model.fit_calls[0]["validation_data"])
            # ModelCheckpoint wrote the improved weights; train() must not save again.
            self.assertNotIn(str(model_path), model.saved_paths)
            self.assertEqual(model_path.read_text(encoding="utf-8"), f"best-{model.fit_calls[0]['initial_epoch']}")
            # Improved run evaluates the in-memory model and never reloads model_target.
            self.assertEqual(len(model.evaluated_datasets), 1)
            self.assertEqual(loaded, [] if fresh else [str(last_ckpt_path)])

    def test_fresh_run_with_improvement_relies_on_model_checkpoint_save(self):
        self._run(fresh=True)

    def test_resume_run_with_improvement_relies_on_model_checkpoint_save(self):
        self._run(fresh=False)


class ModelInputShapeValidationTest(unittest.TestCase):
    def test_load_model_rejects_legacy_or_invalid_input_shapes(self):
        for bad_shape in [(None, 20, 34), (None, 26), (None, 26, 34, 1), [(None, 26, 34)], None]:
            with self.subTest(input_shape=bad_shape):
                fake_keras, _ = _make_fake_keras(loaded_input_shape=bad_shape)
                with tempfile.TemporaryDirectory() as tmp_dir:
                    ckpt = Path(tmp_dir) / "legacy.keras"
                    ckpt.write_text("legacy-checkpoint", encoding="utf-8")
                    with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                        with self.assertRaises(ValueError) as ctx:
                            load_model(ckpt)
                message = str(ctx.exception)
                self.assertIn(str(ckpt), message)
                self.assertIn("ADR-0002", message)
                self.assertIn(str(mahjong_v0.OBSERVATION_SHAPE), message)
                self.assertIn("26", message)
                self.assertIn("--fresh", message)

    def test_load_model_accepts_current_observation_shape(self):
        fake_keras, _ = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "current.keras"
            ckpt.write_text("current-checkpoint", encoding="utf-8")
            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                model = load_model(ckpt)
        self.assertEqual(model.input_shape, (None, *mahjong_v0.OBSERVATION_SHAPE))

    def test_train_resume_rejects_legacy_checkpoint_before_compile_or_fit(self):
        for source in ("model", "last_checkpoint"):
            with self.subTest(source=source):
                fake_keras, tracker = _make_fake_keras(loaded_input_shape=(None, 20, 34))
                with tempfile.TemporaryDirectory() as tmp_dir:
                    root = Path(tmp_dir)
                    data_path = root / "data.npy"
                    labels_path = root / "labels.npy"
                    model_path = root / "discard_model.keras"
                    last_ckpt_path = root / "last_checkpoint.keras"
                    np.save(data_path, np.zeros((20, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
                    np.save(labels_path, np.eye(mahjong_v0.NUM_TILE_ACTIONS, dtype=np.int8)[:20])
                    model_path.write_text("legacy-model", encoding="utf-8")
                    if source == "last_checkpoint":
                        last_ckpt_path.write_text("legacy-last", encoding="utf-8")

                    with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                        with self.assertRaises(ValueError) as ctx:
                            train(
                                data_path=data_path,
                                labels_path=labels_path,
                                model_path=model_path,
                                log_dir=root / "logs",
                                fresh=False,
                            )

                    expected_source = last_ckpt_path if source == "last_checkpoint" else model_path
                    self.assertIn(str(expected_source), str(ctx.exception))
                    self.assertEqual(tracker["loaded_paths"], [str(expected_source)])
                    loaded = tracker["created_models"][0]
                    self.assertIsNone(loaded.compiled)
                    self.assertEqual(loaded.fit_calls, [])


class DiscardModelArchitectureTest(unittest.TestCase):
    def test_dropout_precedes_output_dense_and_float32_logits(self):
        fake_keras, _ = _make_fake_keras()
        with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
            model = create_discard_model()

        # Walk back from float32 linear logits Activation output to Flatten.
        output_node = model.outputs
        self.assertEqual(output_node.op, "Activation")
        self.assertEqual(output_node.args, ("linear",))
        self.assertEqual(output_node.kwargs.get("dtype"), "float32")

        dense_node = output_node.parents[0]
        self.assertEqual(dense_node.op, "Dense")
        self.assertEqual(dense_node.args, (mahjong_v0.ACTION_SPACE_SIZE,))

        dropout_node = dense_node.parents[0]
        self.assertEqual(dropout_node.op, "Dropout")
        self.assertEqual(dropout_node.args, (0.2,))

        flatten_node = dropout_node.parents[0]
        self.assertEqual(flatten_node.op, "Flatten")

        self.assertEqual(model.inputs.op, "Input")
        self.assertEqual(model.inputs.kwargs["shape"], mahjong_v0.OBSERVATION_SHAPE)

    def test_masked_loss_and_accuracy_ignore_illegal_actions_and_register_serializable(self):
        fake_keras, tracker = _make_fake_keras()
        custom = agent_module._get_masked_custom_objects(fake_keras)
        loss_fn = custom["masked_softmax_crossentropy"]
        acc_fn = custom["categorical_accuracy"]
        self.assertIn(("mahjongai", "masked_softmax_crossentropy"), tracker["registered_objects"])
        self.assertIn(("mahjongai", "categorical_accuracy"), tracker["registered_objects"])

        # Legal actions: {2, 35}. Target: 35. Illegal action 0 has huge logit +50.
        num_actions = mahjong_v0.ACTION_SPACE_SIZE
        logits = np.zeros((2, num_actions), dtype=np.float32)
        logits[0, 0] = 50.0  # illegal huge logit must not affect loss or accuracy
        logits[0, 2] = 1.0
        logits[0, 35] = 3.0  # legal winner & target
        logits[1, 0] = 50.0  # illegal huge logit
        logits[1, 2] = 4.0  # legal wrong prediction
        logits[1, 35] = 1.0  # legal target

        labels = np.zeros((2, num_actions), dtype=np.float32)
        labels[0, 35] = 1.0
        labels[1, 35] = 1.0
        masks = np.zeros((2, num_actions), dtype=np.float32)
        masks[:, [2, 35]] = 1.0
        packed_y = np.concatenate([labels, masks], axis=1)

        losses = loss_fn(packed_y, logits)
        # Exact legal-only softmax CE: -log(e^z_t / (e^z_2 + e^z_35))
        expected_0 = -np.log(np.exp(3.0) / (np.exp(1.0) + np.exp(3.0)))
        expected_1 = -np.log(np.exp(1.0) / (np.exp(4.0) + np.exp(1.0)))
        np.testing.assert_allclose(losses, [expected_0, expected_1], rtol=1e-5, atol=1e-5)

        # Changing illegal logit must not change loss (zero gradient w.r.t. illegal logits).
        logits_perturbed = logits.copy()
        logits_perturbed[:, 0] = -1000.0
        np.testing.assert_allclose(loss_fn(packed_y, logits_perturbed), losses, rtol=1e-6, atol=1e-6)

        accs = acc_fn(packed_y, logits)
        np.testing.assert_array_equal(accs, np.array([1.0, 0.0], dtype=np.float32))

    def test_train_unified_39_action_packs_masks_and_compiles_masked_loss(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            masks_path = root / "action_masks.npy"
            episodes_path = root / "discard_episodes.npy"

            n = 20
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            labels = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            masks = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            for i in range(n):
                if i % 2 == 0:
                    labels[i, i % 10] = 1
                    masks[i, [i % 10, (i + 1) % 10]] = 1
                else:
                    labels[i, mahjong_v0.PONG_ACTION] = 1
                    masks[i, [mahjong_v0.PASS_ACTION, mahjong_v0.PONG_ACTION]] = 1
            np.save(data_path, obs)
            np.save(labels_path, labels)
            np.save(masks_path, masks)
            np.save(episodes_path, np.repeat(np.arange(10, dtype=np.int32), 2))

            with (
                mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(
                    data_path=data_path,
                    labels_path=labels_path,
                    model_path=root / "model.keras",
                    log_dir=root / "logs",
                    fresh=True,
                )

            model = tracker["created_models"][0]
            self.assertEqual(model.output_shape, (None, mahjong_v0.ACTION_SPACE_SIZE))
            fit_ds = model.fit_calls[0]["train_ds"]
            self.assertEqual(fit_ds.labels.shape[1], 2 * mahjong_v0.ACTION_SPACE_SIZE)
            self.assertEqual(model.compiled["loss"].__name__, "masked_softmax_crossentropy")
            self.assertEqual(model.compiled["metrics"][0].__name__, "categorical_accuracy")

    def test_train_rejects_missing_masks_for_39_action_dataset(self):
        fake_keras, _ = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            np.save(root / "discard_data.npy", np.zeros((10, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(root / "discard_labels.npy", np.eye(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)[:10])
            np.save(root / "discard_episodes.npy", np.repeat(np.arange(5, dtype=np.int32), 2))

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with self.assertRaises(FileNotFoundError):
                    train(
                        data_path=root / "discard_data.npy",
                        labels_path=root / "discard_labels.npy",
                        model_path=root / "model.keras",
                        log_dir=root / "logs",
                        fresh=True,
                    )

    def test_load_model_rejects_invalid_output_shape(self):
        for bad_out in [(None, 10), (None, 42), (None, 34, 1)]:
            with self.subTest(output_shape=bad_out):
                fake_keras, _ = _make_fake_keras(loaded_output_shape=bad_out)
                with tempfile.TemporaryDirectory() as tmp_dir:
                    ckpt = Path(tmp_dir) / "bad_out.keras"
                    ckpt.write_text("bad", encoding="utf-8")
                    with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                        with self.assertRaises(ValueError):
                            load_model(ckpt)

    def test_model_is_lightweight_tile_axis_backbone(self):
        fake_keras, _ = _make_fake_keras()
        with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
            model = create_discard_model()

        nodes = _collect_nodes(model.outputs)
        ops = [node.op for node in nodes]
        self.assertEqual(model.inputs.op, "Input")
        self.assertEqual(model.inputs.kwargs["shape"], mahjong_v0.OBSERVATION_SHAPE)
        # Input -> Permute((2, 1)) onto the tile axis -> Conv1D stem.
        permute_node = nodes[1]
        self.assertEqual(permute_node.op, "Permute")
        self.assertEqual(permute_node.args, ((2, 1),))
        stem = nodes[2]
        self.assertEqual(stem.op, "Conv1D")
        self.assertEqual(stem.args[0], agent_module._TILE_AXIS_CHANNELS)
        self.assertEqual(stem.kwargs.get("padding"), "same")

        # Stem + 2 convs per residual block + fusion + per-tile projection.
        self.assertEqual(ops.count("Conv1D"), 2 * agent_module._TILE_AXIS_BLOCKS + 3)
        self.assertIn("GlobalAveragePooling1D", ops)
        self.assertIn("RepeatVector", ops)
        self.assertIn("Concatenate", ops)
        self.assertNotIn("Conv2D", ops)

    def test_tile_axis_param_count_within_budget(self):
        count = agent_module.tile_axis_model_param_count()
        self.assertLess(count, 1_500_000)
        # Exact trainable param counts (stem Conv1D has no BatchNormalization).
        self.assertEqual(agent_module.tile_axis_model_param_count(output_dim=34), 836_903)
        self.assertEqual(count, 837_078)
        self.assertGreater(
            agent_module.tile_axis_model_param_count(output_dim=39),
            agent_module.tile_axis_model_param_count(output_dim=34),
        )

    def test_custom_objects_cache_is_scoped_to_module_and_collectible(self):
        import gc
        import weakref

        fake_keras, _ = _make_fake_keras()
        ref = weakref.ref(fake_keras)
        objs_a = agent_module._get_masked_custom_objects(fake_keras)
        objs_b = agent_module._get_masked_custom_objects(fake_keras)
        self.assertIs(objs_a, objs_b)

        # A distinct module instance gets its own closures (no stale id() reuse).
        other_keras, _ = _make_fake_keras()
        objs_other = agent_module._get_masked_custom_objects(other_keras)
        self.assertIsNot(objs_a, objs_other)

        del fake_keras, objs_a, objs_b
        gc.collect()
        self.assertIsNone(ref())

    def test_train_rejects_resuming_legacy_softmax_output_layer_checkpoint(self):
        class Softmax:
            pass

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            model_path = root / "discard_model.keras"
            model_path.write_text("legacy", encoding="utf-8")

            n = 6
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            obs[:, 0, 0] = 1
            labels = np.zeros((n, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            labels[:, 0] = 1
            np.save(data_path, obs)
            np.save(labels_path, labels)

            fake_keras, _ = _make_fake_keras(loaded_output_shape=(None, mahjong_v0.NUM_TILE_ACTIONS))
            orig_load = fake_keras.saving.load_model

            def _load_softmax_model(path):
                model = orig_load(path)
                model.layers = [Softmax()]
                return model

            fake_keras.saving.load_model = staticmethod(_load_softmax_model)
            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with self.assertRaisesRegex(ValueError, "--fresh"):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=model_path,
                        log_dir=root / "logs",
                        epochs=1,
                        batch_size=2,
                        fresh=False,
                    )

    def test_train_rejects_resuming_legacy_unmasked_loss_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            model_path = root / "discard_model.keras"
            model_path.write_text("legacy", encoding="utf-8")

            n = 6
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            obs[:, 0, 0] = 1
            labels = np.zeros((n, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            labels[:, 0] = 1
            np.save(data_path, obs)
            np.save(labels_path, labels)

            fake_keras, _ = _make_fake_keras(loaded_output_shape=(None, mahjong_v0.NUM_TILE_ACTIONS))
            orig_load = fake_keras.saving.load_model

            def _load_legacy_loss_model(path):
                model = orig_load(path)
                model.optimizer = object()
                model.loss = "categorical_crossentropy"
                return model

            fake_keras.saving.load_model = staticmethod(_load_legacy_loss_model)
            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                with self.assertRaisesRegex(ValueError, "--fresh"):
                    train(
                        data_path=data_path,
                        labels_path=labels_path,
                        model_path=model_path,
                        log_dir=root / "logs",
                        epochs=1,
                        batch_size=2,
                        fresh=False,
                    )

    def test_train_allows_resuming_masked_logits_checkpoint(self):
        class Activation:
            def __init__(self, name):
                self.activation = name

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            data_path = root / "discard_data.npy"
            labels_path = root / "discard_labels.npy"
            masks_path = root / "action_masks.npy"
            model_path = root / "discard_model.keras"
            model_path.write_text("masked", encoding="utf-8")

            n = 6
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            labels = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            labels[:, 0] = 1
            masks = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            masks[:, 0] = 1
            np.save(data_path, obs)
            np.save(labels_path, labels)
            np.save(masks_path, masks)

            fake_keras, tracker = _make_fake_keras(loaded_output_shape=(None, mahjong_v0.ACTION_SPACE_SIZE))
            orig_load = fake_keras.saving.load_model

            def _load_masked_model(path):
                model = orig_load(path)
                model.layers = [Activation("linear")]
                model.optimizer = type("_Opt", (), {"learning_rate": 1e-4})()
                model.loss = agent_module._get_masked_custom_objects(fake_keras)["masked_softmax_crossentropy"]
                return model

            fake_keras.saving.load_model = staticmethod(_load_masked_model)
            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                train(
                    data_path=data_path,
                    labels_path=labels_path,
                    masks_path=masks_path,
                    model_path=model_path,
                    log_dir=root / "logs",
                    epochs=1,
                    batch_size=2,
                    fresh=False,
                )
            self.assertEqual(len(tracker["created_models"][-1].fit_calls), 1)

    def test_load_model_loads_existing_checkpoint_or_creates_new(self):
        fake_keras, tracker = _make_fake_keras()
        with tempfile.TemporaryDirectory() as tmp_dir:
            existing = Path(tmp_dir) / "existing.keras"
            existing.write_text("checkpoint", encoding="utf-8")
            missing = Path(tmp_dir) / "missing.keras"

            with mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)):
                load_model(existing)
                created = load_model(missing)

            self.assertEqual(tracker["loaded_paths"], [str(existing)])
            self.assertEqual(created.outputs.op, "Activation")
            self.assertEqual(created.output_shape, (None, mahjong_v0.ACTION_SPACE_SIZE))


if __name__ == "__main__":
    unittest.main()
