"""Tests for the end-to-end training script in scripts/train.py."""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent import train_pipeline
from env import mahjong_v0

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
COLAB_CLI_SCRIPT = REPO_ROOT / "scripts" / "train_colab.sh"


class TrainScriptCliSubprocessTest(unittest.TestCase):
    def test_help_runs_cleanly_without_ml(self):
        result = subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--output-dir", result.stdout)
        self.assertIn("--mixed-precision", result.stdout)

    def test_skip_train_generates_26x34_dataset_without_ml(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "run_out"
            result = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_SCRIPT),
                    "--output-dir",
                    str(out_dir),
                    "--agent",
                    "algorithm",
                    "--episodes",
                    "2",
                    "--seed",
                    "10",
                    "--skip-train",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            data_path = out_dir / "discard_data.npy"
            labels_path = out_dir / "discard_labels.npy"
            self.assertTrue(data_path.exists())
            self.assertTrue(labels_path.exists())
            data = np.load(data_path)
            labels = np.load(labels_path)
            self.assertEqual(data.ndim, 3)
            self.assertEqual(data.shape[1:], mahjong_v0.OBSERVATION_SHAPE)
            self.assertEqual(labels.shape, (len(data), mahjong_v0.ACTION_SPACE_SIZE))
            self.assertGreater(len(data), 0)
            masks_path = out_dir / "action_masks.npy"
            self.assertTrue(masks_path.exists())
            masks = np.load(masks_path)
            self.assertEqual(masks.shape, (len(data), mahjong_v0.ACTION_SPACE_SIZE))
            self.assertEqual(masks.dtype, np.int8)
            episodes_path = out_dir / "discard_episodes.npy"
            self.assertTrue(episodes_path.exists())
            episodes = np.load(episodes_path)
            self.assertEqual(episodes.shape, (len(data),))
            self.assertEqual(episodes.dtype, np.int32)


class TrainScriptOrchestrationTest(unittest.TestCase):
    def setUp(self):
        self.train_script = train_pipeline

    def _seed_dataset(
        self,
        out_dir: Path,
        *,
        with_episodes: bool = True,
        with_masks: bool = True,
        action_dim: int = mahjong_v0.ACTION_SPACE_SIZE,
    ) -> tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        data_path = out_dir / "discard_data.npy"
        labels_path = out_dir / "discard_labels.npy"
        np.save(data_path, np.zeros((10, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
        np.save(labels_path, np.eye(action_dim, dtype=np.int8)[:10])
        if with_masks:
            np.save(out_dir / "action_masks.npy", np.ones((10, action_dim), dtype=np.int8))
        if with_episodes:
            np.save(out_dir / "discard_episodes.npy", np.repeat(np.arange(5, dtype=np.int32), 2))
        return data_path, labels_path

    def test_default_pipeline_generates_trains_fresh_and_evaluates_disjoint_seeds(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "exp1"
            data_path = out_dir / "discard_data.npy"
            labels_path = out_dir / "discard_labels.npy"
            model_path = out_dir / "discard_model.keras"
            log_dir = out_dir / "logs"

            def _fake_generate(policy, *, data_path, labels_path, episodes_path, masks_path, times, seed):
                self._seed_dataset(Path(data_path).parent)

            eval_calls: list[tuple[str, int, int | None]] = []

            def _fake_eval(policy, *, times, seed):
                eval_calls.append((type(policy).__name__, times, seed))

            stub_model_agent = mock.Mock()
            stub_model_agent.__class__.__name__ = "ModelAgent"

            with (
                mock.patch.object(self.train_script, "make_train_data", side_effect=_fake_generate) as mock_gen,
                mock.patch.object(self.train_script, "train", return_value=(0.2, 0.85)) as mock_train,
                mock.patch.object(self.train_script, "ModelAgent", return_value=stub_model_agent) as mock_ma,
                mock.patch.object(self.train_script, "run_agent_in_times", side_effect=_fake_eval),
                mock.patch.object(self.train_script, "_configure_runtime") as mock_runtime,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--episodes",
                        "50",
                        "--epochs",
                        "12",
                        "--batch-size",
                        "64",
                        "--lr",
                        "0.0005",
                        "--seed",
                        "100",
                        "--eval-episodes",
                        "15",
                    ]
                )

            self.assertEqual(rc, 0)
            mock_gen.assert_called_once()
            self.assertEqual(mock_gen.call_args.kwargs["times"], 50)
            self.assertEqual(mock_gen.call_args.kwargs["seed"], 100)
            self.assertEqual(mock_gen.call_args.kwargs["data_path"], data_path)
            self.assertEqual(mock_gen.call_args.kwargs["labels_path"], labels_path)
            self.assertIsNone(mock_gen.call_args.kwargs["episodes_path"])
            self.assertIsNone(mock_gen.call_args.kwargs["masks_path"])

            mock_runtime.assert_called_once_with(mixed_precision=False)
            mock_train.assert_called_once_with(
                data_path=data_path,
                labels_path=labels_path,
                episodes_path=None,
                masks_path=None,
                lr=0.0005,
                epochs=12,
                batch_size=64,
                model_path=model_path,
                log_dir=log_dir,
                seed=100,
                test_rate=0.2,
                validation_rate=0.1,
                fresh=True,
            )
            mock_ma.assert_called_once_with(discard_path=str(model_path))
            # Disjoint eval seed = seed (100) + episodes (50) = 150
            self.assertEqual(eval_calls, [("ModelAgent", 15, 150), ("AlgorithmAgent", 15, 150)])

    def test_reuse_data_skips_generation_when_present_and_resume_passes_fresh_false(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "exp2"
            self._seed_dataset(out_dir)

            with (
                mock.patch.object(self.train_script, "make_train_data") as mock_gen,
                mock.patch.object(self.train_script, "train", return_value=(0.1, 0.9)) as mock_train,
                mock.patch.object(self.train_script, "_configure_runtime"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--reuse-data",
                        "--resume",
                        "--eval-episodes",
                        "0",
                    ]
                )

            self.assertEqual(rc, 0)
            mock_gen.assert_not_called()
            mock_train.assert_called_once()
            self.assertFalse(mock_train.call_args.kwargs["fresh"])

    def test_resume_with_legacy_20x34_checkpoint_fails_fast_before_training(self):
        from tests._agent_fakes import FakeDataset
        from tests.test_agent_pipeline import _make_fake_keras

        fake_keras, tracker = _make_fake_keras(loaded_input_shape=(None, 20, 34))
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "legacy_resume"
            self._seed_dataset(out_dir)
            model_path = out_dir / "discard_model.keras"
            model_path.write_text("legacy-20x34-model", encoding="utf-8")

            from agent import agent as agent_module

            with (
                mock.patch.object(agent_module, "_require_ml", return_value=(fake_keras, FakeDataset)),
                mock.patch.object(self.train_script, "_configure_runtime"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(ValueError) as ctx:
                    self.train_script.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--reuse-data",
                            "--resume",
                            "--eval-episodes",
                            "0",
                        ]
                    )

            message = str(ctx.exception)
            self.assertIn("ADR-0002", message)
            self.assertIn(str(mahjong_v0.OBSERVATION_SHAPE), message)
            self.assertIn("26", message)
            loaded = tracker["created_models"][0]
            self.assertIsNone(loaded.compiled)
            self.assertEqual(loaded.fit_calls, [])

    def test_resume_eval_falls_back_to_last_checkpoint_when_best_model_not_updated(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "exp_resume_eval"
            self._seed_dataset(out_dir)
            last_ckpt = out_dir / "last_checkpoint.keras"
            last_ckpt.write_text("last-ckpt", encoding="utf-8")

            stub_model_agent = mock.Mock()
            stub_model_agent.__class__.__name__ = "ModelAgent"

            with (
                mock.patch.object(self.train_script, "train", return_value=(0.2, 0.8)),
                mock.patch.object(self.train_script, "_configure_runtime"),
                mock.patch.object(self.train_script, "ModelAgent", return_value=stub_model_agent) as mock_ma,
                mock.patch.object(self.train_script, "run_agent_in_times"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--reuse-data",
                        "--resume",
                        "--eval-episodes",
                        "5",
                    ]
                )

            self.assertEqual(rc, 0)
            mock_ma.assert_called_once_with(discard_path=str(last_ckpt))

    def test_skip_generate_raises_when_dataset_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "missing"
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(FileNotFoundError):
                    self.train_script.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--skip-generate",
                            "--skip-train",
                        ]
                    )

    def test_reuse_data_rejects_legacy_20x34_observation_shape(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "legacy"
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "discard_data.npy", np.zeros((4, 20, 34), dtype=np.int8))
            np.save(out_dir / "discard_labels.npy", np.eye(34, dtype=np.int8)[:4])

            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError) as ctx:
                    self.train_script.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--reuse-data",
                            "--skip-train",
                        ]
                    )
            self.assertIn("26", str(ctx.exception))

    def test_reuse_data_rejects_mismatched_episodes_length_and_warns_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            legacy_dir = Path(tmp_dir) / "legacy"
            self._seed_dataset(legacy_dir, with_episodes=False)
            stderr_buf = io.StringIO()
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(legacy_dir),
                        "--reuse-data",
                        "--skip-train",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("warning", stderr_buf.getvalue().lower())

            bad_dir = Path(tmp_dir) / "bad"
            self._seed_dataset(bad_dir, with_episodes=False)
            np.save(bad_dir / "discard_episodes.npy", np.arange(3, dtype=np.int32))
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    self.train_script.main(
                        [
                            "--output-dir",
                            str(bad_dir),
                            "--reuse-data",
                            "--skip-train",
                        ]
                    )

    def test_custom_episodes_path_is_forwarded_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "exp_ep"
            custom_ep = Path(tmp_dir) / "meta" / "episodes.npy"
            self._seed_dataset(out_dir, with_episodes=False)
            custom_ep.parent.mkdir(parents=True, exist_ok=True)
            np.save(custom_ep, np.repeat(np.arange(5, dtype=np.int32), 2))

            with (
                mock.patch.object(self.train_script, "train", return_value=(0.1, 0.9)) as mock_train,
                mock.patch.object(self.train_script, "_configure_runtime"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--episodes-path",
                        str(custom_ep),
                        "--reuse-data",
                        "--eval-episodes",
                        "0",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(mock_train.call_args.kwargs["episodes_path"], custom_ep)

    def test_custom_masks_path_and_legacy_34_class_validation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "exp_m"
            custom_masks = Path(tmp_dir) / "meta" / "masks.npy"
            self._seed_dataset(out_dir, with_masks=False)
            # Missing masks for 39-action dataset must fail fast.
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(FileNotFoundError):
                    self.train_script.main(
                        ["--output-dir", str(out_dir), "--reuse-data", "--skip-train"]
                    )
            custom_masks.parent.mkdir(parents=True, exist_ok=True)
            np.save(custom_masks, np.ones((10, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8))
            with (
                mock.patch.object(self.train_script, "train", return_value=(0.1, 0.9)) as mock_train,
                mock.patch.object(self.train_script, "_configure_runtime"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--masks-path",
                        str(custom_masks),
                        "--reuse-data",
                        "--eval-episodes",
                        "0",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_train.call_args.kwargs["masks_path"], custom_masks)

            # Legacy 34-class dataset without action_masks.npy warns and succeeds.
            legacy_dir = Path(tmp_dir) / "legacy34"
            self._seed_dataset(legacy_dir, with_masks=False, action_dim=mahjong_v0.NUM_TILE_ACTIONS)
            stderr_buf = io.StringIO()
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = self.train_script.main(
                    ["--output-dir", str(legacy_dir), "--reuse-data", "--skip-train"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("action masks", stderr_buf.getvalue().lower())

    def test_configure_runtime_enables_mixed_precision_only_with_gpu(self):
        fake_keras = mock.Mock()
        fake_tf_gpu = mock.Mock()
        fake_tf_gpu.config.list_physical_devices.return_value = ["GPU:0"]

        with (
            mock.patch.dict(sys.modules, {"tensorflow": fake_tf_gpu, "keras": fake_keras}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.train_script._configure_runtime(mixed_precision=True)
        fake_keras.mixed_precision.set_global_policy.assert_called_once_with("mixed_float16")

        fake_keras_cpu = mock.Mock()
        fake_tf_cpu = mock.Mock()
        fake_tf_cpu.config.list_physical_devices.return_value = []

        with (
            mock.patch.dict(sys.modules, {"tensorflow": fake_tf_cpu, "keras": fake_keras_cpu}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.train_script._configure_runtime(mixed_precision=True)
        fake_keras_cpu.mixed_precision.set_global_policy.assert_not_called()

    def test_configure_runtime_warns_when_set_memory_growth_raises_runtime_error(self):
        fake_keras = mock.Mock()
        fake_tf_gpu = mock.Mock()
        fake_tf_gpu.config.list_physical_devices.return_value = ["GPU:0"]
        fake_tf_gpu.config.experimental.set_memory_growth.side_effect = RuntimeError("already initialized")

        stderr_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"tensorflow": fake_tf_gpu, "keras": fake_keras}),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr_buf),
        ):
            self.train_script._configure_runtime(mixed_precision=False)

        self.assertIn("already initialized", stderr_buf.getvalue())

    def test_rejects_empty_dataset_file_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "empty"
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "discard_data.npy", np.empty((0, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8))
            np.save(out_dir / "discard_labels.npy", np.empty((0, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8))

            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError) as ctx:
                    self.train_script.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--skip-generate",
                            "--skip-train",
                        ]
                    )
            self.assertIn("empty", str(ctx.exception).lower())

    def test_rejects_invalid_numeric_arguments(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = ["--output-dir", tmp_dir]
            for bad_args in (
                ["--episodes", "-1"],
                ["--episodes", "0"],
                ["--epochs", "0"],
                ["--batch-size", "0"],
                ["--lr", "0"],
                ["--lr", "-0.001"],
                ["--lr", "nan"],
                ["--eval-episodes", "-2"],
            ):
                with self.subTest(bad_args=bad_args):
                    with (
                        mock.patch.object(
                            self.train_script,
                            "make_train_data",
                            side_effect=AssertionError("must fail fast before generating data"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        with self.assertRaises(ValueError):
                            self.train_script.main([*base, *bad_args])

    def test_zero_episodes_allowed_with_skip_generate_or_reuse_data_but_negative_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "zero_episodes"
            self._seed_dataset(out_dir)

            with (
                mock.patch.object(self.train_script, "make_train_data") as mock_gen,
                mock.patch.object(self.train_script, "train") as mock_train,
                mock.patch.object(self.train_script, "_configure_runtime"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--episodes",
                        "0",
                        "--skip-generate",
                        "--skip-train",
                    ]
                )
                self.assertEqual(rc, 0)
                rc = self.train_script.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--episodes",
                        "0",
                        "--reuse-data",
                        "--skip-train",
                        "--eval-episodes",
                        "0",
                    ]
                )
                self.assertEqual(rc, 0)
            mock_gen.assert_not_called()
            mock_train.assert_not_called()

            for flag in ("--skip-generate", "--reuse-data"):
                with self.subTest(flag=flag):
                    with self.assertRaises(ValueError):
                        self.train_script.main(
                            [
                                "--output-dir",
                                str(out_dir),
                                "--episodes",
                                "-1",
                                flag,
                                "--skip-train",
                            ]
                        )


class ColabCliScriptContractTest(unittest.TestCase):
    def test_colab_cli_script_syntax_and_help(self):
        self.assertTrue(COLAB_CLI_SCRIPT.exists(), f"Expected script at {COLAB_CLI_SCRIPT}")
        syntax = subprocess.run(
            ["bash", "-n", str(COLAB_CLI_SCRIPT)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

        help_res = subprocess.run(
            ["bash", str(COLAB_CLI_SCRIPT), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(help_res.returncode, 0, msg=help_res.stderr)
        self.assertIn("--gpu", help_res.stdout)
        self.assertIn("--episodes", help_res.stdout)
        self.assertIn("--output-dir", help_res.stdout)

        bad_res = subprocess.run(
            ["bash", str(COLAB_CLI_SCRIPT), "--unknown-flag"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(bad_res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
