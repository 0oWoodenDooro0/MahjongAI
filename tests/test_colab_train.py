"""Tests for agent.colab_train GPU fallback orchestration and project script entry points."""

import ast
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent

SHARED_TRAINING_FLAGS = (
    "--output-dir",
    "--agent",
    "--episodes",
    "--epochs",
    "--batch-size",
    "--lr",
    "--eval-episodes",
    "--seed",
)


def _exec_remote_setup_script(
    script: str,
    *,
    pyproject_bytes: bytes,
    missing_packages: set[str] | None = None,
) -> list[list[str]]:
    """Execute a remote Colab setup script in-process with side effects stubbed."""
    popen_cmds: list[list[str]] = []

    class _FakePopen:
        def __init__(self, cmd, **kwargs):
            popen_cmds.append([str(part) for part in cmd])
            self.stdout = iter(())

        def wait(self) -> int:
            return 0

    fake_tar = mock.MagicMock()
    fake_tar.__enter__.return_value = fake_tar
    fake_tar.__exit__.return_value = False

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(Path, "exists", return_value=False))
        stack.enter_context(mock.patch.object(Path, "mkdir"))
        stack.enter_context(mock.patch.object(Path, "read_bytes", return_value=pyproject_bytes))
        stack.enter_context(mock.patch("tarfile.open", return_value=fake_tar))
        stack.enter_context(mock.patch("subprocess.Popen", side_effect=_FakePopen))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        if missing_packages is not None:
            def _fake_find_spec(name, *args, **kwargs):
                if name in missing_packages:
                    return None
                return importlib.util.spec_from_loader(name, loader=None)

            stack.enter_context(mock.patch("importlib.util.find_spec", side_effect=_fake_find_spec))
        exec(compile(script, "<colab-setup>", "exec"), {})
    return popen_cmds


class ColabGpuFallbackTest(unittest.TestCase):
    def test_resolve_gpu_chain_defaults_and_overrides(self):
        from agent.colab_train import DEFAULT_GPU, resolve_gpu_chain

        self.assertEqual(DEFAULT_GPU, "L4")
        self.assertEqual(resolve_gpu_chain("L4"), ["L4", "T4"])
        self.assertEqual(resolve_gpu_chain("A100"), ["A100", "L4", "T4"])
        self.assertEqual(resolve_gpu_chain("H100"), ["H100", "A100", "L4", "T4"])
        self.assertEqual(resolve_gpu_chain("G4"), ["G4", "T4"])
        self.assertEqual(resolve_gpu_chain("T4"), ["T4"])
        self.assertEqual(resolve_gpu_chain("CPU"), ["CPU"])
        self.assertEqual(resolve_gpu_chain("L4", allow_fallback=False), ["L4"])
        self.assertEqual(
            resolve_gpu_chain("L4", custom_fallbacks=["T4", "CPU", "T4"]),
            ["L4", "T4", "CPU"],
        )

        with self.assertRaises(ValueError):
            resolve_gpu_chain("V100")
        with self.assertRaises(ValueError):
            resolve_gpu_chain("L4", custom_fallbacks=["INVALID"])

    def test_provision_session_downgrades_on_capacity_error(self):
        from agent.colab_train import provision_session

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "L4":
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="",
                    stderr="[colab] Backend returned HTTP 503 while allocating L4 (request_id=14019).",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n", stderr="")

        with (
            mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            chosen = provision_session(
                colab_prefix=["colab"],
                session="mahjong-test",
                gpu_chain=["L4", "T4"],
            )

        self.assertEqual(chosen, "T4")
        self.assertEqual(
            calls,
            [
                ["colab", "new", "-s", "mahjong-test", "--gpu", "L4"],
                ["colab", "new", "-s", "mahjong-test", "--gpu", "T4"],
            ],
        )

    def test_provision_session_does_not_fallback_on_auth_error(self):
        from agent.colab_train import provision_session

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="[colab] HTTP 401 Unauthorized: token expired",
            )

        with (
            mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                provision_session(
                    colab_prefix=["colab"],
                    session="mahjong-test",
                    gpu_chain=["L4", "T4"],
                )

        self.assertEqual(len(calls), 1)
        self.assertIn("401", str(ctx.exception))

    def test_provision_session_raises_when_all_accelerators_fail(self):
        from agent.colab_train import provision_session

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP 503 unavailable")

        with (
            mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                provision_session(
                    colab_prefix=["colab"],
                    session="mahjong-test",
                    gpu_chain=["L4", "T4"],
                )

        self.assertIn("L4", str(ctx.exception))
        self.assertIn("T4", str(ctx.exception))

    def test_main_stops_session_even_when_remote_training_fails(self):
        from agent import colab_train

        stop_calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            if "stop" in cmd:
                stop_calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "upload" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "exec" in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="remote failure")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    colab_train.main(
                        [
                            "--session",
                            "mahjong-err-test",
                            "--output-dir",
                            tmp_dir,
                        ]
                    )

        self.assertEqual(stop_calls, [["colab", "stop", "-s", "mahjong-err-test"]])

    def test_main_emits_valid_remote_python_scripts(self):
        from agent import colab_train

        exec_scripts: list[str] = []

        def _fake_run(cmd, **kwargs):
            if "exec" in cmd:
                exec_scripts.append(kwargs["input"])
            if "download" in cmd:
                Path(cmd[-1]).write_bytes(b"downloaded")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--session",
                        "mahjong-syntax-test",
                        "--output-dir",
                        tmp_dir,
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertEqual(len(exec_scripts), 2)
        for idx, script in enumerate(exec_scripts):
            with self.subTest(remote_script_index=idx):
                ast.parse(script, feature_version=(3, 10))

        # Execute the remote setup script with filesystem/subprocess side effects stubbed
        # so any nested `python -c` verification snippet is also syntax-checked.
        popen_cmds = _exec_remote_setup_script(
            exec_scripts[0],
            pyproject_bytes=(REPO_ROOT / "pyproject.toml").read_bytes(),
        )

        inline_snippets = [
            cmd[cmd.index("-c") + 1]
            for cmd in popen_cmds
            if "-c" in cmd and cmd.index("-c") + 1 < len(cmd)
        ]
        self.assertTrue(inline_snippets, "Expected setup script to run an inline python -c check")
        for snippet in inline_snippets:
            ast.parse(snippet, feature_version=(3, 10))

    def test_shared_training_flags_match_between_train_and_colab_parsers(self):
        from agent import colab_train, train_pipeline

        train_actions = {action.dest: action for action in train_pipeline._build_parser()._actions}
        colab_actions = {action.dest: action for action in colab_train._build_parser()._actions}
        for flag in SHARED_TRAINING_FLAGS:
            dest = flag.lstrip("-").replace("-", "_")
            with self.subTest(flag=flag):
                self.assertIn(dest, train_actions)
                self.assertIn(dest, colab_actions)
                train_action = train_actions[dest]
                colab_action = colab_actions[dest]
                self.assertEqual(train_action.type, colab_action.type)
                self.assertEqual(train_action.default, colab_action.default)
                self.assertEqual(train_action.choices, colab_action.choices)

    def test_main_rejects_invalid_numeric_arguments_before_colab_cli_check(self):
        from agent import colab_train

        for bad_args in (
            ["--episodes", "0"],
            ["--episodes", "-1"],
            ["--epochs", "0"],
            ["--batch-size", "0"],
            ["--lr", "0"],
            ["--lr", "nan"],
            ["--eval-episodes", "-1"],
        ):
            with self.subTest(bad_args=bad_args):
                # shutil.which returns None: a RuntimeError here would mean the CLI
                # check ran before validation, so ValueError proves fail-fast ordering.
                with (
                    mock.patch("agent.colab_train.shutil.which", return_value=None),
                    mock.patch("agent.colab_train.provision_session") as mock_provision,
                    self.assertRaises(ValueError),
                ):
                    colab_train.main(bad_args)
                mock_provision.assert_not_called()

    def test_main_reuse_data_and_resume_validate_missing_local_files_before_provisioning(self):
        from agent import colab_train

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session") as mock_provision,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(FileNotFoundError):
                    colab_train.main(["--output-dir", tmp_dir, "--reuse-data"])
                with self.assertRaises(FileNotFoundError):
                    colab_train.main(["--output-dir", tmp_dir, "--resume"])
                mock_provision.assert_not_called()

    def test_main_reuse_data_and_resume_upload_artifacts_and_pass_env_flags(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "download" in cmd:
                Path(cmd[-1]).write_bytes(b"downloaded")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            (out_dir / "discard_data.npy").write_bytes(b"data")
            (out_dir / "discard_labels.npy").write_bytes(b"labels")
            (out_dir / "discard_model.keras").write_bytes(b"model")

            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--session",
                        "mahjong-resume-test",
                        "--output-dir",
                        tmp_dir,
                        "--reuse-data",
                        "--resume",
                    ]
                )

        self.assertEqual(rc, 0)
        setup_idx = next(
            i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" not in cmd
        )
        train_idx = next(
            i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" in cmd
        )
        artifact_uploads = [
            cmd[-1]
            for cmd in calls[setup_idx + 1 : train_idx]
            if "upload" in cmd
        ]
        self.assertEqual(
            artifact_uploads,
            [
                "/content/output/discard_data.npy",
                "/content/output/discard_labels.npy",
                "/content/output/discard_model.keras",
            ],
        )
        train_cmd = calls[train_idx]
        self.assertIn("MAHJONG_REUSE_DATA=1", train_cmd)
        self.assertIn("MAHJONG_RESUME=1", train_cmd)

        # Verify the remote training script itself forwards --reuse-data and --resume.
        popen_cmds: list[list[str]] = []

        class _FakePopen:
            def __init__(self, cmd, **kwargs):
                popen_cmds.append([str(part) for part in cmd])
                self.stdout = iter(())

            def wait(self) -> int:
                return 0

        fake_env = {
            "MAHJONG_AGENT": "algorithm",
            "MAHJONG_EPISODES": "2000",
            "MAHJONG_EPOCHS": "50",
            "MAHJONG_BATCH_SIZE": "64",
            "MAHJONG_LR": "0.001",
            "MAHJONG_EVAL_EPISODES": "50",
            "MAHJONG_SEED": "42",
            "MAHJONG_MIXED_PRECISION": "1",
            "MAHJONG_REUSE_DATA": "1",
            "MAHJONG_RESUME": "1",
        }
        with (
            mock.patch.dict("os.environ", fake_env, clear=False),
            mock.patch("subprocess.Popen", side_effect=_FakePopen),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            exec(compile(colab_train._REMOTE_TRAIN_SCRIPT, "<colab-train>", "exec"), {})

        self.assertEqual(len(popen_cmds), 1)
        self.assertIn("--reuse-data", popen_cmds[0])
        self.assertIn("--resume", popen_cmds[0])
        self.assertIn("--mixed-precision", popen_cmds[0])

    def test_main_interrupt_during_training_rescues_artifacts_before_stopping(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "exec" in cmd and "--env" in cmd:
                raise KeyboardInterrupt()
            if "download" in cmd:
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                if not remote_path.endswith(".npy"):
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 Not Found")
                local_path.write_bytes(f"content:{remote_path}".encode())
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            stdout_buf = io.StringIO()
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--session",
                        "mahjong-int-test",
                        "--output-dir",
                        tmp_dir,
                    ]
                )

            self.assertEqual(rc, 130)
            self.assertEqual(
                (out_dir / "discard_data.npy").read_bytes(),
                b"content:/content/output/discard_data.npy",
            )
            self.assertEqual(
                (out_dir / "discard_labels.npy").read_bytes(),
                b"content:/content/output/discard_labels.npy",
            )
            self.assertFalse((out_dir / "discard_model.keras").exists())
            self.assertEqual(list(out_dir.glob("*.part")), [])

        download_indices = [i for i, cmd in enumerate(calls) if "download" in cmd]
        stop_indices = [i for i, cmd in enumerate(calls) if "stop" in cmd]
        self.assertTrue(download_indices)
        self.assertEqual(len(stop_indices), 1)
        self.assertLess(max(download_indices), stop_indices[0])
        out_text = stdout_buf.getvalue()
        self.assertIn("--reuse-data", out_text)
        self.assertNotIn("--resume", out_text)

    def test_main_training_failure_rescues_checkpoint_and_reraises(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "exec" in cmd and "--env" in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="OOM")
            if "download" in cmd:
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                local_path.write_bytes(f"saved:{remote_path}".encode())
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            stdout_buf = io.StringIO()
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    colab_train.main(
                        [
                            "--session",
                            "mahjong-fail-rescue",
                            "--output-dir",
                            tmp_dir,
                        ]
                    )

            self.assertEqual(
                (out_dir / "training_state.json").read_bytes(),
                b"saved:/content/output/training_state.json",
            )
            self.assertEqual(
                (out_dir / "last_checkpoint.keras").read_bytes(),
                b"saved:/content/output/last_checkpoint.keras",
            )
            self.assertEqual(
                (out_dir / "discard_model.keras").read_bytes(),
                b"saved:/content/output/discard_model.keras",
            )
            self.assertEqual(
                (out_dir / "discard_data.npy").read_bytes(),
                b"saved:/content/output/discard_data.npy",
            )
            self.assertEqual(
                (out_dir / "discard_labels.npy").read_bytes(),
                b"saved:/content/output/discard_labels.npy",
            )
            self.assertEqual(
                (out_dir / "discard_episodes.npy").read_bytes(),
                b"saved:/content/output/discard_episodes.npy",
            )
            self.assertEqual(
                (out_dir / "action_masks.npy").read_bytes(),
                b"saved:/content/output/action_masks.npy",
            )

        download_indices = [i for i, cmd in enumerate(calls) if "download" in cmd]
        stop_indices = [i for i, cmd in enumerate(calls) if "stop" in cmd]
        self.assertEqual(len(download_indices), 7)
        self.assertEqual(len(stop_indices), 1)
        self.assertLess(max(download_indices), stop_indices[0])
        out_text = stdout_buf.getvalue()
        self.assertIn("--reuse-data", out_text)
        self.assertIn("--resume", out_text)

    def test_main_attach_requires_session(self):
        from agent import colab_train

        with self.assertRaises(ValueError):
            colab_train.main(["--attach"])

    def test_main_attach_reuses_existing_session_without_local_artifacts(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "download" in cmd:
                Path(cmd[-1]).write_bytes(b"downloaded")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session") as mock_provision,
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--attach",
                        "--session",
                        "mahjong-live",
                        "--output-dir",
                        tmp_dir,
                        "--reuse-data",
                        "--resume",
                        "--keep-session",
                    ]
                )

        self.assertEqual(rc, 0)
        mock_provision.assert_not_called()
        uploads = [cmd[-1] for cmd in calls if "upload" in cmd]
        self.assertEqual(uploads, ["/content/mahjongai.tar.gz"])
        train_cmd = next(cmd for cmd in calls if "exec" in cmd and "--env" in cmd)
        self.assertIn("MAHJONG_REUSE_DATA=1", train_cmd)
        self.assertIn("MAHJONG_RESUME=1", train_cmd)
        self.assertIn("MAHJONG_MIXED_PRECISION=1", train_cmd)
        self.assertFalse(any("stop" in cmd for cmd in calls))

    def test_main_attach_stops_session_by_default_and_reports_non_404_rescue_errors(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "exec" in cmd and "--env" in cmd:
                raise KeyboardInterrupt()
            if "download" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="[colab] Download failed: HTTP 401 Unauthorized"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            stderr_buf = io.StringIO()
            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session") as mock_provision,
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = colab_train.main(
                    [
                        "--attach",
                        "--session",
                        "mahjong-live-stop",
                        "--output-dir",
                        tmp_dir,
                        "--reuse-data",
                        "--resume",
                    ]
                )

        self.assertEqual(rc, 130)
        mock_provision.assert_not_called()
        self.assertIn("HTTP 401 Unauthorized", stderr_buf.getvalue())
        self.assertIn(["colab", "stop", "-s", "mahjong-live-stop"], calls)

    def test_upload_file_chunks_large_artifact_retries_and_verifies_reassembly(self):
        import hashlib
        from agent import colab_train

        payload = b"0123456789abcdefghijKLMNO"
        expected_sha = hashlib.sha256(payload).hexdigest()
        uploaded_parts: dict[str, bytes] = {}
        exec_calls: list[tuple[list[str], str]] = []
        chunk1_attempts = 0

        def _fake_run(cmd, **kwargs):
            nonlocal chunk1_attempts
            if "upload" in cmd:
                local_chunk = Path(cmd[-2])
                remote_chunk = cmd[-1]
                if remote_chunk.endswith(".part.0001"):
                    chunk1_attempts += 1
                    if chunk1_attempts == 1:
                        return subprocess.CompletedProcess(
                            cmd, 1, stdout="", stderr="TimeoutError('The write operation timed out')"
                        )
                uploaded_parts[remote_chunk] = local_chunk.read_bytes()
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "exec" in cmd:
                exec_calls.append((list(cmd), kwargs["input"]))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            src_file = Path(tmp_dir) / "discard_model.keras"
            src_file.write_bytes(payload)

            with (
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                colab_train._upload_file(
                    colab_prefix=["colab"],
                    session="mahjong-chunk-test",
                    local_path=src_file,
                    remote_path="/content/output/discard_model.keras",
                    chunk_size=10,
                    max_attempts=3,
                )

        self.assertEqual(chunk1_attempts, 2)
        self.assertEqual(
            sorted(uploaded_parts.keys()),
            [
                "/content/output/.upload_parts/discard_model.keras.part.0000",
                "/content/output/.upload_parts/discard_model.keras.part.0001",
                "/content/output/.upload_parts/discard_model.keras.part.0002",
            ],
        )
        self.assertEqual(len(exec_calls), 1)
        reassemble_cmd, reassemble_script = exec_calls[0]
        ast.parse(reassemble_script, feature_version=(3, 10))
        self.assertIn("MAHJONG_PART_COUNT=3", reassemble_cmd)
        self.assertIn(f"MAHJONG_EXPECTED_SHA256={expected_sha}", reassemble_cmd)

        # Execute the remote reassembly script locally against the captured chunks.
        with tempfile.TemporaryDirectory() as remote_tmp:
            remote_root = Path(remote_tmp)
            parts_dir = remote_root / ".upload_parts"
            parts_dir.mkdir()
            for remote_chunk, chunk_bytes in uploaded_parts.items():
                (parts_dir / Path(remote_chunk).name).write_bytes(chunk_bytes)
            target_file = remote_root / "discard_model.keras"

            fake_env = {
                "MAHJONG_PARTS_DIR": str(parts_dir),
                "MAHJONG_PART_PREFIX": "discard_model.keras.part.",
                "MAHJONG_PART_COUNT": "3",
                "MAHJONG_TARGET_PATH": str(target_file),
                "MAHJONG_EXPECTED_SHA256": expected_sha,
            }
            with (
                mock.patch.dict("os.environ", fake_env, clear=False),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                exec(compile(reassemble_script, "<colab-reassemble>", "exec"), {})

            self.assertEqual(target_file.read_bytes(), payload)
            self.assertEqual(list(parts_dir.iterdir()), [])

            # Checksum mismatch must fail without writing target and still clean up part files.
            for remote_chunk, chunk_bytes in uploaded_parts.items():
                (parts_dir / Path(remote_chunk).name).write_bytes(chunk_bytes)
            bad_target = remote_root / "bad_model.keras"
            bad_env = {
                **fake_env,
                "MAHJONG_TARGET_PATH": str(bad_target),
                "MAHJONG_EXPECTED_SHA256": "0" * 64,
            }
            with (
                mock.patch.dict("os.environ", bad_env, clear=False),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    exec(compile(reassemble_script, "<colab-reassemble-bad>", "exec"), {})

            self.assertFalse(bad_target.exists())
            self.assertEqual(list(parts_dir.iterdir()), [])

    def test_upload_file_raises_after_exhausting_chunk_retries(self):
        from agent import colab_train

        upload_attempts = 0

        def _fake_run(cmd, **kwargs):
            nonlocal upload_attempts
            upload_attempts += 1
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="write timed out")

        with tempfile.TemporaryDirectory() as tmp_dir:
            src_file = Path(tmp_dir) / "discard_model.keras"
            src_file.write_bytes(b"0123456789abcdef")

            with (
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(RuntimeError):
                    colab_train._upload_file(
                        colab_prefix=["colab"],
                        session="mahjong-chunk-fail",
                        local_path=src_file,
                        remote_path="/content/output/discard_model.keras",
                        chunk_size=10,
                        max_attempts=3,
                    )

        self.assertEqual(upload_attempts, 3)

    def test_main_resume_prefers_last_checkpoint_and_preserves_local_best_when_unbeaten(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "download" in cmd:
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                if remote_path.endswith("discard_model.keras"):
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 Not Found")
                local_path.write_bytes(f"updated:{remote_path}".encode())
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            (out_dir / "discard_data.npy").write_bytes(b"data")
            (out_dir / "discard_labels.npy").write_bytes(b"labels")
            (out_dir / "discard_model.keras").write_bytes(b"local-best-model")
            (out_dir / "last_checkpoint.keras").write_bytes(b"epoch-12-ckpt")
            (out_dir / "training_state.json").write_text('{"completed_epoch": 12}', encoding="utf-8")

            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--session",
                        "mahjong-state-resume",
                        "--output-dir",
                        tmp_dir,
                        "--reuse-data",
                        "--resume",
                    ]
                )

            self.assertEqual(rc, 0)
            # Local best model must remain untouched when remote did not improve upon it.
            self.assertEqual((out_dir / "discard_model.keras").read_bytes(), b"local-best-model")
            self.assertEqual(
                (out_dir / "last_checkpoint.keras").read_bytes(),
                b"updated:/content/output/last_checkpoint.keras",
            )
            self.assertEqual(
                (out_dir / "training_state.json").read_bytes(),
                b"updated:/content/output/training_state.json",
            )

        setup_idx = next(i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" not in cmd)
        train_idx = next(i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" in cmd)
        artifact_uploads = [cmd[-1] for cmd in calls[setup_idx + 1 : train_idx] if "upload" in cmd]
        self.assertEqual(
            artifact_uploads,
            [
                "/content/output/discard_data.npy",
                "/content/output/discard_labels.npy",
                "/content/output/last_checkpoint.keras",
                "/content/output/training_state.json",
            ],
        )

    def test_main_reuse_data_uploads_episodes_file_when_present(self):
        from agent import colab_train

        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "download" in cmd:
                Path(cmd[-1]).write_bytes(b"downloaded")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            (out_dir / "discard_data.npy").write_bytes(b"data")
            (out_dir / "discard_labels.npy").write_bytes(b"labels")
            (out_dir / "action_masks.npy").write_bytes(b"masks")
            (out_dir / "discard_episodes.npy").write_bytes(b"episodes")

            with (
                mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                mock.patch("agent.colab_train.provision_session", return_value="T4"),
                mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = colab_train.main(
                    [
                        "--session",
                        "mahjong-ep-upload",
                        "--output-dir",
                        tmp_dir,
                        "--reuse-data",
                    ]
                )

        self.assertEqual(rc, 0)
        setup_idx = next(i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" not in cmd)
        train_idx = next(i for i, cmd in enumerate(calls) if "exec" in cmd and "--env" in cmd)
        artifact_uploads = [cmd[-1] for cmd in calls[setup_idx + 1 : train_idx] if "upload" in cmd]
        self.assertEqual(
            artifact_uploads,
            [
                "/content/output/discard_data.npy",
                "/content/output/discard_labels.npy",
                "/content/output/action_masks.npy",
                "/content/output/discard_episodes.npy",
            ],
        )

    def test_main_download_data_downloads_masks_and_episodes_and_tolerates_legacy_404(self):
        from agent import colab_train

        for has_optional in (True, False):
            with self.subTest(has_optional=has_optional):
                def _fake_run(cmd, *, _has_optional=has_optional, **kwargs):
                    if "download" in cmd:
                        remote_path, local_path = cmd[-2], Path(cmd[-1])
                        if (
                            remote_path.endswith(("discard_episodes.npy", "action_masks.npy"))
                            and not _has_optional
                        ):
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="404 Not Found")
                        local_path.write_bytes(f"dl:{remote_path}".encode())
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    out_dir = Path(tmp_dir)
                    with (
                        mock.patch("agent.colab_train.shutil.which", return_value="/usr/bin/colab"),
                        mock.patch("agent.colab_train.provision_session", return_value="T4"),
                        mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run),
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()),
                    ):
                        rc = colab_train.main(
                            [
                                "--session",
                                "mahjong-ep-download",
                                "--output-dir",
                                tmp_dir,
                                "--download-data",
                            ]
                        )

                    self.assertEqual(rc, 0)
                    self.assertTrue((out_dir / "discard_data.npy").exists())
                    self.assertTrue((out_dir / "discard_labels.npy").exists())
                    ep_path = out_dir / "discard_episodes.npy"
                    masks_path = out_dir / "action_masks.npy"
                    if has_optional:
                        self.assertEqual(ep_path.read_bytes(), b"dl:/content/output/discard_episodes.npy")
                        self.assertEqual(masks_path.read_bytes(), b"dl:/content/output/action_masks.npy")
                    else:
                        self.assertFalse(ep_path.exists())
                        self.assertFalse(masks_path.exists())

    def test_download_atomic_fails_when_cli_exits_zero_without_writing_file(self):
        from agent import colab_train

        def _fake_run(cmd, **kwargs):
            # Simulate a broken CLI that exits 0 without writing the downloaded file.
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "discard_model.keras"
            with mock.patch("agent.colab_train.subprocess.run", side_effect=_fake_run):
                status, detail = colab_train._download_atomic(
                    colab_prefix=["colab"],
                    session="mahjong-empty-dl",
                    remote_path="/content/output/discard_model.keras",
                    target_path=target,
                )

        self.assertEqual(status, "error")
        self.assertIn("without writing", detail)
        self.assertFalse(target.exists())


class RemoteSetupDependencySpecTest(unittest.TestCase):
    """The remote setup script must read dependency specs from the uploaded pyproject.toml."""

    def _exec_setup_script(self, pyproject_bytes: bytes, missing_packages: set[str]) -> list[list[str]]:
        from agent import colab_train

        return _exec_remote_setup_script(
            colab_train._REMOTE_SETUP_SCRIPT,
            pyproject_bytes=pyproject_bytes,
            missing_packages=missing_packages,
        )

    @staticmethod
    def _pip_install_cmds(popen_cmds: list[list[str]]) -> list[list[str]]:
        return [
            cmd for cmd in popen_cmds if "pip" in cmd and "install" in cmd and "-e" not in cmd
        ]

    def test_setup_script_has_no_hardcoded_dependency_specs(self):
        from agent import colab_train

        script = colab_train._REMOTE_SETUP_SCRIPT
        for hardcoded in ("pettingzoo~=", "gymnasium~=", "keras>=", "tensorflow>="):
            self.assertNotIn(hardcoded, script)
        self.assertIn("pyproject.toml", script)
        self.assertIn("tomllib", script)

    def test_missing_core_package_installs_non_numpy_specs_from_pyproject(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_bytes()
        popen_cmds = self._exec_setup_script(pyproject, missing_packages={"pettingzoo"})

        install_cmds = self._pip_install_cmds(popen_cmds)
        self.assertEqual(len(install_cmds), 1)
        # numpy is preinstalled, so it must be skipped; gymnasium + pettingzoo installed.
        self.assertNotIn("gymnasium~=1.0.0", install_cmds[0][: install_cmds[0].index("-q")])
        args = install_cmds[0][install_cmds[0].index("-q") + 1 :]
        self.assertEqual(sorted(args), sorted(["gymnasium~=1.0.0", "pettingzoo~=1.24.3"]))
        self.assertNotIn("numpy~=2.0.2", args)

    def test_missing_ml_package_installs_ml_specs_from_pyproject(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_bytes()
        popen_cmds = self._exec_setup_script(pyproject, missing_packages={"keras"})

        install_cmds = self._pip_install_cmds(popen_cmds)
        self.assertEqual(len(install_cmds), 1)
        args = install_cmds[0][install_cmds[0].index("-q") + 1 :]
        self.assertEqual(sorted(args), sorted(["keras>=3.15.0,<4", "tensorflow>=2.18.0"]))

    def test_custom_pyproject_specs_are_honored(self):
        pyproject = (
            b'[project]\nname = "demo"\ndependencies = ["foo-bar>=1.0"]\n'
            b'\n[project.optional-dependencies]\nml = ["baz-qux~=2.0"]\n'
        )
        popen_cmds = self._exec_setup_script(pyproject, missing_packages={"foo_bar", "baz_qux"})

        install_cmds = self._pip_install_cmds(popen_cmds)
        self.assertEqual(len(install_cmds), 2)
        all_args = [arg for cmd in install_cmds for arg in cmd]
        self.assertIn("foo-bar>=1.0", all_args)
        self.assertIn("baz-qux~=2.0", all_args)

    def test_unparseable_dependency_spec_raises_value_error(self):
        pyproject = b'[project]\nname = "demo"\ndependencies = ["==broken"]\n'
        with self.assertRaises(ValueError):
            self._exec_setup_script(pyproject, missing_packages=set())

    def test_all_packages_present_skips_pip_install_before_editable_install(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_bytes()
        popen_cmds = self._exec_setup_script(pyproject, missing_packages=set())

        self.assertEqual(self._pip_install_cmds(popen_cmds), [])
        editable = [cmd for cmd in popen_cmds if "-e" in cmd]
        self.assertEqual(len(editable), 1)
        self.assertEqual(editable[0][-1], "/content/MahjongAI")


class ProjectScriptsEntryPointTest(unittest.TestCase):
    def test_project_scripts_help_works_without_ml(self):
        bin_dir = Path(sys.executable).parent
        for script_name in ("mahjong-train", "mahjong-train-colab"):
            with self.subTest(script=script_name):
                script_path = bin_dir / script_name
                self.assertTrue(
                    script_path.exists(),
                    f"Expected installed project script {script_path}",
                )
                result = subprocess.run(
                    [str(script_path), "--help"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr)


if __name__ == "__main__":
    unittest.main()
