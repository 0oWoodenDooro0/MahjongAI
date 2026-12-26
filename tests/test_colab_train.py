"""Tests for agent.colab_train GPU fallback orchestration and project script entry points."""

import ast
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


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

        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(Path, "mkdir"),
            mock.patch("tarfile.open", return_value=fake_tar),
            mock.patch("subprocess.Popen", side_effect=_FakePopen),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            exec(compile(exec_scripts[0], "<colab-setup>", "exec"), {})

        inline_snippets = [
            cmd[cmd.index("-c") + 1]
            for cmd in popen_cmds
            if "-c" in cmd and cmd.index("-c") + 1 < len(cmd)
        ]
        self.assertTrue(inline_snippets, "Expected setup script to run an inline python -c check")
        for snippet in inline_snippets:
            ast.parse(snippet, feature_version=(3, 10))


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
