"""Packaging contract tests for issue #57.

These tests lock three guarantees:

1. The ``mahjong``, ``env``, and ``agent`` packages are discoverable from an
   installed environment (not just via CWD-relative imports from the repo).
2. Core non-ML agents (``AlgorithmAgent``, ``RandomAgent``, ``run_in_agent``)
   work without ``keras`` / ``tensorflow`` installed.
3. ML-only entry points raise a chained ``ImportError`` with an install hint
   (``uv sync --extra ml``) when the optional ``[ml]`` extra is missing.
"""

import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


class InstalledPackageDiscoveryTest(unittest.TestCase):
    def test_packages_importable_outside_repo(self):
        """``import mahjong, env, agent`` works from a directory outside the repo."""
        result = subprocess.run(
            [sys.executable, "-c", "import mahjong, env, agent"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)


class CoreAgentsWithoutMlTest(unittest.TestCase):
    def test_algorithm_agent_constructible_without_ml(self):
        from agent import AlgorithmAgent

        agent = AlgorithmAgent()
        self.assertIsNotNone(agent)

    def test_random_agent_runs_seeded_episode_without_ml(self):
        from agent import RandomAgent, run_in_agent

        state = run_in_agent(RandomAgent(), seed=0)
        self.assertIn("win", state)
        self.assertIn("move_count", state)


class MissingMlExtraGuardTest(unittest.TestCase):
    """With keras/tensorflow blocked, ML entry points must raise ImportError."""

    def _assert_missing_ml_guard(self, call):
        blocker = {"keras": None, "tensorflow": None, "tensorflow.data": None}
        with mock.patch.dict(sys.modules, blocker):
            with self.assertRaises(ImportError) as ctx:
                call()
        self.assertIn("uv sync --extra ml", str(ctx.exception))
        # The error must be chained from the underlying ModuleNotFoundError.
        self.assertIsInstance(ctx.exception.__cause__, ModuleNotFoundError)

    def test_model_agent_requires_ml(self):
        from agent import ModelAgent

        self._assert_missing_ml_guard(lambda: ModelAgent("dummy.keras"))

    def test_create_discard_model_requires_ml(self):
        from agent import create_discard_model

        self._assert_missing_ml_guard(create_discard_model)

    def test_load_model_requires_ml(self):
        from agent import load_model

        self._assert_missing_ml_guard(lambda: load_model("nonexistent.keras"))

    def test_train_requires_ml(self):
        from agent import train

        self._assert_missing_ml_guard(lambda: train("missing_data.npy", "missing_labels.npy"))

    def test_split_data_requires_ml(self):
        from agent import split_data

        data = np.zeros((2, 26, 34))
        labels = np.zeros((2, 34))
        self._assert_missing_ml_guard(lambda: split_data(data, labels))


if __name__ == "__main__":
    unittest.main()
