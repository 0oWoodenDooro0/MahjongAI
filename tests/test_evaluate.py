"""Tests for agent.evaluate multi-agent head-to-head arena, offline metrics, and report CLI."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent import AlgorithmAgent, RandomAgent
from agent.evaluate import MatchResult
from env import mahjong_v0

REPO_ROOT = Path(__file__).resolve().parent.parent


class EvaluateMatchupTest(unittest.TestCase):
    def test_wilson_interval_bounds(self):
        from agent.evaluate import wilson_interval

        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))
        low, high = wilson_interval(50, 100)
        self.assertGreater(low, 0.39)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertLess(high, 0.61)
        self.assertAlmostEqual(low + high, 1.0, places=6)

        low_all, high_all = wilson_interval(10, 10)
        self.assertGreater(low_all, 0.5)
        self.assertLessEqual(high_all, 1.0)

    def test_play_match_tracks_winner_deal_in_self_draw_and_rewards(self):
        from agent.evaluate import play_match

        seats = [AlgorithmAgent(), RandomAgent(), RandomAgent(), RandomAgent()]
        saw_win = False
        for seed in range(20):
            res = play_match(seats, seed=seed)
            self.assertGreater(res.move_count, 0)
            self.assertEqual(len(res.rewards), 4)
            if res.winner_seat is not None:
                saw_win = True
                self.assertIn(res.winner_seat, (0, 1, 2, 3))
                for seat_idx, r in enumerate(res.rewards):
                    self.assertEqual(r, 1.0 if seat_idx == res.winner_seat else -1.0)
                if res.self_draw:
                    self.assertIsNone(res.deal_in_seat)
                else:
                    self.assertIsNotNone(res.deal_in_seat)
                    self.assertNotEqual(res.deal_in_seat, res.winner_seat)
            else:
                self.assertEqual(res.rewards, (0.0, 0.0, 0.0, 0.0))
                self.assertFalse(res.self_draw)
                self.assertIsNone(res.deal_in_seat)

        self.assertTrue(saw_win, "Expected at least one win across 20 Algorithm vs Random games")

    def test_evaluate_matchup_rotates_seats_and_aggregates_counts(self):
        from agent.evaluate import evaluate_matchup

        recorded_seat_orders: list[tuple[str, ...]] = []

        def _fake_play(seat_agents, *, seed=None):
            from agent.evaluate import MatchResult

            recorded_seat_orders.append(tuple(type(a).__name__ for a in seat_agents))
            cand_seat = next(i for i, a in enumerate(seat_agents) if isinstance(a, AlgorithmAgent))
            if seed % 4 == 0:
                rewards = tuple(1.0 if i == cand_seat else -1.0 for i in range(4))
                ms = tuple(1.0 if i == cand_seat else 0.1 for i in range(4))
                return MatchResult(cand_seat, None, True, 40, rewards, ms)
            if seed % 4 == 1:
                loser = (cand_seat + 1) % 4
                rewards = tuple(1.0 if i == cand_seat else -1.0 for i in range(4))
                ms = tuple(2.0 if i == cand_seat else 0.1 for i in range(4))
                return MatchResult(cand_seat, loser, False, 50, rewards, ms)
            if seed % 4 == 2:
                opp_winner = (cand_seat + 1) % 4
                rewards = tuple(1.0 if i == opp_winner else -1.0 for i in range(4))
                ms = tuple(3.0 if i == cand_seat else 0.1 for i in range(4))
                return MatchResult(opp_winner, cand_seat, False, 60, rewards, ms)
            ms = tuple(4.0 if i == cand_seat else 0.1 for i in range(4))
            return MatchResult(None, None, False, 80, (0.0, 0.0, 0.0, 0.0), ms)

        with (
            mock.patch("agent.evaluate.play_match", side_effect=_fake_play),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            summary = evaluate_matchup(
                candidate_name="AlgorithmAgent",
                candidate_agent=AlgorithmAgent(),
                opponent_name="RandomAgent",
                opponent_agent=RandomAgent(),
                episodes=8,
                seed=100,
                rotate_seats=True,
            )

        self.assertEqual(
            [order.index("AlgorithmAgent") for order in recorded_seat_orders],
            [0, 1, 2, 3, 0, 1, 2, 3],
        )
        self.assertEqual(summary.episodes, 8)
        self.assertEqual(summary.wins, 4)
        self.assertEqual(summary.self_draw_wins, 2)
        self.assertEqual(summary.discard_wins, 2)
        self.assertEqual(summary.deal_ins, 2)
        self.assertEqual(summary.draws, 2)
        self.assertAlmostEqual(summary.win_rate, 0.5)
        self.assertAlmostEqual(summary.deal_in_rate, 0.25)
        self.assertAlmostEqual(summary.draw_rate, 0.25)
        self.assertAlmostEqual(summary.mean_reward, 0.25)
        self.assertAlmostEqual(summary.avg_win_moves, 45.0)
        self.assertAlmostEqual(summary.avg_inference_ms, 2.5)
        self.assertLess(summary.win_rate_ci_low, summary.win_rate)
        self.assertGreater(summary.win_rate_ci_high, summary.win_rate)


class ParityDiagnosticsTest(unittest.TestCase):
    """Parity-delta & deal-in-share diagnostics for head-to-head matchups."""

    @staticmethod
    def _fake_play(seat_agents, *, seed=None):
        """Deterministic 8-phase cycle: phases 0/2 candidate self-draw win,
        1 candidate deal-in win, 3/6 opponent self-draw win, 4 opponent win
        via deal-in on candidate, 5/7 draw.  -> wins=3, deal_ins=1, draws=2.
        """
        phase = seed % 8
        cand = seed % 4
        ms = (0.1, 0.1, 0.1, 0.1)

        def _rewards(winner_seat):
            return tuple(1.0 if i == winner_seat else -1.0 for i in range(4))

        if phase in (0, 2):
            return MatchResult(cand, None, True, 30 + phase, _rewards(cand), ms)
        if phase == 1:
            return MatchResult(cand, (cand + 2) % 4, False, 31, _rewards(cand), ms)
        if phase in (3, 6):
            opp = (cand + 1) % 4
            return MatchResult(opp, None, True, 33, _rewards(opp), ms)
        if phase == 4:
            opp = (cand + 1) % 4
            return MatchResult(opp, cand, False, 34, _rewards(opp), ms)
        return MatchResult(None, None, False, 35, (0.0, 0.0, 0.0, 0.0), ms)

    def test_parity_formulas_and_deltas_are_exact(self):
        from agent.evaluate import evaluate_matchup

        with (
            mock.patch("agent.evaluate.play_match", side_effect=self._fake_play),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            summary = evaluate_matchup(
                candidate_name="AlgorithmAgent",
                candidate_agent=AlgorithmAgent(),
                opponent_name="RandomAgent",
                opponent_agent=RandomAgent(),
                episodes=8,
                seed=0,
                rotate_seats=True,
            )

        self.assertEqual(summary.wins, 3)
        self.assertEqual(summary.deal_ins, 1)
        self.assertEqual(summary.draws, 2)
        # opponent_wins = episodes - wins - draws
        self.assertEqual(summary.opponent_wins, 8 - 3 - 2)

        self.assertAlmostEqual(summary.win_rate, 3 / 8, places=10)
        self.assertAlmostEqual(summary.draw_rate, 2 / 8, places=10)
        self.assertAlmostEqual(summary.parity_win_rate, (1.0 - 2 / 8) / 4.0, places=10)
        self.assertAlmostEqual(
            summary.win_rate_delta_vs_parity,
            3 / 8 - (1.0 - 2 / 8) / 4.0,
            places=10,
        )
        # reward_sum = 3*(+1) + 3*(-1) + 2*0 = 0
        self.assertAlmostEqual(summary.mean_reward, 0.0, places=10)
        self.assertAlmostEqual(summary.parity_mean_reward, -0.5 * (1.0 - 2 / 8), places=10)
        self.assertAlmostEqual(
            summary.mean_reward_delta_vs_parity,
            0.0 - (-0.5 * (1.0 - 2 / 8)),
            places=10,
        )
        self.assertAlmostEqual(summary.deal_in_share_of_opp_wins, 1 / 3, places=10)

    def test_deal_in_share_is_zero_when_no_opponent_wins(self):
        from agent.evaluate import evaluate_matchup

        def _all_candidate_wins(seat_agents, *, seed=None):
            cand = seed % 4
            rewards = tuple(1.0 if i == cand else -1.0 for i in range(4))
            return MatchResult(cand, None, True, 40, rewards, (0.1, 0.1, 0.1, 0.1))

        with (
            mock.patch("agent.evaluate.play_match", side_effect=_all_candidate_wins),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            summary = evaluate_matchup(
                candidate_name="AlgorithmAgent",
                candidate_agent=AlgorithmAgent(),
                opponent_name="RandomAgent",
                opponent_agent=RandomAgent(),
                episodes=4,
                seed=0,
                rotate_seats=True,
            )

        self.assertEqual(summary.wins, 4)
        self.assertEqual(summary.opponent_wins, 0)
        self.assertEqual(summary.deal_in_share_of_opp_wins, 0.0)
        # draw_rate = 0 -> parity baseline is a uniform 25% win / -0.5 reward.
        self.assertAlmostEqual(summary.parity_win_rate, 0.25, places=10)
        self.assertAlmostEqual(summary.parity_mean_reward, -0.5, places=10)
        self.assertAlmostEqual(summary.win_rate_delta_vs_parity, 0.75, places=10)
        self.assertAlmostEqual(summary.mean_reward_delta_vs_parity, 1.5, places=10)


class OfflineEvaluationTest(unittest.TestCase):
    def test_evaluate_offline_predictions_computes_raw_and_masked_top_k(self):
        from agent.evaluate import evaluate_offline_predictions

        obs = np.zeros((2, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
        # Sample 0: legal hand has tiles {2, 5, 9}, label is tile 5.
        # Model puts highest prob on illegal tile 0 (0.6), second highest on legal tile 5 (0.25).
        obs[0, 0, [2, 5, 9]] = 1
        # Sample 1: legal hand has tiles {1, 3, 7, 10}, label is tile 7.
        # Model puts highest prob on legal tile 7 (0.5).
        obs[1, 0, [1, 3, 7, 10]] = 1

        labels = np.zeros((2, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
        labels[0, 5] = 1
        labels[1, 7] = 1

        probs = np.zeros((2, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.float32)
        probs[0, 0] = 0.60
        probs[0, 5] = 0.25
        probs[0, 2] = 0.10
        probs[0, 9] = 0.05
        probs[1, 7] = 0.50
        probs[1, 1] = 0.30
        probs[1, 3] = 0.15
        probs[1, 10] = 0.05

        fake_model = mock.Mock()
        fake_model.predict.return_value = probs

        metrics = evaluate_offline_predictions(fake_model, obs, labels, batch_size=2)
        self.assertEqual(metrics.samples, 2)
        self.assertAlmostEqual(metrics.raw_top1, 0.5)
        self.assertAlmostEqual(metrics.raw_top3, 1.0)
        self.assertAlmostEqual(metrics.masked_top1, 1.0)
        self.assertAlmostEqual(metrics.masked_top3, 1.0)
        self.assertAlmostEqual(metrics.legal_tile_mass, 0.70, places=5)
        # Legacy 34-class breakdown has 2 discard samples and 0 call samples.
        self.assertEqual(metrics.discard_samples, 2)
        self.assertAlmostEqual(metrics.discard_masked_top1, 1.0)
        self.assertAlmostEqual(metrics.discard_masked_top3, 1.0)
        self.assertEqual(metrics.call_samples, 0)
        self.assertIsNone(metrics.call_masked_top1)
        self.assertIsNone(metrics.call_masked_top3)

    def test_evaluate_offline_predictions_unified_39_action_logits_and_breakdown(self):
        from agent.evaluate import evaluate_offline_predictions

        n = 4
        obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
        labels = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
        masks = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
        logits = np.full((n, mahjong_v0.ACTION_SPACE_SIZE), -10.0, dtype=np.float32)

        # Sample 0 (discard, correct): legal {2, 5}, target 5, illegal 35 has huge logit.
        labels[0, 5] = 1
        masks[0, [2, 5]] = 1
        logits[0, 35] = 50.0
        logits[0, 5] = 2.0
        logits[0, 2] = 0.0

        # Sample 1 (discard, wrong): legal {1, 3}, target 1, pred picks 3.
        labels[1, 1] = 1
        masks[1, [1, 3]] = 1
        logits[1, 3] = 2.0
        logits[1, 1] = 0.0

        # Sample 2 (call/pass, correct): legal {PASS=34, PONG=36}, target PONG.
        labels[2, mahjong_v0.PONG_ACTION] = 1
        masks[2, [mahjong_v0.PASS_ACTION, mahjong_v0.PONG_ACTION]] = 1
        logits[2, mahjong_v0.PONG_ACTION] = 3.0
        logits[2, mahjong_v0.PASS_ACTION] = 1.0

        # Sample 3 (call/pass, correct): legal {PASS=34, CHOW=35}, target PASS.
        labels[3, mahjong_v0.PASS_ACTION] = 1
        masks[3, [mahjong_v0.PASS_ACTION, mahjong_v0.CHOW_ACTION]] = 1
        logits[3, mahjong_v0.PASS_ACTION] = 2.5
        logits[3, mahjong_v0.CHOW_ACTION] = -0.5

        fake_model = mock.Mock()
        fake_model.predict.return_value = logits

        # Missing masks for 39-action must fail fast.
        with self.assertRaises(ValueError):
            evaluate_offline_predictions(fake_model, obs, labels, batch_size=2)

        metrics = evaluate_offline_predictions(
            fake_model, obs, labels, action_masks=masks, batch_size=2
        )
        self.assertEqual(metrics.samples, 4)
        self.assertAlmostEqual(metrics.masked_top1, 0.75)
        self.assertAlmostEqual(metrics.discard_samples, 2)
        self.assertAlmostEqual(metrics.discard_masked_top1, 0.5)
        self.assertEqual(metrics.call_samples, 2)
        self.assertAlmostEqual(metrics.call_masked_top1, 1.0)
        # Sample 0 has almost all raw softmax mass on illegal action 35 (~0.0 legal mass),
        # while samples 1-3 have ~1.0 legal mass -> average ~0.75.
        self.assertGreater(metrics.legal_tile_mass, 0.7)
        self.assertLess(metrics.legal_tile_mass, 0.8)

    def test_render_markdown_report_includes_discard_and_call_breakdown(self):
        from agent.evaluate import OfflineMetrics, render_markdown_report

        offline = OfflineMetrics(
            samples=100,
            raw_top1=0.5,
            raw_top3=0.8,
            masked_top1=0.72,
            masked_top3=0.91,
            legal_tile_mass=0.85,
            discard_samples=80,
            discard_masked_top1=0.6875,
            discard_masked_top3=0.9,
            call_samples=20,
            call_masked_top1=0.85,
            call_masked_top3=0.95,
        )
        md = render_markdown_report(
            model_path=Path("m.keras"),
            training_state={},
            offline=offline,
            matchups=[],
            generated_at="2027-01-01T00:00:00Z",
        )
        self.assertIn("Discard Masked Top-1", md)
        self.assertIn("Call/Pass Masked Top-1", md)
        self.assertIn("68.75%", md)
        self.assertIn("85.00%", md)

    def test_main_evaluates_unified_39_action_dataset_with_masks(self):
        from agent import evaluate

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "discard_model.keras").write_text("fake", encoding="utf-8")
            n = 10
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            labels = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            masks = np.zeros((n, mahjong_v0.ACTION_SPACE_SIZE), dtype=np.int8)
            for i in range(n):
                if i % 2 == 0:
                    labels[i, 0] = 1
                    masks[i, [0, 1]] = 1
                else:
                    labels[i, mahjong_v0.PASS_ACTION] = 1
                    masks[i, [mahjong_v0.PASS_ACTION, mahjong_v0.PONG_ACTION]] = 1
            np.save(root / "discard_data.npy", obs)
            np.save(root / "discard_labels.npy", labels)
            np.save(root / "action_masks.npy", masks)
            np.save(root / "discard_episodes.npy", np.repeat(np.arange(5, dtype=np.int32), 2))

            fake_model = mock.Mock()
            fake_model.predict.side_effect = lambda x, **_kw: np.zeros(
                (len(x), mahjong_v0.ACTION_SPACE_SIZE), dtype=np.float32
            )
            stub_agent = AlgorithmAgent()
            stub_agent.discard_model = fake_model
            fake_matchup = evaluate.MatchupSummary(
                label="m", candidate="c", opponent="o", episodes=4, seed=5000, rotate_seats=True,
                wins=0, self_draw_wins=0, discard_wins=0, deal_ins=0, draws=4,
                win_rate=0.0, win_rate_ci_low=0.0, win_rate_ci_high=0.0,
                deal_in_rate=0.0, draw_rate=1.0, mean_reward=0.0, avg_win_moves=0.0, avg_inference_ms=0.0,
                opponent_wins=0, parity_win_rate=0.0, win_rate_delta_vs_parity=0.0,
                parity_mean_reward=0.0, mean_reward_delta_vs_parity=0.0, deal_in_share_of_opp_wins=0.0,
            )
            with (
                mock.patch("agent.evaluate.ModelAgent", return_value=stub_agent),
                mock.patch("agent.evaluate.evaluate_matchup", return_value=fake_matchup),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = evaluate.main(["--output-dir", str(root), "--episodes", "4", "--split-seed", "42"])
            self.assertEqual(rc, 0)
            payload = json.loads((root / "eval" / "eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["offline"]["samples"], 2)
            self.assertEqual(payload["offline"]["discard_samples"], 1)
            self.assertEqual(payload["offline"]["call_samples"], 1)

    def test_select_test_split_matches_agent_split_data(self):
        from agent import agent as agent_module
        from agent.evaluate import select_test_split
        from tests._agent_fakes import FakeDataset

        n = 50
        x = np.arange(n, dtype=np.int32).reshape(n, 1, 1)
        y = np.arange(n, dtype=np.int32).reshape(n, 1)
        test_x, test_y = select_test_split(x, y, test_rate=0.2, validation_rate=0.1, seed=42)

        with mock.patch.object(agent_module, "_require_ml", return_value=(None, FakeDataset)):
            _train_ds, _val_ds, expected_test_ds = agent_module.split_data(
                x, y, test_rate=0.2, validation_rate=0.1, seed=42
            )
        np.testing.assert_array_equal(test_x, expected_test_ds.data)
        np.testing.assert_array_equal(test_y, expected_test_ds.labels)

    def test_select_test_split_with_episode_ids_matches_agent_split_data(self):
        from agent import agent as agent_module
        from agent.evaluate import select_test_split
        from tests._agent_fakes import FakeDataset

        # 10 episodes of varying lengths (2..4 samples each).
        episode_ids = np.array(
            [ep for ep in range(10) for _ in range(2 + (ep % 3))],
            dtype=np.int32,
        )
        n = len(episode_ids)
        x = np.arange(n, dtype=np.int32).reshape(n, 1, 1)
        y = episode_ids.reshape(n, 1)

        test_x, test_y = select_test_split(
            x, y, test_rate=0.2, validation_rate=0.1, seed=17, episode_ids=episode_ids
        )
        with mock.patch.object(agent_module, "_require_ml", return_value=(None, FakeDataset)):
            train_ds, val_ds, expected_test_ds = agent_module.split_data(
                x, y, test_rate=0.2, validation_rate=0.1, seed=17, episode_ids=episode_ids
            )
        np.testing.assert_array_equal(test_x, expected_test_ds.data)
        np.testing.assert_array_equal(test_y, expected_test_ds.labels)
        test_eps = set(test_y[:, 0].tolist())
        train_eps = set(train_ds.labels[:, 0].tolist())
        val_eps = set(val_ds.labels[:, 0].tolist())
        self.assertEqual(len(test_eps), 2)
        self.assertEqual(test_eps & train_eps, set())
        self.assertEqual(test_eps & val_eps, set())


class EvaluateCliAndReportTest(unittest.TestCase):
    def test_main_writes_markdown_and_json_reports_and_fails_fast_if_model_missing(self):
        from agent import evaluate

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                evaluate.main(["--output-dir", str(root), "--episodes", "4"])

            model_path = root / "discard_model.keras"
            model_path.write_text("fake-model", encoding="utf-8")
            (root / "training_state.json").write_text(
                json.dumps(
                    {
                        "completed_epoch": 25,
                        "best_val_categorical_accuracy": 0.625,
                        "best_epoch": 20,
                        "learning_rate": 0.0001,
                    }
                ),
                encoding="utf-8",
            )
            obs = np.zeros((10, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            obs[:, 0, 0] = 1
            obs[:, 0, 1] = 1
            labels = np.zeros((10, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            labels[:, 0] = 1
            np.save(root / "discard_data.npy", obs)
            np.save(root / "discard_labels.npy", labels)

            fake_probs = np.zeros((2, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.float32)
            fake_probs[:, 0] = 0.9
            fake_probs[:, 1] = 0.1
            fake_model = mock.Mock()
            fake_model.predict.return_value = fake_probs

            stub_model_agent = AlgorithmAgent()
            stub_model_agent.discard_model = fake_model

            with (
                mock.patch("agent.evaluate.ModelAgent", return_value=stub_model_agent),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = evaluate.main(
                    [
                        "--output-dir",
                        str(root),
                        "--episodes",
                        "4",
                        "--seed",
                        "5000",
                    ]
                )

            self.assertEqual(rc, 0)
            md_path = root / "eval" / "eval_report.md"
            json_path = root / "eval" / "eval_report.json"
            self.assertTrue(md_path.is_file())
            self.assertTrue(json_path.is_file())

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Masked Top-1", md_text)
            self.assertIn("ModelAgent vs 3 RandomAgent", md_text)
            self.assertIn("ModelAgent vs 3 AlgorithmAgent", md_text)
            self.assertIn("AlgorithmAgent vs 3 RandomAgent", md_text)
            # Default matchup list stays backwards-compatible (no ShantenAgent).
            self.assertNotIn("ShantenAgent", md_text)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["training_state"]["completed_epoch"], 25)
            self.assertEqual(payload["offline"]["samples"], 2)
            self.assertAlmostEqual(payload["offline"]["masked_top1"], 1.0)
            self.assertEqual(len(payload["matchups"]), 3)

    def test_main_uses_episodes_file_for_offline_split_and_warns_when_legacy_missing(self):
        from agent import evaluate

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model_path = root / "discard_model.keras"
            model_path.write_text("fake-model", encoding="utf-8")

            # 5 episodes with varying lengths: 2, 3, 4, 2, 5 (= 16 samples total).
            # With test_rate=0.2, grouped split holds out 1 whole episode (not int(16*0.2)=3).
            ep_lengths = [2, 3, 4, 2, 5]
            episode_ids = np.array(
                [ep for ep, length in enumerate(ep_lengths) for _ in range(length)],
                dtype=np.int32,
            )
            n = len(episode_ids)
            obs = np.zeros((n, *mahjong_v0.OBSERVATION_SHAPE), dtype=np.int8)
            obs[:, 0, 0] = 1
            labels = np.zeros((n, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            labels[:, 0] = 1
            np.save(root / "discard_data.npy", obs)
            np.save(root / "discard_labels.npy", labels)

            # Legacy case (no discard_episodes.npy): warns on stderr, uses sample-level (3 samples).
            fake_matchup = evaluate.MatchupSummary(
                label="m", candidate="c", opponent="o", episodes=4, seed=5000, rotate_seats=True,
                wins=0, self_draw_wins=0, discard_wins=0, deal_ins=0, draws=4,
                win_rate=0.0, win_rate_ci_low=0.0, win_rate_ci_high=0.0,
                deal_in_rate=0.0, draw_rate=1.0, mean_reward=0.0, avg_win_moves=0.0, avg_inference_ms=0.0,
                opponent_wins=0, parity_win_rate=0.0, win_rate_delta_vs_parity=0.0,
                parity_mean_reward=0.0, mean_reward_delta_vs_parity=0.0,
                deal_in_share_of_opp_wins=0.0,
            )
            fake_model_legacy = mock.Mock()
            fake_model_legacy.predict.side_effect = lambda x, **_kw: np.tile(
                np.eye(1, mahjong_v0.NUM_TILE_ACTIONS, 0, dtype=np.float32), (len(x), 1)
            )
            stub_agent = AlgorithmAgent()
            stub_agent.discard_model = fake_model_legacy
            stderr_legacy = io.StringIO()
            with (
                mock.patch("agent.evaluate.ModelAgent", return_value=stub_agent),
                mock.patch("agent.evaluate.evaluate_matchup", return_value=fake_matchup),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_legacy),
            ):
                rc = evaluate.main(["--output-dir", str(root), "--episodes", "4", "--split-seed", "42"])
            self.assertEqual(rc, 0)
            self.assertIn("warning", stderr_legacy.getvalue().lower())
            legacy_payload = json.loads((root / "eval" / "eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(legacy_payload["offline"]["samples"], int(n * 0.2))

            # Grouped case: explicit --episodes-path matches split_indices exactly with no warning.
            custom_ep = root / "meta" / "episodes.npy"
            custom_ep.parent.mkdir(parents=True, exist_ok=True)
            np.save(custom_ep, episode_ids)
            masks = np.zeros((n, mahjong_v0.NUM_TILE_ACTIONS), dtype=np.int8)
            masks[:, 0] = 1
            np.save(root / "action_masks.npy", masks)
            from agent.agent import split_indices

            _tr, _va, expected_test_idx = split_indices(
                n, test_rate=0.2, validation_rate=0.1, seed=42, episode_ids=episode_ids
            )
            stderr_grouped = io.StringIO()
            with (
                mock.patch("agent.evaluate.ModelAgent", return_value=stub_agent),
                mock.patch("agent.evaluate.evaluate_matchup", return_value=fake_matchup),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr_grouped),
            ):
                rc = evaluate.main([
                    "--output-dir", str(root), "--episodes", "4", "--split-seed", "42",
                    "--episodes-path", str(custom_ep),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(stderr_grouped.getvalue(), "")
            grouped_payload = json.loads((root / "eval" / "eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(grouped_payload["offline"]["samples"], len(expected_test_idx))

            # Missing explicit --episodes-path fails fast.
            with mock.patch("agent.evaluate.ModelAgent", return_value=stub_agent):
                with self.assertRaises(FileNotFoundError):
                    evaluate.main([
                        "--output-dir", str(root), "--episodes", "4",
                        "--episodes-path", str(root / "missing.npy"),
                    ])

    def test_default_episodes_is_200_and_opponents_flag_validates(self):
        from agent import evaluate

        self.assertEqual(evaluate.DEFAULT_EVAL_EPISODES, 200)
        self.assertEqual(evaluate.DEFAULT_EVAL_EPISODES % 4, 0)
        parser = evaluate._build_parser()
        self.assertEqual(parser.parse_args([]).episodes, 200)
        self.assertEqual(parser.parse_args([]).opponents, "random,algorithm")
        self.assertEqual(
            evaluate._parse_opponents("random, shanten ,algorithm"),
            ("random", "shanten", "algorithm"),
        )
        with self.assertRaises(ValueError):
            evaluate._parse_opponents("bogus")
        with self.assertRaises(ValueError):
            evaluate._parse_opponents("")
        with self.assertRaises(ValueError):
            evaluate.main(["--output-dir", "/nonexistent-eval-dir", "--opponents", "bogus"])

    def test_main_with_shanten_opponent_renders_parity_sections(self):
        from agent import evaluate

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "discard_model.keras").write_text("fake-model", encoding="utf-8")
            stub_model_agent = AlgorithmAgent()

            with (
                mock.patch("agent.evaluate.ModelAgent", return_value=stub_model_agent),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = evaluate.main(
                    [
                        "--output-dir",
                        str(root),
                        "--episodes",
                        "4",
                        "--opponents",
                        "random,shanten",
                        "--skip-offline",
                    ]
                )
            self.assertEqual(rc, 0)

            md_text = (root / "eval" / "eval_report.md").read_text(encoding="utf-8")
            self.assertIn("ModelAgent vs 3 RandomAgent", md_text)
            self.assertIn("ModelAgent vs 3 ShantenAgent", md_text)
            self.assertIn("Parity", md_text)
            self.assertIn("Deal-In Share", md_text)

            payload = json.loads((root / "eval" / "eval_report.json").read_text(encoding="utf-8"))
            opponents = {m["opponent"] for m in payload["matchups"]}
            self.assertEqual(opponents, {"RandomAgent", "ShantenAgent"})
            for matchup in payload["matchups"]:
                for key in (
                    "opponent_wins",
                    "parity_win_rate",
                    "win_rate_delta_vs_parity",
                    "parity_mean_reward",
                    "mean_reward_delta_vs_parity",
                    "deal_in_share_of_opp_wins",
                ):
                    self.assertIn(key, matchup)

    def test_script_and_entry_point_help_work_without_ml(self):
        script_file = REPO_ROOT / "scripts" / "evaluate.py"
        self.assertTrue(script_file.is_file(), f"Expected wrapper script at {script_file}")
        for cmd in (
            [sys.executable, str(script_file), "--help"],
            [str(Path(sys.executable).parent / "mahjong-eval"), "--help"],
        ):
            with self.subTest(cmd=cmd):
                res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("--episodes", res.stdout)
                self.assertIn("--model-path", res.stdout)


if __name__ == "__main__":
    unittest.main()
