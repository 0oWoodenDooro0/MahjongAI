import contextlib
import io
import random
import warnings
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo.test import api_test

from agent import AlgorithmAgent, ModelAgent, RandomAgent, create_discard_model, run_in_agent
from env import mahjong_v0
from mahjong import Action, Tile, TripletMeld

# The optional [ml] extra (keras + tensorflow) backs ModelAgent/checkpoint code paths;
# the canonical core-only environment must not require it.
_ML_EXTRA_INSTALLED = find_spec("keras") is not None and find_spec("tensorflow") is not None


class TestMahjongEnv(TestCase):
    def test_official_pettingzoo_api_test(self):
        for factory in (mahjong_v0.env, mahjong_v0.raw_env):
            with self.subTest(env=factory.__name__):
                random_state = random.getstate()
                np_state = np.random.get_state()
                env = factory()
                try:
                    random.seed(0)
                    np.random.seed(0)
                    for agent in env.possible_agents:
                        env.action_space(agent).seed(0)
                        env.observation_space(agent).seed(0)
                    buffer = io.StringIO()
                    with contextlib.redirect_stdout(buffer):
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                message=(
                                    r"^Observation space for each agent probably should be "
                                    r"gymnasium\.spaces\.box or gymnasium\.spaces\.discrete$"
                                ),
                                category=UserWarning,
                            )
                            warnings.filterwarnings(
                                "ignore",
                                message=r"^Observation is not a NumPy array$",
                                category=UserWarning,
                            )
                            api_test(env, num_cycles=1000)
                    self.assertIn("Passed API test", buffer.getvalue())
                finally:
                    env.close()
                    random.setstate(random_state)
                    np.random.set_state(np_state)

    def test_metadata_and_spaces(self):
        env = mahjong_v0.raw_env()
        self.assertEqual(env.metadata["name"], "mahjong_env_v0")
        self.assertIn("human", env.metadata["render_modes"])
        self.assertEqual(
            env.possible_agents, ["player_0", "player_1", "player_2", "player_3"]
        )
        self.assertEqual(mahjong_v0.OBSERVATION_SHAPE, (26, 34))
        self.assertEqual(mahjong_v0.OBSERVATION_CHANNELS, 26)

        env.reset(seed=0)
        for agent in env.possible_agents:
            obs_space = env.observation_space(agent)
            act_space = env.action_space(agent)
            self.assertIsInstance(obs_space, Dict)
            self.assertIsInstance(obs_space["observation"], Box)
            self.assertEqual(obs_space["observation"].shape, (26, 34))
            self.assertEqual(obs_space["observation"].dtype, np.int8)
            self.assertIsInstance(obs_space["action_mask"], Box)
            self.assertEqual(obs_space["action_mask"].shape, (39,))
            self.assertEqual(obs_space["action_mask"].dtype, np.int8)
            self.assertIsInstance(act_space, Discrete)
            self.assertEqual(act_space.n, 39)
            self.assertTrue(obs_space.contains(env.observe(agent)))
        env.close()

    def test_reset_seed_is_deterministic(self):
        random_state = random.getstate()
        env1 = mahjong_v0.env()
        env2 = mahjong_v0.env()
        try:
            random.seed(111)
            env1.reset(seed=42)
            random.seed(222)
            env2.reset(seed=42)

            self.assertEqual(env1.agent_selection, env2.agent_selection)
            for agent in env1.possible_agents:
                obs1 = env1.observe(agent)
                obs2 = env2.observe(agent)
                np.testing.assert_array_equal(obs1["observation"], obs2["observation"])
                np.testing.assert_array_equal(obs1["action_mask"], obs2["action_mask"])

            for _ in range(15):
                agent = env1.agent_selection
                self.assertEqual(agent, env2.agent_selection)
                obs1, rew1, term1, trunc1, _ = env1.last()
                obs2, rew2, term2, trunc2, _ = env2.last()
                np.testing.assert_array_equal(obs1["observation"], obs2["observation"])
                np.testing.assert_array_equal(obs1["action_mask"], obs2["action_mask"])
                self.assertEqual((rew1, term1, trunc1), (rew2, term2, trunc2))
                if term1 or trunc1:
                    env1.step(None)
                    env2.step(None)
                    if not env1.agents:
                        break
                else:
                    action = int(np.flatnonzero(obs1["action_mask"])[0])
                    env1.step(action)
                    env2.step(action)
        finally:
            env1.close()
            env2.close()
            random.setstate(random_state)

    def test_render_mode_none_is_quiet_and_human_mode_prints_state(self):
        env = mahjong_v0.env(render_mode=None)
        try:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                env.reset(seed=0)
                obs, _, _, _, _ = env.last()
                env.step(int(np.flatnonzero(obs["action_mask"])[0]))
            self.assertEqual(buffer.getvalue(), "")
        finally:
            env.close()

        env = mahjong_v0.env(render_mode="human")
        try:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                env.reset(seed=0)
                after_reset = buffer.getvalue()
                obs, _, _, _, _ = env.last()
                env.step(int(np.flatnonzero(obs["action_mask"])[0]))
            after_step = buffer.getvalue()
            self.assertNotEqual(after_reset, "")
            self.assertGreater(len(after_step), len(after_reset))
        finally:
            env.close()

    def test_terminal_step_emits_rewards_terminations_and_observations_on_win(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        # Set up a discard from player_0 that lets player_1 win on Tile.Dragon1.
        env.game.players[0].hand.tiles = [
            Tile.Dragon1,
            Tile.C1, Tile.C3, Tile.C5, Tile.C7, Tile.C9,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5, Tile.B7, Tile.B9,
            Tile.W4,
        ]
        env.game.players[1].hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1,
        ]
        env.game.players[2].hand.tiles = [Tile.Dragon3] * 16
        env.game.players[3].hand.tiles = [Tile.Dragon2] * 16

        self.assertEqual(env.agent_selection, "player_0")
        env.step(int(Tile.Dragon1))

        self.assertEqual(env.agent_selection, "player_1")
        obs, reward, terminated, truncated, info = env.last()
        self.assertEqual(info["action_type"], Action.WIN)
        self.assertEqual(obs["action_mask"][mahjong_v0.WIN_ACTION], 1)
        self.assertEqual(obs["action_mask"][mahjong_v0.PASS_ACTION], 1)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

        env.step(mahjong_v0.WIN_ACTION)
        self.assertTrue(env.game.over)
        self.assertEqual(set(env.agents), set(env.possible_agents))

        seen_terminal: dict[str, tuple[float, bool, bool]] = {}
        for agent in env.agent_iter(max_iter=10):
            term_obs, term_rew, term_done, term_trunc, term_info = env.last()
            self.assertTrue(env.observation_space(agent).contains(term_obs))
            self.assertIsInstance(term_info, dict)
            self.assertIn("hand", term_info)
            self.assertIn("dark", term_info)
            seen_terminal[agent] = (term_rew, term_done, term_trunc)
            env.step(None)

        self.assertEqual(env.agents, [])
        self.assertEqual(
            seen_terminal,
            {
                "player_0": (-1.0, True, False),
                "player_1": (1.0, True, False),
                "player_2": (-1.0, True, False),
                "player_3": (-1.0, True, False),
            },
        )
        env.close()

    def test_terminal_step_emits_zero_rewards_on_wall_draw(self):
        env = mahjong_v0.env()
        env.reset(seed=0)
        seen_terminal: dict[str, tuple[float, bool, bool]] = {}
        for agent in env.agent_iter(max_iter=2000):
            obs, rew, term, trunc, info = env.last()
            self.assertTrue(env.observation_space(agent).contains(obs))
            self.assertIsInstance(info, dict)
            if term or trunc:
                seen_terminal[agent] = (rew, term, trunc)
                env.step(None)
            else:
                mask = obs["action_mask"]
                if mask[mahjong_v0.PASS_ACTION] == 1:
                    env.step(mahjong_v0.PASS_ACTION)
                else:
                    env.step(int(np.flatnonzero(mask)[0]))

        self.assertEqual(env.agents, [])
        self.assertFalse(bool(env.unwrapped.game.state["win"]))
        self.assertEqual(
            seen_terminal,
            {
                "player_0": (0.0, True, False),
                "player_1": (0.0, True, False),
                "player_2": (0.0, True, False),
                "player_3": (0.0, True, False),
            },
        )
        env.close()

    def test_illegal_action_raises_value_error(self):
        env = mahjong_v0.env()
        env.reset(seed=0)
        obs, _, _, _, _ = env.last()
        illegal_actions = np.flatnonzero(obs["action_mask"] == 0)
        self.assertGreater(len(illegal_actions), 0)
        with self.assertRaises(ValueError):
            env.step(int(illegal_actions[0]))
        env.close()

        raw = mahjong_v0.raw_env()
        raw.reset(seed=0)
        raw_obs, _, _, _, _ = raw.last()
        legal_action = int(np.flatnonzero(raw_obs["action_mask"])[0])
        with self.assertRaises(ValueError):
            raw.step(float(legal_action) + 0.5)
        with self.assertRaises(ValueError):
            raw.step(None)
        raw.close()

    def test_algorithm_and_random_agents_play_complete_episodes(self):
        for policy in (AlgorithmAgent(), RandomAgent()):
            state = run_in_agent(policy, render_mode=None, seed=1)
            self.assertGreater(state["move_count"], 0)
            self.assertGreater(len(state["discard_input"]), 0)
            self.assertEqual(len(state["discard_input"]), len(state["discard_output"]))
            self.assertEqual(len(state["discard_input"]), len(state["action_masks"]))
            self.assertEqual(state["discard_input"][0].shape, (26, 34))
            self.assertEqual(state["discard_output"][0].shape, (39,))
            self.assertEqual(state["action_masks"][0].shape, (39,))

    def test_observation_includes_own_declaration_and_relative_seat_order(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        # Give each seat a distinct declared meld so absolute vs relative order is unambiguous.
        env.game.players[0].declaration.call(TripletMeld((Tile.C1, Tile.C1, Tile.C1)))
        env.game.players[1].declaration.call(TripletMeld((Tile.D2, Tile.D2, Tile.D2)))
        env.game.players[2].declaration.call(TripletMeld((Tile.B3, Tile.B3, Tile.B3)))
        env.game.players[3].declaration.call(TripletMeld((Tile.W4, Tile.W4, Tile.W4)))

        for idx in range(4):
            agent = f"player_{idx}"
            obs = env.observe(agent)["observation"]
            self.assertEqual(obs.shape, (26, 34))
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_OWN_HAND_SLICE],
                env.game.players[idx].hand.observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_OWN_DECLARATION_SLICE],
                env.game.players[idx].declaration.observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_DOWNSTREAM_DECLARATION_SLICE],
                env.game.players[(idx + 1) % 4].declaration.observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_ACROSS_DECLARATION_SLICE],
                env.game.players[(idx + 2) % 4].declaration.observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_UPSTREAM_DECLARATION_SLICE],
                env.game.players[(idx + 3) % 4].declaration.observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_RIVER_SLICE],
                env.game.board.river_observation(),
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_CANDIDATE_TILE_PLANE], np.zeros(34, dtype=np.int8)
            )
            np.testing.assert_array_equal(
                obs[mahjong_v0.OBS_CANDIDATE_MELD_PLANE], np.zeros(34, dtype=np.int8)
            )
        env.close()

    def test_observation_encodes_candidate_chow_options_and_disambiguates_trigger_tile(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        # player_0 discards C5; player_1 holds C3, C4, C5, C6, C7 so three CHOW options are queued:
        # (C3, C4, C5), (C4, C5, C6), (C5, C6, C7).
        env.game.players[0].hand.tiles = [
            Tile.C5,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5, Tile.B7, Tile.B9,
            Tile.W1, Tile.W2, Tile.W3, Tile.W4, Tile.Dragon1, Tile.Dragon2,
        ]
        env.game.players[1].hand.tiles = [
            Tile.C3, Tile.C4, Tile.C5, Tile.C6, Tile.C7,
            Tile.D1, Tile.D4, Tile.D7, Tile.B1, Tile.B4, Tile.B7,
            Tile.W1, Tile.W2, Tile.W3, Tile.Dragon1, Tile.Dragon3,
        ]
        env.game.players[2].hand.tiles = [Tile.Dragon3] * 16
        env.game.players[3].hand.tiles = [Tile.Dragon2] * 16

        # On DISCARD, candidate planes are zero for the acting player.
        discard_obs = env.observe("player_0")["observation"]
        np.testing.assert_array_equal(discard_obs[24], np.zeros(34, dtype=np.int8))
        np.testing.assert_array_equal(discard_obs[25], np.zeros(34, dtype=np.int8))

        env.step(int(Tile.C5))
        expected_melds = [
            (Tile.C3, Tile.C4, Tile.C5),
            (Tile.C4, Tile.C5, Tile.C6),
            (Tile.C5, Tile.C6, Tile.C7),
        ]
        for idx, meld_tiles in enumerate(expected_melds):
            self.assertEqual(env.agent_selection, "player_1")
            obs = env.observe("player_1")["observation"]
            expected_trigger = np.zeros(34, dtype=np.int8)
            expected_trigger[int(Tile.C5)] = 1
            expected_meld = np.zeros(34, dtype=np.int8)
            for t in meld_tiles:
                expected_meld[int(t)] = 1
            np.testing.assert_array_equal(obs[24], expected_trigger)
            np.testing.assert_array_equal(obs[25], expected_meld)

            # Non-acting players must not see player_1's candidate offer.
            for other in ("player_0", "player_2", "player_3"):
                other_obs = env.observe(other)["observation"]
                np.testing.assert_array_equal(other_obs[24], np.zeros(34, dtype=np.int8))
                np.testing.assert_array_equal(other_obs[25], np.zeros(34, dtype=np.int8))

            if idx < len(expected_melds) - 1:
                env.step(mahjong_v0.PASS_ACTION)
        env.close()

    def test_observation_encodes_pong_kong_closed_kong_add_kong_and_win_candidates(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)

        # 1. Closed kong on draw phase (river is empty -> must use next_action["tile"], not river[-1]).
        env.game.players[0].hand.tiles = [
            Tile.W1, Tile.W1, Tile.W1, Tile.W1,
            Tile.C1, Tile.C3, Tile.C5, Tile.C7, Tile.C9,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5,
        ]
        env.game.next_step = env.game.check_draw_next_step()
        env._sync_state_from_game()
        obs = env.observe("player_0")["observation"]
        expected_w1 = np.zeros(34, dtype=np.int8)
        expected_w1[int(Tile.W1)] = 1
        np.testing.assert_array_equal(obs[24], expected_w1)
        np.testing.assert_array_equal(obs[25], expected_w1)

        # 2. Add kong on draw phase.
        env.game.players[0].declaration.call(TripletMeld((Tile.W2, Tile.W2, Tile.W2)))
        env.game.players[0].hand.tiles = [
            Tile.W2,
            Tile.C1, Tile.C3, Tile.C5, Tile.C7, Tile.C9,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5,
        ]
        env.game.next_step = env.game.check_draw_next_step()
        env._sync_state_from_game()
        obs = env.observe("player_0")["observation"]
        expected_w2 = np.zeros(34, dtype=np.int8)
        expected_w2[int(Tile.W2)] = 1
        np.testing.assert_array_equal(obs[24], expected_w2)
        np.testing.assert_array_equal(obs[25], expected_w2)

        # 3. Self-draw win on draw phase (even when game.state["draw"] is None, e.g. opening hand).
        env.game.players[0].declaration.melds.clear()
        env.game.players[0].hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        env.game.state["draw"] = None
        env.game.next_step = env.game.check_draw_next_step()
        env._sync_state_from_game()
        obs = env.observe("player_0")["observation"]
        expected_d1 = np.zeros(34, dtype=np.int8)
        expected_d1[int(Tile.Dragon1)] = 1
        np.testing.assert_array_equal(obs[24], expected_d1)
        np.testing.assert_array_equal(obs[25], np.zeros(34, dtype=np.int8))

        # 4. Discard win + open kong + pong on discard.
        env.game.players[0].hand.tiles = [
            Tile.Dragon1,
            Tile.C1, Tile.C3, Tile.C5, Tile.C7, Tile.C9,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5, Tile.B7, Tile.B9,
            Tile.W4,
        ]
        env.game.players[1].hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1,
        ]
        env.game.players[2].hand.tiles = [
            Tile.Dragon1, Tile.Dragon1, Tile.Dragon1,
            Tile.C2, Tile.C4, Tile.C6, Tile.C8,
            Tile.D2, Tile.D4, Tile.D6, Tile.D8,
            Tile.B2, Tile.B4, Tile.B6, Tile.B8,
            Tile.W3,
        ]
        env.game.players[3].hand.tiles = [Tile.Dragon2] * 16
        env.game.turn = 0
        env.game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
        env._sync_state_from_game()
        env.step(int(Tile.Dragon1))

        # First offer: player_1 discard WIN on Dragon1 (trigger=Dragon1, meld=zeros)
        self.assertEqual(env.agent_selection, "player_1")
        obs = env.observe("player_1")["observation"]
        np.testing.assert_array_equal(obs[24], expected_d1)
        np.testing.assert_array_equal(obs[25], np.zeros(34, dtype=np.int8))

        # Pass win -> next offer: player_2 open KONG on Dragon1 (trigger=Dragon1, meld=Dragon1)
        env.step(mahjong_v0.PASS_ACTION)
        self.assertEqual(env.agent_selection, "player_2")
        obs = env.observe("player_2")["observation"]
        self.assertEqual(env.infos["player_2"]["action_type"], Action.KONG)
        np.testing.assert_array_equal(obs[24], expected_d1)
        np.testing.assert_array_equal(obs[25], expected_d1)

        # Pass kong -> next offer: player_2 PONG on Dragon1 (trigger=Dragon1, meld=Dragon1)
        env.step(mahjong_v0.PASS_ACTION)
        self.assertEqual(env.agent_selection, "player_2")
        obs = env.observe("player_2")["observation"]
        self.assertEqual(env.infos["player_2"]["action_type"], Action.PONG)
        np.testing.assert_array_equal(obs[24], expected_d1)
        np.testing.assert_array_equal(obs[25], expected_d1)
        env.close()

    def test_observation_win_candidate_uses_payload_tile_for_self_draw_and_discard(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)

        # 1. Self-draw win: payload tile differs from hand.tiles[-1].
        env.game.turn = 0
        env.game.players[0].hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.Dragon1, Tile.Dragon1,
        ]
        env.game.next_step = env.game.check_draw_next_step(Tile.C1)
        env._sync_state_from_game()

        self.assertEqual(env.infos["player_0"]["action_type"], Action.WIN)
        obs = env.observe("player_0")["observation"]
        expected_c1 = np.zeros(34, dtype=np.int8)
        expected_c1[int(Tile.C1)] = 1
        np.testing.assert_array_equal(obs[24], expected_c1)
        np.testing.assert_array_equal(obs[25], np.zeros(34, dtype=np.int8))

        # 2. Discard win: payload tile is the discarded tile.
        env.game.players[0].hand.tiles = [
            Tile.Dragon1,
            Tile.C1, Tile.C3, Tile.C5, Tile.C7, Tile.C9,
            Tile.D1, Tile.D3, Tile.D5, Tile.D7, Tile.D9,
            Tile.B1, Tile.B3, Tile.B5, Tile.B7, Tile.B9,
            Tile.W4,
        ]
        env.game.players[1].hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1,
        ]
        env.game.turn = 0
        env.game.next_step = env.game.check_discard_next_step(Tile.Dragon1)
        env._sync_state_from_game()

        self.assertEqual(env.agent_selection, "player_1")
        self.assertEqual(env.infos["player_1"]["action_type"], Action.WIN)
        obs = env.observe("player_1")["observation"]
        expected_d1 = np.zeros(34, dtype=np.int8)
        expected_d1[int(Tile.Dragon1)] = 1
        np.testing.assert_array_equal(obs[24], expected_d1)
        np.testing.assert_array_equal(obs[25], np.zeros(34, dtype=np.int8))
        env.close()

    def test_self_draw_win_awards_positive_reward_to_winner_and_negative_to_others(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        env.game.players[0].hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        env.game.next_step = env.game.check_draw_next_step()
        env._sync_state_from_game()

        self.assertEqual(env.agent_selection, "player_0")
        obs, reward, terminated, truncated, info = env.last()
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["action_type"], Action.WIN)
        self.assertFalse(terminated or truncated)

        env.step(mahjong_v0.WIN_ACTION)
        seen_terminal: dict[str, tuple[float, bool, bool]] = {}
        for agent in env.agent_iter(max_iter=10):
            term_obs, term_rew, term_done, term_trunc, _ = env.last()
            # Terminal observations must zero candidate planes.
            np.testing.assert_array_equal(term_obs["observation"][24], np.zeros(34, dtype=np.int8))
            np.testing.assert_array_equal(term_obs["observation"][25], np.zeros(34, dtype=np.int8))
            seen_terminal[agent] = (term_rew, term_done, term_trunc)
            env.step(None)

        self.assertEqual(
            seen_terminal,
            {
                "player_0": (1.0, True, False),
                "player_1": (-1.0, True, False),
                "player_2": (-1.0, True, False),
                "player_3": (-1.0, True, False),
            },
        )
        env.close()

    def test_non_terminal_steps_emit_zero_reward_regardless_of_shanten_change(self):
        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        # Even if player_0 worsens shanten by breaking a meld, sparse terminal reward stays 0.0.
        for _ in range(12):
            obs, rew, term, trunc, _ = env.last()
            if term or trunc:
                break
            self.assertEqual(rew, 0.0)
            legal = np.flatnonzero(obs["action_mask"])
            env.step(int(legal[0]))
            if not env.game.over:
                self.assertEqual(env.rewards, {a: 0.0 for a in env.agents})
        env.close()

    @skipUnless(_ML_EXTRA_INSTALLED, "requires the optional [ml] extra: uv sync --extra ml")
    def test_discard_model_consume_observation_shape(self):
        model = create_discard_model()
        self.assertEqual(model.input_shape, (None, 26, 34))
        self.assertEqual(model.output_shape, (None, 34))

    def test_model_agent_action_consumes_observation_shape(self):
        seen_shapes: list[tuple[int, ...]] = []

        class _StubModel:
            def predict(self, x, verbose=0):
                seen_shapes.append(tuple(x.shape))
                return np.ones((1, 34), dtype=np.float32)

        policy = ModelAgent.__new__(ModelAgent)
        policy.discard_model = _StubModel()

        env = mahjong_v0.raw_env()
        env.reset(seed=0)
        obs, _, _, _, _ = env.last()
        action_mask = policy.action(agent=env.agent_selection, observation_space=obs)
        self.assertEqual(seen_shapes, [(1, 26, 34)])
        self.assertEqual(action_mask.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertEqual(int(action_mask.sum()), 1)
        chosen = int(np.argmax(action_mask))
        self.assertEqual(obs["action_mask"][chosen], 1)
        env.close()
