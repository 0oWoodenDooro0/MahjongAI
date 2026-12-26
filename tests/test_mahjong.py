import random
from unittest import TestCase

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo.test import api_test

from agent import AlgorithmAgent, RandomAgent, run_in_agent
from env import mahjong_v0
from mahjong import Action, Tile


class TestMahjongEnv(TestCase):
    def test_official_pettingzoo_api_test(self):
        api_test(mahjong_v0.env(), num_cycles=1000)
        api_test(mahjong_v0.raw_env(), num_cycles=1000)

    def test_metadata_and_spaces(self):
        env = mahjong_v0.raw_env()
        self.assertEqual(env.metadata["name"], "mahjong_env_v0")
        self.assertIn("human", env.metadata["render_modes"])
        self.assertEqual(
            env.possible_agents, ["player_0", "player_1", "player_2", "player_3"]
        )

        env.reset(seed=0)
        for agent in env.possible_agents:
            obs_space = env.observation_space(agent)
            act_space = env.action_space(agent)
            self.assertIsInstance(obs_space, Dict)
            self.assertIsInstance(obs_space["observation"], Box)
            self.assertEqual(obs_space["observation"].shape, (20, 34))
            self.assertEqual(obs_space["observation"].dtype, np.int8)
            self.assertIsInstance(obs_space["action_mask"], Box)
            self.assertEqual(obs_space["action_mask"].shape, (39,))
            self.assertEqual(obs_space["action_mask"].dtype, np.int8)
            self.assertIsInstance(act_space, Discrete)
            self.assertEqual(act_space.n, 39)
            self.assertTrue(obs_space.contains(env.observe(agent)))
        env.close()

    def test_reset_seed_is_deterministic(self):
        env1 = mahjong_v0.env()
        env2 = mahjong_v0.env()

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

        env1.close()
        env2.close()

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
            self.assertEqual(state["discard_input"][0].shape, (20, 34))
            self.assertEqual(state["discard_output"][0].shape, (34,))
