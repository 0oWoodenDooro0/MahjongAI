from collections import Counter
from unittest import TestCase

import numpy as np

from env import mahjong_v0
from mahjong import Action, Tile


class TestGameInvariants(TestCase):
    def _assert_tile_conservation(self, game) -> None:
        all_tiles = list(game.board.wall) + list(game.board.river)
        for player in game.players:
            all_tiles.extend(player.hand.tiles)
            for meld in player.declaration.melds:
                all_tiles.extend(meld.tiles)

        self.assertEqual(
            len(all_tiles),
            136,
            f"Tile conservation violated: expected 136 tiles, got {len(all_tiles)} "
            f"(move_count={game.state.get('move_count')}, last_action={game.state.get('action')})",
        )
        counts = Counter(all_tiles)
        for tile in Tile:
            self.assertEqual(
                counts[tile],
                4,
                f"Tile {tile} count is {counts[tile]}, expected 4 "
                f"(move_count={game.state.get('move_count')}, last_action={game.state.get('action')})",
            )

    def _assert_hand_sizes(self, game) -> None:
        extra_tile_players = 0
        for player in game.players:
            meld_count = len(player.declaration.melds)
            expected_base = 16 - 3 * meld_count
            hand_len = len(player.hand.tiles)
            self.assertIn(
                hand_len,
                (expected_base, expected_base + 1),
                f"Invalid hand size for player {player.turn}: got {hand_len}, "
                f"expected {expected_base} or {expected_base + 1} with {meld_count} melds "
                f"(move_count={game.state.get('move_count')}, last_action={game.state.get('action')})",
            )
            if hand_len == expected_base + 1:
                extra_tile_players += 1
        self.assertLessEqual(
            extra_tile_players,
            1,
            f"Expected at most 1 player with 3k+2 tiles, got {extra_tile_players} "
            f"(move_count={game.state.get('move_count')}, last_action={game.state.get('action')})",
        )

    def _assert_observation_and_mask(self, env, agent: str, observation: dict) -> None:
        self.assertTrue(env.observation_space(agent).contains(observation))
        obs = observation["observation"]
        mask = observation["action_mask"]

        self.assertEqual(obs.shape, (26, 34))
        self.assertTrue(np.isin(obs, [0, 1]).all())
        self.assertEqual(mask.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertTrue(np.isin(mask, [0, 1]).all())

        game = env.unwrapped.game
        player_idx = env.unwrapped.agent_name_mapping[agent]
        self_player = game.players[player_idx]
        np.testing.assert_array_equal(obs[0:4], self_player.hand.observation())
        np.testing.assert_array_equal(obs[4:8], self_player.declaration.observation())
        for offset in range(1, 4):
            opp = game.players[(player_idx + offset) % 4]
            start = 4 + offset * 4
            np.testing.assert_array_equal(
                obs[start : start + 4], opp.declaration.observation()
            )
        np.testing.assert_array_equal(obs[20:24], game.board.river_observation())

        if game.over:
            np.testing.assert_array_equal(obs[24], np.zeros(34, dtype=np.int8))
            np.testing.assert_array_equal(obs[25], np.zeros(34, dtype=np.int8))
            np.testing.assert_array_equal(
                mask, np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
            )
            return

        next_action = next(iter(game.next_step[0].values()))
        action_type = next_action["type"]
        next_player_idx = next_action["player"]
        self.assertEqual(agent, f"player_{next_player_idx}")

        expected_trigger = np.zeros(34, dtype=np.int8)
        expected_meld = np.zeros(34, dtype=np.int8)
        if action_type in (Action.CHOW, Action.PONG, Action.KONG):
            expected_trigger[int(game.board.river[-1])] = 1
            for tile in next_action["tile"]:
                expected_meld[int(tile)] = 1
        elif action_type == Action.CLOSEDKONG:
            expected_trigger[int(next_action["tile"].tiles[0])] = 1
            for tile in next_action["tile"]:
                expected_meld[int(tile)] = 1
        elif action_type == Action.ADDKONG:
            expected_trigger[int(next_action["tile"])] = 1
            expected_meld[int(next_action["tile"])] = 1
        elif action_type == Action.WIN:
            if len(self_player.hand.tiles) % 3 == 1:
                expected_win_tile = game.board.river[-1]
            else:
                expected_win_tile = self_player.hand.tiles[-1]
            self.assertEqual(next_action["tile"], expected_win_tile)
            expected_trigger[int(expected_win_tile)] = 1
        np.testing.assert_array_equal(obs[24], expected_trigger)
        np.testing.assert_array_equal(obs[25], expected_meld)

        expected_mask = np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
        if action_type == Action.DISCARD:
            expected_mask[: mahjong_v0.NUM_TILE_ACTIONS] = game.players[
                player_idx
            ].hand.mask()
        elif action_type == Action.CHOW:
            expected_mask[mahjong_v0.PASS_ACTION] = 1
            expected_mask[mahjong_v0.CHOW_ACTION] = 1
        elif action_type == Action.PONG:
            expected_mask[mahjong_v0.PASS_ACTION] = 1
            expected_mask[mahjong_v0.PONG_ACTION] = 1
        elif action_type in (Action.KONG, Action.CLOSEDKONG, Action.ADDKONG):
            expected_mask[mahjong_v0.PASS_ACTION] = 1
            expected_mask[mahjong_v0.KONG_ACTION] = 1
        elif action_type == Action.WIN:
            expected_mask[mahjong_v0.PASS_ACTION] = 1
            expected_mask[mahjong_v0.WIN_ACTION] = 1
        else:
            self.fail(f"Unexpected action_type: {action_type}")

        self.assertGreaterEqual(int(mask.sum()), 1, f"No legal action for agent={agent}")
        np.testing.assert_array_equal(mask, expected_mask)

    def test_seeded_episodes_preserve_tiles_and_action_masks(self):
        expected_max_steps = 400
        for seed in range(5):
            rng = np.random.default_rng(seed)
            env = mahjong_v0.env(render_mode=None)
            env.reset(seed=seed)

            self._assert_tile_conservation(env.unwrapped.game)
            self._assert_hand_sizes(env.unwrapped.game)

            steps = 0
            terminal_agents: set[str] = set()
            terminal_rewards: dict[str, float] = {}
            for agent in env.agent_iter(max_iter=expected_max_steps):
                obs, reward, terminated, truncated, _ = env.last()
                self._assert_observation_and_mask(env, agent, obs)
                if terminated or truncated:
                    terminal_agents.add(agent)
                    terminal_rewards[agent] = reward
                    env.step(None)
                else:
                    self.assertEqual(reward, 0.0)
                    legal = np.flatnonzero(obs["action_mask"])
                    action = int(rng.choice(legal))
                    env.step(action)
                steps += 1
                self._assert_tile_conservation(env.unwrapped.game)
                self._assert_hand_sizes(env.unwrapped.game)

            self.assertFalse(
                env.agents,
                f"Episode with seed={seed} did not terminate within {expected_max_steps} steps",
            )
            self.assertEqual(terminal_agents, set(env.possible_agents))
            if env.unwrapped.game.state["win"]:
                winner = f"player_{env.unwrapped.game.turn}"
                expected_rewards = {
                    a: (1.0 if a == winner else -1.0) for a in env.possible_agents
                }
            else:
                expected_rewards = {a: 0.0 for a in env.possible_agents}
            self.assertEqual(terminal_rewards, expected_rewards)
            env.close()
