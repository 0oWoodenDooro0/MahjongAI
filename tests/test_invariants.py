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

        self.assertEqual(obs.shape, (20, 34))
        self.assertTrue(np.isin(obs, [0, 1]).all())
        self.assertEqual(mask.shape, (mahjong_v0.ACTION_SPACE_SIZE,))
        self.assertTrue(np.isin(mask, [0, 1]).all())

        game = env.unwrapped.game
        if game.over:
            np.testing.assert_array_equal(
                mask, np.zeros(mahjong_v0.ACTION_SPACE_SIZE, dtype=np.int8)
            )
            return

        next_action = next(iter(game.next_step[0].values()))
        action_type = next_action["type"]
        player_idx = next_action["player"]
        self.assertEqual(agent, f"player_{player_idx}")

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
            for agent in env.agent_iter(max_iter=expected_max_steps):
                obs, _, terminated, truncated, _ = env.last()
                self._assert_observation_and_mask(env, agent, obs)
                if terminated or truncated:
                    terminal_agents.add(agent)
                    env.step(None)
                else:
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
            env.close()
