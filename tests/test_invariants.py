import random
from collections import Counter
from unittest import TestCase

import numpy as np

from env import mahjong_v0
from mahjong import Tile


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

    def _assert_observation_and_mask(self, env, observations) -> None:
        for agent in env.agents:
            self.assertIn(agent, observations)
            obs = observations[agent]["observation"]
            mask = observations[agent]["action_mask"]

            self.assertEqual(obs.shape, (20, 34))
            self.assertTrue(np.isin(obs, [0, 1]).all())

            expected_mask_len = env.action_space(agent).n
            if agent == "discard":
                self.assertIsNotNone(mask)
                self.assertEqual(mask.shape, (expected_mask_len,))
                self.assertTrue(np.isin(mask, [0, 1]).all())
                self.assertGreaterEqual(int(mask.sum()), 1, f"No legal action for agent={agent}")
                player_idx = env.game.next_step[0]["discard"]["player"]
                np.testing.assert_array_equal(mask, env.game.players[player_idx].hand.mask())
            else:
                self.assertIsNone(mask)

    def test_seeded_episodes_preserve_tiles_and_action_masks(self):
        expected_max_steps = 400
        for seed in range(5):
            random.seed(seed)
            rng = np.random.default_rng(seed)
            env = mahjong_v0.parallel_env(render_mode=None)
            observations, _ = env.reset(seed=seed)

            self._assert_tile_conservation(env.game)
            self._assert_hand_sizes(env.game)
            self._assert_observation_and_mask(env, observations)

            steps = 0
            while env.agents and steps < expected_max_steps:
                actions = {}
                for agent in env.agents:
                    mask = observations[agent]["action_mask"]
                    if mask is None:
                        actions[agent] = int(rng.integers(0, env.action_space(agent).n))
                    else:
                        legal = np.flatnonzero(mask)
                        actions[agent] = int(rng.choice(legal))
                observations, _, _, _, _ = env.step(actions)
                steps += 1
                self._assert_tile_conservation(env.game)
                self._assert_hand_sizes(env.game)
                if env.agents:
                    self._assert_observation_and_mask(env, observations)

            self.assertFalse(env.agents, f"Episode with seed={seed} did not terminate within {expected_max_steps} steps")
            env.close()
