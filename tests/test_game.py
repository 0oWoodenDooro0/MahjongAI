from collections import Counter
from unittest import TestCase

from mahjong import Action, Game, Tile
from mahjong.meld import TripletMeld


def _setup_conserved_game(hands_by_seat: dict[int, list[Tile]]) -> Game:
    """Create a Game with exact 136-tile conservation (4 of each Tile)."""
    game = Game()
    remaining: list[Tile] = [tile for tile in Tile for _ in range(4)]
    for seat, tiles in hands_by_seat.items():
        for tile in tiles:
            remaining.remove(tile)
        game.players[seat].hand.tiles = list(tiles)
    for seat in range(len(game.players)):
        if seat not in hands_by_seat:
            game.players[seat].hand.tiles = [remaining.pop() for _ in range(16)]
    game.board.wall = remaining
    game.board.river = []
    return game


class TestGame(TestCase):
    def _assert_tile_conservation(self, game: Game) -> None:
        all_tiles = list(game.board.wall) + list(game.board.river)
        for player in game.players:
            all_tiles.extend(player.hand.tiles)
            for meld in player.declaration.melds:
                all_tiles.extend(meld.tiles)
        self.assertEqual(len(all_tiles), 136)
        counts = Counter(all_tiles)
        for tile in Tile:
            self.assertEqual(counts[tile], 4)

    def test_deal(self):
        game = Game()
        game.deal()
        for player in game.players:
            self.assertEqual(16, len(player.hand))
        self.assertEqual(72, len(game.board.wall))

    def test_draw(self):
        game = Game()
        game.draw()
        self.assertEqual(len(game.board.wall), 135)
        game.board.wall = [Tile.C2, Tile.C2, Tile.C2]
        self.assertIsNone(game.draw())
        self.assertTrue(game.over)

    def test_get_discard_tile(self):
        game = Game()
        game.board.discard_to_river(Tile.C2)
        self.assertEqual(Tile.C2, game.get_discard_tile())

    def test_get_turn_player(self):
        game = Game()
        game.turn = 1
        self.assertEqual(game.players[1], game.get_turn_player())

    def test_turn_next(self):
        game = Game()
        game.turn = 3
        game.turn_next()
        self.assertEqual(0, game.turn)

    def test_win(self):
        game = Game()
        game.win()
        self.assertTrue(game.over)

    def test_decline_closed_kong_transitions_to_discard_without_extra_draw(self):
        game = Game()
        player = game.players[0]
        player.hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
        ]
        wall_before = len(game.board.wall)
        hand_before = len(player.hand.tiles)
        game.next_step = game.check_draw_next_step()

        self.assertEqual(game.next_step[0]["kong"]["type"], Action.CLOSEDKONG)
        game.step(0)

        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), hand_before)
        self.assertEqual(game.turn, 0)
        self.assertIsNone(game.state["draw"])
        self.assertEqual(
            game.next_step,
            [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}],
        )

    def test_decline_add_kong_transitions_to_discard_without_extra_draw(self):
        game = Game()
        player = game.players[0]
        player.declaration.call(TripletMeld((Tile.C1, Tile.C1, Tile.C1)))
        player.hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
        ]
        wall_before = len(game.board.wall)
        hand_before = len(player.hand.tiles)
        game.next_step = game.check_draw_next_step()

        self.assertEqual(game.next_step[0]["kong"]["type"], Action.ADDKONG)
        game.step(0)

        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), hand_before)
        self.assertEqual(game.turn, 0)
        self.assertIsNone(game.state["draw"])
        self.assertEqual(
            game.next_step,
            [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}],
        )

    def test_decline_self_win_transitions_to_discard_without_extra_draw(self):
        game = Game()
        player = game.players[0]
        player.hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1, Tile.W1,
        ]
        wall_before = len(game.board.wall)
        hand_before = len(player.hand.tiles)
        game.next_step = game.check_draw_next_step()

        self.assertEqual(game.next_step[0]["win"]["type"], Action.WIN)
        game.step(0)

        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), hand_before)
        self.assertEqual(game.turn, 0)
        self.assertIsNone(game.state["draw"])
        self.assertEqual(
            game.next_step,
            [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}],
        )

    def test_decline_multiple_draw_actions_transitions_to_discard(self):
        game = Game()
        player = game.players[0]
        # 17-tile winning hand that also contains 4x C1 for CLOSEDKONG
        player.hand.tiles = [
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1,
        ]
        wall_before = len(game.board.wall)
        hand_before = len(player.hand.tiles)
        game.next_step = game.check_draw_next_step()

        self.assertEqual(game.next_step[0]["win"]["type"], Action.WIN)
        game.step(0)
        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), hand_before)
        self.assertEqual(game.next_step[0]["kong"]["type"], Action.CLOSEDKONG)

        game.step(0)
        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), hand_before)
        self.assertEqual(game.turn, 0)
        self.assertEqual(
            game.next_step,
            [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}],
        )

    def test_accept_self_win_ends_game_without_extra_draw(self):
        game = Game()
        player = game.players[0]
        player.hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1, Tile.W1,
        ]
        wall_before = len(game.board.wall)
        game.next_step = game.check_draw_next_step()

        game.step(1)

        self.assertTrue(game.over)
        self.assertTrue(game.state["win"])
        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(player.hand.tiles), 17)
        self.assertEqual(game.next_step, [])

    def test_discard_win_by_non_adjacent_seat_awards_tile_to_winner_and_preserves_tiles(self):
        # P0 discards W1; P2 (non-adjacent seat) wins on discard (ron).
        for winner_seat in (2, 3):
            with self.subTest(winner_seat=winner_seat):
                p0_hand = [
                    Tile.C1, Tile.C1, Tile.C2, Tile.C2,
                    Tile.C3, Tile.C3, Tile.C4, Tile.C4,
                    Tile.C5, Tile.C5, Tile.C6, Tile.C6,
                    Tile.C7, Tile.C7, Tile.C8, Tile.C8,
                    Tile.W1,
                ]
                winner_hand = [
                    Tile.B1, Tile.B2, Tile.B3,
                    Tile.B4, Tile.B5, Tile.B6,
                    Tile.B7, Tile.B8, Tile.B9,
                    Tile.D1, Tile.D2, Tile.D3,
                    Tile.D4, Tile.D5, Tile.D6,
                    Tile.W1,
                ]
                # Ensure other seats cannot win or claim W1 by giving them safe tiles
                other_seat = 3 if winner_seat == 2 else 2
                p1_hand = [
                    Tile.D7, Tile.D7, Tile.D8, Tile.D8,
                    Tile.D9, Tile.D9, Tile.W2, Tile.W2,
                    Tile.W3, Tile.W3, Tile.W4, Tile.W4,
                    Tile.Dragon1, Tile.Dragon1, Tile.Dragon2, Tile.Dragon2,
                ]
                other_hand = [
                    Tile.C9, Tile.C9, Tile.C9, Tile.C9,
                    Tile.D7, Tile.D8, Tile.D9, Tile.W2,
                    Tile.W3, Tile.W4, Tile.Dragon1, Tile.Dragon2,
                    Tile.Dragon3, Tile.Dragon3, Tile.Dragon3, Tile.Dragon3,
                ]
                game = _setup_conserved_game({
                    0: p0_hand,
                    1: p1_hand,
                    winner_seat: winner_hand,
                    other_seat: other_hand,
                })
                game.turn = 0
                game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
                wall_before = len(game.board.wall)

                game.step(int(Tile.W1))
                self.assertEqual(game.next_step[0]["win"]["player"], winner_seat)
                self.assertEqual(game.next_step[0]["win"]["type"], Action.WIN)

                game.step(1)

                self.assertTrue(game.over)
                self.assertTrue(game.state["win"])
                self.assertEqual(game.turn, winner_seat)
                self.assertEqual(game.next_step, [])
                self.assertEqual(len(game.board.wall), wall_before)
                self.assertEqual(len(game.board.river), 0)
                self.assertEqual(len(game.players[1].hand.tiles), 16)
                self.assertEqual(len(game.players[winner_seat].hand.tiles), 17)
                self.assertEqual(game.state["player"], f"Player {winner_seat}")
                self.assertEqual(game.state["hand"], sorted(game.players[winner_seat].hand.tiles))
                self.assertIn(Tile.W1, game.players[winner_seat].hand.tiles)
                self.assertEqual(game.players[winner_seat].hand.tiles.count(Tile.W1), 2)

                # Verify 136-tile conservation
                self._assert_tile_conservation(game)

    def test_discard_validates_discarding_player_hand_size_not_next_seat(self):
        # P0 has 16 tiles -> discarding leaves 15 (invalid), while P1 has 16 (valid).
        game = Game()
        game.deal()
        game.players[0].hand.tiles = [Tile.C1] * 4 + [Tile.C2] * 4 + [Tile.C3] * 4 + [Tile.C4] * 3 + [Tile.W1]
        game.players[1].hand.tiles = [Tile.D1] * 4 + [Tile.D2] * 4 + [Tile.D3] * 4 + [Tile.D4] * 4
        game.turn = 0
        game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]

        with self.assertRaisesRegex(Exception, "not right hand tiles"):
            game.step(int(Tile.W1))

        # P0 has 17 tiles -> discarding leaves 16 (valid), even if P1 has 15 tiles.
        game2 = Game()
        game2.deal()
        game2.players[0].hand.tiles = [Tile.C1] * 4 + [Tile.C2] * 4 + [Tile.C3] * 4 + [Tile.C4] * 4 + [Tile.W1]
        game2.players[1].hand.tiles = [Tile.D1] * 4 + [Tile.D2] * 4 + [Tile.D3] * 4 + [Tile.D4] * 3
        game2.players[2].hand.tiles = [Tile.B1] * 4 + [Tile.B2] * 4 + [Tile.B3] * 4 + [Tile.B4] * 4
        game2.players[3].hand.tiles = [Tile.B5] * 4 + [Tile.B6] * 4 + [Tile.B7] * 4 + [Tile.B8] * 4
        game2.turn = 0
        game2.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]

        game2.step(int(Tile.W1))
        self.assertEqual(len(game2.players[0].hand.tiles), 16)
        self.assertEqual(game2.turn, 1)

    def test_step_raises_runtime_error_when_game_is_over(self):
        game = Game()
        player = game.players[0]
        player.hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1, Tile.W1,
        ]
        game.next_step = game.check_draw_next_step()
        game.step(1)
        self.assertTrue(game.over)

        with self.assertRaises(RuntimeError):
            game.step(1)

        # Also guard when game.over is True even if next_step is populated
        game2 = Game()
        game2.init_game()
        game2.win()
        with self.assertRaises(RuntimeError):
            game2.step(0)

    def test_check_discard_next_step_orders_winners_by_turn_order(self):
        waiting_hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1,
        ]
        expected_orders = {
            0: [1, 2, 3],
            1: [2, 3, 0],
            2: [3, 0, 1],
            3: [0, 1, 2],
        }
        for discarder, expected in expected_orders.items():
            with self.subTest(discarder=discarder):
                game = Game()
                game.turn = discarder
                for seat in expected:
                    game.players[seat].hand.tiles = list(waiting_hand)
                steps = game.check_discard_next_step(Tile.W1)
                win_players = [step["win"]["player"] for step in steps if "win" in step]
                self.assertEqual(win_players, expected)

    def test_check_discard_next_step_win_payload_carries_discard_tile_for_all_winners(self):
        waiting_hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1,
        ]
        for discarder in range(4):
            with self.subTest(discarder=discarder):
                game = Game()
                game.turn = discarder
                for seat in range(4):
                    if seat != discarder:
                        game.players[seat].hand.tiles = list(waiting_hand)
                steps = game.check_discard_next_step(Tile.W1)
                win_steps = [step["win"] for step in steps if "win" in step]
                self.assertEqual(
                    [w["player"] for w in win_steps],
                    [(discarder + offset) % 4 for offset in (1, 2, 3)],
                )
                for win_step in win_steps:
                    self.assertEqual(win_step["type"], Action.WIN)
                    self.assertEqual(win_step["tile"], Tile.W1)

    def test_discard_win_step_flow_payload_carries_discard_tile_and_preserves_tiles(self):
        # P0 discards W1 from a 17-tile hand; only P1 can win on the discard.
        p0_hand = [
            Tile.C1, Tile.C1, Tile.C2, Tile.C2,
            Tile.C3, Tile.C3, Tile.C4, Tile.C4,
            Tile.C5, Tile.C5, Tile.C6, Tile.C6,
            Tile.C7, Tile.C7, Tile.C8, Tile.C8,
            Tile.W1,
        ]
        p1_hand = [
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.D4, Tile.D5, Tile.D6,
            Tile.W1,
        ]
        p2_hand = [
            Tile.D7, Tile.D7, Tile.D8, Tile.D8,
            Tile.D9, Tile.D9, Tile.W2, Tile.W2,
            Tile.W3, Tile.W3, Tile.W4, Tile.W4,
            Tile.Dragon1, Tile.Dragon1, Tile.Dragon2, Tile.Dragon2,
        ]
        p3_hand = [
            Tile.C9, Tile.C9, Tile.C9,
            Tile.D7, Tile.D8, Tile.D9,
            Tile.Dragon3, Tile.Dragon3, Tile.Dragon3, Tile.Dragon3,
            Tile.W2, Tile.W2, Tile.W3, Tile.W3,
            Tile.W4, Tile.W4,
        ]
        game = _setup_conserved_game({
            0: p0_hand,
            1: p1_hand,
            2: p2_hand,
            3: p3_hand,
        })
        game.turn = 0
        game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
        wall_before = len(game.board.wall)

        game.step(int(Tile.W1))
        win_steps = [step["win"] for step in game.next_step if "win" in step]
        self.assertEqual(len(win_steps), 1)
        self.assertEqual(win_steps[0]["player"], 1)
        self.assertEqual(win_steps[0]["type"], Action.WIN)
        self.assertEqual(win_steps[0]["tile"], Tile.W1)

        game.step(1)
        self.assertTrue(game.over)
        self.assertTrue(game.state["win"])
        self.assertEqual(game.turn, 1)
        self.assertEqual(game.next_step, [])
        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(game.board.river), 0)
        self.assertEqual(len(game.players[1].hand.tiles), 17)
        self._assert_tile_conservation(game)

    def test_check_draw_next_step_win_payload_carries_explicit_draw_tile_with_hand_tail_fallback(self):
        game = Game()
        player = game.players[0]
        player.hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.Dragon1, Tile.Dragon1,
        ]
        self.assertTrue(player.can_self_win())

        # An explicit draw tile decoupled from the hand tail wins the payload.
        steps = game.check_draw_next_step(Tile.C1)
        win_step = next(step["win"] for step in steps if "win" in step)
        self.assertEqual(win_step["player"], 0)
        self.assertEqual(win_step["type"], Action.WIN)
        self.assertEqual(win_step["tile"], Tile.C1)
        self.assertNotEqual(win_step["tile"], player.hand.tiles[-1])

        # Backward-compatible no-argument call falls back to the hand tail.
        steps = game.check_draw_next_step()
        win_step = next(step["win"] for step in steps if "win" in step)
        self.assertEqual(win_step["tile"], player.hand.tiles[-1])
        self.assertEqual(win_step["tile"], Tile.Dragon1)

    def test_step_draw_paths_carry_exact_drawn_tile_for_self_draw_win(self):
        # 1) Normal end-of-turn draw: P0 discards, P1 self-wins on the drawn W1.
        game = Game()
        game.players[0].hand.tiles = [
            Tile.C4, Tile.C5, Tile.C6, Tile.C7, Tile.C8, Tile.C9,
            Tile.D4, Tile.D5, Tile.D6, Tile.D7, Tile.D8, Tile.D9,
            Tile.W2, Tile.W2,
        ]
        game.players[1].hand.tiles = [
            Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9, Tile.B1, Tile.B2, Tile.B3, Tile.W1,
        ]
        game.players[2].hand.tiles = [
            Tile.B4, Tile.B4, Tile.B4, Tile.B4,
            Tile.D2, Tile.D2, Tile.D2, Tile.D2,
            Tile.W4, Tile.W4, Tile.W4, Tile.W4,
            Tile.Dragon1, Tile.Dragon1, Tile.Dragon1, Tile.Dragon1,
        ]
        game.players[3].hand.tiles = [
            Tile.B5, Tile.B5, Tile.B5, Tile.B5,
            Tile.D3, Tile.D3, Tile.D3, Tile.D3,
            Tile.W3, Tile.W3, Tile.W3, Tile.W3,
            Tile.Dragon2, Tile.Dragon2, Tile.Dragon2, Tile.Dragon2,
        ]
        game.board.wall = [Tile.B9] * 20 + [Tile.W1]
        game.turn = 0
        game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]

        game.step(int(Tile.W2))
        self.assertFalse(game.over)
        self.assertEqual(game.turn, 1)
        self.assertEqual(game.state["draw"], Tile.W1)
        win_steps = [step["win"] for step in game.next_step if "win" in step]
        self.assertEqual(len(win_steps), 1)
        self.assertEqual(win_steps[0]["player"], 1)
        self.assertEqual(win_steps[0]["tile"], Tile.W1)

        # 2) Kong replacement draw (_complete_kong_draw): seat 0 wins on the W1 replacement.
        waiting_13 = [
            Tile.C2, Tile.C3, Tile.C4,
            Tile.C5, Tile.C6, Tile.C7,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.W1,
        ]
        game_kong = self._setup_conserved_game_with_melds(
            hands_by_seat={0: [Tile.C1] * 4 + waiting_13},
            replacement_tiles=[Tile.W1],
        )
        game_kong.next_step = game_kong.check_draw_next_step()
        self.assertEqual(game_kong.next_step[0]["kong"]["type"], Action.CLOSEDKONG)
        game_kong.step(1)
        self.assertFalse(game_kong.over)
        self.assertEqual(game_kong.state["draw"], Tile.W1)
        win_steps = [step["win"] for step in game_kong.next_step if "win" in step]
        self.assertEqual(len(win_steps), 1)
        self.assertEqual(win_steps[0]["player"], 0)
        self.assertEqual(win_steps[0]["tile"], Tile.W1)

    def test_init_game_self_draw_win_payload_carries_dealt_draw_tile(self):
        win_hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.C7, Tile.C8, Tile.C9,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.W1, Tile.W1,
        ]
        game = Game()
        wall = [Tile.Dragon3] * len(game.board.wall)
        # deal() pops from the wall tail: seat 0 receives indices 135, 131, ..., 75
        # (stride 4); the 65th pop (index 71) becomes seat 0's first drawn tile.
        for index, tile in enumerate(win_hand[:16]):
            wall[135 - 4 * index] = tile
        wall[71] = win_hand[16]
        game.board.wall = wall

        game.init_game()

        self.assertEqual(game.turn, 0)
        self.assertEqual(len(game.players[0].hand.tiles), 17)
        win_steps = [step["win"] for step in game.next_step if "win" in step]
        self.assertEqual(len(win_steps), 1)
        self.assertEqual(win_steps[0]["player"], 0)
        self.assertEqual(win_steps[0]["type"], Action.WIN)
        self.assertEqual(win_steps[0]["tile"], win_hand[16])

    def test_multi_winner_turn_order_decline_passes_win_to_next_seat(self):
        # P2 discards W1; P3 and P0 can both win. P3 has priority, declines, and P0 wins.
        p2_hand = [
            Tile.C1, Tile.C1, Tile.C2, Tile.C2,
            Tile.C3, Tile.C3, Tile.C4, Tile.C4,
            Tile.C5, Tile.C5, Tile.C6, Tile.C6,
            Tile.C7, Tile.C7, Tile.C8, Tile.C8,
            Tile.W1,
        ]
        p3_hand = [
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.D4, Tile.D5, Tile.D6,
            Tile.W1,
        ]
        p0_hand = [
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B4, Tile.B5, Tile.B6,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.D4, Tile.D5, Tile.D6,
            Tile.W1,
        ]
        p1_hand = [
            Tile.D7, Tile.D7, Tile.D8, Tile.D8,
            Tile.D9, Tile.D9, Tile.W2, Tile.W2,
            Tile.W3, Tile.W3, Tile.W4, Tile.W4,
            Tile.Dragon1, Tile.Dragon1, Tile.Dragon2, Tile.Dragon2,
        ]
        game = _setup_conserved_game({0: p0_hand, 1: p1_hand, 2: p2_hand, 3: p3_hand})
        game.turn = 2
        game.next_step = [{"discard": {"player": 2, "tile": None, "type": Action.DISCARD}}]
        wall_before = len(game.board.wall)

        game.step(int(Tile.W1))
        win_players = [step["win"]["player"] for step in game.next_step if "win" in step]
        self.assertEqual(win_players, [3, 0])

        # P3 declines -> P0 gets offered next, no draw yet
        game.step(0)
        self.assertFalse(game.over)
        self.assertEqual(game.next_step[0]["win"]["player"], 0)
        self.assertEqual(len(game.board.wall), wall_before)

        # P0 accepts -> P0 wins with W1
        game.step(1)
        self.assertTrue(game.over)
        self.assertTrue(game.state["win"])
        self.assertEqual(game.turn, 0)
        self.assertEqual(game.next_step, [])
        self.assertEqual(len(game.board.wall), wall_before)
        self.assertEqual(len(game.board.river), 0)
        self.assertEqual(len(game.players[3].hand.tiles), 16)
        self.assertEqual(len(game.players[0].hand.tiles), 17)
        self.assertEqual(game.state["player"], "Player 0")
        self.assertEqual(game.state["hand"], sorted(game.players[0].hand.tiles))
        self._assert_tile_conservation(game)

    def _setup_conserved_game_with_melds(
        self,
        hands_by_seat: dict[int, list[Tile]],
        melds_by_seat: dict[int, list[TripletMeld]] | None = None,
        replacement_tiles: list[Tile] | None = None,
        wall_size: int | None = None,
    ) -> Game:
        """Create a conserved 136-tile game with optional pre-existing melds,
        deterministic replacement tiles at wall[0:], and optional exact wall size."""
        melds_by_seat = melds_by_seat or {}
        replacement_tiles = replacement_tiles or []
        game = Game()
        remaining: list[Tile] = [tile for tile in Tile for _ in range(4)]

        for seat, melds in melds_by_seat.items():
            for meld in melds:
                for tile in meld.tiles:
                    remaining.remove(tile)
                game.players[seat].declaration.call(meld)

        for seat, tiles in hands_by_seat.items():
            for tile in tiles:
                remaining.remove(tile)
            game.players[seat].hand.tiles = list(tiles)

        for tile in replacement_tiles:
            remaining.remove(tile)

        for seat in range(len(game.players)):
            if seat not in hands_by_seat:
                needed = 16 - 3 * len(game.players[seat].declaration.melds)
                game.players[seat].hand.tiles = [remaining.pop() for _ in range(needed)]

        wall = list(replacement_tiles) + remaining
        river: list[Tile] = []
        if wall_size is not None:
            excess = len(wall) - wall_size
            self.assertGreaterEqual(excess, 0)
            river = wall[wall_size:]
            wall = wall[:wall_size]

        game.board.wall = wall
        game.board.river = river
        return game

    def test_kong_replacement_draw_records_draw_and_preserves_tiles(self):
        # 1) CLOSEDKONG
        game_closed = self._setup_conserved_game_with_melds(
            hands_by_seat={
                0: [
                    Tile.C1, Tile.C1, Tile.C1, Tile.C1,
                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                    Tile.C7, Tile.C8, Tile.C9,
                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                ],
            },
            replacement_tiles=[Tile.W4],
        )
        game_closed.next_step = game_closed.check_draw_next_step()
        wall_before = len(game_closed.board.wall)
        self.assertEqual(game_closed.next_step[0]["kong"]["type"], Action.CLOSEDKONG)

        game_closed.step(1)
        self.assertFalse(game_closed.over)
        self.assertEqual(game_closed.state["draw"], Tile.W4)
        self.assertEqual(len(game_closed.board.wall), wall_before - 1)
        self.assertIn(Tile.W4, game_closed.players[0].hand.tiles)
        self.assertEqual(game_closed.state["hand"], sorted(game_closed.players[0].hand.tiles))
        self.assertEqual(game_closed.next_step[0]["discard"]["type"], Action.DISCARD)
        self._assert_tile_conservation(game_closed)

        # 2) ADDKONG
        game_add = self._setup_conserved_game_with_melds(
            hands_by_seat={
                0: [
                    Tile.C1,
                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                    Tile.C7, Tile.C8, Tile.C9,
                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                ],
            },
            melds_by_seat={0: [TripletMeld((Tile.C1, Tile.C1, Tile.C1))]},
            replacement_tiles=[Tile.W4],
        )
        game_add.next_step = game_add.check_draw_next_step()
        wall_before = len(game_add.board.wall)
        self.assertEqual(game_add.next_step[0]["kong"]["type"], Action.ADDKONG)

        game_add.step(1)
        self.assertFalse(game_add.over)
        self.assertEqual(game_add.state["draw"], Tile.W4)
        self.assertEqual(len(game_add.board.wall), wall_before - 1)
        self.assertIn(Tile.W4, game_add.players[0].hand.tiles)
        self.assertEqual(game_add.state["hand"], sorted(game_add.players[0].hand.tiles))
        self.assertEqual(game_add.next_step[0]["discard"]["type"], Action.DISCARD)
        self._assert_tile_conservation(game_add)

        # 3) Discard KONG (明槓)
        game_open = self._setup_conserved_game_with_melds(
            hands_by_seat={
                0: [
                    Tile.C1,
                    Tile.D1, Tile.D2, Tile.D3, Tile.D4, Tile.D5, Tile.D6,
                    Tile.D7, Tile.D8, Tile.D9, Tile.W1, Tile.W1,
                    Tile.W2, Tile.W2, Tile.W3, Tile.W3, Tile.Dragon1,
                ],
                2: [
                    Tile.C1, Tile.C1, Tile.C1,
                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                    Tile.C7, Tile.C8, Tile.C9,
                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                ],
            },
            replacement_tiles=[Tile.W4],
        )
        game_open.turn = 0
        game_open.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
        game_open.step(int(Tile.C1))
        wall_before = len(game_open.board.wall)
        self.assertEqual(game_open.next_step[0]["kong"]["type"], Action.KONG)
        self.assertEqual(game_open.next_step[0]["kong"]["player"], 2)

        game_open.step(1)
        self.assertFalse(game_open.over)
        self.assertEqual(game_open.turn, 2)
        self.assertEqual(game_open.state["draw"], Tile.W4)
        self.assertEqual(len(game_open.board.wall), wall_before - 1)
        self.assertIn(Tile.W4, game_open.players[2].hand.tiles)
        self.assertEqual(game_open.state["hand"], sorted(game_open.players[2].hand.tiles))
        self.assertEqual(game_open.next_step[0]["discard"]["type"], Action.DISCARD)
        self._assert_tile_conservation(game_open)

    def test_win_after_kong_offered_accept_and_decline(self):
        # Winning 13-tile base hand waiting on W1 after kong (4 melds + pair W1)
        waiting_13 = [
            Tile.C2, Tile.C3, Tile.C4,
            Tile.C5, Tile.C6, Tile.C7,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.W1,
        ]
        # Test across CLOSEDKONG, ADDKONG, and KONG (both accept and decline WIN)
        for kong_kind in ("closed", "add", "open"):
            for accept_win in (True, False):
                with self.subTest(kong_kind=kong_kind, accept_win=accept_win):
                    if kong_kind == "closed":
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={0: [Tile.C1] * 4 + waiting_13},
                            replacement_tiles=[Tile.W1],
                        )
                        game.next_step = game.check_draw_next_step()
                        kong_seat = 0
                    elif kong_kind == "add":
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={0: [Tile.C1] + waiting_13},
                            melds_by_seat={0: [TripletMeld((Tile.C1, Tile.C1, Tile.C1))]},
                            replacement_tiles=[Tile.W1],
                        )
                        game.next_step = game.check_draw_next_step()
                        kong_seat = 0
                    else:
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={
                                0: [
                                    Tile.C1,
                                    Tile.B4, Tile.B5, Tile.B6, Tile.B7, Tile.B8, Tile.B9,
                                    Tile.D4, Tile.D5, Tile.D6, Tile.D7, Tile.D8, Tile.D9,
                                    Tile.W2, Tile.W2, Tile.W3, Tile.W3,
                                ],
                                2: [Tile.C1] * 3 + waiting_13,
                            },
                            replacement_tiles=[Tile.W1],
                        )
                        game.turn = 0
                        game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
                        game.step(int(Tile.C1))
                        kong_seat = 2

                    # Accept the kong
                    game.step(1)
                    self.assertFalse(game.over)
                    self.assertEqual(game.state["draw"], Tile.W1)
                    self.assertEqual(game.next_step[0]["win"]["type"], Action.WIN)
                    self.assertEqual(game.next_step[0]["win"]["player"], kong_seat)
                    self.assertEqual(game.next_step[-1]["discard"]["type"], Action.DISCARD)

                    wall_after_kong = len(game.board.wall)
                    if accept_win:
                        game.step(1)
                        self.assertTrue(game.over)
                        self.assertTrue(game.state["win"])
                        self.assertEqual(game.turn, kong_seat)
                        self.assertEqual(game.next_step, [])
                        self.assertEqual(len(game.board.wall), wall_after_kong)
                    else:
                        game.step(0)
                        self.assertFalse(game.over)
                        self.assertEqual(len(game.board.wall), wall_after_kong)
                        self.assertEqual(
                            game.next_step,
                            [{"discard": {"player": kong_seat, "tile": None, "type": Action.DISCARD}}],
                        )
                    self._assert_tile_conservation(game)

    def test_chained_kongs_offered_after_replacement_draw(self):
        # P0 has 4x C1 (CLOSEDKONG) and 3x C2; replacement tile 1 is C2 (enables second CLOSEDKONG),
        # replacement tile 2 is W1 (completes winning hand after chained kong).
        game = self._setup_conserved_game_with_melds(
            hands_by_seat={
                0: [
                    Tile.C1, Tile.C1, Tile.C1, Tile.C1,
                    Tile.C2, Tile.C2, Tile.C2,
                    Tile.B1, Tile.B2, Tile.B3,
                    Tile.D1, Tile.D2, Tile.D3,
                    Tile.D4, Tile.D5, Tile.D6,
                    Tile.W1,
                ],
            },
            replacement_tiles=[Tile.C2, Tile.W1],
        )
        game.next_step = game.check_draw_next_step()
        self.assertEqual(game.next_step[0]["kong"]["type"], Action.CLOSEDKONG)

        # First CLOSEDKONG (C1) -> draws C2 -> offers second CLOSEDKONG (C2)
        game.step(1)
        self.assertEqual(game.state["draw"], Tile.C2)
        self.assertEqual(game.next_step[0]["kong"]["type"], Action.CLOSEDKONG)
        self.assertEqual(game.next_step[0]["kong"]["tile"].tiles, (Tile.C2, Tile.C2, Tile.C2, Tile.C2))

        # Second CLOSEDKONG (C2) -> draws W1 -> offers WIN (槓上開花)
        game.step(1)
        self.assertEqual(game.state["draw"], Tile.W1)
        self.assertEqual(len(game.players[0].declaration.melds), 2)
        self.assertEqual(game.next_step[0]["win"]["type"], Action.WIN)

        game.step(1)
        self.assertTrue(game.over)
        self.assertTrue(game.state["win"])
        self._assert_tile_conservation(game)

        # Also verify chained KONG -> ADDKONG -> DISCARD
        game_add = self._setup_conserved_game_with_melds(
            hands_by_seat={
                0: [
                    Tile.C1,
                    Tile.B4, Tile.B5, Tile.B6, Tile.B7, Tile.B8, Tile.B9,
                    Tile.D4, Tile.D5, Tile.D6, Tile.D7, Tile.D8, Tile.D9,
                    Tile.W2, Tile.W2, Tile.W3, Tile.W3,
                ],
                2: [
                    Tile.C1, Tile.C1, Tile.C1,
                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                    Tile.C7, Tile.C8, Tile.C9,
                    Tile.B1, Tile.B2,
                ],
            },
            melds_by_seat={2: [TripletMeld((Tile.D1, Tile.D1, Tile.D1))]},
            replacement_tiles=[Tile.D1, Tile.W4],
        )
        game_add.turn = 0
        game_add.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
        game_add.step(int(Tile.C1))
        self.assertEqual(game_add.next_step[0]["kong"]["type"], Action.KONG)

        # P2 accepts KONG (C1) -> draws D1 -> offers ADDKONG (D1)
        game_add.step(1)
        self.assertEqual(game_add.turn, 2)
        self.assertEqual(game_add.state["draw"], Tile.D1)
        self.assertEqual(game_add.next_step[0]["kong"]["type"], Action.ADDKONG)
        self.assertEqual(game_add.next_step[0]["kong"]["tile"], Tile.D1)

        # P2 accepts ADDKONG (D1) -> draws W4 -> offers DISCARD
        game_add.step(1)
        self.assertEqual(game_add.state["draw"], Tile.W4)
        self.assertEqual(game_add.next_step, [{"discard": {"player": 2, "tile": None, "type": Action.DISCARD}}])
        self._assert_tile_conservation(game_add)

    def test_kong_wall_exhaustion_ends_game_cleanly(self):
        for kong_kind in ("closed", "add", "open"):
            for wall_size in (16, 0):
                with self.subTest(kong_kind=kong_kind, wall_size=wall_size):
                    if kong_kind == "closed":
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={
                                0: [
                                    Tile.C1, Tile.C1, Tile.C1, Tile.C1,
                                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                                    Tile.C7, Tile.C8, Tile.C9,
                                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                                ],
                            },
                            wall_size=wall_size,
                        )
                        game.next_step = game.check_draw_next_step()
                        kong_seat = 0
                    elif kong_kind == "add":
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={
                                0: [
                                    Tile.C1,
                                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                                    Tile.C7, Tile.C8, Tile.C9,
                                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                                ],
                            },
                            melds_by_seat={0: [TripletMeld((Tile.C1, Tile.C1, Tile.C1))]},
                            wall_size=wall_size,
                        )
                        game.next_step = game.check_draw_next_step()
                        kong_seat = 0
                    else:
                        game = self._setup_conserved_game_with_melds(
                            hands_by_seat={
                                0: [
                                    Tile.C1,
                                    Tile.D1, Tile.D2, Tile.D3, Tile.D4, Tile.D5, Tile.D6,
                                    Tile.D7, Tile.D8, Tile.D9, Tile.W1, Tile.W1,
                                    Tile.W2, Tile.W2, Tile.W3, Tile.W3, Tile.Dragon1,
                                ],
                                2: [
                                    Tile.C1, Tile.C1, Tile.C1,
                                    Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
                                    Tile.C7, Tile.C8, Tile.C9,
                                    Tile.B1, Tile.B2, Tile.B3, Tile.B4, Tile.B5,
                                ],
                            },
                            wall_size=wall_size,
                        )
                        game.turn = 0
                        game.next_step = [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}]
                        game.step(int(Tile.C1))
                        kong_seat = 2

                    game.step(1)
                    self.assertTrue(game.over)
                    self.assertEqual(game.next_step, [])
                    self.assertIsNone(game.state["draw"])
                    self.assertEqual(len(game.board.wall), wall_size)
                    self.assertEqual(game.turn, kong_seat)
                    self.assertEqual(game.state["hand"], sorted(game.players[kong_seat].hand.tiles))
                    self._assert_tile_conservation(game)

    def test_multiple_closed_kongs_queued_decline_and_accept(self):
        hand_with_two_quads = [
            Tile.C1, Tile.C1, Tile.C1, Tile.C1,
            Tile.C2, Tile.C2, Tile.C2, Tile.C2,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.W1, Tile.W2, Tile.W3,
        ]
        # Case 1: Decline both closed kongs -> transitions to DISCARD without drawing
        game1 = self._setup_conserved_game_with_melds(hands_by_seat={0: hand_with_two_quads})
        game1.next_step = game1.check_draw_next_step()
        wall_before = len(game1.board.wall)

        self.assertEqual(len(game1.next_step), 3)
        self.assertEqual(game1.next_step[0]["kong"]["type"], Action.CLOSEDKONG)
        self.assertEqual(game1.next_step[0]["kong"]["tile"].tiles, (Tile.C1, Tile.C1, Tile.C1, Tile.C1))
        self.assertEqual(game1.next_step[1]["kong"]["type"], Action.CLOSEDKONG)
        self.assertEqual(game1.next_step[1]["kong"]["tile"].tiles, (Tile.C2, Tile.C2, Tile.C2, Tile.C2))
        self.assertEqual(game1.next_step[2]["discard"]["type"], Action.DISCARD)

        game1.step(0)
        self.assertEqual(len(game1.board.wall), wall_before)
        self.assertEqual(game1.next_step[0]["kong"]["tile"].tiles, (Tile.C2, Tile.C2, Tile.C2, Tile.C2))

        game1.step(0)
        self.assertEqual(len(game1.board.wall), wall_before)
        self.assertEqual(
            game1.next_step,
            [{"discard": {"player": 0, "tile": None, "type": Action.DISCARD}}],
        )

        # Case 2: Decline first (C1), accept second (C2) -> draws replacement tile and re-offers C1 before DISCARD
        game2 = self._setup_conserved_game_with_melds(
            hands_by_seat={0: hand_with_two_quads},
            replacement_tiles=[Tile.W4],
        )
        game2.next_step = game2.check_draw_next_step()
        game2.step(0)  # decline C1
        game2.step(1)  # accept C2

        self.assertFalse(game2.over)
        self.assertEqual(game2.state["draw"], Tile.W4)
        self.assertEqual(len(game2.players[0].declaration.melds), 1)
        self.assertEqual(game2.players[0].declaration.melds[0].tiles, (Tile.C2, Tile.C2, Tile.C2, Tile.C2))
        self.assertEqual(game2.next_step[0]["kong"]["type"], Action.CLOSEDKONG)
        self.assertEqual(game2.next_step[0]["kong"]["tile"].tiles, (Tile.C1, Tile.C1, Tile.C1, Tile.C1))
        self.assertEqual(game2.next_step[-1]["discard"]["type"], Action.DISCARD)
        self._assert_tile_conservation(game2)
