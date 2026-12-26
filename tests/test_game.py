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
