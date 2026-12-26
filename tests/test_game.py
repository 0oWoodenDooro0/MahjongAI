from unittest import TestCase

from mahjong import Action, Game, Tile
from mahjong.meld import TripletMeld


class TestGame(TestCase):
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
