import copy
import random
from typing import Optional, Dict, Any

from .action import Action
from .board import Board
from .player import Player
from .tile import Tile


class Game:
    def __init__(self, rng: Optional[random.Random] = None):
        self.board = Board(rng=rng)
        self.players = [Player(0), Player(1), Player(2), Player(3)]
        self.turn = 0
        self.over = False
        self.next_step = []
        self.state: Dict[str, Any] = {"move_count": 0, "win": None, "draw": None, "player": None, "action": None,
                                      "hand": None, "discard": None}

    def init_game(self):
        self.deal()
        draw_tile = self.draw()
        self.get_turn_player().draw(draw_tile)
        self.next_step = self.check_draw_next_step(draw_tile)

    def deal(self):
        for _ in range(16):
            for player in self.players:
                draw_tile = self.board.draw()
                player.draw(draw_tile)

    def draw(self) -> Optional[Tile]:
        draw_tile = self.board.draw()
        if draw_tile is None:
            self.over = True
        return draw_tile

    def draw_replacement(self) -> Optional[Tile]:
        draw_tile = self.board.draw_replacement()
        if draw_tile is None:
            self.over = True
        return draw_tile

    def _complete_kong_draw(self, player: Player) -> None:
        draw_tile = self.draw_replacement()
        self.state["draw"] = draw_tile
        if draw_tile is None:
            self.next_step = []
            return
        player.draw(draw_tile)
        self.next_step = self.check_draw_next_step(draw_tile)

    def get_discard_tile(self) -> Tile:
        return self.board.get_last_discard_tile()

    def get_turn_player(self) -> Player:
        return self.players[self.turn]

    def turn_next(self):
        self.turn = (self.turn + 1) % len(self.players)

    def win(self):
        self.over = True

    def check_discard_next_step(self, discard_tile: Tile):
        next_step = []
        opponents = [
            self.players[(self.turn + offset) % len(self.players)]
            for offset in range(1, len(self.players))
        ]
        for player in opponents:
            if player.can_win(discard_tile):
                next_step.append({"win": {"player": player.turn, "tile": discard_tile, "type": Action.WIN}})
        for player in opponents:
            if kong_tiles := player.can_kong(discard_tile):
                next_step.append({"kong": {"player": player.turn, "tile": kong_tiles, "type": Action.KONG}})
            if pong_tiles := player.can_pong(discard_tile):
                next_step.append({"pong": {"player": player.turn, "tile": pong_tiles, "type": Action.PONG}})
        next_player = opponents[0]
        if chow_tiles_list := next_player.can_chow(discard_tile):
            for chow_tiles in chow_tiles_list:
                next_step.append({"chow": {"player": next_player.turn, "tile": chow_tiles, "type": Action.CHOW}})
        return next_step

    def check_draw_next_step(self, draw_tile: Optional[Tile] = None):
        next_step = []
        player = self.get_turn_player()
        if player.can_self_win():
            win_tile = draw_tile if draw_tile is not None else player.hand.tiles[-1]
            next_step.append({"win": {"player": player.turn, "tile": win_tile, "type": Action.WIN}})
        if add_kong_tile_list := player.can_add_kong():
            for add_kong_tile in add_kong_tile_list:
                next_step.append({"kong": {"player": player.turn, "tile": add_kong_tile, "type": Action.ADDKONG}})
        if closed_kong_tiles_list := player.can_closed_kong():
            for closed_kong_tiles in closed_kong_tiles_list:
                next_step.append({"kong": {"player": player.turn, "tile": closed_kong_tiles, "type": Action.CLOSEDKONG}})
        next_step.append({"discard": {"player": player.turn, "tile": None, "type": Action.DISCARD}})
        return next_step

    def step(self, action: int):
        if self.over:
            raise RuntimeError("Cannot step a finished game")
        self.state["draw"] = None
        self.state["discard"] = None
        next_step = self.next_step[0]
        action_agent = list(next_step.keys())[0]
        next_action = next_step[action_agent]
        player = self.players[next_action["player"]]
        self.state["player"] = str(player)
        self.state["action"] = next_action["type"]
        match next_action["type"]:
            case Action.DISCARD:
                discard_tile = Tile(action)
                player.discard(discard_tile)
                if len(player.hand.tiles) not in [1, 4, 7, 10, 13, 16]:
                    raise Exception("not right hand tiles")
                self.board.discard_to_river(discard_tile)
                self.next_step = self.check_discard_next_step(discard_tile)
                self.turn_next()
                self.state["move_count"] += 1
                self.state["discard"] = discard_tile
            case Action.CHOW:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    self.turn = player.turn
                    player.chow(next_action["tile"], self.get_discard_tile())
                    self.next_step = [{"discard": {"player": self.turn, "tile": None, "type": Action.DISCARD}}]
                    self.state["move_count"] += 1
            case Action.PONG:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    self.turn = player.turn
                    player.pong(next_action["tile"], self.get_discard_tile())
                    self.next_step = [{"discard": {"player": self.turn, "tile": None, "type": Action.DISCARD}}]
                    self.state["move_count"] += 1
            case Action.KONG:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    self.turn = player.turn
                    player.kong(next_action["tile"], self.get_discard_tile())
                    self._complete_kong_draw(player)
                    self.state["move_count"] += 1
            case Action.CLOSEDKONG:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    self.turn = player.turn
                    player.closed_kong(next_action["tile"])
                    self._complete_kong_draw(player)
                    self.state["move_count"] += 1
            case Action.ADDKONG:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    self.turn = player.turn
                    player.add_kong(next_action["tile"])
                    self._complete_kong_draw(player)
                    self.state["move_count"] += 1
            case Action.WIN:
                if action == 0 and self.next_step:
                    self.next_step.pop(0)
                else:
                    if len(player.hand.tiles) in [1, 4, 7, 10, 13, 16]:
                        player.draw(self.get_discard_tile())
                    if len(player.hand.tiles) not in [2, 5, 8, 11, 14, 17]:
                        raise Exception("not right hand tiles")
                    self.turn = player.turn
                    self.win()
                    self.next_step = []
                    self.state["move_count"] += 1
                    self.state["win"] = True

        if not self.over and not self.next_step:
            draw_tile = self.draw()
            self.state["draw"] = draw_tile
            if draw_tile is None:
                self.over = True
                return
            self.get_turn_player().draw(draw_tile)
            self.next_step = self.check_draw_next_step(draw_tile)

        self.state["hand"] = sorted(copy.deepcopy(self.get_turn_player().hand.tiles))
