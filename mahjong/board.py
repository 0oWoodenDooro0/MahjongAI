import random
from typing import Optional

import numpy as np

from .tile import Tile


class Board:
    def __init__(self, rng: Optional[random.Random] = None):
        self.river: list[Tile] = []
        self.wall: list[Tile] = []
        for tile in Tile:
            self.wall.extend((tile, tile, tile, tile))
        shuffler = random if rng is None else rng
        shuffler.shuffle(self.wall)

    def draw(self) -> Optional[Tile]:
        if len(self.wall) <= 16:
            return None
        return self.wall.pop()

    def draw_replacement(self) -> Optional[Tile]:
        if len(self.wall) <= 16:
            return None
        return self.wall.pop(0)

    def discard_to_river(self, tile: Tile):
        self.river.append(tile)

    def get_last_discard_tile(self) -> Tile:
        return self.river.pop()

    def river_observation(self):
        mask = np.asarray([self.river.count(Tile(i)) for i in range(34)])
        observation = []
        for i in range(4):
            observation.append(np.where(mask > i, 1, 0))
        return np.asarray(observation, dtype=np.int8)
