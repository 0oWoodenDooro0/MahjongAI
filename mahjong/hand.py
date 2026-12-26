from functools import lru_cache
from typing import Iterable, List, Tuple

import numpy as np

from .tile import Tile


def _prune_pareto(pairs: Iterable[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    best_by_melds: dict[int, int] = {}
    for melds, taatsu in pairs:
        if melds not in best_by_melds or taatsu > best_by_melds[melds]:
            best_by_melds[melds] = taatsu

    # Score = melds + min(melds + taatsu, 5), which is monotone in (melds, melds + taatsu).
    # Iterating melds descending keeps only pairs that strictly increase (melds + taatsu).
    pruned: list[Tuple[int, int]] = []
    max_blocks = -1
    for melds in sorted(best_by_melds, reverse=True):
        taatsu = best_by_melds[melds]
        blocks = melds + taatsu
        if blocks > max_blocks:
            pruned.append((melds, taatsu))
            max_blocks = blocks
    return tuple(pruned)


@lru_cache(maxsize=65536)
def _suit_blocks(counts: Tuple[int, ...]) -> Tuple[Tuple[int, int], ...]:
    idx = 0
    n = len(counts)
    while idx < n and counts[idx] == 0:
        idx += 1
    if idx == n:
        return ((0, 0),)
    if idx > 0:
        return _suit_blocks(counts[idx:])

    c0 = counts[0]
    results: list[Tuple[int, int]] = []

    if c0 >= 3:
        for melds, taatsu in _suit_blocks((c0 - 3,) + counts[1:]):
            results.append((melds + 1, taatsu))
    if n >= 3 and counts[1] >= 1 and counts[2] >= 1:
        for melds, taatsu in _suit_blocks((c0 - 1, counts[1] - 1, counts[2] - 1) + counts[3:]):
            results.append((melds + 1, taatsu))
    if c0 >= 2:
        for melds, taatsu in _suit_blocks((c0 - 2,) + counts[1:]):
            results.append((melds, taatsu + 1))
    if n >= 2 and counts[1] >= 1:
        for melds, taatsu in _suit_blocks((c0 - 1, counts[1] - 1) + counts[2:]):
            results.append((melds, taatsu + 1))
    if n >= 3 and counts[2] >= 1:
        for melds, taatsu in _suit_blocks((c0 - 1, counts[1], counts[2] - 1) + counts[3:]):
            results.append((melds, taatsu + 1))

    # Leave all remaining copies of counts[0] isolated (unused).
    results.extend(_suit_blocks(counts[1:]))
    return _prune_pareto(results)


def _combine_blocks(
    left: Tuple[Tuple[int, int], ...], right: Tuple[Tuple[int, int], ...]
) -> Tuple[Tuple[int, int], ...]:
    return _prune_pareto((m1 + m2, t1 + t2) for m1, t1 in left for m2, t2 in right)


class Hand:
    def __init__(self, tiles: List[Tile] = None):
        self.tiles = tiles
        if tiles is None:
            self.tiles = []

    def draw(self, tile: Tile):
        self.tiles.append(tile)

    def discard(self, tile: Tile):
        self.tiles.remove(tile)

    def count(self, tile: Tile):
        return self.tiles.count(tile)

    def mask(self) -> np.ndarray:
        data = [int(self.tiles.count(Tile(i)) > 0) for i in range(34)]
        return np.asarray(data, dtype=np.int8)

    def observation(self) -> np.ndarray:
        mask = np.asarray([self.tiles.count(Tile(i)) for i in range(34)])
        observation = []
        for i in range(4):
            observation.append(np.where(mask > i, 1, 0))
        return np.asarray(observation, dtype=np.int8)

    def check_listen_count(self) -> int:
        counts = [0] * 34
        for tile in self.tiles:
            counts[int(tile)] += 1

        declared_melds = max(0, 5 - len(self.tiles) // 3)
        suits = (tuple(counts[0:9]), tuple(counts[9:18]), tuple(counts[18:27]))
        honors = counts[27:34]

        suit_patterns = tuple(_suit_blocks(suit) for suit in suits)
        honor_melds = sum(1 for c in honors if c >= 3)
        honor_taatsu = sum(1 for c in honors if c == 2)

        def _evaluate(
            combined: Tuple[Tuple[int, int], ...],
            extra_melds: int,
            extra_taatsu: int,
            has_head: int,
        ) -> int:
            best = 10
            for melds, taatsu in combined:
                total_melds = min(5, declared_melds + extra_melds + melds)
                total_taatsu = extra_taatsu + taatsu
                shanten = 10 - (total_melds + min(total_melds + total_taatsu, 5)) - has_head
                if shanten < best:
                    best = shanten
            return best

        base_combined = _combine_blocks(_combine_blocks(suit_patterns[0], suit_patterns[1]), suit_patterns[2])
        best_shanten = _evaluate(base_combined, honor_melds, honor_taatsu, has_head=0)

        for suit_idx, suit in enumerate(suits):
            other_combined = _combine_blocks(
                suit_patterns[(suit_idx + 1) % 3],
                suit_patterns[(suit_idx + 2) % 3],
            )
            for tile_idx, count in enumerate(suit):
                if count >= 2:
                    reduced_suit = suit[:tile_idx] + (count - 2,) + suit[tile_idx + 1:]
                    combined = _combine_blocks(_suit_blocks(reduced_suit), other_combined)
                    candidate = _evaluate(combined, honor_melds, honor_taatsu, has_head=1)
                    if candidate < best_shanten:
                        best_shanten = candidate

        for count in honors:
            if count >= 2:
                reduced_count = count - 2
                delta_melds = (1 if reduced_count >= 3 else 0) - (1 if count >= 3 else 0)
                delta_taatsu = (1 if reduced_count == 2 else 0) - (1 if count == 2 else 0)
                candidate = _evaluate(
                    base_combined,
                    honor_melds + delta_melds,
                    honor_taatsu + delta_taatsu,
                    has_head=1,
                )
                if candidate < best_shanten:
                    best_shanten = candidate

        return best_shanten

    @property
    def listen_count(self) -> int:
        return self.check_listen_count()

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, item):
        return self.tiles[item]

    def __iter__(self):
        return iter(self.tiles)

    def __next__(self):
        return next(self.__iter__())
