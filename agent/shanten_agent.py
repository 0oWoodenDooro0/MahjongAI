"""16-tile Taiwanese Mahjong shanten/ukeire heuristic agent.

Pure Python + NumPy implementation with no TensorFlow/Keras dependency. Uses
only legal ADR-0002 ``(26, 34)`` observation planes and ``(39,)`` action masks
(never accesses hidden wall or opponent hands).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
from gymnasium.spaces import Discrete

from .algorithmAgent import Agent
from env.mahjong_v0 import (
    ACTION_SPACE_SIZE,
    CHOW_ACTION,
    KONG_ACTION,
    NUM_TILE_ACTIONS,
    OBS_ACROSS_DECLARATION_SLICE,
    OBS_CANDIDATE_MELD_PLANE,
    OBS_CANDIDATE_TILE_PLANE,
    OBS_DOWNSTREAM_DECLARATION_SLICE,
    OBS_OWN_DECLARATION_SLICE,
    OBS_OWN_HAND_SLICE,
    OBS_RIVER_SLICE,
    OBS_UPSTREAM_DECLARATION_SLICE,
    PASS_ACTION,
    PONG_ACTION,
    WIN_ACTION,
)

_SUIT_END = 27
_MAX_MELDS = 5


def _prune_pareto(pairs: Iterable[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    best_by_melds: dict[int, int] = {}
    for melds, taatsu in pairs:
        if melds not in best_by_melds or taatsu > best_by_melds[melds]:
            best_by_melds[melds] = taatsu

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
    start = 0
    end = len(counts)
    while start < end and counts[start] == 0:
        start += 1
    if start == end:
        return ((0, 0),)
    while end > start and counts[end - 1] == 0:
        end -= 1
    if start > 0 or end < len(counts):
        return _suit_blocks(counts[start:end])

    c0 = counts[0]
    n = len(counts)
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

    results.extend(_suit_blocks(counts[1:]))
    return _prune_pareto(results)


def _combine_blocks(
    left: Tuple[Tuple[int, int], ...],
    right: Tuple[Tuple[int, int], ...],
) -> Tuple[Tuple[int, int], ...]:
    if left == ((0, 0),):
        return right
    if right == ((0, 0),):
        return left
    return _prune_pareto((m1 + m2, t1 + t2) for m1, t1 in left for m2, t2 in right)


def _evaluate_blocks(
    combined: Tuple[Tuple[int, int], ...],
    declared_melds: int,
    extra_melds: int,
    extra_taatsu: int,
    has_head: int,
) -> int:
    best = 2 * _MAX_MELDS
    base_melds = declared_melds + extra_melds
    for melds, taatsu in combined:
        total_melds = base_melds + melds
        if total_melds > _MAX_MELDS:
            total_melds = _MAX_MELDS
        total_blocks = total_melds + extra_taatsu + taatsu
        if total_blocks > _MAX_MELDS:
            total_blocks = _MAX_MELDS
        shanten = 2 * _MAX_MELDS - (total_melds + total_blocks) - has_head
        if shanten < best:
            best = shanten
    return best


def calculate_shanten(
    counts: Sequence[int],
    *,
    declared_melds: int | None = None,
) -> int:
    """Compute exact standard 16-tile Taiwanese Mahjong shanten (5 melds + 1 pair).

    Returns ``-1`` for a winning hand, ``0`` for tenpai, ``1`` for 1-shanten, etc.
    When ``declared_melds`` is omitted, it is inferred as ``max(0, 5 - total_tiles // 3)``.
    """
    if len(counts) != NUM_TILE_ACTIONS:
        raise ValueError(f"Expected {NUM_TILE_ACTIONS} tile counts, got {len(counts)}")

    if declared_melds is None:
        total_tiles = sum(int(c) for c in counts)
        declared_melds = max(0, _MAX_MELDS - total_tiles // 3)
    elif declared_melds < 0 or declared_melds > _MAX_MELDS:
        raise ValueError(f"declared_melds must be in [0, {_MAX_MELDS}], got {declared_melds}")

    suits = (
        tuple(int(c) for c in counts[0:9]),
        tuple(int(c) for c in counts[9:18]),
        tuple(int(c) for c in counts[18:27]),
    )
    honors = tuple(int(c) for c in counts[_SUIT_END:NUM_TILE_ACTIONS])

    suit_patterns = (_suit_blocks(suits[0]), _suit_blocks(suits[1]), _suit_blocks(suits[2]))
    honor_melds = sum(1 for c in honors if c >= 3)
    honor_taatsu = sum(1 for c in honors if c == 2)

    base_combined = _combine_blocks(
        _combine_blocks(suit_patterns[0], suit_patterns[1]),
        suit_patterns[2],
    )
    best_shanten = _evaluate_blocks(
        base_combined, declared_melds, honor_melds, honor_taatsu, has_head=0
    )

    for suit_idx, suit in enumerate(suits):
        other_combined = _combine_blocks(
            suit_patterns[(suit_idx + 1) % 3],
            suit_patterns[(suit_idx + 2) % 3],
        )
        for tile_idx, count in enumerate(suit):
            if count >= 2:
                reduced = suit[:tile_idx] + (count - 2,) + suit[tile_idx + 1 :]
                combined = _combine_blocks(_suit_blocks(reduced), other_combined)
                candidate = _evaluate_blocks(
                    combined, declared_melds, honor_melds, honor_taatsu, has_head=1
                )
                if candidate < best_shanten:
                    best_shanten = candidate

    for count in honors:
        if count >= 2:
            reduced = count - 2
            delta_melds = (1 if reduced >= 3 else 0) - (1 if count >= 3 else 0)
            delta_taatsu = (1 if reduced == 2 else 0) - (1 if count == 2 else 0)
            candidate = _evaluate_blocks(
                base_combined,
                declared_melds,
                honor_melds + delta_melds,
                honor_taatsu + delta_taatsu,
                has_head=1,
            )
            if candidate < best_shanten:
                best_shanten = candidate

    return best_shanten


def compute_unseen_counts(observation: np.ndarray) -> np.ndarray:
    """Compute remaining unseen copies per tile from legal ``(26, 34)`` planes only."""
    own_hand = observation[OBS_OWN_HAND_SLICE].sum(axis=0, dtype=np.int16)
    own_decl = observation[OBS_OWN_DECLARATION_SLICE].sum(axis=0, dtype=np.int16)
    down_decl = observation[OBS_DOWNSTREAM_DECLARATION_SLICE].sum(axis=0, dtype=np.int16)
    across_decl = observation[OBS_ACROSS_DECLARATION_SLICE].sum(axis=0, dtype=np.int16)
    up_decl = observation[OBS_UPSTREAM_DECLARATION_SLICE].sum(axis=0, dtype=np.int16)
    river = observation[OBS_RIVER_SLICE].sum(axis=0, dtype=np.int16)
    visible = own_hand + own_decl + down_decl + across_decl + up_decl + river
    return np.clip(4 - visible, 0, 4).astype(np.int8)


def _candidate_improving_tiles(counts: Sequence[int], unseen: Sequence[int]) -> list[int]:
    candidates: set[int] = set()
    for tile in range(_SUIT_END):
        if counts[tile] <= 0:
            continue
        suit_base = (tile // 9) * 9
        rank = tile - suit_base
        low = max(0, rank - 2)
        high = min(8, rank + 2)
        for r in range(low, high + 1):
            idx = suit_base + r
            if unseen[idx] > 0:
                candidates.add(idx)
    for tile in range(_SUIT_END, NUM_TILE_ACTIONS):
        if counts[tile] > 0 and unseen[tile] > 0:
            candidates.add(tile)
    return sorted(candidates)


def compute_ukeire(
    counts: Sequence[int],
    unseen: Sequence[int],
    *,
    declared_melds: int | None = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Return ``(total_live_ukeire, improving_tile_indices)`` for ``counts``."""
    base_shanten = calculate_shanten(counts, declared_melds=declared_melds)
    if declared_melds is None:
        declared_melds = max(0, _MAX_MELDS - sum(int(c) for c in counts) // 3)
    work = [int(c) for c in counts]
    total = 0
    improving: list[int] = []
    for tile in _candidate_improving_tiles(work, unseen):
        if work[tile] >= 4:
            continue
        work[tile] += 1
        new_shanten = calculate_shanten(work, declared_melds=declared_melds)
        work[tile] -= 1
        if new_shanten < base_shanten:
            total += int(unseen[tile])
            improving.append(tile)
    return total, tuple(improving)


def _one_hot(action_idx: int) -> np.ndarray:
    vec = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
    vec[action_idx] = 1
    return vec


def _tile_safety_score(tile: int, unseen: Sequence[int], river: Sequence[int]) -> int:
    """Return heuristic discard safety score (higher = safer) from public planes."""
    river_count = int(river[tile])
    unseen_count = int(unseen[tile])

    if river_count >= 3:
        score = 100
    elif river_count == 2:
        score = 75
    elif river_count == 1:
        score = 50
    else:
        score = 0

    if tile >= _SUIT_END:
        score += 24
        if unseen_count == 0:
            score += 200
        elif unseen_count == 1 and river_count >= 1:
            score += 40
        return score

    suit_base = (tile // 9) * 9
    rank = tile - suit_base
    if rank in (0, 8):
        score += 18
    elif rank in (1, 7):
        score += 12
    elif rank in (2, 6):
        score += 4

    dead_left = rank == 0 or unseen[suit_base + rank - 1] == 0
    dead_right = rank == 8 or unseen[suit_base + rank + 1] == 0
    if rank > 0 and unseen[suit_base + rank - 1] == 0:
        score += 10
    if rank < 8 and unseen[suit_base + rank + 1] == 0:
        score += 10
    if dead_left and dead_right:
        score += 6
    return score


def _max_opponent_melds(observation: np.ndarray) -> int:
    return max(
        int(observation[OBS_DOWNSTREAM_DECLARATION_SLICE].sum()) // 3,
        int(observation[OBS_ACROSS_DECLARATION_SLICE].sum()) // 3,
        int(observation[OBS_UPSTREAM_DECLARATION_SLICE].sum()) // 3,
    )


def _should_fold(
    observation: np.ndarray,
    total_river: int,
    best_shanten: int,
    best_ukeire: int,
) -> bool:
    opp_melds = _max_opponent_melds(observation)
    return (
        (opp_melds >= 3 and best_shanten >= 2)
        or (opp_melds >= 4 and best_shanten >= 1)
        or (total_river >= 48 and best_shanten >= 2)
        or (best_shanten == 0 and best_ukeire == 0 and opp_melds >= 2)
    )


class ShantenAgent(Agent):
    """Heuristic teacher agent using 16-tile shanten, live ukeire, call gating, and defense."""

    def action(
        self,
        agent: str,
        action_space: Discrete,
        observation_space: Dict[str, Any],
        info: Dict[str, Any] | None = None,
    ) -> np.ndarray:
        observation = observation_space["observation"]
        mask = np.asarray(observation_space["action_mask"], dtype=np.int8)
        tile_mask = mask[:NUM_TILE_ACTIONS]
        if np.any(tile_mask):
            return _one_hot(self._choose_discard(observation, tile_mask))
        return _one_hot(self._choose_call(observation, mask))

    def _best_discard_outcome(
        self,
        hand_counts: list[int],
        unseen: Sequence[int],
        declared_melds: int,
    ) -> Tuple[int, int, int]:
        """Return ``(best_tile, best_shanten, best_ukeire)`` ignoring defense."""
        best_shanten = 2 * _MAX_MELDS
        candidates: list[Tuple[int, int]] = []
        for tile, count in enumerate(hand_counts):
            if count <= 0:
                continue
            hand_counts[tile] -= 1
            s = calculate_shanten(hand_counts, declared_melds=declared_melds)
            hand_counts[tile] += 1
            candidates.append((tile, s))
            if s < best_shanten:
                best_shanten = s

        best_tile = candidates[0][0]
        best_ukeire = -1
        for tile, s in candidates:
            if s != best_shanten:
                continue
            hand_counts[tile] -= 1
            ukeire, _ = compute_ukeire(
                hand_counts, unseen, declared_melds=declared_melds
            )
            hand_counts[tile] += 1
            if ukeire > best_ukeire:
                best_ukeire = ukeire
                best_tile = tile
        return best_tile, best_shanten, best_ukeire

    def _choose_call(self, observation: np.ndarray, mask: np.ndarray) -> int:
        if mask[WIN_ACTION]:
            return WIN_ACTION

        pass_or_first = PASS_ACTION if mask[PASS_ACTION] else int(np.flatnonzero(mask)[0])
        hand_counts = observation[OBS_OWN_HAND_SLICE].sum(axis=0, dtype=np.int16).tolist()
        own_decl = observation[OBS_OWN_DECLARATION_SLICE].sum(axis=0, dtype=np.int16).tolist()
        unseen = compute_unseen_counts(observation).tolist()
        declared_melds = max(0, _MAX_MELDS - sum(hand_counts) // 3)

        trigger_plane = observation[OBS_CANDIDATE_TILE_PLANE]
        if not np.any(trigger_plane):
            return pass_or_first
        trigger_idx = int(np.argmax(trigger_plane))

        if mask[CHOW_ACTION]:
            meld_plane = observation[OBS_CANDIDATE_MELD_PLANE]
            to_remove = [int(t) for t in np.flatnonzero(meld_plane) if int(t) != trigger_idx]
            if len(to_remove) == 2 and all(hand_counts[t] >= 1 for t in to_remove):
                cur_shanten = calculate_shanten(hand_counts, declared_melds=declared_melds)
                post_counts = hand_counts.copy()
                for t in to_remove:
                    post_counts[t] -= 1
                _, post_shanten, post_ukeire = self._best_discard_outcome(
                    post_counts, unseen, declared_melds + 1
                )
                if post_shanten < cur_shanten and (post_shanten > 0 or post_ukeire > 0):
                    return CHOW_ACTION
            return pass_or_first

        if mask[PONG_ACTION]:
            if hand_counts[trigger_idx] >= 2:
                cur_shanten = calculate_shanten(hand_counts, declared_melds=declared_melds)
                post_counts = hand_counts.copy()
                post_counts[trigger_idx] -= 2
                _, post_shanten, post_ukeire = self._best_discard_outcome(
                    post_counts, unseen, declared_melds + 1
                )
                if post_shanten < cur_shanten and (post_shanten > 0 or post_ukeire > 0):
                    return PONG_ACTION
            return pass_or_first

        if mask[KONG_ACTION]:
            # CLOSEDKONG: player holds all 4 copies (self-turn, draws replacement).
            if hand_counts[trigger_idx] == 4:
                _, cur_shanten, cur_ukeire = self._best_discard_outcome(
                    hand_counts, unseen, declared_melds
                )
                post_counts = hand_counts.copy()
                post_counts[trigger_idx] = 0
                post_shanten = calculate_shanten(post_counts, declared_melds=declared_melds + 1)
                post_ukeire, _ = compute_ukeire(
                    post_counts, unseen, declared_melds=declared_melds + 1
                )
                if post_shanten < cur_shanten or (
                    post_shanten == cur_shanten
                    and post_ukeire >= cur_ukeire
                    and (post_shanten > 0 or post_ukeire > 0)
                ):
                    return KONG_ACTION
                return pass_or_first

            # ADDKONG: player already declared a triplet and holds the 4th copy (self-turn).
            if own_decl[trigger_idx] == 3 and hand_counts[trigger_idx] >= 1:
                _, cur_shanten, cur_ukeire = self._best_discard_outcome(
                    hand_counts, unseen, declared_melds
                )
                post_counts = hand_counts.copy()
                post_counts[trigger_idx] -= 1
                post_shanten = calculate_shanten(post_counts, declared_melds=declared_melds)
                post_ukeire, _ = compute_ukeire(
                    post_counts, unseen, declared_melds=declared_melds
                )
                if post_shanten < cur_shanten or (
                    post_shanten == cur_shanten
                    and post_ukeire >= cur_ukeire
                    and (post_shanten > 0 or post_ukeire > 0)
                ):
                    return KONG_ACTION
                return pass_or_first

            # Open KONG (daiminkan): player holds 3 copies and claims 4th discard.
            if hand_counts[trigger_idx] == 3:
                cur_shanten = calculate_shanten(hand_counts, declared_melds=declared_melds)
                post_counts = hand_counts.copy()
                post_counts[trigger_idx] = 0
                post_shanten = calculate_shanten(post_counts, declared_melds=declared_melds + 1)
                post_ukeire, _ = compute_ukeire(
                    post_counts, unseen, declared_melds=declared_melds + 1
                )
                if post_shanten < cur_shanten and (post_shanten > 0 or post_ukeire > 0):
                    return KONG_ACTION
            return pass_or_first

        return pass_or_first

    def _choose_discard(self, observation: np.ndarray, tile_mask: np.ndarray) -> int:
        hand_counts = observation[OBS_OWN_HAND_SLICE].sum(axis=0, dtype=np.int16).tolist()
        river = observation[OBS_RIVER_SLICE].sum(axis=0, dtype=np.int16).tolist()
        unseen = compute_unseen_counts(observation).tolist()
        declared_melds = max(0, _MAX_MELDS - sum(hand_counts) // 3)
        legal_tiles = [int(t) for t in np.flatnonzero(tile_mask)]

        best_shanten = 2 * _MAX_MELDS
        shanten_by_tile: list[Tuple[int, int]] = []
        for tile in legal_tiles:
            hand_counts[tile] -= 1
            s = calculate_shanten(hand_counts, declared_melds=declared_melds)
            hand_counts[tile] += 1
            shanten_by_tile.append((tile, s))
            if s < best_shanten:
                best_shanten = s

        best_off_key: Tuple[int, int, int] | None = None
        best_off_tile = legal_tiles[0]
        best_ukeire = -1
        for tile, s in shanten_by_tile:
            if s != best_shanten:
                continue
            hand_counts[tile] -= 1
            ukeire, _ = compute_ukeire(
                hand_counts, unseen, declared_melds=declared_melds
            )
            hand_counts[tile] += 1
            if ukeire > best_ukeire:
                best_ukeire = ukeire
            safety = _tile_safety_score(tile, unseen, river)
            key = (s, -ukeire, -safety)
            if best_off_key is None or key < best_off_key:
                best_off_key = key
                best_off_tile = tile

        if _should_fold(observation, sum(river), best_shanten, best_ukeire):
            best_fold_key: Tuple[int, int] | None = None
            fold_candidates: list[Tuple[int, int, int]] = []
            for tile, s in shanten_by_tile:
                safety = _tile_safety_score(tile, unseen, river)
                fold_key = (safety, -s)
                if best_fold_key is None or fold_key > best_fold_key:
                    best_fold_key = fold_key
                    fold_candidates = [(tile, s, safety)]
                elif fold_key == best_fold_key:
                    fold_candidates.append((tile, s, safety))

            if len(fold_candidates) == 1:
                return fold_candidates[0][0]
            best_fold_tile = fold_candidates[0][0]
            best_fold_ukeire = -1
            for tile, _, _ in fold_candidates:
                hand_counts[tile] -= 1
                ukeire, _ = compute_ukeire(
                    hand_counts, unseen, declared_melds=declared_melds
                )
                hand_counts[tile] += 1
                if ukeire > best_fold_ukeire:
                    best_fold_ukeire = ukeire
                    best_fold_tile = tile
            return best_fold_tile

        return best_off_tile
