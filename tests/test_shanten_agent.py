from collections.abc import Sequence
import random
import unittest

import numpy as np

from agent.shanten_agent import (
    ShantenAgent,
    calculate_shanten,
    compute_ukeire,
    compute_unseen_counts,
)
from env.mahjong_v0 import (
    ACTION_SPACE_SIZE,
    CHOW_ACTION,
    KONG_ACTION,
    NUM_TILE_ACTIONS,
    OBSERVATION_SHAPE,
    OBS_DOWNSTREAM_DECLARATION_SLICE,
    OBS_OWN_DECLARATION_SLICE,
    OBS_OWN_HAND_SLICE,
    OBS_RIVER_SLICE,
    PASS_ACTION,
    PONG_ACTION,
    WIN_ACTION,
)
from gymnasium.spaces import Discrete
from mahjong import Hand, Tile


def _thermometer(counts: Sequence[int]) -> np.ndarray:
    arr = np.asarray(counts, dtype=np.int8)
    return np.stack([(arr > i).astype(np.int8) for i in range(4)], axis=0)


def _make_obs(
    hand: Sequence[Tile],
    *,
    own_decl: Sequence[Tile] = (),
    down_decl: Sequence[Tile] = (),
    across_decl: Sequence[Tile] = (),
    up_decl: Sequence[Tile] = (),
    river: Sequence[Tile] = (),
    trigger: Tile | None = None,
    candidate_meld: Sequence[Tile] = (),
) -> np.ndarray:
    obs = np.zeros(OBSERVATION_SHAPE, dtype=np.int8)
    obs[OBS_OWN_HAND_SLICE] = _thermometer(_counts(*hand))
    obs[OBS_OWN_DECLARATION_SLICE] = _thermometer(_counts(*own_decl))
    obs[OBS_DOWNSTREAM_DECLARATION_SLICE] = _thermometer(_counts(*down_decl))
    obs[12:16] = _thermometer(_counts(*across_decl))
    obs[16:20] = _thermometer(_counts(*up_decl))
    obs[OBS_RIVER_SLICE] = _thermometer(_counts(*river))
    if trigger is not None:
        obs[24, int(trigger)] = 1
    for tile in candidate_meld:
        obs[25, int(tile)] = 1
    return obs


def _discard_mask(hand: Sequence[Tile]) -> np.ndarray:
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
    for tile in hand:
        mask[int(tile)] = 1
    return mask


def _call_mask(accept_action: int) -> np.ndarray:
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
    mask[PASS_ACTION] = 1
    mask[accept_action] = 1
    return mask


def _counts(*tiles: Tile) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[int(tile)] += 1
    return counts


class ShantenCalculationTests(unittest.TestCase):
    def test_winning_concealed_hand_is_minus_one(self):
        tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D2, Tile.D2, Tile.D2,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        self.assertEqual(calculate_shanten(_counts(*tiles)), -1)

    def test_tenpai_concealed_hands_are_zero(self):
        # Tanki wait on Dragon1
        tanki = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D2, Tile.D2, Tile.D2,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1,
        ]
        self.assertEqual(calculate_shanten(_counts(*tanki)), 0)

        # Ryanmen wait on D4/D7
        ryanmen = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D5, Tile.D6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        self.assertEqual(calculate_shanten(_counts(*ryanmen)), 0)

        # Shanpon wait on W1/Dragon1
        shanpon = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D2, Tile.D2, Tile.D2,
            Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        self.assertEqual(calculate_shanten(_counts(*shanpon)), 0)

    def test_one_shanten_concealed_hand(self):
        # 4 melds + 1 pair + 2 isolated tiles (16 tiles) -> 1-shanten
        tiles = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D2, Tile.D2, Tile.D2,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W1, Tile.W3,
        ]
        self.assertEqual(calculate_shanten(_counts(*tiles)), 1)

    def test_melded_hands_with_explicit_and_inferred_declared_melds(self):
        # 2 declared melds -> 10 concealed tiles for tenpai
        tenpai_10 = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.D5, Tile.D6,
            Tile.B7, Tile.B7, Tile.B7,
            Tile.Dragon2, Tile.Dragon2,
        ]
        self.assertEqual(calculate_shanten(_counts(*tenpai_10), declared_melds=2), 0)
        self.assertEqual(calculate_shanten(_counts(*tenpai_10)), 0)

        # 4 declared melds -> 4 concealed tiles for tenpai (wait on D5/D8)
        tenpai_4 = [Tile.D6, Tile.D7, Tile.Dragon3, Tile.Dragon3]
        self.assertEqual(calculate_shanten(_counts(*tenpai_4), declared_melds=4), 0)
        self.assertEqual(calculate_shanten(_counts(*tenpai_4)), 0)

        # 5 declared melds -> 2 concealed tiles for win, 1 for tanki tenpai
        self.assertEqual(calculate_shanten(_counts(Tile.W1, Tile.W1), declared_melds=5), -1)
        self.assertEqual(calculate_shanten(_counts(Tile.W1), declared_melds=5), 0)

        # 3 declared melds -> 7 concealed tiles, 1-shanten
        one_shanten_7 = [
            Tile.C2, Tile.C3, Tile.C4,
            Tile.D1, Tile.D2,
            Tile.W1, Tile.W4,
        ]
        self.assertEqual(calculate_shanten(_counts(*one_shanten_7), declared_melds=3), 1)
        self.assertEqual(calculate_shanten(_counts(*one_shanten_7)), 1)

    def test_matches_hand_listen_count_on_random_hands(self):
        rng = random.Random(2027)
        deck = [Tile(i) for i in range(34) for _ in range(4)]
        for hand_size in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17):
            for _ in range(10):
                sample = rng.sample(deck, hand_size)
                expected = Hand(sample).check_listen_count()
                actual = calculate_shanten(_counts(*sample))
                self.assertEqual(actual, expected, f"Mismatch for hand_size={hand_size}: {sample}")

    def test_rejects_invalid_counts_length(self):
        with self.assertRaises(ValueError):
            calculate_shanten([0] * 33)


class UkeireAndDiscardTests(unittest.TestCase):
    def test_compute_unseen_counts_uses_observable_planes_only(self):
        hand = [Tile.C1, Tile.C1, Tile.D5]
        down_decl = [Tile.C1, Tile.C1, Tile.C1]
        river = [Tile.D5, Tile.D5, Tile.W1]
        obs = _make_obs(hand, down_decl=down_decl, river=river)
        unseen = compute_unseen_counts(obs)
        self.assertEqual(unseen.shape, (NUM_TILE_ACTIONS,))
        self.assertEqual(int(unseen[Tile.C1]), 0)  # clamped: 4 - 2 - 3 -> 0
        self.assertEqual(int(unseen[Tile.D5]), 1)  # 4 - 1 - 2
        self.assertEqual(int(unseen[Tile.W1]), 3)  # 4 - 1
        self.assertEqual(int(unseen[Tile.B9]), 4)

    def test_compute_ukeire_counts_only_live_improving_tiles(self):
        # Ryanmen tenpai waiting on D4 and D7 (4 + 4 = 8 max live tiles)
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D5, Tile.D6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ]
        obs = _make_obs(hand, river=[Tile.D4, Tile.D4, Tile.D4, Tile.D4, Tile.D7])
        unseen = compute_unseen_counts(obs)
        total, waits = compute_ukeire(_counts(*hand), unseen, declared_melds=0)
        self.assertEqual(total, 3)  # 0 live D4 + 3 live D7
        self.assertEqual(waits, (int(Tile.D7),))

    def test_discard_prefers_live_wait_over_dead_wait(self):
        # 17-tile hand:
        # Discard D2 -> tanki on D1 (0 live if 3 in river)
        # Discard D1 -> tanki on D2 (3 live in wall)
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.D1, Tile.D2,
        ]
        # D1 has 3 in river (0 left); D2 has 0 in river (3 left)
        obs = _make_obs(hand, river=[Tile.D1, Tile.D1, Tile.D1, Tile.D3, Tile.D3, Tile.D3, Tile.D3])
        mask = _discard_mask(hand)
        policy = ShantenAgent()
        action_vec = policy.action(
            agent="player_0",
            action_space=Discrete(ACTION_SPACE_SIZE),
            observation_space={"observation": obs, "action_mask": mask},
            info={"dark": [Tile.D1] * 10},  # poison hidden info must be ignored
        )
        self.assertEqual(action_vec.shape, (ACTION_SPACE_SIZE,))
        self.assertEqual(int(action_vec.sum()), 1)
        self.assertEqual(int(np.argmax(action_vec)), int(Tile.D1))

    def test_discard_drops_isolated_tile_to_keep_tenpai(self):
        # 17-tile hand: 4 melds + pair + D5, D6 + isolated W2
        # Discarding W2 achieves tenpai (wait on D4/D7)
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D5, Tile.D6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W2,
        ]
        obs = _make_obs(hand)
        mask = _discard_mask(hand)
        policy = ShantenAgent()
        action_vec = policy.action(
            agent="player_0",
            action_space=Discrete(ACTION_SPACE_SIZE),
            observation_space={"observation": obs, "action_mask": mask},
            info={},
        )
        self.assertEqual(int(np.argmax(action_vec)), int(Tile.W2))


class CallGatingTests(unittest.TestCase):
    def setUp(self):
        self.policy = ShantenAgent()
        self.action_space = Discrete(ACTION_SPACE_SIZE)

    def _decide(self, obs: np.ndarray, mask: np.ndarray) -> int:
        vec = self.policy.action(
            agent="player_0",
            action_space=self.action_space,
            observation_space={"observation": obs, "action_mask": mask},
            info={},
        )
        self.assertEqual(vec.shape, (ACTION_SPACE_SIZE,))
        self.assertEqual(int(vec.sum()), 1)
        idx = int(np.argmax(vec))
        self.assertEqual(int(mask[idx]), 1)
        return idx

    def test_always_accepts_win(self):
        hand = [Tile.C1, Tile.C2, Tile.C3, Tile.W1]
        obs = _make_obs(hand, trigger=Tile.W1)
        self.assertEqual(self._decide(obs, _call_mask(WIN_ACTION)), WIN_ACTION)

    def test_accepts_chow_that_improves_shanten(self):
        # 2-shanten hand with D5, D6 + isolated W1, W2, W3; claiming D4 -> 1-shanten
        hand_2sh = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.Dragon1, Tile.Dragon1,
            Tile.D5, Tile.D6,
            Tile.W1, Tile.W2, Tile.W3,
        ]
        self.assertEqual(calculate_shanten(_counts(*hand_2sh)), 2)
        obs = _make_obs(
            hand_2sh,
            trigger=Tile.D4,
            candidate_meld=(Tile.D4, Tile.D5, Tile.D6),
        )
        self.assertEqual(self._decide(obs, _call_mask(CHOW_ACTION)), CHOW_ACTION)

    def test_passes_chow_that_breaks_complete_meld_without_improving_shanten(self):
        # Hand already contains D4, D5, D6 complete sequence (duplicate-tile disambiguation case).
        # Calling CHOW (D4, D5, D6) on D4 leaves D4 (removes D5, D6), breaking the sequence!
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.Dragon1, Tile.Dragon1,
            Tile.D4, Tile.D5, Tile.D6,
            Tile.W1, Tile.W2,
        ]
        self.assertEqual(calculate_shanten(_counts(*hand)), 1)
        obs = _make_obs(
            hand,
            trigger=Tile.D4,
            candidate_meld=(Tile.D4, Tile.D5, Tile.D6),
        )
        self.assertEqual(self._decide(obs, _call_mask(CHOW_ACTION)), PASS_ACTION)

    def test_passes_chow_leading_to_dead_tenpai(self):
        # Claiming D4 gives tenpai waiting only on D1/D4? No: make tanki on Dragon2 with all 3 other Dragon2 visible.
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.Dragon1, Tile.Dragon1, Tile.Dragon1,
            Tile.D5, Tile.D6,
            Tile.Dragon2, Tile.Dragon3,
        ]
        # Claiming D4 leaves Dragon2, Dragon3 -> discarding Dragon3 gives tanki on Dragon2 (0 live)
        # and discarding Dragon2 gives tanki on Dragon3 (0 live).
        river = [
            Tile.Dragon2, Tile.Dragon2, Tile.Dragon2,
            Tile.Dragon3, Tile.Dragon3, Tile.Dragon3,
        ]
        obs = _make_obs(
            hand,
            river=river,
            trigger=Tile.D4,
            candidate_meld=(Tile.D4, Tile.D5, Tile.D6),
        )
        self.assertEqual(self._decide(obs, _call_mask(CHOW_ACTION)), PASS_ACTION)

    def test_accepts_pong_that_improves_shanten(self):
        # 1-shanten: 3 melds + 1 pair + W1 pair + 2 isolated tiles -> PONG W1 moves to 0-shanten?
        # Wait: 4 melds (C1-3, C4-6, B3-5) = 3 melds, + D5-6 + Dragon1x2 + W1x2 + W2 = 1-shanten.
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D5, Tile.D6,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W1, Tile.W1,
            Tile.W2,
        ]
        self.assertEqual(calculate_shanten(_counts(*hand)), 1)
        obs = _make_obs(
            hand,
            trigger=Tile.W1,
            candidate_meld=(Tile.W1,),
        )
        self.assertEqual(self._decide(obs, _call_mask(PONG_ACTION)), PONG_ACTION)

    def test_passes_pong_that_breaks_only_head_without_improving_shanten(self):
        # 1-shanten where Dragon1, Dragon1 is a pair and taking it into a triplet keeps shanten at 1 (actually test verifies no blind call).
        # 4 melds + pair (Dragon1x2) + 2 isolated (W1, W2) = 16 tiles, shanten = 1.
        # PONG Dragon1 -> 5 melds + W1, W2 -> discard W2 -> 5 melds + W1 (tanki = 0-shanten, so that's actually good!).
        # Better case: already holding Dragon1x3 (a complete triplet) and calling PONG doesn't apply? Wait: player.can_pong triggers if count >= 2!
        # With count == 3 (triplet in hand + 4th discarded), calling PONG breaks the triplet leaving 1 isolated tile!
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D2, Tile.D3, Tile.D4,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon2,
        ]
        # Before: tenpai (0-shanten, tanki on Dragon2).
        # Calling PONG on W1 removes two W1s, leaving W1 + Dragon2 -> discard one -> tanki tenpai (same shanten, exposed hand, no improvement).
        self.assertEqual(calculate_shanten(_counts(*hand)), 0)
        obs = _make_obs(
            hand,
            trigger=Tile.W1,
            candidate_meld=(Tile.W1,),
        )
        self.assertEqual(self._decide(obs, _call_mask(PONG_ACTION)), PASS_ACTION)

    def test_passes_open_kong_when_shanten_does_not_improve(self):
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D2, Tile.D3, Tile.D4,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon2,
        ]
        obs = _make_obs(
            hand,
            trigger=Tile.W1,
            candidate_meld=(Tile.W1,),
        )
        self.assertEqual(self._decide(obs, _call_mask(KONG_ACTION)), PASS_ACTION)

    def test_closed_kong_accepted_when_safe_and_passed_when_breaking_sequence(self):
        # Safe closed kong: 4x W1 + 4 melds? Wait: 17 tiles = 4x W1 + 3 melds + D5,D6 + Dragon1x2 (13 tiles)
        # Wait: discarding W1 leaves 3x W1 (meld) + 3 melds + D5,D6 + Dragon1x2 -> tenpai!
        # Closed kong on W1 leaves 1 declared meld + 3 melds + D5,D6 + Dragon1x2 -> tenpai (same shanten, free draw).
        safe_hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D5, Tile.D6,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W1, Tile.W1, Tile.W1, Tile.W1,
        ]
        safe_obs = _make_obs(safe_hand, trigger=Tile.W1, candidate_meld=(Tile.W1,))
        self.assertEqual(self._decide(safe_obs, _call_mask(KONG_ACTION)), KONG_ACTION)

        # Bad closed kong: 4x C3 where the 4th C3 completes C1-C2-C3 (tenpai if discarded, worse if konged!)
        bad_hand = [
            Tile.C1, Tile.C2,
            Tile.C3, Tile.C3, Tile.C3, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D5, Tile.D6,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W1,
        ]
        # Wait: discarding W1 gives C1,C2,C3 + C3,C3,C3 + C4,C5,C6 + B3,B4,B5 + D5,D6 + Dragon1x2 (0-shanten!).
        # Closed kong on C3 leaves C1,C2 + C4,C5,C6 + B3,B4,B5 + D5,D6 + Dragon1x2 + W1 (1-shanten!).
        bad_obs = _make_obs(bad_hand, trigger=Tile.C3, candidate_meld=(Tile.C3,))
        self.assertEqual(self._decide(bad_obs, _call_mask(KONG_ACTION)), PASS_ACTION)

    def test_add_kong_accepted_when_preserving_shanten(self):
        # 1 declared meld (W1x3), 14 tiles concealed, holding 4th W1 as isolated tile
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D5, Tile.D6,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W1,
        ]
        obs = _make_obs(
            hand,
            own_decl=(Tile.W1, Tile.W1, Tile.W1),
            trigger=Tile.W1,
            candidate_meld=(Tile.W1,),
        )
        self.assertEqual(self._decide(obs, _call_mask(KONG_ACTION)), KONG_ACTION)


class DefenseTests(unittest.TestCase):
    def setUp(self):
        self.policy = ShantenAgent()
        self.action_space = Discrete(ACTION_SPACE_SIZE)

    def _discard(self, obs: np.ndarray, hand: Sequence[Tile]) -> int:
        vec = self.policy.action(
            agent="player_0",
            action_space=self.action_space,
            observation_space={"observation": obs, "action_mask": _discard_mask(hand)},
            info={},
        )
        return int(np.argmax(vec))

    def test_tie_breaks_toward_river_visible_tile(self):
        # W2 has 2 copies in opponent declaration; W3 has 2 copies in river; W4 has 2 copies in declaration.
        # All three have identical unseen count (1) -> identical (shanten, ukeire).
        # Defense must prefer river-visible W3 over declaration-only W2/W4.
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.D2, Tile.D2, Tile.D2,
            Tile.Dragon1, Tile.Dragon1,
            Tile.W2, Tile.W3, Tile.W4,
        ]
        obs = _make_obs(
            hand,
            down_decl=[Tile.W2, Tile.W2, Tile.W4, Tile.W4],
            river=[Tile.W3, Tile.W3],
        )
        self.assertEqual(self._discard(obs, hand), int(Tile.W3))

    def test_tie_breaks_toward_honor_over_middle_suited_tile(self):
        # 5 melds + pair-candidate isolated W2 (honor) vs isolated D5 (middle suited tile).
        # Wait: make both W2 and D5 completely isolated with equal shanten & ukeire.
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.Dragon1, Tile.Dragon1,
            Tile.D5,
            Tile.W2,
            Tile.W3,
        ]
        # Both D5 and W2/W3 are isolated; wait — D5 can connect with D3,D4,D6,D7 so D5 actually has higher ukeire!
        # Put all D3,D4,D6,D7 visible in river/decl (4 each) so D5 has 0 neighbors live AND W2 has equal ukeire?
        # Even cleaner: give both W2 and W3 0 live extra copies, and test W1 vs D5 with D3..D7 dead:
        dead_neighbors = (
            [Tile.D3] * 4 + [Tile.D4] * 4 + [Tile.D6] * 4 + [Tile.D7] * 4
            + [Tile.D5] * 3 + [Tile.W2] * 3 + [Tile.W3] * 3
        )
        # With 0 live copies of D3..D7, D5, W2, W3, discarding D5 vs W2 vs W3 has identical (shanten=1, ukeire=0)!
        # Honor W2/W3 must be preferred over middle suited tile D5.
        obs = _make_obs(hand, river=dead_neighbors)
        chosen = self._discard(obs, hand)
        self.assertIn(chosen, (int(Tile.W2), int(Tile.W3)))

    def test_folds_to_safe_river_tile_when_opponent_has_three_melds_and_hand_is_far(self):
        # Hand is 2-shanten (contains C5-C6 connected + W1 isolated that is safe in river).
        # Wait: even better, make offensive best discard be D5 (unseen middle tile) while W1 (in river)
        # breaks a pair/taatsu (sacrificing 1 shanten? Wait: test that W1 is discarded instead of dangerous D5).
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.D2, Tile.D3,
            Tile.B4, Tile.B5,
            Tile.W1, Tile.W1,
            Tile.W2, Tile.W3,
            Tile.Dragon1, Tile.Dragon2, Tile.Dragon3,
            Tile.C5, Tile.C6,
            Tile.D5,
        ]
        # Opponent downstream has 3 declared melds (9 tiles).
        down_decl = [
            Tile.B1, Tile.B1, Tile.B1,
            Tile.B2, Tile.B2, Tile.B2,
            Tile.B9, Tile.B9, Tile.B9,
        ]
        # W1 has 2 visible in river (so 4 total visible with our 2 -> DEAD honor, 100% safe!).
        # D5 is completely unseen middle tile.
        obs = _make_obs(hand, down_decl=down_decl, river=[Tile.W1, Tile.W1])
        self.assertEqual(self._discard(obs, hand), int(Tile.W1))

    def test_does_not_fold_when_already_tenpai_with_live_waits(self):
        # Tenpai hand (discarding D5 keeps tenpai wait on W2/W3? No, make D5 isolated so dropping D5 gives tenpai).
        hand = [
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.B3, Tile.B4, Tile.B5,
            Tile.B7, Tile.B8, Tile.B9,
            Tile.D2, Tile.D3,
            Tile.W1, Tile.W1,
            Tile.D5,
        ]
        down_decl = [
            Tile.W2, Tile.W2, Tile.W2,
            Tile.W3, Tile.W3, Tile.W3,
            Tile.W4, Tile.W4, Tile.W4,
        ]
        # Even though W1 is visible in river (safe), discarding W1 breaks our only pair and ruins tenpai!
        # With opponent at 3 melds and us already tenpai with live D1/D4 waits, push by discarding D5.
        obs = _make_obs(hand, down_decl=down_decl, river=[Tile.W1, Tile.W1])
        self.assertEqual(self._discard(obs, hand), int(Tile.D5))


class IntegrationAndCliTests(unittest.TestCase):
    def test_exported_from_agent_package(self):
        import agent

        self.assertIs(agent.ShantenAgent, ShantenAgent)
        self.assertIn("ShantenAgent", agent.__all__)

    def test_agent_cli_accepts_shanten_for_generate_and_eval(self):
        from agent.agent import _build_parser

        parser = _build_parser()
        gen_args = parser.parse_args(["generate", "--agent", "shanten", "--times", "1"])
        self.assertEqual(gen_args.agent, "shanten")
        eval_args = parser.parse_args(["eval", "--agent", "shanten", "--times", "1"])
        self.assertEqual(eval_args.agent, "shanten")

    def test_train_pipeline_builds_shanten_teacher_and_accepts_cli_flag(self):
        from agent.train_pipeline import _build_parser, _build_teacher

        teacher = _build_teacher("shanten")
        self.assertIsInstance(teacher, ShantenAgent)
        args = _build_parser().parse_args(["--agent", "shanten", "--episodes", "1"])
        self.assertEqual(args.agent, "shanten")

    def test_runs_full_episode_in_mahjong_env_without_illegal_actions(self):
        from agent.agent import run_in_agent

        state = run_in_agent(ShantenAgent(), seed=123)
        self.assertIn("move_count", state)
        self.assertGreater(state["move_count"], 0)


if __name__ == "__main__":
    unittest.main()
