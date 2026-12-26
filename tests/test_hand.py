import random
from unittest import TestCase

import numpy as np

from mahjong import Hand, Player, Tile


class TestHand(TestCase):
    def test_draw(self):
        hand = Hand()
        hand.draw(Tile.C1)
        self.assertEqual([Tile.C1], hand.tiles)

    def test_discard(self):
        hand = Hand([Tile.C1, Tile.C2, Tile.C3])
        hand.discard(Tile.C3)
        self.assertEqual([Tile.C1, Tile.C2], hand.tiles)

    def test_init_copies_input_list(self):
        source = [Tile.C1, Tile.C2]
        hand = Hand(source)
        source.append(Tile.C3)
        self.assertEqual([Tile.C1, Tile.C2], hand.tiles)

        hand.draw(Tile.D1)
        self.assertEqual([Tile.C1, Tile.C2, Tile.C3], source)

    def test_hand_is_iterable_not_iterator(self):
        hand = Hand([Tile.C1, Tile.C2])
        self.assertEqual(list(hand), [Tile.C1, Tile.C2])
        self.assertFalse(hasattr(hand, "__next__"))
        with self.assertRaises(TypeError):
            next(hand)

    def test_count(self):
        hand = Hand([Tile.C1, Tile.C2, Tile.C2])
        self.assertEqual(2, hand.count(Tile.C2))

    def test_mask(self):
        hand = Hand()
        hand.draw(Tile.C1)
        hand.draw(Tile.C2)
        mask = hand.mask()
        for i in range(34):
            if i == 0 or i == 1:
                self.assertEqual(1, mask[i])
            else:
                self.assertEqual(0, mask[i])

    def test_observation(self):
        hand = Hand()
        hand.draw(Tile.C1)
        hand.draw(Tile.C2)
        observation = hand.observation()
        np.testing.assert_equal(np.asarray([np.asarray(
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            np.zeros(34), np.zeros(34), np.zeros(34)]), observation)

    def test_check_listen_count(self):
        hand = Hand(
            [Tile.C2, Tile.C2, Tile.C3, Tile.C6, Tile.C7, Tile.B1, Tile.B3, Tile.B8, Tile.B9, Tile.D3, Tile.D7, Tile.D8,
             Tile.W2, Tile.Dragon1, Tile.Dragon1, Tile.Dragon1])
        self.assertEqual(hand.check_listen_count(), 3)
        hand = Hand(
            [Tile.C1, Tile.C2, Tile.C3, Tile.C5, Tile.C6, Tile.C8, Tile.C9, Tile.B2, Tile.B3, Tile.B5, Tile.B6, Tile.B8,
             Tile.B9, Tile.D1, Tile.D2, Tile.D3])
        self.assertEqual(hand.check_listen_count(), 3)
        hand = Hand(
            [Tile.C1, Tile.C2, Tile.C3, Tile.C5, Tile.C6, Tile.C8, Tile.C9, Tile.B2, Tile.B3, Tile.B5, Tile.B6, Tile.B9,
             Tile.B9, Tile.D1, Tile.D2, Tile.D3])
        self.assertEqual(hand.check_listen_count(), 2)
        hand = Hand([Tile.D3, Tile.D3, Tile.D3, Tile.C7, Tile.C7, Tile.C8, Tile.C8, Tile.D9, Tile.B1, Tile.B2])
        self.assertEqual(hand.check_listen_count(), 1)
        hand = Hand([Tile.C1, Tile.D3, Tile.D3, Tile.C7, Tile.C7, Tile.C8, Tile.C8, Tile.D9, Tile.B1, Tile.B2])
        self.assertEqual(hand.check_listen_count(), 2)

    def test_check_listen_count_winning_17_tile_hands(self):
        # Standard 5 melds + 1 pair (17 tiles)
        winning_hand = Hand([
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ])
        self.assertTrue(Player.check_is_win(winning_hand.tiles))
        self.assertEqual(winning_hand.check_listen_count(), -1)

        # Overlapping winning hand where greedy sequence extraction fails:
        # Optimal: (C1,C1) head + (C2,C2,C2) + (C3,C4,C5) + D123 + B123 + W1x3
        overlapping_win = Hand([
            Tile.C1, Tile.C1, Tile.C2, Tile.C2, Tile.C2, Tile.C3, Tile.C4, Tile.C5,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
        ])
        self.assertTrue(Player.check_is_win(overlapping_win.tiles))
        self.assertEqual(overlapping_win.check_listen_count(), -1)

    def test_check_listen_count_tenpai_waits(self):
        # Tanki (single pair wait): 5 melds + 1 isolated tile
        tanki = Hand([
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1, Tile.W1,
            Tile.Dragon1,
        ])
        self.assertEqual(tanki.check_listen_count(), 0)

        # Ryanmen (two-sided sequence wait): 4 melds + 1 pair + D7,D8
        ryanmen = Hand([
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1,
            Tile.D7, Tile.D8,
        ])
        self.assertEqual(ryanmen.check_listen_count(), 0)

        # Shanpon (dual-pair wait): 4 melds + 2 pairs
        shanpon = Hand([
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1,
            Tile.Dragon1, Tile.Dragon1,
        ])
        self.assertEqual(shanpon.check_listen_count(), 0)

    def test_check_listen_count_pairless_and_triplet_false_positive_hands(self):
        # 4 melds + 2 sequence taatsu, no pair -> 1-shanten (not tenpai)
        pairless = Hand([
            Tile.C1, Tile.C2, Tile.C3,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D7, Tile.D8,
            Tile.B7, Tile.B8,
        ])
        self.assertEqual(pairless.check_listen_count(), 1)

        # Triplet C1x3 must not falsely count as a separate head/pair -> 1-shanten
        triplet_only = Hand([
            Tile.C1, Tile.C1, Tile.C1,
            Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D7, Tile.D8,
            Tile.B7, Tile.B8,
        ])
        self.assertEqual(triplet_only.check_listen_count(), 1)

        # 17-tile pairless 3 melds (with triplet) + 4 taatsu -> 2-shanten
        triplet_17_pairless = Hand([
            Tile.C1, Tile.C1, Tile.C1,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.C4, Tile.C5,
            Tile.C7, Tile.C8,
            Tile.D5, Tile.D6,
            Tile.B5, Tile.B6,
        ])
        self.assertFalse(Player.check_is_win(triplet_17_pairless.tiles))
        self.assertEqual(triplet_17_pairless.check_listen_count(), 2)

    def test_check_listen_count_overlapping_shapes(self):
        # Splitting C1x3 into head (C1,C1) + sequence (C1,C2,C3) gives 4 melds + head + taatsu = tenpai (0)
        split_triplet_for_head = Hand([
            Tile.C1, Tile.C1, Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.D7, Tile.D8,
        ])
        self.assertEqual(split_triplet_for_head.check_listen_count(), 0)

        # Classic 134457m trap: skipping meld (C3,C4,C5) for 3 taatsu (C1,C3)+(C4,C4)+(C5,C7) gives 2-shanten
        skip_meld_for_three_taatsu = Hand([
            Tile.C1, Tile.C3, Tile.C4, Tile.C4, Tile.C5, Tile.C7,
            Tile.D1, Tile.D2, Tile.D3,
            Tile.B1, Tile.B2, Tile.B3,
            Tile.W1, Tile.W1,
            Tile.W2, Tile.W3,
        ])
        self.assertEqual(skip_meld_for_three_taatsu.check_listen_count(), 2)

        # Greedy kanchan (C1,C3) must not destroy meld (C3,C4,C5) when taatsu are capped -> 3-shanten
        kanchan_vs_meld = Hand([
            Tile.C1, Tile.C3, Tile.C4, Tile.C5,
            Tile.D1, Tile.D2, Tile.D5, Tile.D6,
            Tile.B1, Tile.B2, Tile.B5, Tile.B6,
            Tile.W1, Tile.W1, Tile.W2, Tile.W2,
        ])
        self.assertEqual(kanchan_vs_meld.check_listen_count(), 3)

    def test_check_listen_count_open_meld_reduced_lengths(self):
        # (pre-draw 3k+1 tenpai, post-draw 3k+2 win, pre-draw 3k+1 1-shanten)
        cases = [
            # 1 declared meld (13/14 tiles)
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6, Tile.D1, Tile.D2, Tile.D3, Tile.B1, Tile.B2, Tile.B3, Tile.W1],
                0,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6, Tile.D1, Tile.D2, Tile.D3, Tile.B1, Tile.B2, Tile.B3, Tile.W1, Tile.W1],
                -1,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.C4, Tile.C5, Tile.C6, Tile.D1, Tile.D2, Tile.D3, Tile.D7, Tile.D8, Tile.B7, Tile.B8],
                1,
            ),
            # 2 declared melds (10/11 tiles)
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D1, Tile.D2, Tile.D3, Tile.B1, Tile.B2, Tile.B3, Tile.W1],
                0,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D1, Tile.D2, Tile.D3, Tile.B1, Tile.B2, Tile.B3, Tile.W1, Tile.W1],
                -1,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D1, Tile.D2, Tile.D3, Tile.D7, Tile.D8, Tile.B7, Tile.B8],
                1,
            ),
            # 3 declared melds (7/8 tiles)
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D1, Tile.D2, Tile.D3, Tile.W1],
                0,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D1, Tile.D2, Tile.D3, Tile.W1, Tile.W1],
                -1,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.D7, Tile.D8, Tile.B7, Tile.B8],
                1,
            ),
            # 4 declared melds (4/5 tiles)
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.W1],
                0,
            ),
            (
                [Tile.C1, Tile.C2, Tile.C3, Tile.W1, Tile.W1],
                -1,
            ),
            (
                [Tile.D7, Tile.D8, Tile.B7, Tile.B8],
                1,
            ),
            # 5 declared melds (1/2 tiles)
            ([Tile.W1], 0),
            ([Tile.W1, Tile.W1], -1),
            ([Tile.W1, Tile.W2], 0),
        ]
        for tiles, expected in cases:
            with self.subTest(length=len(tiles), expected=expected):
                self.assertEqual(Hand(tiles).check_listen_count(), expected)

    def test_check_listen_count_matches_win_and_step_invariants(self):
        rng = random.Random(50)
        deck = [Tile(i) for i in range(34) for _ in range(4)]

        for length in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17):
            for _ in range(15):
                tiles = rng.sample(deck, length)
                shanten = Hand(tiles).check_listen_count()
                if length % 3 == 2:
                    is_win = Player.check_is_win(tiles)
                    self.assertEqual(shanten == -1, is_win)
                    if not is_win:
                        best_after_discard = min(
                            Hand(tiles[:i] + tiles[i + 1:]).check_listen_count()
                            for i in range(len(tiles))
                        )
                        self.assertEqual(shanten, best_after_discard)
                else:
                    can_win_next = any(Player.check_is_win(tiles + [Tile(t)]) for t in range(34))
                    self.assertEqual(shanten == 0, can_win_next)
                    best_after_draw = min(
                        Hand(tiles + [Tile(t)]).check_listen_count()
                        for t in range(34)
                    )
                    self.assertEqual(shanten, 1 + best_after_draw)
