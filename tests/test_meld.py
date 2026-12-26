from unittest import TestCase

from mahjong import TripletMeld, Tile, QuadrupletMeld, SequenceMeld


class TestTripletMeld(TestCase):
    def test_is_valid(self):
        self.assertTrue(TripletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2)))
        self.assertFalse(TripletMeld.is_valid((Tile.C2, Tile.C2, Tile.C9)))

    def test_is_valid_rejects_empty_and_wrong_length(self):
        self.assertFalse(TripletMeld.is_valid(()))
        self.assertFalse(TripletMeld.is_valid((Tile.C2, Tile.C2)))
        self.assertFalse(TripletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2, Tile.C9)))
        self.assertFalse(TripletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2, Tile.C2)))
        with self.assertRaises(ValueError):
            TripletMeld(())
        with self.assertRaises(ValueError):
            TripletMeld((Tile.C2, Tile.C2, Tile.C2, Tile.C9))


class TestSequenceMeld(TestCase):
    def test_is_valid(self):
        self.assertTrue(SequenceMeld.is_valid((Tile.C2, Tile.C3, Tile.C4)))
        self.assertTrue(SequenceMeld.is_valid((Tile.C4, Tile.C2, Tile.C3)))
        self.assertFalse(SequenceMeld.is_valid((Tile.B8, Tile.B9, Tile.W1)))
        self.assertFalse(SequenceMeld.is_valid((Tile.C8, Tile.C9, Tile.D1)))
        self.assertFalse(SequenceMeld.is_valid((Tile.W1, Tile.W2, Tile.W3)))

    def test_is_valid_rejects_empty_and_wrong_length(self):
        self.assertFalse(SequenceMeld.is_valid(()))
        self.assertFalse(SequenceMeld.is_valid((Tile.C1, Tile.C2)))
        self.assertFalse(SequenceMeld.is_valid((Tile.C1, Tile.C2, Tile.C3, Tile.C9)))
        self.assertFalse(SequenceMeld.is_valid((Tile.C1, Tile.C2, Tile.C3, Tile.C3)))
        with self.assertRaises(ValueError):
            SequenceMeld(())
        with self.assertRaises(ValueError):
            SequenceMeld((Tile.C1, Tile.C2, Tile.C3, Tile.C9))


class TestQuadrupletMeld(TestCase):
    def test_is_valid(self):
        self.assertTrue(QuadrupletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2, Tile.C2)))
        self.assertFalse(QuadrupletMeld.is_valid((Tile.C2, Tile.C2, Tile.C9, Tile.C2)))

    def test_is_valid_rejects_empty_and_wrong_length(self):
        self.assertFalse(QuadrupletMeld.is_valid(()))
        self.assertFalse(QuadrupletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2)))
        self.assertFalse(QuadrupletMeld.is_valid((Tile.C2, Tile.C2, Tile.C2, Tile.C2, Tile.C9)))
        with self.assertRaises(ValueError):
            QuadrupletMeld(())
        with self.assertRaises(ValueError):
            QuadrupletMeld((Tile.C2, Tile.C2, Tile.C2, Tile.C2, Tile.C9))


class TestMeldProtocol(TestCase):
    def test_meld_is_iterable_not_iterator(self):
        meld = SequenceMeld((Tile.C1, Tile.C2, Tile.C3))
        self.assertEqual(list(meld), [Tile.C1, Tile.C2, Tile.C3])
        self.assertFalse(hasattr(meld, "__next__"))
        with self.assertRaises(TypeError):
            next(meld)
