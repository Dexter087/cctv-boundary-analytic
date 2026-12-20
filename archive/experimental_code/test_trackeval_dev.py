"""Check that the development TrackEval adapter preserves identity changes."""

import unittest
from collections import defaultdict

import numpy as np

from evaluate_trackeval_dev import evaluate, sequence_data


class TrackEvalAdapterTests(unittest.TestCase):
    def test_identity_fragment_lowers_association_without_losing_boxes(self):
        box = np.array([10, 10, 30, 50], dtype=float)
        truth = defaultdict(list, {1: [(7, box)], 2: [(7, box)]})
        continuous = defaultdict(list, {1: [(42, box)], 2: [(42, box)]})
        fragmented = defaultdict(list, {1: [(42, box)], 2: [(43, box)]})
        intact = evaluate(sequence_data(truth, continuous, 2))
        broken = evaluate(sequence_data(truth, fragmented, 2))
        self.assertEqual(intact["HOTA"], 1.0)
        self.assertEqual(intact["IDF1"], 1.0)
        self.assertEqual(broken["DetA"], 1.0)
        self.assertLess(broken["AssA"], intact["AssA"])
        self.assertLess(broken["IDF1"], intact["IDF1"])


if __name__ == "__main__":
    unittest.main()
