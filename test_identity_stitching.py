"""Behavior checks for cautious identity joins near a boundary."""

import unittest

import cv2
import numpy as np

from identity_stitching import IdentityStitcher


def observation(raw_id, x, color):
    image = np.zeros((500, 500, 3), dtype=np.uint8)
    box = [x, 300, x + 40, 420]
    cv2.rectangle(image, (x, 300), (x + 40, 420), color, -1)
    return image, {"box": box, "class": "person", "confidence": 0.8, "track_id": raw_id}


class IdentityStitchingTests(unittest.TestCase):
    def test_unique_same_appearance_rejoins(self):
        stitcher = IdentityStitcher("y", 400, min_similarity=0.74, min_overlap=0.3)
        for frame in range(1, 4):
            image, box = observation(10, 100 + frame, (0, 0, 220))
            stitcher.process([box], image, frame)
        image, box = observation(11, 106, (0, 0, 220))
        result = stitcher.process([box], image, 5)
        self.assertEqual(result[0]["track_id"], stitcher.raw_to_canonical[10])
        self.assertEqual(len(stitcher.stitches), 1)

    def test_different_appearance_keeps_new_id(self):
        stitcher = IdentityStitcher("y", 400, min_similarity=0.74, min_overlap=0.3)
        for frame in range(1, 4):
            image, box = observation(10, 100 + frame, (0, 0, 220))
            stitcher.process([box], image, frame)
        image, box = observation(11, 106, (220, 0, 0))
        result = stitcher.process([box], image, 5)
        self.assertNotEqual(result[0]["track_id"], stitcher.raw_to_canonical[10])
        self.assertEqual(len(stitcher.stitches), 0)

    def test_ambiguous_new_tracks_do_not_join(self):
        stitcher = IdentityStitcher("y", 400, min_similarity=0.74, min_overlap=0.3)
        for frame in range(1, 4):
            image, box = observation(10, 100, (0, 0, 220))
            stitcher.process([box], image, frame)
        image = np.zeros((500, 500, 3), dtype=np.uint8)
        boxes = []
        for raw, x in ((11, 98), (12, 102)):
            cv2.rectangle(image, (x, 300), (x + 40, 420), (0, 0, 220), -1)
            boxes.append({"box": [x, 300, x + 40, 420], "class": "person",
                          "confidence": 0.8, "track_id": raw})
        stitcher.process(boxes, image, 5)
        self.assertEqual(len(stitcher.stitches), 0)

    def test_reappearing_alias_cannot_share_one_identity(self):
        stitcher = IdentityStitcher("y", 400, min_similarity=0.74, min_overlap=0.3)
        for frame in range(1, 4):
            image, box = observation(10, 100, (0, 0, 220))
            stitcher.process([box], image, frame)
        image, box = observation(11, 102, (0, 0, 220))
        stitcher.process([box], image, 5)
        image = np.zeros((500, 500, 3), dtype=np.uint8)
        boxes = [{"box": [103, 300, 143, 420], "class": "person", "confidence": 0.8,
                  "track_id": 11},
                 {"box": [210, 300, 250, 420], "class": "person", "confidence": 0.8,
                  "track_id": 10}]
        result = stitcher.process(boxes, image, 6)
        self.assertNotEqual(result[0]["track_id"], result[1]["track_id"])


if __name__ == "__main__":
    unittest.main()
