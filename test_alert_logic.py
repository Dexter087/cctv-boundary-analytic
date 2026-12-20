"""Focused checks for crossing direction, hysteresis, and track gaps."""

import unittest

from run_alert_prototype import frame_alerts, tracked_alerts


CONFIG = {"line_axis": "x", "line_value": 480, "deadband": 20, "fps": 25}


def detection(x, track_id=7):
    return {"box": [x - 10, 100, x + 10, 200], "class": "vehicle",
            "confidence": 0.9, "track_id": track_id}


class AlertLogicTests(unittest.TestCase):
    def test_track_crossing_is_single_and_interpolated(self):
        states = {}
        self.assertEqual(tracked_alerts("S", CONFIG, states, [detection(440)], 0, 1), [])
        self.assertEqual(tracked_alerts("S", CONFIG, states, [detection(480)], 0.04, 2), [])
        alerts = tracked_alerts("S", CONFIG, states, [detection(520)], 0.08, 3)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["direction"], "-1 to 1")
        self.assertAlmostEqual(alerts[0]["crossing_timestamp_s"], 0.04)
        self.assertEqual(tracked_alerts("S", CONFIG, states, [detection(530)], 0.12, 4), [])

    def test_stale_track_cannot_create_crossing(self):
        states = {}
        tracked_alerts("S", CONFIG, states, [detection(440)], 0, 1)
        self.assertEqual(tracked_alerts("S", CONFIG, states, [detection(520)], 1, 30), [])

    def test_configured_gap_preserves_longer_track(self):
        states = {}
        config = {**CONFIG, "max_track_gap_frames": 60}
        tracked_alerts("S", config, states, [detection(440)], 0, 1)
        self.assertEqual(len(tracked_alerts("S", config, states,
                                            [detection(520)], 1, 30)), 1)

    def test_frame_rule_uses_only_adjacent_boxes(self):
        alerts = frame_alerts("S", CONFIG, [detection(460)], [detection(500)], 1)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["direction"], "-1 to 1")
        self.assertEqual(alerts[0]["track_id"], "")

    def test_adjacent_interpolation_uses_observed_line_pair(self):
        states = {}
        config = {**CONFIG, "crossing_interpolation": "adjacent"}
        for frame, x in enumerate((440, 470, 475, 482), start=1):
            self.assertEqual(tracked_alerts("S", config, states, [detection(x)],
                                            (frame - 1) / 25, frame), [])
        alerts = tracked_alerts("S", config, states, [detection(520)], 0.16, 5)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["direction"], "-1 to 1")
        self.assertAlmostEqual(alerts[0]["crossing_timestamp_s"], 0.109, places=3)
        self.assertAlmostEqual(alerts[0]["alert_timestamp_s"], 0.16)

    def test_adjacent_interpolation_discards_reversed_jitter(self):
        states = {}
        config = {**CONFIG, "crossing_interpolation": "adjacent"}
        for frame, x in enumerate((440, 475, 482, 440), start=1):
            self.assertEqual(tracked_alerts("S", config, states, [detection(x)],
                                            (frame - 1) / 25, frame), [])
        alerts = tracked_alerts("S", config, states, [detection(520)], 0.16, 5)
        self.assertEqual(len(alerts), 1)
        self.assertAlmostEqual(alerts[0]["crossing_timestamp_s"], 0.14)


if __name__ == "__main__":
    unittest.main()
