"""Recompute track-crossing alerts from saved detections without inference."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from run_alert_prototype import FIELDS, tracked_alerts, write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="MOT20-01")
    parser.add_argument("--axis", choices=("x", "y"), default="y")
    parser.add_argument("--line", type=float, default=400)
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--deadband", type=float, default=20)
    parser.add_argument("--max-track-gap", type=int, default=15)
    parser.add_argument("--crossing-interpolation", choices=("stable", "adjacent"),
                        default="stable")
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.detections.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[int(row["frame"])].append({
                "box": [float(row[k]) for k in ("x1", "y1", "x2", "y2")],
                "class": row["class"], "confidence": float(row["confidence"]),
                "track_id": int(row["track_id"]) if row["track_id"] else None})
    config = {"line_axis": args.axis, "line_value": args.line, "fps": args.fps,
              "deadband": args.deadband, "max_track_gap_frames": args.max_track_gap,
              "crossing_interpolation": args.crossing_interpolation}
    states, alerts = {}, []
    for frame in range(1, max(groups) + 1):
        alerts.extend(tracked_alerts(args.label, config, states, groups.get(frame, []),
                                      (frame - 1) / args.fps, frame))
    write_csv(args.output, alerts, FIELDS)
    print(f"{len(alerts)} alerts")


if __name__ == "__main__":
    main()
