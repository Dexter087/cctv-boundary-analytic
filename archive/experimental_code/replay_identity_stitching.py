"""Test short-gap identity stitching on saved detections without rerunning YOLO."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from identity_stitching import IdentityStitcher, STITCH_FIELDS
from run_alert_prototype import FIELDS, tracked_alerts, write_csv


DETECTION_FIELDS = ["sequence", "frame", "timestamp_s", "class", "track_id",
                    "raw_track_id", "confidence", "x1", "y1", "x2", "y2"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="MOT20-05")
    parser.add_argument("--axis", choices=("x", "y"), default="y")
    parser.add_argument("--line", type=float, default=400)
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--deadband", type=float, default=20)
    parser.add_argument("--max-track-gap", type=int, default=60)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stitch-max-gap", type=int, default=15)
    parser.add_argument("--stitch-zone", type=float, default=90)
    parser.add_argument("--min-similarity", type=float, default=0.74)
    parser.add_argument("--ambiguity-margin", type=float, default=0.12)
    parser.add_argument("--distance-height", type=float, default=0.40)
    parser.add_argument("--min-overlap", type=float, default=0.30)
    args = parser.parse_args()
    grouped = defaultdict(list)
    with args.detections.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            frame = int(row["frame"])
            if args.max_frames and frame > args.max_frames:
                continue
            grouped[frame].append({"box": [float(row[k]) for k in ("x1", "y1", "x2", "y2")],
                                   "class": row["class"], "confidence": float(row["confidence"]),
                                   "track_id": int(row["track_id"]) if row["track_id"] else None})
    if not grouped:
        raise RuntimeError("No detections to replay")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    stitcher = IdentityStitcher(args.axis, args.line, max_gap=args.stitch_max_gap,
                                zone=args.stitch_zone, min_similarity=args.min_similarity,
                                ambiguity_margin=args.ambiguity_margin,
                                distance_height=args.distance_height,
                                min_overlap=args.min_overlap)
    config = {"line_axis": args.axis, "line_value": args.line, "fps": args.fps,
              "deadband": args.deadband, "max_track_gap_frames": args.max_track_gap}
    raw_states, stitched_states = {}, {}
    raw_alerts, stitched_alerts, stitched_rows = [], [], []
    try:
        for frame in range(1, max(grouped) + 1):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended before frame {frame}")
            boxes = grouped[frame]
            stitched = stitcher.process(boxes, image, frame)
            timestamp = (frame - 1) / args.fps
            raw_alerts.extend(tracked_alerts(args.label, config, raw_states, boxes, timestamp, frame))
            stitched_alerts.extend(tracked_alerts(args.label, config, stitched_states,
                                                  stitched, timestamp, frame))
            for box in stitched:
                x1, y1, x2, y2 = box["box"]
                stitched_rows.append({"sequence": args.label, "frame": frame,
                                      "timestamp_s": round(timestamp, 4), "class": box["class"],
                                      "track_id": box["track_id"], "raw_track_id": box["raw_track_id"],
                                      "confidence": round(box["confidence"], 4),
                                      "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    finally:
        capture.release()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "raw_alerts.csv", raw_alerts, FIELDS)
    write_csv(args.output / "stitched_alerts.csv", stitched_alerts, FIELDS)
    write_csv(args.output / "stitched_detections.csv", stitched_rows, DETECTION_FIELDS)
    write_csv(args.output / "stitches.csv", stitcher.stitches, STITCH_FIELDS)
    summary = {"frames": max(grouped), "detections": len(stitched_rows),
               "stitches": len(stitcher.stitches), "raw_alerts": len(raw_alerts),
               "stitched_alerts": len(stitched_alerts),
               "settings": {"max_gap": args.stitch_max_gap, "zone": args.stitch_zone,
                            "min_similarity": args.min_similarity,
                            "ambiguity_margin": args.ambiguity_margin,
                            "distance_height": args.distance_height,
                            "min_overlap": args.min_overlap}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
