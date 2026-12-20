"""Create boundary-overlay videos for a complete manual holdout scan."""

from collections import defaultdict
from pathlib import Path
import csv
import json

import cv2

ROOT = Path(__file__).parent
PROCESSED = ROOT / "data" / "processed"
DESTINATION = ROOT / "review_videos"
DESTINATION.mkdir(exist_ok=True)
sequences = {row["id"]: row for row in json.loads((PROCESSED / "sequences.json").read_text())}
ignored = json.loads((PROCESSED / "ignored_regions.json").read_text())
frames = defaultdict(list)
with (PROCESSED / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        if sequences[row["sequence"]]["split"] == "holdout":
            frames[row["sequence"]].append(row)

for sid, rows in frames.items():
    seq = sequences[sid]
    width, height = int(rows[0]["width"]), int(rows[0]["height"])
    destination = DESTINATION / f"{sid}-boundary-review.mp4"
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), seq["fps"], (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {destination}")
    capture = cv2.VideoCapture(str(ROOT / rows[0]["media_path"])) if rows[0]["media_kind"] == "video" else None
    try:
        for row in rows:
            if capture:
                success, image = capture.read()
                if not success:
                    raise RuntimeError(f"Cannot decode {sid} frame {row['frame']}")
            else:
                image = cv2.imread(str(ROOT / row["media_path"]))
                if image is None:
                    raise RuntimeError(f"Cannot read {row['media_path']}")
            if seq["line_axis"] == "x":
                x = seq["line_value"]
                cv2.line(image, (x, 0), (x, height - 1), (0, 255, 255), 2)
            else:
                y = seq["line_value"]
                cv2.line(image, (0, y), (width - 1, y), (0, 255, 255), 2)
            for region in ignored.get(sid, []):
                x1, y1 = round(region["left"]), round(region["top"])
                x2, y2 = round(region["left"] + region["width"]), round(region["top"] + region["height"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 1)
            cv2.putText(image, f"{sid} | frame {row['frame']} | {float(row['timestamp_s']):.2f}s",
                        (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(image, f"{sid} | frame {row['frame']} | {float(row['timestamp_s']):.2f}s",
                        (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            writer.write(image)
    finally:
        writer.release()
        if capture:
            capture.release()
    check = cv2.VideoCapture(str(destination))
    encoded_frames = round(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if encoded_frames != len(rows):
        raise RuntimeError(f"Encoded {encoded_frames} of {len(rows)} frames for {sid}")
    print(f"{sid}: {encoded_frames} frames, {destination.stat().st_size / 1_000_000:.1f} MB", flush=True)
