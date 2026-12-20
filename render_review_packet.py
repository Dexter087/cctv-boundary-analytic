"""Render before/crossing/after panels for the deterministic event audit queue."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import cv2

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"

parser = ArgumentParser()
parser.add_argument("--priority", choices=("high", "routine", "all"), default="high")
parser.add_argument("--limit", type=int, default=0, help="0 renders every selected event")
args = parser.parse_args()

with (OUT / "audit_queue.csv").open(newline="", encoding="utf-8") as source:
    events = [row for row in csv.DictReader(source)
              if args.priority == "all" or row["review_priority"] == args.priority]
if args.limit:
    events = events[:args.limit]
sequence_fps = {row["id"]: row["fps"] for row in json.loads((OUT / "sequences.json").read_text())}

wanted = {}
for row in events:
    sid, center = row["sequence"], int(row["frame"])
    if row["review_priority"] == "high":
        confirmation = int(row["confirmation_frame"])
        anchor = max(1, confirmation - round(float(row["transition_s"]) * sequence_fps[sid]))
        wanted[row["event_id"]] = [anchor, center, confirmation]
    else:
        offset = max(10, min(2 * sequence_fps[sid], round(float(row["transition_s"]) * sequence_fps[sid] / 2)))
        wanted[row["event_id"]] = [max(1, center - offset), center, center + offset]

frames = {}
with (OUT / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        frames[(row["sequence"], int(row["frame"]))] = row

target_boxes = {}
keys = {(event["sequence"], int(event["track_id"]), frame)
        for event in events for frame in wanted[event["event_id"]]}
with (OUT / "annotations.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        key = (row["sequence"], int(row["track_id"]), int(row["frame"]))
        if key in keys:
            target_boxes[key] = row

destination = ROOT / "review_packet"
destination.mkdir(exist_ok=True)
index = []
for event in events:
    sid = event["sequence"]
    panels = []
    for number in wanted[event["event_id"]]:
        key = (sid, number)
        if key not in frames:
            number = max(frame for sequence, frame in frames if sequence == sid)
        frame = frames[(sid, number)]
        path = ROOT / frame["media_path"]
        if frame["media_kind"] == "video":
            capture = cv2.VideoCapture(str(path))
            capture.set(cv2.CAP_PROP_POS_FRAMES, number - 1)
            success, image = capture.read()
            capture.release()
            if not success:
                raise RuntimeError(f"Cannot read {sid} frame {number}")
        else:
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Cannot read {path}")
        line_value = int(event["line_value"])
        if event["line_axis"] == "x":
            cv2.line(image, (line_value, 0), (line_value, image.shape[0] - 1), (0, 255, 255), 2)
        else:
            cv2.line(image, (0, line_value), (image.shape[1] - 1, line_value), (0, 255, 255), 2)
        target = target_boxes.get((sid, int(event["track_id"]), number))
        if target:
            x1, y1, x2, y2 = (int(float(target[k])) for k in ("x1", "y1", "x2", "y2"))
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
        scale = min(480 / image.shape[1], 270 / image.shape[0])
        resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
        panel = cv2.copyMakeBorder(resized, 0, 270 - resized.shape[0], 0,
                                   480 - resized.shape[1], cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(panel, f"frame {number}" + (" / target missing" if target is None else ""),
                    (8, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        panels.append(panel)
    output = destination / (event["event_id"].replace(":", "_") + ".jpg")
    cv2.imwrite(str(output), cv2.hconcat(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    index.append({"event_id": event["event_id"], "sequence": sid, "timestamp_s": event["timestamp_s"],
                  "priority": event["review_priority"], "image": output.name,
                  "audit_decision": "", "audit_notes": ""})

with (destination / "index.csv").open("w", newline="", encoding="utf-8") as output:
    writer = csv.DictWriter(output, list(index[0]) if index else ["event_id"])
    writer.writeheader()
    writer.writerows(index)
print(f"Rendered {len(index)} review panels to {destination}")
