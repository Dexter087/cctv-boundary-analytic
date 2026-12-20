"""Save midframe overlays for visual checks of newly added sequences."""

from collections import defaultdict
from pathlib import Path
import csv
import json

import cv2

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
NEW = {"MOT20-02", "MOT20-03", "MVI_40243", "MVI_40181", "MVI_40981", "MVI_63525"}

rows = defaultdict(list)
with (OUT / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        if row["sequence"] in NEW:
            rows[row["sequence"]].append(row)

samples = {sid: frames[len(frames) // 2] for sid, frames in rows.items()}
boxes = defaultdict(list)
with (OUT / "annotations.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        if row["sequence"] in samples and row["frame"] == samples[row["sequence"]]["frame"]:
            boxes[row["sequence"]].append(row)

settings = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
for sid, frame in samples.items():
    path = ROOT / frame["media_path"]
    if frame["media_kind"] == "video":
        capture = cv2.VideoCapture(str(path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame["frame"]) - 1)
        success, image = capture.read()
        capture.release()
        if not success:
            raise RuntimeError(f"Cannot decode {sid} frame {frame['frame']}")
    else:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Cannot read {path}")
    line = settings[sid]
    if line["line_axis"] == "x":
        x = line["line_value"]
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), (0, 255, 255), 2)
    else:
        y = line["line_value"]
        cv2.line(image, (0, y), (image.shape[1] - 1, y), (0, 255, 255), 2)
    for box in boxes[sid]:
        x1, y1, x2, y2 = (int(float(box[key])) for key in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 210, 0), 1)
    target = ROOT / f"{sid}-overlay.jpg"
    cv2.imwrite(str(target), image)
    print(f"{sid}: frame {frame['frame']}, {len(boxes[sid])} boxes -> {target.name}")
