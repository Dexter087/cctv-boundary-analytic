"""Check media references, normalized boxes, and provisional event integrity."""

from collections import Counter
from pathlib import Path
import csv
import json
from zipfile import ZipFile

import cv2

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
sequences = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}

frames = {}
frame_counts = Counter()
with (OUT / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        key = (row["sequence"], int(row["frame"]))
        assert key not in frames, f"Duplicate frame: {key}"
        assert (ROOT / row["media_path"]).is_file(), f"Missing media: {row['media_path']}"
        frames[key] = row
        frame_counts[row["sequence"]] += 1
for sid, count in frame_counts.items():
    assert {frame for sequence, frame in frames if sequence == sid} == set(range(1, count + 1))
    representative = [1, count // 2, count]
    for number in representative:
        row = frames[(sid, number)]
        if row["media_kind"] == "image":
            image = cv2.imread(str(ROOT / row["media_path"]))
        else:
            capture = cv2.VideoCapture(str(ROOT / row["media_path"]))
            capture.set(cv2.CAP_PROP_POS_FRAMES, number - 1)
            ok, image = capture.read()
            capture.release()
            assert ok
        assert image is not None and image.shape[:2] == (int(row["height"]), int(row["width"]))

box_keys = set()
box_count = 0
with (OUT / "annotations.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        key = (row["sequence"], int(row["frame"]), int(row["track_id"]))
        assert key not in box_keys, f"Duplicate track box: {key}"
        box_keys.add(key)
        frame = frames[(key[0], key[1])]
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        assert 0 <= x1 < x2 <= int(frame["width"]), key
        assert 0 <= y1 < y2 <= int(frame["height"]), key
        assert row["class"] in ("person", "vehicle")
        if row["visibility"]:
            assert 0 <= float(row["visibility"]) <= 1, key
        if row["truncation_ratio"]:
            assert 0 <= float(row["truncation_ratio"]) <= 1, key
        box_count += 1

ids = set()
event_count = 0
priority = Counter()
with (OUT / "event_candidates_for_review.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        assert row["event_id"] not in ids, f"Duplicate event ID: {row['event_id']}"
        ids.add(row["event_id"])
        sid = row["sequence"]
        frame = frames[(sid, int(row["frame"]))]
        duration = frame_counts[sid] / sequences[sid]["fps"]
        assert 0 <= float(row["timestamp_s"]) <= duration
        orthogonal_extent = int(frame["height"] if sequences[sid]["line_axis"] == "x" else frame["width"])
        assert 0 <= float(row["crossing_coordinate"]) <= orthogonal_extent
        assert int(row["crossing_gap_frames"]) >= 1
        if row["crossing_visibility"]:
            assert 0 <= float(row["crossing_visibility"]) <= 1
        if row["crossing_truncation_ratio"]:
            assert 0 <= float(row["crossing_truncation_ratio"]) <= 1
        assert row["review_status"] == "pending"
        priority[row["review_priority"]] += 1
        event_count += 1

for name in ("MOT17Labels.zip", "MOT20Labels.zip", "DETRAC-Train-Annotations-XML.zip"):
    with ZipFile(ROOT / name) as archive:
        assert archive.testzip() is None, f"Corrupt archive: {name}"

report = {"sequences": len(sequences), "frames": len(frames), "boxes": box_count,
          "candidate_events": event_count, "priority": dict(priority),
          "all_checks_passed": True}
(OUT / "validation_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
