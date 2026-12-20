"""Build a separate MOT20-01 crowded development check from published tracks."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import configparser

import cv2

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "MOT20-01-preview.mp4"
ARCHIVE = ROOT / "MOT20Labels.zip"
OUT = ROOT / "runs" / "crowd_dev"
LINE_Y = 400
DEADBAND = 20


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert (frames, fps, width, height) == (429, 25, 960, 540)
    prefix = "MOT20Labels/train/MOT20-01/"
    tracks = defaultdict(list)
    with ZipFile(ARCHIVE) as archive:
        config = configparser.ConfigParser()
        config.read_string(archive.read(prefix + "seqinfo.ini").decode())
        sx = width / int(config["Sequence"]["imWidth"])
        sy = height / int(config["Sequence"]["imHeight"])
        for row in csv.reader(archive.read(prefix + "gt/gt.txt").decode().splitlines()):
            if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
                continue
            frame, track = int(row[0]), int(row[1])
            left, top, box_width, box_height = map(float, row[2:6])
            x1, x2 = max(0, left * sx), min(width, (left + box_width) * sx)
            y2 = min(height, (top + box_height) * sy)
            if x2 <= x1 or y2 <= 0:
                continue
            tracks[track].append((frame, (x1 + x2) / 2, y2, float(row[8])))
    events = []
    for track, samples in tracks.items():
        samples.sort()
        stable_side = None
        stable_index = None
        crossings = 0
        for i, sample in enumerate(samples):
            y = sample[2]
            current_side = -1 if y < LINE_Y - DEADBAND else (1 if y > LINE_Y + DEADBAND else 0)
            if current_side == 0:
                continue
            if stable_side is not None and current_side != stable_side:
                crossing_pair = next((j for j in range(i - 1, stable_index - 1, -1)
                                      if (samples[j][2] - LINE_Y) * (samples[j + 1][2] - LINE_Y) <= 0
                                      and samples[j][2] != samples[j + 1][2]), None)
                if crossing_pair is not None:
                    a, b = samples[crossing_pair:crossing_pair + 2]
                    fraction = (LINE_Y - a[2]) / (b[2] - a[2])
                    crossing_frame = a[0] + fraction * (b[0] - a[0])
                    crossing_x = a[1] + fraction * (b[1] - a[1])
                    crossings += 1
                    events.append({"event_id": f"MOT20-01:{track}:{crossings}",
                                   "sequence": "MOT20-01", "class": "person",
                                   "direction": f"{stable_side} to {current_side}",
                                   "timestamp_s": round((crossing_frame - 1) / fps, 3),
                                   "crossing_coordinate": round(crossing_x, 2),
                                   "review_status": "pending", "track_id": track,
                                   "crossing_visibility": round(a[3] + fraction * (b[3] - a[3]), 3)})
            stable_side, stable_index = current_side, i
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "reference_candidates.csv"
    if not events:
        raise RuntimeError("The selected line produced no development crossings")
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(sorted(events, key=lambda e: e["timestamp_s"]))
    (OUT / "config.json").write_text(json.dumps({"source": str(VIDEO), "fps": fps,
                                                 "line_axis": "y", "line_value": LINE_Y,
                                                 "deadband": DEADBAND, "events": len(events)}, indent=2))
    print(f"{len(events)} provisional crossings on {frames} crowded development frames")


if __name__ == "__main__":
    main()
