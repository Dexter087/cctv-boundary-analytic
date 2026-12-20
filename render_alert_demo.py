"""Render short clips showing both methods' alert points on the monitored line."""

import argparse
import csv
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "prototype_v1")
    parser.add_argument("--sequences", nargs="*", default=["MOT17-04", "MVI_40752"])
    parser.add_argument("--duration", type=float, default=12)
    args = parser.parse_args()
    config = {x["id"]: x for x in json.loads((ROOT / "data" / "processed" / "sequences.json").read_text())}
    methods = {"baseline": rows(args.run / "baseline_alerts.csv"),
               "tracked": rows(args.run / "tracked_alerts.csv")}
    output = args.run / "demo_clips"
    output.mkdir(parents=True, exist_ok=True)
    for sequence in args.sequences:
        seq = config[sequence]
        source = ROOT / "review_videos" / f"{sequence}-boundary-review.mp4"
        expected_class = "person" if sequence.startswith("MOT") else "vehicle"
        clip_alerts = [(name, event) for name, events in methods.items() for event in events
                       if event["sequence"] == sequence and event["class"] == expected_class]
        if not clip_alerts:
            print(f"{sequence}: no alert to demonstrate")
            continue
        tracked_times = [float(event["alert_timestamp_s"]) for name, event in clip_alerts
                         if name == "tracked"]
        anchor = tracked_times[0] if tracked_times else float(clip_alerts[0][1]["alert_timestamp_s"])
        start_s = max(0, anchor - 4)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {source}")
        fps = seq["fps"]
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        start_frame = round(start_s * fps)
        end_frame = min(frame_total, round((start_s + args.duration) * fps))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        destination = output / f"{sequence}-alert-demo.mp4"
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {destination}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        try:
            for frame_idx in range(start_frame, end_frame):
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {source} frame {frame_idx}")
                time_s = frame_idx / fps
                cv2.rectangle(image, (0, 0), (width, 74), (22, 24, 30), -1)
                cv2.putText(image, "FRAME BASELINE: cyan  |  TRACK CONFIRMED: green",
                            (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                active = [(name, event) for name, event in clip_alerts
                          if 0 <= time_s - float(event["alert_timestamp_s"]) < 0.7]
                cv2.putText(image, f"{sequence}  t={time_s:.2f}s  alerts={len(active)}",
                            (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                for name, event in active:
                    coordinate = round(float(event["crossing_coordinate"]))
                    point = ((seq["line_value"], coordinate) if seq["line_axis"] == "x"
                             else (coordinate, seq["line_value"]))
                    color = (255, 255, 0) if name == "baseline" else (0, 220, 0)
                    cv2.circle(image, point, 11, color, 3)
                writer.write(image)
        finally:
            capture.release()
            writer.release()
        print(destination)


if __name__ == "__main__":
    main()
