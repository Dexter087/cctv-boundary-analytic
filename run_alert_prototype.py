"""Run a pretrained detector and compare frame and track crossing rules.

The two rules consume the same detected boxes. The frame rule pairs boxes only
with the preceding frame. The track rule uses ByteTrack IDs and line hysteresis.
Neither rule reads the published ground-truth tracks.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
FIELDS = ["sequence", "class", "direction", "crossing_timestamp_s",
          "crossing_coordinate", "alert_timestamp_s", "track_id", "confidence"]


def load_inputs():
    with (PROCESSED / "sequences.json").open(encoding="utf-8") as f:
        sequences = {row["id"]: row for row in json.load(f)}
    frames = defaultdict(list)
    with (PROCESSED / "frames.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames[row["sequence"]].append(row)
    return sequences, frames


def position(box):
    x1, y1, x2, y2 = box["box"]
    return ((x1 + x2) / 2, y2)


def side(point, config, deadband=0):
    axis = 0 if config["line_axis"] == "x" else 1
    distance = point[axis] - config["line_value"]
    return -1 if distance < -deadband else (1 if distance > deadband else 0)


def make_alert(sequence, config, klass, previous, current, track_id=""):
    old_pt, old_time = previous
    new_pt, new_time = current
    axis = 0 if config["line_axis"] == "x" else 1
    line = config["line_value"]
    delta = new_pt[axis] - old_pt[axis]
    fraction = np.clip((line - old_pt[axis]) / delta, 0, 1) if delta else 0.5
    crossing_time = old_time + fraction * (new_time - old_time)
    orthogonal = 1 - axis
    coordinate = old_pt[orthogonal] + fraction * (new_pt[orthogonal] - old_pt[orthogonal])
    return {"sequence": sequence, "class": klass,
            "direction": f"{side(old_pt, config, 0)} to {side(new_pt, config, 0)}",
            "crossing_timestamp_s": round(float(crossing_time), 3),
            "crossing_coordinate": round(float(coordinate), 2),
            "alert_timestamp_s": round(float(new_time), 3),
            "track_id": track_id}


def frame_alerts(sequence, config, previous_boxes, boxes, timestamp):
    """Match adjacent-frame footpoints without remembering track IDs."""
    alerts = []
    for klass in ("person", "vehicle"):
        prior = [b for b in previous_boxes if b["class"] == klass]
        current = [b for b in boxes if b["class"] == klass]
        if not prior or not current:
            continue
        distances = np.array([[np.linalg.norm(np.subtract(position(a), position(b)))
                               for b in current] for a in prior])
        rows, cols = linear_sum_assignment(distances)
        for i, j in zip(rows, cols):
            old_pt, new_pt = position(prior[i]), position(current[j])
            # A fixed distance cap avoids pairing unrelated objects across a scene.
            if distances[i, j] > 60 or side(old_pt, config) == side(new_pt, config):
                continue
            if side(old_pt, config) == 0 or side(new_pt, config) == 0:
                continue
            alert = make_alert(sequence, config, klass,
                               (old_pt, timestamp - 1 / config["fps"]),
                               (new_pt, timestamp))
            alert["confidence"] = round(current[j]["confidence"], 3)
            alerts.append(alert)
    return alerts


def tracked_alerts(sequence, config, states, boxes, timestamp, frame_number):
    """Require stable observations on opposite sides of a deadband."""
    if config.get("crossing_interpolation") == "adjacent":
        return tracked_alerts_adjacent(sequence, config, states, boxes, timestamp, frame_number)
    alerts = []
    max_gap = config.get("max_track_gap_frames", 15)
    for box in boxes:
        track_id = box["track_id"]
        if track_id is None:
            continue
        key = (box["class"], track_id)
        point = position(box)
        current_side = side(point, config, config["deadband"])
        state = states.get(key)
        if state is None or frame_number - state["last_frame"] > max_gap:
            states[key] = {"stable_side": current_side, "point": point,
                           "time": timestamp, "last_frame": frame_number}
            continue
        state["last_frame"] = frame_number
        if current_side == 0:
            continue
        if state["stable_side"] == 0:
            state.update(stable_side=current_side, point=point, time=timestamp)
        elif current_side != state["stable_side"]:
            alert = make_alert(sequence, config, box["class"],
                               (state["point"], state["time"]), (point, timestamp),
                               str(track_id))
            alert["confidence"] = round(box["confidence"], 3)
            alerts.append(alert)
            state.update(stable_side=current_side, point=point, time=timestamp)
        else:
            state.update(point=point, time=timestamp)
    for key, state in list(states.items()):
        if frame_number - state["last_frame"] > max_gap:
            del states[key]
    return alerts


def tracked_alerts_adjacent(sequence, config, states, boxes, timestamp, frame_number):
    """Confirm with hysteresis, then time the last observed line intersection."""
    alerts = []
    axis = 0 if config["line_axis"] == "x" else 1
    line = config["line_value"]
    max_gap = config.get("max_track_gap_frames", 15)
    for box in boxes:
        track_id = box["track_id"]
        if track_id is None:
            continue
        key = (box["class"], track_id)
        point = position(box)
        current_side = side(point, config, config["deadband"])
        state = states.get(key)
        if state is None or frame_number - state["last_frame"] > max_gap:
            states[key] = {"stable_side": current_side, "anchor": (point, timestamp),
                           "previous": (point, timestamp), "crossing_pair": None,
                           "last_frame": frame_number}
            continue
        previous_point, previous_time = state["previous"]
        stable_side = state["stable_side"]
        state["last_frame"] = frame_number
        state["previous"] = (point, timestamp)
        if stable_side == 0:
            if current_side:
                state["stable_side"] = current_side
                state["anchor"] = (point, timestamp)
            continue
        old_distance = previous_point[axis] - line
        new_distance = point[axis] - line
        crossed_from_stable = ((stable_side == -1 and old_distance < 0 <= new_distance)
                               or (stable_side == 1 and old_distance > 0 >= new_distance))
        if crossed_from_stable and old_distance != new_distance:
            state["crossing_pair"] = ((previous_point, previous_time), (point, timestamp))
        if current_side == stable_side:
            state["crossing_pair"] = None
            state["anchor"] = (point, timestamp)
        elif current_side == -stable_side:
            start, end = state["crossing_pair"] or (state["anchor"], (point, timestamp))
            alert = make_alert(sequence, config, box["class"], start, end, str(track_id))
            alert["direction"] = f"{stable_side} to {current_side}"
            alert["alert_timestamp_s"] = round(float(timestamp), 3)
            alert["confidence"] = round(box["confidence"], 3)
            alerts.append(alert)
            state["stable_side"] = current_side
            state["anchor"] = (point, timestamp)
            state["crossing_pair"] = None
    for key, state in list(states.items()):
        if frame_number - state["last_frame"] > max_gap:
            del states[key]
    return alerts


def model_boxes(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    coords = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(coords)
    records = []
    for rect, cls, conf, track_id in zip(coords, classes, confidences, ids):
        if cls == 0:
            klass = "person"
        elif cls in (2, 3, 5, 7):
            klass = "vehicle"
        else:
            continue
        records.append({"box": rect, "class": klass, "confidence": float(conf),
                        "track_id": None if track_id is None else int(track_id)})
    return records


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_sequence(sequence, config, rows, args):
    from ultralytics import YOLO
    from identity_stitching import IdentityStitcher, STITCH_FIELDS

    crowded = sequence.startswith("MOT20") and bool(args.crowd_model)
    model_name = args.crowd_model if crowded else args.model
    image_size = args.crowd_image_size if crowded else args.image_size
    max_track_gap = args.crowd_max_track_gap if crowded else args.max_track_gap
    tracker_name = args.crowd_tracker if crowded and args.crowd_tracker else args.tracker
    model = YOLO(model_name)
    config = {**config, "max_track_gap_frames": max_track_gap,
              "crossing_interpolation": args.crossing_interpolation}
    video = None
    if rows[0]["media_kind"] == "video":
        video = cv2.VideoCapture(str(ROOT / rows[0]["media_path"]))
        if not video.isOpened():
            raise RuntimeError(f"Cannot open video for {sequence}")
    previous_boxes = []
    states = {}
    stitcher = (IdentityStitcher(config["line_axis"], config["line_value"])
                if crowded and args.crowd_stitch_ids else None)
    baseline, tracked = [], []
    processed = 0
    start = time.perf_counter()
    try:
        for row in rows[:args.max_frames] if args.max_frames else rows:
            if video is not None:
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError(f"Video ended before frame {row['frame']} of {sequence}")
            else:
                frame = cv2.imread(str(ROOT / row["media_path"]))
                if frame is None:
                    raise RuntimeError(f"Cannot read {row['media_path']}")
            result = model.track(frame, persist=True, tracker=tracker_name,
                                 classes=[0, 2, 3, 5, 7], conf=args.confidence,
                                 imgsz=image_size, device=args.device,
                                 verbose=False)[0]
            expected_class = "person" if sequence.startswith("MOT") else "vehicle"
            boxes = [b for b in model_boxes(result) if b["class"] == expected_class]
            raw_boxes = boxes
            timestamp = (int(row["frame"]) - 1) / config["fps"]
            frame_number = int(row["frame"])
            if stitcher is not None:
                boxes = stitcher.process(raw_boxes, frame, frame_number)
            if processed:
                baseline.extend(frame_alerts(sequence, config, previous_boxes, raw_boxes, timestamp))
            tracked.extend(tracked_alerts(sequence, config, states, boxes,
                                          timestamp, frame_number))
            previous_boxes = raw_boxes
            processed += 1
            if processed % 250 == 0:
                print(f"{sequence}: {processed}/{len(rows)} frames", flush=True)
    finally:
        if video is not None:
            video.release()
    elapsed = time.perf_counter() - start
    if stitcher is not None:
        write_csv(args.output / f"{sequence}_stitches.csv", stitcher.stitches, STITCH_FIELDS)
    return baseline, tracked, {"sequence": sequence, "frames_processed": processed,
                               "elapsed_processing_s": round(elapsed, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--max-track-gap", type=int, default=15)
    parser.add_argument("--crossing-interpolation", choices=("stable", "adjacent"),
                        default="stable", help="Experimental adjacent-observation crossing time")
    parser.add_argument("--crowd-model", help="Optional model for MOT20 pedestrian crowds")
    parser.add_argument("--crowd-tracker", help="Optional tracker configuration for MOT20 crowds")
    parser.add_argument("--crowd-image-size", type=int, default=960)
    parser.add_argument("--crowd-max-track-gap", type=int, default=60)
    parser.add_argument("--crowd-stitch-ids", action="store_true",
                        help="Experimental short-gap identity recovery on MOT20 crowds")
    parser.add_argument("--sequences", nargs="*", help="Default: all sequences")
    parser.add_argument("--max-frames", type=int, default=0, help="For smoke checks only")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "prototype_v1")
    args = parser.parse_args()
    sequences, frames = load_inputs()
    selected = args.sequences or list(sequences)
    for sequence in selected:
        if sequence not in sequences:
            parser.error(f"Unknown sequence: {sequence}")
    args.output.mkdir(parents=True, exist_ok=True)
    all_baseline, all_tracked, manifests = [], [], []
    for sequence in selected:
        baseline, tracked, manifest = run_sequence(sequence, sequences[sequence], frames[sequence], args)
        all_baseline.extend(baseline)
        all_tracked.extend(tracked)
        manifests.append(manifest)
        print(f"{sequence}: baseline={len(baseline)}, tracked={len(tracked)}, "
              f"fps={manifest['frames_processed']/manifest['elapsed_processing_s']:.1f}", flush=True)
        write_csv(args.output / "baseline_alerts.csv", all_baseline, FIELDS)
        write_csv(args.output / "tracked_alerts.csv", all_tracked, FIELDS)
        write_csv(args.output / "run_manifest.csv", manifests,
                  ["sequence", "frames_processed", "elapsed_processing_s"])
    with (args.output / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args) | {"output": str(args.output), "selected_sequences": selected}, f, indent=2)
    holdout = {sid for sid in selected if sequences[sid]["split"] == "holdout"}
    for name, records in (("baseline", all_baseline), ("tracked", all_tracked)):
        write_csv(args.output / f"{name}_alerts_holdout.csv",
                  [r for r in records if r["sequence"] in holdout], FIELDS)
    write_csv(args.output / "run_manifest_holdout.csv",
              [r for r in manifests if r["sequence"] in holdout],
              ["sequence", "frames_processed", "elapsed_processing_s"])


if __name__ == "__main__":
    main()
