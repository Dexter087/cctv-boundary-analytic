"""Compare saved MOT20-05 tracker outputs with TrackEval HOTA and IDF1.

This evaluates only the first 250 frames and published class-1 person boxes.
It does not apply the full MOTChallenge distractor/ignore protocol and is a
development diagnostic, not an official benchmark or a reviewed event score.
"""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity

from evaluate_tracking import load_truth

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DEFAULT_RUNS = {
    "ByteTrack buffer 30": "external_tracking_conservative_buffer30",
    "TrackTrack balanced": "external_tracking_tracktrack_balanced",
    "FastTracker": "external_tracking_fasttrack",
    "BoT-SORT appearance": "external_tracking_botsort_reid",
}


def detections(path, limit):
    by_frame = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["class"] != "person" or not row["track_id"]:
                continue
            frame = int(row["frame"])
            if frame > limit:
                continue
            box = np.array([float(row[key]) for key in ("x1", "y1", "x2", "y2")], dtype=float)
            by_frame[frame].append((int(row["track_id"]), box))
    return by_frame


def box_ious(gt, pred):
    if not gt or not pred:
        return np.zeros((len(gt), len(pred)), dtype=float)
    a = np.stack([box for _, box in gt])
    b = np.stack([box for _, box in pred])
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    side = np.maximum(0, bottom_right - top_left)
    intersection = side[:, :, 0] * side[:, :, 1]
    area_a = np.maximum(0, a[:, 2] - a[:, 0]) * np.maximum(0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def sequence_data(truth, pred, limit):
    gt_keys = sorted({identity for frame in range(1, limit + 1) for identity, _ in truth[frame]})
    pred_keys = sorted({identity for frame in range(1, limit + 1) for identity, _ in pred[frame]})
    gt_map = {identity: index for index, identity in enumerate(gt_keys)}
    pred_map = {identity: index for index, identity in enumerate(pred_keys)}
    gt_ids, tracker_ids, similarity = [], [], []
    gt_count = pred_count = 0
    for frame in range(1, limit + 1):
        gt, tracked = truth[frame], pred[frame]
        gt_this = np.array([gt_map[identity] for identity, _ in gt], dtype=int)
        pred_this = np.array([pred_map[identity] for identity, _ in tracked], dtype=int)
        if len(gt_this) != len(set(gt_this)) or len(pred_this) != len(set(pred_this)):
            raise ValueError(f"Duplicate track ID in frame {frame}")
        gt_ids.append(gt_this)
        tracker_ids.append(pred_this)
        similarity.append(box_ious(gt, tracked))
        gt_count += len(gt)
        pred_count += len(tracked)
    return {"num_timesteps": limit, "num_gt_ids": len(gt_keys),
            "num_tracker_ids": len(pred_keys), "num_gt_dets": gt_count,
            "num_tracker_dets": pred_count, "gt_ids": gt_ids,
            "tracker_ids": tracker_ids, "similarity_scores": similarity}


def evaluate(data):
    hota = HOTA().eval_sequence(data)
    identity = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    clear = CLEAR({"PRINT_CONFIG": False}).eval_sequence(data)
    return {"HOTA": round(float(np.mean(hota["HOTA"])), 4),
            "DetA": round(float(np.mean(hota["DetA"])), 4),
            "AssA": round(float(np.mean(hota["AssA"])), 4),
            "IDF1": round(float(identity["IDF1"]), 4),
            "IDP": round(float(identity["IDP"]), 4),
            "IDR": round(float(identity["IDR"]), 4),
            "MOTA": round(float(clear["MOTA"]), 4),
            "IDSW": int(clear["IDSW"]),
            "ground_truth_boxes": data["num_gt_dets"],
            "predicted_boxes": data["num_tracker_dets"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--output", type=Path, default=RUNS / "trackeval_dev_comparison.json")
    args = parser.parse_args()
    if args.frames <= 0:
        parser.error("--frames must be positive")
    truth = load_truth("MOT20-05")
    report = {"sequence": "MOT20-05", "frames": args.frames,
              "metric_implementation": "TrackEval 1.3.0",
              "scope": "Person class only; raw published boxes; no distractor/ignore preprocessing; development diagnostic",
              "runs": {}}
    for label, folder in DEFAULT_RUNS.items():
        path = RUNS / folder / "detections.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        summary = json.loads((RUNS / folder / "summary.json").read_text())
        if summary["frames_processed"] < args.frames or Path(summary["source"]).name != "MOT20-05-preview.mp4":
            raise ValueError(f"{folder} does not contain {args.frames} MOT20-05 frames")
        report["runs"][label] = evaluate(sequence_data(truth, detections(path, args.frames), args.frames))
        print(f"{label}: HOTA={report['runs'][label]['HOTA']:.3f} "
              f"IDF1={report['runs'][label]['IDF1']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
