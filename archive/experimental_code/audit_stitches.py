"""Check proposed ID joins against MOT ground-truth tracks for diagnostics."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_tracking import iou, load_detections, load_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--stitches", required=True)
    parser.add_argument("--sequence", choices=("MOT20-01", "MOT20-05"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    detections = load_detections(Path(args.detections))
    truth = load_truth(args.sequence)
    occurrences = defaultdict(list)
    for frame, boxes in detections.items():
        for raw, _ in boxes:
            occurrences[raw].append(frame)
    with open(args.stitches, newline="", encoding="utf-8") as source:
        stitches = list(csv.DictReader(source))
    needed = set()
    old_frames = []
    for row in stitches:
        frame = int(row["frame"])
        old = int(row["old_raw_id"])
        old_frame = max((f for f in occurrences[old] if f < frame), default=None)
        old_frames.append(old_frame)
        needed.add(frame)
        if old_frame is not None:
            needed.add(old_frame)
    assignments = {}
    for frame in needed:
        gt, pred = truth[frame], detections[frame]
        mapping = {}
        if gt and pred:
            overlaps = np.array([[iou(a[1], b[1]) for b in pred] for a in gt])
            rows, cols = linear_sum_assignment(-overlaps)
            for i, j in zip(rows, cols):
                if overlaps[i, j] >= 0.5:
                    mapping[pred[j][0]] = gt[i][0]
        assignments[frame] = mapping
    counts = {"correct": 0, "wrong": 0, "unknown": 0}
    examples = []
    for row, old_frame in zip(stitches, old_frames):
        frame = int(row["frame"])
        old_id = assignments.get(old_frame, {}).get(int(row["old_raw_id"]))
        new_id = assignments[frame].get(int(row["new_raw_id"]))
        verdict = ("unknown" if old_id is None or new_id is None
                   else "correct" if old_id == new_id else "wrong")
        counts[verdict] += 1
        examples.append({"frame": frame, "old_raw_id": int(row["old_raw_id"]),
                         "new_raw_id": int(row["new_raw_id"]), "old_gt": old_id,
                         "new_gt": new_id, "verdict": verdict})
    report = {"counts": counts, "examples": examples}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
