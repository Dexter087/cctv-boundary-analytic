"""Diagnostic detection coverage and ID switches on a MOT20 video."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent


def load_truth(sequence):
    groups = defaultdict(list)
    with ZipFile(ROOT / "MOT20Labels.zip") as archive:
        path = f"MOT20Labels/train/{sequence}/gt/gt.txt"
        rows = csv.reader(archive.read(path).decode().splitlines())
        for row in rows:
            if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
                continue
            frame, identity = int(row[0]), int(row[1])
            x, y, w, h = map(float, row[2:6])
            groups[frame].append((identity, np.array([x, y, x + w, y + h]) * 0.5))
    return groups


def load_detections(path):
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["class"] != "person" or not row["track_id"]:
                continue
            groups[int(row["frame"])].append((int(row["track_id"]),
                                              np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])))
    return groups


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return overlap / (aa + bb - overlap) if aa + bb > overlap else 0


def score(truth, detections, max_frames=0):
    total_gt = matches = switches = predictions = 0
    switch_gaps = Counter()
    switches_near_line = 0
    track_pairs = Counter()
    last_identity = {}
    matched_tracks = set()
    for frame in range(1, min(max(detections), max_frames or max(detections)) + 1):
        gt, pred = truth[frame], detections[frame]
        total_gt += len(gt)
        predictions += len(pred)
        if not gt or not pred:
            continue
        overlaps = np.array([[iou(a[1], b[1]) for b in pred] for a in gt])
        rows, cols = linear_sum_assignment(-overlaps)
        for i, j in zip(rows, cols):
            if overlaps[i, j] < 0.5:
                continue
            gt_id, pred_id = gt[i][0], pred[j][0]
            matches += 1
            track_pairs[gt_id, pred_id] += 1
            matched_tracks.add(gt_id)
            if gt_id in last_identity:
                old_id, old_frame = last_identity[gt_id]
                if frame - old_frame <= 30 and old_id != pred_id:
                    switches += 1
                    gap = frame - old_frame
                    switch_gaps["1 frame" if gap == 1 else ("2-5 frames" if gap <= 5 else "6-30 frames")] += 1
                    if abs(gt[i][1][3] - 400) <= 90:
                        switches_near_line += 1
            last_identity[gt_id] = (pred_id, frame)
    gt_ids = sorted({key[0] for key in track_pairs})
    pred_ids = sorted({key[1] for key in track_pairs})
    identity_true_positives = 0
    if gt_ids and pred_ids:
        gt_index = {identity: i for i, identity in enumerate(gt_ids)}
        pred_index = {identity: i for i, identity in enumerate(pred_ids)}
        overlap_counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int32)
        for (gt_id, pred_id), count in track_pairs.items():
            overlap_counts[gt_index[gt_id], pred_index[pred_id]] = count
        rows, cols = linear_sum_assignment(-overlap_counts)
        identity_true_positives = int(overlap_counts[rows, cols].sum())
    return {"ground_truth_boxes": total_gt, "predicted_boxes": predictions,
            "matched_boxes_iou50": matches, "box_recall_iou50": round(matches / total_gt, 4),
            "identity_consistency_of_matches": round(identity_true_positives / matches, 4),
            "diagnostic_identity_f1": round(2 * identity_true_positives / (total_gt + predictions), 4),
            "matched_ground_truth_tracks": len(matched_tracks),
            "id_switches_within_30_frames": switches,
            "switches_by_gap": dict(switch_gaps),
            "switches_within_90px_of_y400": switches_near_line,
            "switches_per_1000_matches": round(1000 * switches / matches, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--sequence", choices=("MOT20-01", "MOT20-05"), default="MOT20-01")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(score(load_truth(args.sequence), load_detections(args.detections),
                           args.max_frames), indent=2))


if __name__ == "__main__":
    main()
