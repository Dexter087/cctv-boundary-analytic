"""Score saved MOT20 crossing alerts against provisional published-track crossings."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from evaluate_events import match_group, read_csv, summarize
from evaluate_tracking import load_truth


def crossings(sequence, limit, line, deadband, fps):
    tracks = defaultdict(list)
    for frame, objects in load_truth(sequence).items():
        if frame > limit:
            continue
        for identity, box in objects:
            tracks[identity].append((frame, (box[0] + box[2]) / 2, box[3]))
    events = []
    for identity, samples in tracks.items():
        samples.sort()
        stable_side = None
        stable_index = None
        for index, (_, x, y) in enumerate(samples):
            side = -1 if y < line - deadband else (1 if y > line + deadband else 0)
            if side == 0:
                continue
            if stable_side is not None and side != stable_side:
                pair = next((j for j in range(index - 1, stable_index - 1, -1)
                             if (samples[j][2] - line) * (samples[j + 1][2] - line) <= 0
                             and samples[j][2] != samples[j + 1][2]), None)
                if pair is not None:
                    a, b = samples[pair:pair + 2]
                    fraction = (line - a[2]) / (b[2] - a[2])
                    event_frame = a[0] + fraction * (b[0] - a[0])
                    events.append({"event_id": f"{sequence}:{identity}:{len(events)+1}",
                                   "sequence": sequence, "class": "person",
                                   "direction": f"{stable_side} to {side}",
                                   "timestamp_s": round((event_frame - 1) / fps, 3),
                                   "crossing_coordinate": round(a[1] + fraction * (b[1] - a[1]), 2),
                                   "review_status": "pending"})
            stable_side, stable_index = side, index
    return sorted(events, key=lambda row: row["timestamp_s"])


def score(predictions, truth, width, seconds):
    tp = fp = fn = 0
    latencies = []
    for direction in ("-1 to 1", "1 to -1"):
        pred = [row for row in predictions if row["direction"] == direction]
        ref = [row for row in truth if row["direction"] == direction]
        pairs = match_group(pred, ref, 0.5, width * 0.04)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(ref) - len(pairs)
        latencies.extend(float(pred[i]["alert_timestamp_s"]) - float(ref[j]["timestamp_s"])
                         for i, j in pairs)
    return summarize(tp, fp, fn, seconds, latencies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=("MOT20-01", "MOT20-05"), required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--line", type=float, default=400)
    parser.add_argument("--deadband", type=float, default=20)
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    reference = crossings(args.sequence, args.frames, args.line, args.deadband, args.fps)
    if args.reference_output:
        args.reference_output.parent.mkdir(parents=True, exist_ok=True)
        with args.reference_output.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(reference[0]))
            writer.writeheader()
            writer.writerows(reference)
    report = {"provisional_reference_count": len(reference)}
    for path in args.predictions:
        report[str(path)] = score(read_csv(path), reference, args.width, args.frames / args.fps)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
