"""Compare candidate model settings on development video only.

The reference is derived from published tracks and is not human reviewed.
"""

import argparse
import json
from pathlib import Path

from evaluate_events import OUT, match_group, read_csv, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="MOT17-02")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
    seq = dict(configs[args.sequence])
    if seq["split"] != "development":
        parser.error("Only development sequences can be scored here")
    frames = [row for row in read_csv(OUT / "frames.csv") if row["sequence"] == args.sequence]
    truth = [{**row, "review_status": "accepted"}
             for row in read_csv(OUT / "event_candidates_for_review.csv")
             if row["sequence"] == args.sequence]
    predictions = [row for row in read_csv(args.predictions) if row["sequence"] == args.sequence]
    tp = fp = fn = 0
    latencies = []
    tolerance = int(frames[0]["width"]) * (0.04 if args.sequence.startswith("MOT") else 0.08)
    for direction in ("-1 to 1", "1 to -1"):
        p = [row for row in predictions if row["direction"] == direction]
        t = [row for row in truth if row["direction"] == direction]
        matches = match_group(p, t, 0.5, tolerance)
        tp += len(matches)
        fp += len(p) - len(matches)
        fn += len(t) - len(matches)
        latencies.extend(float(p[i]["alert_timestamp_s"]) - float(t[j]["timestamp_s"])
                         for i, j in matches)
    summary = summarize(tp, fp, fn, len(frames) / seq["fps"], latencies)
    report = {"status": "diagnostic_unreviewed_development",
              "sequence": args.sequence, "predictions": str(args.predictions),
              "results": summary}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
