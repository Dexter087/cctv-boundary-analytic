"""Score MOT20-01 development alerts against provisional track crossings."""

import argparse
import json
from pathlib import Path

from evaluate_events import match_group, read_csv, summarize

ROOT = Path(__file__).resolve().parent
TRUTH = ROOT / "runs" / "crowd_dev" / "reference_candidates.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    predictions = read_csv(args.predictions)
    truth = read_csv(TRUTH)
    tp = fp = fn = 0
    latencies = []
    for direction in ("-1 to 1", "1 to -1"):
        pred = [row for row in predictions if row["direction"] == direction]
        ref = [row for row in truth if row["direction"] == direction]
        matches = match_group(pred, ref, 0.5, 960 * 0.04)
        tp += len(matches)
        fp += len(pred) - len(matches)
        fn += len(ref) - len(matches)
        latencies.extend(float(pred[i]["alert_timestamp_s"]) - float(ref[j]["timestamp_s"])
                         for i, j in matches)
    print(json.dumps(summarize(tp, fp, fn, 429 / 25, latencies), indent=2))


if __name__ == "__main__":
    main()
