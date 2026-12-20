"""Score completed holdout runs against a reviewed or explicitly provisional reference.

Required CSVs:
  reference: event_id,sequence,class,direction,timestamp_s,crossing_coordinate,review_status
  predictions: sequence,class,direction,crossing_timestamp_s,crossing_coordinate,alert_timestamp_s
  run manifest: sequence,frames_processed,elapsed_processing_s
"""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
TIME_TOLERANCES = (0.25, 0.5, 1.0)
PRIMARY_TIME_TOLERANCE = TIME_TOLERANCES[1]
SPATIAL_TOLERANCES = {"person": 0.04, "vehicle": 0.08}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def wilson(successes, attempts):
    if attempts == 0:
        return None
    z = 1.959963984540054
    p = successes / attempts
    denominator = 1 + z * z / attempts
    center = (p + z * z / (2 * attempts)) / denominator
    half = z * math.sqrt(p * (1 - p) / attempts + z * z / (4 * attempts * attempts)) / denominator
    return [round(center - half, 4), round(center + half, 4)]


def summarize(tp, fp, fn, seconds, latencies=None):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    hours = seconds / 3600
    low = 0 if fp == 0 else 0.5 * chi2.ppf(0.025, 2 * fp) / hours
    high = 0.5 * chi2.ppf(0.975, 2 * (fp + 1)) / hours
    result = {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
              "precision_95_wilson": wilson(tp, tp + fp), "recall": recall,
              "recall_95_wilson": wilson(tp, tp + fn), "f1": f1,
              "exposure_minutes": seconds / 60, "false_alerts_per_hour": fp / hours,
              "false_alerts_per_hour_95_poisson": [low, high]}
    if latencies:
        result["alert_latency_s_median"] = float(np.median(latencies))
        result["alert_latency_s_p95"] = float(np.percentile(latencies, 95))
    return result


def in_ignored_region(event, seq, regions):
    point = float(event["crossing_coordinate"])
    x, y = (seq["line_value"], point) if seq["line_axis"] == "x" else (point, seq["line_value"])
    return any(box["left"] <= x <= box["left"] + box["width"] and
               box["top"] <= y <= box["top"] + box["height"]
               for box in regions)


def crossing_distance(prediction, reference):
    dt = abs(float(prediction["crossing_timestamp_s"]) - float(reference["timestamp_s"]))
    dx = abs(float(prediction["crossing_coordinate"]) - float(reference["crossing_coordinate"]))
    return dt, dx


def match_group(predictions, reference, time_tolerance, space_tolerance):
    n_pred, n_ref = len(predictions), len(reference)
    if not n_pred or not n_ref:
        return []
    size = n_pred + n_ref
    unmatched_cost = 100.0
    costs = np.zeros((size, size), dtype=np.float32)
    costs[:n_pred, :n_ref] = 1_000_000.0
    costs[:n_pred, n_ref:] = unmatched_cost
    costs[n_pred:, :n_ref] = unmatched_cost
    for i, pred in enumerate(predictions):
        for j, truth in enumerate(reference):
            dt, dx = crossing_distance(pred, truth)
            if dt <= time_tolerance and dx <= space_tolerance:
                costs[i, j] = dt / time_tolerance + dx / space_tolerance
    row_ids, column_ids = linear_sum_assignment(costs)
    return [(i, j) for i, j in zip(row_ids, column_ids)
            if i < n_pred and j < n_ref and costs[i, j] < unmatched_cost]


def score(predictions, reference, excluded_reference, sequences, frame_counts, time_tolerance):
    pred_groups, truth_groups, excluded_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in predictions:
        pred_groups[(row["sequence"], row["class"], row["direction"])].append(row)
    for row in reference:
        truth_groups[(row["sequence"], row["class"], row["direction"])].append(row)
    for row in excluded_reference:
        excluded_groups[(row["sequence"], row["class"], row["direction"])].append(row)
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "excluded_alerts": 0, "latencies": []})
    for key in set(pred_groups) | set(truth_groups) | set(excluded_groups):
        sid, category, _ = key
        preds, truths = pred_groups[key], truth_groups[key]
        width = frame_counts[sid]["width"]
        spatial_tolerance = width * SPATIAL_TOLERANCES[category]
        matches = match_group(preds, truths, time_tolerance, spatial_tolerance)
        matched_prediction_indices = {i for i, _ in matches}
        remaining = [pred for i, pred in enumerate(preds) if i not in matched_prediction_indices]
        excluded_matches = match_group(remaining, excluded_groups[key], time_tolerance, spatial_tolerance)
        bucket = counts[sid]
        bucket["tp"] += len(matches)
        bucket["fp"] += len(preds) - len(matches) - len(excluded_matches)
        bucket["fn"] += len(truths) - len(matches)
        bucket["excluded_alerts"] += len(excluded_matches)
        for i, j in matches:
            bucket["latencies"].append(float(preds[i]["alert_timestamp_s"]) - float(truths[j]["timestamp_s"]))
    by_sequence = {}
    for sid, seq in sequences.items():
        if seq["split"] != "holdout":
            continue
        bucket = counts[sid]
        seconds = frame_counts[sid]["count"] / seq["fps"]
        by_sequence[sid] = summarize(bucket["tp"], bucket["fp"], bucket["fn"], seconds, bucket["latencies"])
        by_sequence[sid]["excluded_alerts"] = bucket["excluded_alerts"]
    by_class = {}
    for category in ("person", "vehicle"):
        ids = [sid for sid, seq in sequences.items() if seq["split"] == "holdout" and
               (sid.startswith("MOT") if category == "person" else sid.startswith("MVI_"))]
        total = {name: sum(counts[sid][name] for sid in ids) for name in ("tp", "fp", "fn")}
        latencies = [value for sid in ids for value in counts[sid]["latencies"]]
        seconds = sum(frame_counts[sid]["count"] / sequences[sid]["fps"] for sid in ids)
        by_class[category] = summarize(**total, seconds=seconds, latencies=latencies)
        by_class[category]["excluded_alerts"] = sum(counts[sid]["excluded_alerts"] for sid in ids)
    return {"by_sequence": by_sequence, "by_class": by_class}


def main():
    parser = ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--run-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--provisional", action="store_true",
                        help="Label results from a provisional holdout reference")
    args = parser.parse_args()

    sequences = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
    ignored = json.loads((OUT / "ignored_regions.json").read_text())
    frame_counts = defaultdict(lambda: {"count": 0, "width": 0, "height": 0})
    for row in read_csv(OUT / "frames.csv"):
        item = frame_counts[row["sequence"]]
        item["count"] += 1
        item["width"], item["height"] = int(row["width"]), int(row["height"])
    holdout = {sid for sid, seq in sequences.items() if seq["split"] == "holdout"}

    run_rows = read_csv(args.run_manifest)
    assert {row["sequence"] for row in run_rows} == holdout, "Run manifest must list every holdout sequence once"
    assert len(run_rows) == len(holdout), "Duplicate run sequence"
    for row in run_rows:
        assert int(row["frames_processed"]) == frame_counts[row["sequence"]]["count"], "Incomplete sequence run"
        assert float(row["elapsed_processing_s"]) > 0

    reference_rows = read_csv(args.reference)
    assert reference_rows, "Empty reference"
    unreviewed = sum(row.get("reference_origin") == "published_track_unreviewed" for row in reference_rows)
    if unreviewed and not args.provisional:
        parser.error("The reference includes unreviewed candidates; use --provisional to score it")
    assert all(row["review_status"] in ("accepted", "rejected", "excluded") for row in reference_rows), "Reference contains pending or unknown review status"
    ids = [row["event_id"] for row in reference_rows]
    assert len(ids) == len(set(ids)), "Duplicate reference event ID"
    assert {row["sequence"] for row in reference_rows} <= holdout, "Reference contains non-holdout events"
    original_ids = {row["event_id"] for row in read_csv(OUT / "event_candidates_for_review.csv")
                    if row["sequence"] in holdout}
    assert original_ids <= set(ids), "Every holdout candidate must have a review decision"

    def validate_event(row, time_field):
        sid = row["sequence"]
        assert row["class"] == ("person" if sid.startswith("MOT") else "vehicle")
        assert row["direction"] in ("-1 to 1", "1 to -1")
        duration = frame_counts[sid]["count"] / sequences[sid]["fps"]
        assert 0 <= float(row[time_field]) <= duration
        extent = (frame_counts[sid]["height"] if sequences[sid]["line_axis"] == "x"
                  else frame_counts[sid]["width"])
        assert 0 <= float(row["crossing_coordinate"]) <= extent

    for row in reference_rows:
        validate_event(row, "timestamp_s")

    prediction_rows = read_csv(args.predictions)
    assert {row["sequence"] for row in prediction_rows} <= holdout, "Predictions contain non-holdout events"
    for row in prediction_rows:
        validate_event(row, "crossing_timestamp_s")
        sid = row["sequence"]
        duration = frame_counts[sid]["count"] / sequences[sid]["fps"]
        assert 0 <= float(row["alert_timestamp_s"]) <= duration

    excluded = {"reference": 0, "predictions": 0}
    reference = []
    excluded_reference = []
    for row in reference_rows:
        if row["review_status"] == "accepted":
            if in_ignored_region(row, sequences[row["sequence"]], ignored.get(row["sequence"], [])):
                excluded["reference"] += 1
            else:
                reference.append(row)
        elif row["review_status"] == "excluded":
            excluded_reference.append(row)
    predictions = []
    for row in prediction_rows:
        if in_ignored_region(row, sequences[row["sequence"]], ignored.get(row["sequence"], [])):
            excluded["predictions"] += 1
        else:
            predictions.append(row)

    results = {str(tolerance): score(predictions, reference, excluded_reference, sequences, frame_counts, tolerance)
               for tolerance in TIME_TOLERANCES}
    elapsed = sum(float(row["elapsed_processing_s"]) for row in run_rows)
    report = {"primary_time_tolerance_s": PRIMARY_TIME_TOLERANCE,
              "sensitivity_time_tolerances_s": [t for t in TIME_TOLERANCES if t != PRIMARY_TIME_TOLERANCE],
              "spatial_tolerance_fraction_of_preview_width": SPATIAL_TOLERANCES,
              "ignored_region_exclusions": excluded, "manually_excluded_reference_events": len(excluded_reference),
              "processing_fps": sum(frame_counts[sid]["count"] for sid in holdout) / elapsed,
              "results": results}
    if args.provisional:
        report = {"evaluation_status": "provisional", "reference_file": Path(args.reference).name,
                  "unreviewed_published_candidates": unreviewed, **report}
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
