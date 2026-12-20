"""Synthetic checks for one-to-one event scoring; does not create real results."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import sys

from evaluate_events import ROOT, OUT, main, match_group, score


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)


preds = [{"crossing_timestamp_s": "0.2", "crossing_coordinate": "20"},
         {"crossing_timestamp_s": "0.0", "crossing_coordinate": "20"}]
truths = [{"timestamp_s": "0.0", "crossing_coordinate": "20"},
          {"timestamp_s": "0.4", "crossing_coordinate": "20"}]
assert sorted(match_group(preds, truths, 0.25, 30)) == [(0, 1), (1, 0)]
assert not match_group([{"crossing_timestamp_s": "0", "crossing_coordinate": "100"}],
                       [{"timestamp_s": "0", "crossing_coordinate": "0"}], 0.5, 20)
excluded_alert = {"sequence": "MOT17-04", "class": "person", "direction": "-1 to 1",
                  "crossing_timestamp_s": "1.0", "crossing_coordinate": "100", "alert_timestamp_s": "1.1"}
excluded_truth = {"sequence": "MOT17-04", "class": "person", "direction": "-1 to 1",
                  "timestamp_s": "1.0", "crossing_coordinate": "100"}
excluded_result = score([excluded_alert], [], [excluded_truth],
                        {"MOT17-04": {"split": "holdout", "fps": 30},
                         "MVI_63525": {"split": "holdout", "fps": 25}},
                        {"MOT17-04": {"count": 600, "width": 960},
                         "MVI_63525": {"count": 600, "width": 960}}, 0.5)
assert excluded_result["by_class"]["person"]["excluded_alerts"] == 1
assert excluded_result["by_class"]["person"]["fp"] == 0

sequences = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
holdout = {sid for sid, seq in sequences.items() if seq["split"] == "holdout"}
with (OUT / "event_candidates_for_review.csv").open(newline="", encoding="utf-8") as source:
    reference = [{**row, "review_status": "accepted"} for row in csv.DictReader(source)
                 if row["sequence"] in holdout]
chosen = [next(row for row in reference if row["sequence"] == sid)
          for sid in ("MOT17-04", "MVI_63525")]
predictions = [{"sequence": row["sequence"], "class": row["class"], "direction": row["direction"],
                "crossing_timestamp_s": row["timestamp_s"], "crossing_coordinate": row["crossing_coordinate"],
                "alert_timestamp_s": row["timestamp_s"]} for row in chosen]
predictions.append({"sequence": "MOT17-04", "class": "person", "direction": "-1 to 1",
                    "crossing_timestamp_s": "0", "crossing_coordinate": "960", "alert_timestamp_s": "0"})
counts = Counter()
with (OUT / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        counts[row["sequence"]] += 1
manifest = [{"sequence": sid, "frames_processed": counts[sid], "elapsed_processing_s": "1"}
            for sid in sorted(holdout)]

with TemporaryDirectory() as temporary:
    folder = Path(temporary)
    reference_path, predictions_path = folder / "reference.csv", folder / "predictions.csv"
    manifest_path, report_path = folder / "manifest.csv", folder / "report.json"
    write_csv(reference_path, reference, list(reference[0]))
    write_csv(predictions_path, predictions, list(predictions[0]))
    write_csv(manifest_path, manifest, list(manifest[0]))
    sys.argv = ["evaluate_events.py", "--reference", str(reference_path),
                "--predictions", str(predictions_path), "--run-manifest", str(manifest_path),
                "--output", str(report_path)]
    main()
    report = json.loads(report_path.read_text())
    primary = report["results"]["0.5"]["by_class"]
    assert primary["person"]["tp"] == 1 and primary["vehicle"]["tp"] == 1
    assert primary["person"]["fp"] == 1 and primary["vehicle"]["fp"] == 0
    assert primary["person"]["fn"] > 0 and primary["vehicle"]["fn"] > 0
    assert primary["person"]["false_alerts_per_hour_95_poisson"][1] > 0
    reference[0]["review_status"] = "pending"
    write_csv(reference_path, reference, list(reference[0]))
    try:
        main()
    except AssertionError as error:
        assert "pending" in str(error)
    else:
        raise AssertionError("Pending reference incorrectly accepted")

print("Synthetic matching, complete-run, and pending-label checks passed")
