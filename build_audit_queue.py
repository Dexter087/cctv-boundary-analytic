"""Choose reproducible crossing and no-crossing checks for label audit."""

from collections import defaultdict
from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
SEED = "group4-label-audit-v1"

parser = ArgumentParser()
parser.add_argument("--force", action="store_true", help="Replace any existing review templates")
args = parser.parse_args()
review_files = ("audit_queue.csv", "negative_windows_for_review.csv", "full_holdout_scan.csv", "additional_events.csv")
if not args.force and any((OUT / name).exists() for name in review_files):
    raise FileExistsError("Review templates already exist; use --force only to intentionally reset them")


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)


with (OUT / "event_candidates_for_review.csv").open(newline="", encoding="utf-8") as source:
    events = list(csv.DictReader(source))
sequences = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
frame_counts = defaultdict(int)
with (OUT / "frames.csv").open(newline="", encoding="utf-8") as source:
    for row in csv.DictReader(source):
        frame_counts[row["sequence"]] += 1

by_sequence = defaultdict(list)
for event in events:
    by_sequence[event["sequence"]].append(event)

queue = []
for sid, candidates in by_sequence.items():
    high = [row for row in candidates if row["review_priority"] == "high"]
    routine = [row for row in candidates if row["review_priority"] == "routine"]
    sample_count = min(len(routine), max(5, math.ceil(len(routine) * 0.10)))
    selected = high + sorted(routine, key=lambda row: rank(row["event_id"]))[:sample_count]
    for row in selected:
        visibility = row["crossing_visibility"]
        suggestion = "exclude" if visibility and float(visibility) < 0.01 else ""
        note = "Published crossing visibility below 1%; excluded from primary scoring" if suggestion else ""
        queue.append({**row, "audit_decision": suggestion, "corrected_timestamp_s": "",
                      "corrected_crossing_coordinate": "", "corrected_direction": "",
                      "suggested_decision": suggestion, "audit_notes": note})
queue.sort(key=lambda row: (row["sequence"], float(row["timestamp_s"])))
write_csv(OUT / "audit_queue.csv", queue, list(queue[0]))

windows = []
for sid, seq in sequences.items():
    if seq["split"] != "holdout":
        continue
    duration = frame_counts[sid] / seq["fps"]
    candidates = [(start, min(start + 10, duration)) for start in range(0, math.ceil(duration), 10)]
    selected = sorted(candidates, key=lambda span: rank(f"{sid}:{span[0]}"))[:max(1, math.ceil(len(candidates) * 0.10))]
    for start, end in sorted(selected):
        windows.append({"sequence": sid, "start_s": start, "end_s": round(end, 3),
                        "audit_decision": "", "missing_event_notes": ""})
write_csv(OUT / "negative_windows_for_review.csv", windows, list(windows[0]))

scan = [{"sequence": sid, "scan_complete": "", "reviewer": "", "scan_notes": ""}
        for sid, seq in sequences.items() if seq["split"] == "holdout"]
write_csv(OUT / "full_holdout_scan.csv", scan, list(scan[0]))
write_csv(OUT / "additional_events.csv", [],
          ["event_id", "sequence", "timestamp_s", "crossing_coordinate", "class",
           "direction", "review_status", "review_notes"])

print(json.dumps({"event_checks": len(queue), "high_priority": sum(row["review_priority"] == "high" for row in queue),
                  "routine_sample": sum(row["review_priority"] == "routine" for row in queue),
                  "holdout_windows_to_scan": len(windows)}, indent=2))
