"""Suppress repeated nearby crossing alerts in a short time window."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def debounce(rows, time_window, position_window):
    kept = []
    recent = defaultdict(list)
    for row in sorted(rows, key=lambda x: (x["sequence"], float(x["alert_timestamp_s"]))):
        key = (row["sequence"], row["class"])
        t = float(row["alert_timestamp_s"])
        point = float(row["crossing_coordinate"])
        recent[key] = [old for old in recent[key]
                       if t - float(old["alert_timestamp_s"]) <= time_window]
        if any(abs(point - float(old["crossing_coordinate"])) <= position_window
               for old in recent[key]):
            continue
        kept.append(row)
        recent[key].append(row)
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-window", type=float, default=0.5)
    parser.add_argument("--position-window", type=float, default=40)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    result = debounce(rows, args.time_window, args.position_window)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    print(f"Kept {len(result)} of {len(rows)} alerts")


if __name__ == "__main__":
    main()
