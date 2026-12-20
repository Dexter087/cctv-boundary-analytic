"""Filter a completed prototype run to the nine holdout sequences for scoring."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def filter_file(source, target, holdout):
    with source.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [row for row in reader if row["sequence"] in holdout and
                ("class" not in row or row["class"] ==
                 ("person" if row["sequence"].startswith("MOT") else "vehicle"))]
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "prototype_v1")
    args = parser.parse_args()
    sequences = json.loads((ROOT / "data" / "processed" / "sequences.json").read_text())
    holdout = {row["id"] for row in sequences if row["split"] == "holdout"}
    for name in ("baseline_alerts", "tracked_alerts", "run_manifest"):
        count = filter_file(args.run / f"{name}.csv", args.run / f"{name}_holdout.csv", holdout)
        print(f"{name}: {count} holdout rows")


if __name__ == "__main__":
    main()
