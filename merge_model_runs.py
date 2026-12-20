"""Combine predetermined model variants by sequence for one holdout run."""

import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replace = set(args.sequences)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in ("baseline_alerts.csv", "tracked_alerts.csv", "run_manifest.csv"):
        fields, base_rows = read_csv(args.base / filename)
        other_fields, replacement_rows = read_csv(args.replacement / filename)
        if fields != other_fields:
            raise ValueError(f"CSV schema mismatch in {filename}")
        if filename == "run_manifest.csv" and {r["sequence"] for r in replacement_rows} != replace:
            raise ValueError("Replacement manifest does not match selected sequences")
        rows = ([r for r in base_rows if r["sequence"] not in replace] +
                [r for r in replacement_rows if r["sequence"] in replace])
        write_csv(args.output / filename, fields, rows)
        print(f"{filename}: {len(rows)} rows")
    metadata = {"base": str(args.base), "replacement": str(args.replacement),
                "replaced_sequences": sorted(replace)}
    (args.output / "merge_config.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
