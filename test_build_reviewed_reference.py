"""Synthetic review decisions exercise the reference-building gate."""

from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import sys

from build_reviewed_reference import OUT, main


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


with TemporaryDirectory() as temporary:
    folder = Path(temporary)
    scan = read_csv(OUT / "full_holdout_scan.csv")
    for row in scan:
        row["scan_complete"], row["reviewer"] = "yes", "synthetic_test"
    write_csv(folder / "full_holdout_scan.csv", scan)

    windows = read_csv(OUT / "negative_windows_for_review.csv")
    for row in windows:
        row["audit_decision"] = "checked"
    write_csv(folder / "negative_windows_for_review.csv", windows)

    checks = read_csv(OUT / "audit_queue.csv")
    for row in checks:
        row["audit_decision"] = "accept"
    holdout_checks = [row for row in checks if row["sequence"] != "MOT17-02" and row["sequence"] != "MVI_41063"]
    holdout_checks[0]["audit_decision"] = "reject"
    holdout_checks[1]["corrected_timestamp_s"] = str(float(holdout_checks[1]["timestamp_s"]) + 0.01)
    holdout_checks[2]["audit_decision"] = "exclude"
    holdout_checks[2]["audit_notes"] = "Synthetic occlusion check"
    write_csv(folder / "audit_queue.csv", checks)
    (folder / "additional_events.csv").write_text((OUT / "additional_events.csv").read_text())

    target = folder / "synthetic_reference.csv"
    sys.argv = ["build_reviewed_reference.py", "--review-dir", str(folder), "--output", str(target)]
    main()
    reference = read_csv(target)
    assert sum(row["review_status"] == "rejected" for row in reference) == 1
    assert sum(row["review_status"] == "excluded" for row in reference) == 1
    assert sum(row["reference_origin"] == "review_corrected" for row in reference) == 1
    assert all(row["review_status"] in ("accepted", "rejected", "excluded") for row in reference)
    try:
        main()
    except FileExistsError:
        pass
    else:
        raise AssertionError("Frozen reference was overwritten")

print("Synthetic review gate and frozen-reference checks passed")
