"""Create a diagnostic reference from published tracks, without claiming review.

This output is for pipeline debugging only. Use build_reviewed_reference.py for
the final project evaluation after the documented human audit.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "processed"
TARGET = ROOT / "runs" / "provisional_events_from_tracks.csv"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    candidates = read_csv(SOURCE / "event_candidates_for_review.csv")
    decisions = {r["event_id"]: r for r in read_csv(SOURCE / "audit_queue.csv")}
    rows = []
    for candidate in candidates:
        if candidate["sequence"] in ("MOT17-02", "MVI_41063"):
            continue
        decision = decisions.get(candidate["event_id"], {}).get("audit_decision")
        rows.append({**candidate,
                     "review_status": "excluded" if decision == "exclude" else "accepted",
                     "reference_origin": "unreviewed_published_track"})
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with TARGET.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} unreviewed diagnostic events to {TARGET}")


if __name__ == "__main__":
    main()
