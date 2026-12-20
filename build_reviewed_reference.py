"""Freeze a reviewed holdout reference or prepare a separate provisional one."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def reconcile_missed_events(extras, candidates, decisions):
    """Assign missed entries to published candidates at most once per entry and candidate."""
    from evaluate_events import PRIMARY_TIME_TOLERANCE, SPATIAL_TOLERANCES, crossing_distance, match_group

    preview_width = {row["sequence"]: int(row["width"]) for row in read_csv(OUT / "frames.csv")}
    groups = defaultdict(list)
    published = defaultdict(list)
    for row in extras:
        groups[(row["sequence"], row["class"], row["direction"])].append(row)
    for row in candidates:
        published[(row["sequence"], row["class"], row["direction"])].append(row)

    assigned = {}
    eligible = defaultdict(list)
    eligible_by_candidate = defaultdict(set)
    for key, manual in groups.items():
        sequence, category, _ = key
        tracks = published[key]
        tolerance_px = preview_width[sequence] * SPATIAL_TOLERANCES[category]
        predictions = [{**row, "crossing_timestamp_s": row["timestamp_s"]} for row in manual]
        for i, j in match_group(predictions, tracks, PRIMARY_TIME_TOLERANCE, tolerance_px):
            assigned[manual[i]["event_id"]] = tracks[j]["event_id"]
        for prediction in predictions:
            manual_id = prediction["event_id"]
            for track in tracks:
                dt, dx = crossing_distance(prediction, track)
                if dt <= PRIMARY_TIME_TOLERANCE and dx <= tolerance_px:
                    track_id = track["event_id"]
                    eligible_by_candidate[track_id].add(manual_id)
                    eligible[manual_id].append({
                        "candidate_id": track_id,
                        "candidate_decision": decisions.get(track_id, {}).get("audit_decision", "unreviewed"),
                        "time_difference_s": round(dt, 6),
                        "coordinate_difference_px": round(dx, 6),
                    })

    kept = []
    entries = []
    for row in extras:
        manual_id = row["event_id"]
        options = eligible[manual_id]
        competitors = set()
        for option in options:
            competitors.update(eligible_by_candidate[option["candidate_id"]])
        competitors.discard(manual_id)
        match = assigned.get(manual_id)
        if match is None:
            kept.append(row)
        entries.append({
            "missed_event_id": manual_id,
            "sequence": row["sequence"],
            "class": row["class"],
            "direction": row["direction"],
            "timestamp_s": float(row["timestamp_s"]),
            "crossing_coordinate": float(row["crossing_coordinate"]),
            "action": "dropped_match" if match else "kept_unmatched",
            "matched_candidate_id": match,
            "ambiguous": len(options) > 1 or bool(competitors),
            "competing_missed_event_ids": sorted(competitors),
            "eligible_candidates": options,
        })
    return kept, {
        "method": "Maximum cardinality one-to-one matching, then minimum normalized time and position error",
        "grouped_by": ["sequence", "class", "direction"],
        "time_tolerance_s": PRIMARY_TIME_TOLERANCE,
        "coordinate_tolerance_fraction_of_preview_width": SPATIAL_TOLERANCES,
        "input_missed_events": len(extras),
        "dropped_matched": len(assigned),
        "kept_unmatched": len(kept),
        "ambiguous_missed_event_ids": [entry["missed_event_id"] for entry in entries if entry["ambiguous"]],
        "entries": entries,
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--review-dir", default=str(OUT), help="Directory containing completed review CSVs")
    parser.add_argument("--provisional", action="store_true",
                        help="Use unreviewed published candidates provisionally and reconcile missed events")
    args = parser.parse_args()
    target = Path(args.output)
    review_dir = Path(args.review_dir)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite a frozen reference: {target}")
    audit_path = target.with_suffix(".audit.json")
    if args.provisional and audit_path.exists():
        raise FileExistsError(f"Refusing to overwrite the provisional audit: {audit_path}")

    sequences = {row["id"]: row for row in json.loads((OUT / "sequences.json").read_text())}
    holdout = {sid for sid, seq in sequences.items() if seq["split"] == "holdout"}
    scan = read_csv(review_dir / "full_holdout_scan.csv")
    assert {row["sequence"] for row in scan} == holdout and len(scan) == len(holdout)
    assert all(row["scan_complete"].strip().lower() == "yes" and row["reviewer"].strip()
               for row in scan), "Every holdout video needs a completed scan and reviewer name"

    windows = read_csv(review_dir / "negative_windows_for_review.csv")
    assert all(row["audit_decision"] in ("checked", "missing_found") for row in windows), \
        "Every sampled window needs an audit decision"
    assert all(row["missing_event_notes"].strip() for row in windows
               if row["audit_decision"] == "missing_found"), "Describe each missing event"

    checks = [row for row in read_csv(review_dir / "audit_queue.csv")
              if row["sequence"] in holdout]
    assert all(row["audit_decision"] in ("accept", "reject", "exclude") for row in checks), \
        "Every selected candidate needs an accept, reject, or exclude decision"
    assert all(row["audit_notes"].strip() for row in checks if row["audit_decision"] == "exclude"), \
        "Explain each exclusion in audit_notes"
    decisions = {row["event_id"]: row for row in checks}
    assert len(decisions) == len(checks), "Duplicate audit event ID"
    extras = read_csv(review_dir / "additional_events.csv")
    if any(row["audit_decision"] == "missing_found" for row in windows):
        assert extras, "Add documented missing events to additional_events.csv"

    candidates = [row for row in read_csv(OUT / "event_candidates_for_review.csv")
                  if row["sequence"] in holdout]
    candidate_ids = {row["event_id"] for row in candidates}
    assert set(decisions) <= candidate_ids
    extra_ids = [row["event_id"] for row in extras]
    assert len(extra_ids) == len(set(extra_ids)) and candidate_ids.isdisjoint(extra_ids), \
        "Missed event IDs must be unique and different from the original candidates"
    routine_checked = [row for row in checks if row["review_priority"] == "routine"]
    routine_disputed = sum(row["audit_decision"] in ("reject", "exclude") for row in routine_checked)
    routine_rate = routine_disputed / len(routine_checked) if routine_checked else 0
    unreviewed = len(candidate_ids - decisions.keys())
    if not args.provisional and routine_rate > 0.05 and unreviewed:
        raise ValueError("More than 5% of sampled routine events were rejected; review all holdout candidates before freezing")
    if args.provisional:
        extras, dedup = reconcile_missed_events(extras, candidates, decisions)
    reference = []
    for event in candidates:
        record = {**event, "review_status": "accepted", "review_notes": "",
                  "reference_origin": "published_track"}
        decision = decisions.get(event["event_id"])
        if not decision and args.provisional:
            record["reference_origin"] = "published_track_unreviewed"
        if decision:
            record["review_status"] = {"accept": "accepted", "reject": "rejected",
                                       "exclude": "excluded"}[decision["audit_decision"]]
            record["review_notes"] = decision["audit_notes"]
            if record["review_status"] == "accepted":
                for original, correction in (("timestamp_s", "corrected_timestamp_s"),
                                             ("crossing_coordinate", "corrected_crossing_coordinate"),
                                             ("direction", "corrected_direction")):
                    if decision[correction].strip():
                        record[original] = decision[correction].strip()
                        record["reference_origin"] = "review_corrected"
        reference.append(record)

    for event in extras:
        sid = event["sequence"]
        assert sid in holdout and event["review_status"] == "accepted"
        assert event["event_id"] not in candidate_ids
        seq = sequences[sid]
        reference.append({"event_id": event["event_id"], "sequence": sid,
                          "frame": round(float(event["timestamp_s"]) * seq["fps"] + 1),
                          "timestamp_s": event["timestamp_s"],
                          "crossing_coordinate": event["crossing_coordinate"],
                          "confirmation_frame": "", "crossing_gap_frames": "",
                          "transition_s": "", "review_priority": "manual_addition",
                          "track_id": "", "class": event["class"],
                          "direction": event["direction"], "line_axis": seq["line_axis"],
                          "line_value": seq["line_value"], "review_status": "accepted",
                          "review_notes": event["review_notes"], "reference_origin": "manual_addition"})

    ids = [row["event_id"] for row in reference]
    assert len(ids) == len(set(ids)), "Duplicate final event ID"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as output:
        fields = list(reference[0])
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(reference)
    counts = {"accepted": sum(row["review_status"] == "accepted" for row in reference),
              "rejected": sum(row["review_status"] == "rejected" for row in reference),
              "excluded": sum(row["review_status"] == "excluded" for row in reference),
              "manual_additions": len(extras), "reviewed_candidates": len(checks),
              "routine_sample_checked": len(routine_checked),
              "routine_sample_disputed": routine_disputed}
    if args.provisional:
        audit = {
            "evaluation_status": "provisional",
            "reference_file": target.name,
            "reference_counts": counts,
            "full_audit_threshold": 0.05,
            "routine_sample_disagreement_rate": routine_rate,
            "unreviewed_published_candidates": unreviewed,
            "missed_event_deduplication": dedup,
        }
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        counts = {**counts, "evaluation_status": "provisional", "unreviewed_published_candidates": unreviewed,
                  "dedup_report": str(audit_path), "dropped_missed_events": dedup["dropped_matched"]}
    print(json.dumps({"output": str(target), **counts}, indent=2))


if __name__ == "__main__":
    main()
