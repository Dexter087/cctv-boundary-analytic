"""Convert the human review workbook into staged CSVs for the reference builder."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "processed"
DEFAULT_WORKBOOK = ROOT / "outputs" / "01a270b3-d9d1-75c3-a5b5-c082b25cfdcb" / "Crossing_Event_Review.xlsx"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cell(value):
    return "" if value is None else str(value).strip()


def number(value, label):
    if value is None or value == "":
        return ""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not (result == result and abs(result) != float("inf")):
        raise ValueError(f"{label} must be finite")
    return f"{result:.6f}".rstrip("0").rstrip(".")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "review_work" / "imported")
    args = parser.parse_args()
    workbook = load_workbook(args.workbook, read_only=True, data_only=True)
    sequences = {r["id"]: r for r in json.loads((SOURCE / "sequences.json").read_text())}
    holdout = {sid for sid, r in sequences.items() if r["split"] == "holdout"}

    audit_fields, audit = read_csv(SOURCE / "audit_queue.csv")
    event_map = {r["event_id"]: r for r in audit if r["sequence"] in holdout}
    seen = set()
    event_ws = workbook["Event review"]
    for row in event_ws.iter_rows(min_row=6, max_row=233, min_col=2, max_col=24, values_only=True):
        (_, event_id, sequence, source_time, source_coord, _cls, _direction, _axis, _line,
         _priority, _flags, _visibility, _gap, _panel, decision, corrected_time,
         corrected_coord, corrected_direction, reviewer, notes,
         second_reviewer, second_decision, resolution) = row
        event_id = cell(event_id)
        if event_id not in event_map or event_id in seen:
            raise ValueError(f"Unknown or duplicate event ID: {event_id}")
        seen.add(event_id)
        source_row = event_map[event_id]
        if cell(sequence) != source_row["sequence"] or abs(float(source_time)-float(source_row["timestamp_s"])) > 0.001 or abs(float(source_coord)-float(source_row["crossing_coordinate"])) > 0.001:
            raise ValueError(f"Source data changed for {event_id}; restore the original event row")
        decision, reviewer, notes = map(cell, (decision, reviewer, notes))
        if decision not in ("", "accept", "reject", "exclude"):
            raise ValueError(f"Invalid decision for {event_id}: {decision}")
        if source_row["audit_decision"] and decision != source_row["audit_decision"]:
            raise ValueError(f"Pre-excluded event {event_id} must retain its source decision")
        if decision and not source_row["audit_decision"] and not reviewer:
            raise ValueError(f"Enter reviewer name for {event_id}")
        if decision == "exclude" and not notes:
            raise ValueError(f"Explain exclusion for {event_id}")
        second_reviewer, second_decision, resolution = map(cell, (second_reviewer, second_decision, resolution))
        if second_decision and (second_decision not in ("accept", "reject", "exclude") or not second_reviewer):
            raise ValueError(f"Enter a valid second decision and reviewer for {event_id}")
        if second_decision and second_reviewer == reviewer:
            raise ValueError(f"Second reviewer must differ from first reviewer for {event_id}")
        if second_decision and second_decision != decision and not resolution:
            raise ValueError(f"Resolve the two decisions for {event_id} in Resolution notes")
        if decision != "accept" and any(cell(x) for x in (corrected_time, corrected_coord, corrected_direction)):
            raise ValueError(f"Corrections are only valid for accepted event {event_id}")
        direction = cell(corrected_direction)
        if direction and direction not in ("-1 to 1", "1 to -1"):
            raise ValueError(f"Invalid corrected direction for {event_id}")
        audit_note = notes
        if second_decision:
            suffix = f"Second review by {second_reviewer}: {second_decision}."
            if resolution:
                suffix += f" Resolution: {resolution}"
            audit_note = (audit_note + " " + suffix).strip()
        source_row.update(audit_decision=decision,
                          corrected_timestamp_s=number(corrected_time, f"{event_id} corrected time"),
                          corrected_crossing_coordinate=number(corrected_coord, f"{event_id} corrected coordinate"),
                          corrected_direction=direction, audit_notes=audit_note)
    if seen != set(event_map):
        raise ValueError("Event review does not contain every holdout candidate")

    window_fields, windows = read_csv(SOURCE / "negative_windows_for_review.csv")
    window_map = {(r["sequence"], float(r["start_s"]), float(r["end_s"])): r for r in windows}
    seen_windows = set()
    for row in workbook["Window check"].iter_rows(min_row=6, max_row=15, min_col=2, max_col=9, values_only=True):
        _, sid, start, end, _video, decision, reviewer, notes = row
        key = (cell(sid), float(start), float(end))
        if key not in window_map or key in seen_windows:
            raise ValueError(f"Unknown or duplicate sampled window {key}")
        seen_windows.add(key)
        decision, reviewer, notes = map(cell, (decision, reviewer, notes))
        if decision not in ("", "checked", "missing_found"):
            raise ValueError(f"Invalid window decision for {key}")
        if decision and not reviewer:
            raise ValueError(f"Enter reviewer name for window {key}")
        if decision == "missing_found" and not notes:
            raise ValueError(f"Describe the missing crossing in window {key}")
        window_map[key].update(audit_decision=decision, missing_event_notes=notes)
    if seen_windows != set(window_map):
        raise ValueError("The workbook is missing a sampled window")

    scan_fields, scans = read_csv(SOURCE / "full_holdout_scan.csv")
    scan_map = {r["sequence"]: r for r in scans}
    seen_scans = set()
    for row in workbook["Video scan"].iter_rows(min_row=6, max_row=14, min_col=2, max_col=10, values_only=True):
        _, sid, _axis, _line, _deadband, _video, complete, reviewer, notes = row
        sid = cell(sid)
        if sid not in scan_map or sid in seen_scans:
            raise ValueError(f"Unknown or duplicate video scan {sid}")
        seen_scans.add(sid)
        complete, reviewer, notes = map(cell, (complete, reviewer, notes))
        if complete not in ("", "yes", "no"):
            raise ValueError(f"Invalid scan status for {sid}")
        if complete == "yes" and not reviewer:
            raise ValueError(f"Enter reviewer name for video scan {sid}")
        scan_map[sid].update(scan_complete=complete, reviewer=reviewer, scan_notes=notes)
    if seen_scans != holdout:
        raise ValueError("The workbook is missing a holdout video")

    extra_fields, _ = read_csv(SOURCE / "additional_events.csv")
    extras = []
    extra_ids = set(event_map)
    missed_ws = workbook["Missed events"]
    # Read to the end of the sheet even when its saved used range is stale.
    missed_ws.reset_dimensions()
    missed_rows = missed_ws.iter_rows(min_row=6, min_col=2, max_col=9, values_only=True)
    for row_number, row in enumerate(missed_rows, start=6):
        event_id, sid, timestamp, coordinate, cls, direction, reviewer, notes = map(cell, row)
        if not any((event_id, sid, timestamp, coordinate, cls, direction, reviewer, notes)):
            continue
        if not all((event_id, sid, timestamp, coordinate, cls, direction, reviewer, notes)):
            raise ValueError(f"Complete every field for missed event on worksheet row {row_number}")
        if event_id in extra_ids:
            raise ValueError(f"Duplicate new event ID {event_id}")
        extra_ids.add(event_id)
        if sid not in holdout:
            raise ValueError(f"Missed event {event_id} must be in a holdout sequence")
        expected_class = "person" if sid.startswith("MOT") else "vehicle"
        if cls != expected_class or direction not in ("-1 to 1", "1 to -1"):
            raise ValueError(f"Invalid class or direction for missed event {event_id}")
        extras.append({"event_id": event_id, "sequence": sid,
                       "timestamp_s": number(timestamp, f"{event_id} time"),
                       "crossing_coordinate": number(coordinate, f"{event_id} coordinate"),
                       "class": cls, "direction": direction,
                       "review_status": "accepted", "review_notes": f"Reviewer {reviewer}: {notes}"})

    out = args.output_dir
    write_csv(out / "audit_queue.csv", audit_fields, audit)
    write_csv(out / "negative_windows_for_review.csv", window_fields, windows)
    write_csv(out / "full_holdout_scan.csv", scan_fields, scans)
    write_csv(out / "additional_events.csv", extra_fields, extras)
    pending = Counter(r["sequence"] for r in audit if r["sequence"] in holdout and not r["audit_decision"])
    print(json.dumps({"output_dir": str(out), "pending_holdout_decisions": sum(pending.values()),
                      "pending_by_sequence": dict(pending),
                      "pending_windows": sum(not r["audit_decision"] for r in windows),
                      "pending_video_scans": sum(r["scan_complete"] != "yes" for r in scans),
                      "missed_events_entered": len(extras)}, indent=2))


if __name__ == "__main__":
    main()
