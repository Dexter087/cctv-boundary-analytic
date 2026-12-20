"""Check review assets and selected alert outputs before human event auditing."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import cv2
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
RUN = ROOT / "runs" / "hybrid_conservative_buffer30"
BOOK = ROOT / "outputs" / "01a270b3-d9d1-75c3-a5b5-c082b25cfdcb" / "Crossing_Event_Review.xlsx"


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def check(condition, message, errors):
    if not condition:
        errors.append(message)


def main():
    errors = []
    sequences = {item["id"]: item for item in json.loads((PROCESSED / "sequences.json").read_text())}
    holdout = {sid for sid, item in sequences.items() if item["split"] == "holdout"}
    frames = defaultdict(list)
    for row in rows(PROCESSED / "frames.csv"):
        if row["sequence"] in holdout:
            frames[row["sequence"]].append(row)
    check(set(frames) == holdout, "Frame manifest does not cover nine holdout videos", errors)

    queue = [row for row in rows(PROCESSED / "audit_queue.csv") if row["sequence"] in holdout]
    panel_index = {row["event_id"]: row for row in rows(ROOT / "review_packet" / "index.csv")}
    check(len(queue) == len({row["event_id"] for row in queue}), "Duplicate holdout event ID", errors)
    panels_checked = 0
    for row in queue:
        indexed = panel_index.get(row["event_id"])
        if indexed is None:
            errors.append(f"Missing panel index for {row['event_id']}")
            continue
        image = cv2.imread(str(ROOT / "review_packet" / indexed["image"]))
        if image is None or image.shape[:2] != (270, 1440):
            errors.append(f"Missing or malformed panel for {row['event_id']}")
        else:
            panels_checked += 1

    video_info = {}
    for sid in sorted(holdout):
        path = ROOT / "review_videos" / f"{sid}-boundary-review.mp4"
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            errors.append(f"Cannot open review video {sid}")
            continue
        count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        first_ok, _ = capture.read()
        capture.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
        last_ok, _ = capture.read()
        capture.release()
        expected = len(frames[sid])
        check(count == expected and first_ok and last_ok, f"Review video frame coverage failed for {sid}", errors)
        check(abs(fps - sequences[sid]["fps"]) < 0.01, f"Review video FPS differs for {sid}", errors)
        video_info[sid] = {"frames": count, "fps": round(fps, 3)}

    windows = rows(PROCESSED / "negative_windows_for_review.csv")
    check(len(windows) == 10 and all(row["sequence"] in holdout for row in windows),
          "Sampled window list is incomplete", errors)
    for row in windows:
        duration = len(frames[row["sequence"]]) / sequences[row["sequence"]]["fps"]
        check(0 <= float(row["start_s"]) < float(row["end_s"]) <= duration + 0.01,
              f"Window outside video bounds: {row['sequence']}", errors)

    manifest = rows(RUN / "run_manifest_holdout.csv")
    check(len(manifest) == 9 and {row["sequence"] for row in manifest} == holdout,
          "Selected run manifest must list nine unique holdout sequences", errors)
    for row in manifest:
        sid = row["sequence"]
        check(int(row["frames_processed"]) == len(frames[sid])
              and float(row["elapsed_processing_s"]) > 0,
              f"Selected run is incomplete for {sid}", errors)

    alert_counts = {}
    for method in ("baseline", "tracked"):
        full = rows(RUN / f"{method}_alerts.csv")
        selected = rows(RUN / f"{method}_alerts_holdout.csv")
        expected = [row for row in full if row["sequence"] in holdout and
                    row["class"] == ("person" if row["sequence"].startswith("MOT") else "vehicle")]
        check(selected == expected, f"{method} holdout export differs from full run", errors)
        for index, row in enumerate(selected, start=2):
            sid = row["sequence"]
            if sid not in holdout:
                errors.append(f"{method} row {index} has unknown sequence")
                continue
            duration = len(frames[sid]) / sequences[sid]["fps"]
            extent = (int(frames[sid][0]["height"]) if sequences[sid]["line_axis"] == "x"
                      else int(frames[sid][0]["width"]))
            try:
                crossing = float(row["crossing_timestamp_s"])
                alert = float(row["alert_timestamp_s"])
                coordinate = float(row["crossing_coordinate"])
                confidence = float(row["confidence"])
            except (ValueError, KeyError):
                errors.append(f"{method} row {index} has a missing or invalid number")
                continue
            check(all(math.isfinite(v) for v in (crossing, alert, coordinate, confidence))
                  and 0 <= crossing <= alert + 0.001 <= duration + 0.01
                  and 0 <= coordinate <= extent and 0 <= confidence <= 1,
                  f"{method} row {index} is outside time, position, or confidence bounds", errors)
            check(row["direction"] in ("-1 to 1", "1 to -1") and
                  row["class"] == ("person" if sid.startswith("MOT") else "vehicle"),
                  f"{method} row {index} has invalid class or direction", errors)
        alert_counts[method] = {"total": len(selected),
                                "by_sequence": dict(Counter(row["sequence"] for row in selected))}

    workbook = load_workbook(BOOK, read_only=True, data_only=True)
    event_ids = [row[0] for row in workbook["Event review"].iter_rows(
        min_row=6, max_row=233, min_col=3, max_col=3, values_only=True)]
    check(len(event_ids) == len(queue) and set(event_ids) == {row["event_id"] for row in queue},
          "Review workbook event IDs differ from holdout queue", errors)
    book_windows = {(row[0], float(row[1]), float(row[2])) for row in
                    workbook["Window check"].iter_rows(min_row=6, max_row=15,
                                                       min_col=3, max_col=5, values_only=True)}
    source_windows = {(row["sequence"], float(row["start_s"]), float(row["end_s"]))
                      for row in windows}
    book_scans = [row[0] for row in workbook["Video scan"].iter_rows(
        min_row=6, max_row=14, min_col=3, max_col=3, values_only=True)]
    check(book_windows == source_windows and len(book_scans) == len(holdout)
          and set(book_scans) == holdout,
          "Review workbook window or video rows differ from source", errors)

    report = {"role": "automated preflight only; human event decisions remain required",
              "holdout_sequences": len(holdout), "review_panels_decoded": panels_checked,
              "pending_candidate_decisions": sum(not row["audit_decision"] for row in queue),
              "sampled_windows": len(windows), "review_videos": video_info,
              "selected_alerts": alert_counts, "errors": errors}
    target = RUN / "preflight_report.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "review_videos"}, indent=2))
    if errors:
        raise SystemExit(f"Preflight found {len(errors)} issue(s); see {target}")


if __name__ == "__main__":
    main()
