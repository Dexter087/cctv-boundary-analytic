# Group 4 event evaluation protocol — frozen before model scoring

## Scope and split

The task is to alert when a **person** or **vehicle** crosses a virtual line in CCTV-style video. The public street, station, and stadium scenes are proxies; they do not measure actual border deployment performance. MOT17-02 and UA-DETRAC MVI_41063 are development footage. The other nine complete sequences are holdout footage. Do not choose thresholds, line positions, or alert rules using holdout results.

The primary comparison is a frame-based line or zone baseline versus a track-confirmed crossing method, using identical media and boundaries. Report people and vehicles separately; show each sequence's result and then a pooled result within each class. The MOT20 crowd sequences are challenging cases and must also be identifiable separately in the report.

## Event reference

`data/processed/event_candidates_for_review.csv` is generated from published object tracks. It is **not yet a final event reference**. A crossing is confirmed when the tracked footpoint moves beyond the deadband on the opposite side of the line. The event time and position are interpolated at the physical line, rather than taken from the later confirmation frame. The file includes track ID, direction, crossing coordinate along the line, annotation gap, published pedestrian visibility where available, and review flags.

Before scoring, review the selected **holdout** candidates in `audit_queue.csv`, plus the ten sampled holdout windows in `negative_windows_for_review.csv`. The queue has 234 blank decisions in total, but 23 belong to development footage and are not required by the final holdout reference builder; **211 holdout decisions remain**. Nineteen candidates below 1% published visibility are already marked `exclude` with a reason. The event panels are in `review_packet/`. Priority panels show the full transition from the last confirmed side through the estimated line crossing to opposite-side confirmation. Watch all nine videos in `review_videos/` (10.72 minutes total) to catch events missing from the published tracks, then mark `full_holdout_scan.csv`. Record rejected, corrected, excluded, and added events; retain the original candidate ID and review notes. An excluded candidate cannot be judged from the footage, such as one hidden by a pillar; a rejected candidate is a visible false crossing. The reference builder accepts unreviewed routine candidates from the published tracks only after these checks. If more than 5% of sampled routine candidates are rejected or excluded, it requires all holdout candidates to be reviewed. Freeze a versioned event CSV and never overwrite it during model tuning. If this audit is incomplete, report any computed scores as **provisional**.

## Alert matching

Each method must write one row per alert with `sequence`, `class`, `direction`, `crossing_timestamp_s`, `crossing_coordinate`, and `alert_timestamp_s`. `crossing_coordinate` is the y coordinate of the footpoint for a vertical line and the x coordinate for a horizontal line. The last field records when the system actually emitted the alert; it is used to measure latency. The ground-truth and predicted track IDs need not agree.

Within each sequence, class, and direction, use a one-to-one assignment that maximizes the number of matched pairs, then minimizes their total absolute time and position difference. A primary match requires a crossing-time difference of at most **0.5 seconds** and a crossing-coordinate difference of at most **4% of the preview width for people** or **8% for vehicles**. These tolerances are fixed before viewing holdout predictions. Report sensitivity at 0.25 and 1.0 seconds without changing the primary rule. Match accepted events first; then match otherwise unmatched alerts to excluded reference events and remove those alerts from the false-positive count. Count these exclusions separately. Alerts inside a UA-DETRAC ignored region that intersects the monitored line should also be excluded from both methods and counted separately.

## Metrics and uncertainty

- Event precision = matched alerts / all eligible alerts; event recall = matched reference events / all accepted reference events. Report TP, FP, and FN counts and F1 alongside percentages.
- Give 95% Wilson intervals for precision and recall. They describe counting uncertainty, not uncertainty about new camera sites; per-sequence results are essential.
- Report the **raw false-alert count**, exact holdout exposure in minutes, and false alerts per hour. Give an exact Poisson 95% interval for the hourly rate, with the assumption of a constant rate stated. The 10.72-minute holdout cannot estimate a long-term rate tightly, even if it records zero false alerts.
- Report median and 95th-percentile alert latency for matched events. Report processing frames per second and hardware/runtime used. Distinguish offline throughput from real-time latency.
- Show representative false positives, misses, crowded-scene failures, low-light failures, and any ignored-region exclusions.

Do not report an accuracy number until the audit is complete and both methods have run on the frozen holdout. A numerically high score is not a substitute for inspecting failure cases and confidence intervals.

## Reproducible scoring command

For team review, use `outputs/01a270b3-d9d1-75c3-a5b5-c082b25cfdcb/Crossing_Event_Review.xlsx`
and the accompanying Word guide. The workbook assigns separate sequence groups,
records first and second decisions, and has tabs for the ten sampled windows,
nine full video scans, and missed events. After entering the decisions, run
`import_review_workbook.py`. It validates the workbook and writes staged CSVs
under `review_work/imported` without modifying the original review queues:

```powershell
.venv\Scripts\python.exe import_review_workbook.py
.venv\Scripts\python.exe build_reviewed_reference.py --review-dir review_work\imported --output data\processed\reviewed_events_v1.csv
```

The existing direct-CSV workflow below remains available when reviewers are
working in those files instead of the workbook.

For each still-blank `audit_queue.csv` row, enter `accept`, `reject`, or `exclude` in `audit_decision`; explain new exclusions in `audit_notes`. Rows below 1% published visibility already carry an exclusion decision and reason. Optional corrected time, coordinate, and direction have separate columns. Mark sampled windows `checked` or `missing_found`, set every full-video `scan_complete` to `yes` with a reviewer name, and add missed crossings to `additional_events.csv`. Then build the frozen reference:

```powershell
.venv\Scripts\python.exe build_reviewed_reference.py --output data\processed\reviewed_events_v1.csv
```

Create a prediction CSV with the fields specified above, and a run manifest CSV with `sequence,frames_processed,elapsed_processing_s` for all nine holdout sequences, even those with zero alerts. Then run:

```powershell
.venv\Scripts\python.exe evaluate_events.py --reference data\processed\reviewed_events_v1.csv --predictions method_alerts.csv --run-manifest method_run_manifest.csv --output method_report.json
```

The scorer checks complete holdout coverage, pending labels, unique reference IDs, event bounds, class and direction, and ignored regions. `test_build_reviewed_reference.py` and `test_evaluate_events.py` verify the gates with temporary synthetic data. No final reviewed project performance score exists yet.
