# Group 4 data preparation — 16 November 2026

## What is ready

The eleven selected sequences are available locally and indexed in `data/processed/`.

| Sequence | Role | Frames | Objects | Boundary for candidate events |
| --- | --- | ---: | --- | --- |
| MOT17-02 | Development | 600 | People | Vertical midpoint |
| MOT17-04 | Holdout | 1,050 | People | Horizontal midpoint |
| MOT20-02 | Holdout | 2,782 | People, crowded indoor station | Horizontal midpoint |
| MOT20-03 | Holdout | 2,405 | People, crowded stadium exit at night | Horizontal line at y=220 |
| MVI_41063 | Development | 1,505 | Vehicles, sunny | Vertical midpoint |
| MVI_40752 | Holdout | 2,025 | Vehicles, night | Vertical midpoint |
| MVI_63521 | Holdout | 2,055 | Vehicles, rainy | Horizontal midpoint |
| MVI_40243 | Holdout | 1,265 | Vehicles, cloudy highway | Horizontal midpoint |
| MVI_40181 | Holdout | 1,700 | Vehicles, cloudy urban road | Vertical midpoint |
| MVI_40981 | Holdout | 1,995 | Vehicles, night | Horizontal midpoint |
| MVI_63525 | Holdout | 985 | Vehicles, rainy | Horizontal midpoint |

Total: **18,367 frames** (12.06 minutes) and **608,017 valid object boxes**. Development contains 80.20 seconds; holdout contains 643.48 seconds (10.72 minutes). The 11,530 UA-DETRAC images were extracted from selected byte ranges of the public archive; the full 5.6 GB mirror was not downloaded. All extracted ZIP members passed size and CRC checks. Frame counts are complete, frame numbering is contiguous, and sampled boxes visually align with images.

## Chosen preprocessing method

1. Preserve the downloaded videos, images, and original labels unchanged.
2. Use video decoding for MOT17 and ordered image paths for UA-DETRAC. Avoid extracting duplicate MOT17 frames for now.
3. Convert both annotation formats to `data/processed/annotations.csv` with one row per object per frame, including the track ID and a common `person` or `vehicle` class. Keep UA-DETRAC's vehicle subtype and truncation ratio, and MOT's published pedestrian visibility value, in separate columns.
4. Use coordinates in each preview or extracted image. MOT17 and MOT20-02 preview boxes are scaled by 0.5 from their original 1920×1080 labels. MOT20-03 uses 586/1173 horizontally and 0.5 vertically. UA-DETRAC boxes need no scale change. Boxes extending beyond a frame are clipped to the visible image; the counts are in `quality_report.json`.
5. Keep each video wholly in development or holdout. No random frame split.
6. Define a separate virtual boundary for each camera before model development. Derive `event_candidates_for_review.csv` from published tracks. Crossing times are interpolated at the line, while the deadband confirms the direction. All **1,394 candidate events** are marked `pending`. The audit flags **111** for priority review: 44 long transitions and 82 pedestrian crossings below 20% visibility, with 15 overlapping. Nineteen are below 1% visibility. These are not final ground-truth event labels.

## Files and purpose

- `data/processed/frames.csv`: frame index, source path, timestamp, dimensions, frame rate, condition, and split.
- `data/processed/annotations.csv`: normalized visible boxes with object class and track ID.
- `data/processed/sequences.json`: split and boundary configuration.
- `data/processed/ignored_regions.json`: UA-DETRAC regions excluded by its annotation protocol.
- `data/processed/event_candidates_for_review.csv`: crossings to inspect before evaluation.
- `data/processed/quality_report.json`: counts, scaling, and box checks.
- `data/processed/validation_report.json`: integrity checks; all passed on 16 November 2026.
- `data/processed/audit_queue.csv`: 111 priority events plus a deterministic 10% per-sequence sample of routine events (253 checks total). The 19 events with published visibility below 1% are marked `exclude` with a recorded reason; 234 decisions remain for visual review.
- `data/processed/negative_windows_for_review.csv`: ten 10-second holdout windows to inspect for crossings absent from the track-derived list.
- `data/processed/full_holdout_scan.csv`: one completion record per holdout video; `additional_events.csv` holds any missed crossings found during the scan.
- `review_packet/`: 253 image panels with the target box in red and boundary in yellow. Priority panels show the start, line crossing, and confirmation frames; `index.csv` records the event-to-image mapping.
- `review_videos/`: nine complete holdout videos with the yellow boundary, frame/time overlay, and magenta UA-DETRAC ignored-region outlines. Encoded frame counts were checked against the manifests.
- `preprocess.py`: reproducible conversion script. Run it from any location with the project virtual environment's Python.
- `validate_preprocessing.py`, `build_audit_queue.py`, `verify_new_sequences.py`, `render_review_packet.py`: reproducible checks and review preparation.
- `EVALUATION_PROTOCOL.md`, `build_reviewed_reference.py`, `evaluate_events.py`: frozen review/scoring rules, a reference builder that requires review completion, and an evaluator that refuses pending reference labels or incomplete holdout runs. The test scripts use temporary synthetic labels and alerts; they do not produce project performance results.
- `requirements.txt`: local preprocessing and scoring dependencies.

## Processing decisions for the model stage

- Start with native frame rate: 30 fps for MOT17, 25 fps for MOT20 and UA-DETRAC. Downsampling may skip crossings and change tracking behavior.
- Let the detector resize and pad frames at input time. Do not permanently stretch, crop, brighten, or denoise the evaluation footage.
- Apply any image augmentation only if fine-tuning becomes necessary, and only to development data.
- Evaluate people and vehicles separately. Combined averages can hide a poor result in one group.

## Next step

Review the audit queue and watch the entire 10.72-minute holdout with boundary overlays to find missing events. Resolve flagged events, document any corrections, and freeze the reference before scoring a model. Then implement the frame-level baseline. Report false-alert counts and their exposure time alongside an hourly rate and uncertainty interval; 10.72 minutes still cannot establish a precise long-term false-alert rate.
