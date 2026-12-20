# CCTV Boundary Analytics

This repository contains a course prototype for the assigned topic, **AI-based video analytics for border surveillance using existing CCTV infrastructure**. It detects people and vehicles in public benchmark footage and emits alerts when a detected object's bottom-center point crosses a configured line. The footage is a proxy for testing code; it does not establish performance at a real border.

## What is implemented

- A normalized frame and annotation manifest for 11 full sequences from MOT17, MOT20, and UA-DETRAC.
- Nine holdout sequences, with camera-specific boundaries fixed before model evaluation.
- A pretrained YOLO11n detector for ordinary scenes and vehicles, plus a conservatively fine-tuned YOLO11s person detector at 960 pixels for crowded MOT20 scenes. Two crossing rules consume the same model output: adjacent-frame pairing and persistent ByteTrack IDs with a deadband.
- Per-alert CSVs, run manifests, a one-to-one event scorer, boundary-review videos, and short alert demo clips.
- A review workflow for 1,394 track-derived candidate crossings. Candidate events are **not** automatically verified ground truth.

## Recorded results

The selected detector and alert rules have been evaluated on nine complete
holdout sequences. These are **provisional event results** at the primary
0.5-second matching tolerance:

| Class | Method | Precision | Recall | F1 | False alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| Person | Frame baseline | 27.6% | 90.2% | 42.2% | 1,306 |
| Person | ByteTrack confirmation | 84.3% | 73.1% | 78.3% | 75 |
| Vehicle | Frame baseline | 96.3% | 81.8% | 88.4% | 21 |
| Vehicle | ByteTrack confirmation | 98.9% | 83.6% | 90.6% | 6 |

The routine review disputed 13 of 121 candidates (10.7%), exceeding the 5%
threshold for a full review. The provisional reference includes 998 individually
unaudited published candidates and 12 ambiguous assignments in the missed-event
reconciliation. The [evaluation writeup](exports/Group4_Provisional_Evaluation_20261217/PROVISIONAL_EVALUATION.md)
and machine-readable [baseline](exports/Group4_Provisional_Evaluation_20261217/frame_baseline_provisional.json)
and [ByteTrack](exports/Group4_Provisional_Evaluation_20261217/bytetrack_provisional.json)
reports explain the results and their limits.

The Git repository contains the project source, tracker settings, selected
experiment code and results, and the selected model's recorded alert exports.
Original benchmark footage, dataset archives, trained checkpoints, private
human review workbooks, and generated review/video artifacts are kept locally.
The training and preprocessing scripts are included to recreate the model and
dataset using the inputs below.

## Setup

Use Python 3.13 on Windows with an NVIDIA GPU for the recorded run. Install a CUDA-enabled PyTorch build first, following the [official PyTorch selector](https://pytorch.org/get-started/locally/) for your GPU and driver. For the recorded RTX 5060 Laptop GPU run:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ultralytics downloads the pretrained YOLO11 weights on first use. For training,
the expected files are `yolo11n.pt` and `yolo11s.pt`. Keep these and all benchmark
data locally.

### Prepare benchmark data

1. From [MOT17](https://motchallenge.net/data/MOT17/), obtain the label archive
   `MOT17Labels.zip` and the official sequence previews for MOT17-02 and MOT17-04
   (save as `MOT17-02-preview.mp4` and `MOT17-04-preview.mp4` at the project root).
2. Run `.venv\Scripts\python.exe download_mot20.py` to obtain the MOT20-02
   and MOT20-03 previews and `MOT20Labels.zip`. Obtain the MOT20-01 preview
   separately from [MOT20](https://motchallenge.net/data/MOT20/) and place
   `MOT20-01-preview.mp4` at the project root for detector training. The MOT20-05
   preview is needed for the optional crowd development experiments.
3. Obtain `DETRAC-Train-Annotations-XML.zip` from the
   [UA-DETRAC author page](https://sites.google.com/view/daweidu/projects/ua-detrac)
   and place it at the project root. Fetch the selected frame folders under
   `data/ua_detrac` with `.venv\Scripts\python.exe download_selected_detrac.py`.
   If the mirror is unavailable, obtain the same sequences from the original source.
4. Build and validate the manifests and the candidate audit queue:

```cmd
.venv\Scripts\python.exe preprocess.py
.venv\Scripts\python.exe validate_preprocessing.py
.venv\Scripts\python.exe build_audit_queue.py
```

See [dataset selection](DATASET_SELECTION.md) and [preprocessing](PREPROCESSING.md)
for exact sequence IDs, split, resolutions, and original source details.

## Run

```powershell
.venv\Scripts\python.exe validate_preprocessing.py
.venv\Scripts\python.exe run_alert_prototype.py --output runs\reproduction_yolo11n
.venv\Scripts\python.exe export_holdout_outputs.py --run runs\reproduction_yolo11n
.venv\Scripts\python.exe render_alert_demo.py --run runs\reproduction_yolo11n
```

For the selected crowded-person configuration, first reproduce the checkpoint
in the training section below or obtain the saved checkpoint through the team.
Then run:

```powershell
.venv\Scripts\python.exe run_alert_prototype.py --crowd-model runs\person_detector\conservative\weights\best.pt --crowd-image-size 960 --crowd-max-track-gap 60 --output runs\reproduction_hybrid
.venv\Scripts\python.exe export_holdout_outputs.py --run runs\reproduction_hybrid
```

The recorded selected run in `runs\hybrid_conservative_buffer30` combines the original YOLO11n outputs on noncrowded sequences with the fine-tuned detector on MOT20-02 and MOT20-03. `merge_model_runs.py` records that composition. Against **unreviewed** published-track crossing candidates, pedestrian precision is 86.1%, recall 74.4%, and F1 79.9% (416 matched, 67 unmatched alerts, 143 missed candidates). The previous pretrained YOLO11s crowd run had 82.4% precision, 30.9% recall, and 45.0% F1. Vehicle outputs were unchanged. These are diagnostic figures, not final accuracy; the event reference requires human review, and these scenes have been used during model development.

## Person-detector training and identity checks

`prepare_person_training.py` converts aligned person boxes from MOT17-02 and MOT20-01 into YOLO labels: 300 training frames and 115 later-frame validation samples. `train_person_detector.py` runs four low-learning-rate epochs with part of the backbone frozen. The additional MOT20-05 sample contains 133 evenly spaced frames and was never used for training. It was used to select the fine-tuning recipe, so it is validation rather than a final test. To reproduce the checks with the local benchmark media and labels:

```powershell
.venv\Scripts\python.exe prepare_person_training.py
.venv\Scripts\python.exe train_person_detector.py
```

The [official MOT20-05 preview](https://motchallenge.net/sequenceVideos/MOT20-05-raw.mp4) is saved locally as `MOT20-05-preview.mp4`. On MOT20-05, pretrained YOLO11s reached 0.400 mAP50; a 12-epoch fine-tune overfit and fell to 0.157; the selected four-epoch model reached 0.681. The detailed values are in `runs\person_detector\external_comparison.json`. The scripts and sampled data used for this earlier comparison are in `archive\experimental_code` and `archive\experimental_data`.

An additional detector experiment trained on MOT17-05 and
validated on MOT17-09, with MOT17-11 reserved as an untouched detector test.
It improved box localization on those scenes but reduced provisional crossing
F1 on crowded MOT20-05 from 0.851 to 0.804. The selected detector remains the
default. Its comparisons are described in
[IDENTITY_CONTINUITY_FINDINGS.md](IDENTITY_CONTINUITY_FINDINGS.md). Candidate
weights remain local and can be recreated with the archived training scripts.

The archived `evaluate_tracking.py` matched detections to published MOT20 tracks by IoU. On the first 250 MOT20-05 frames, the selected detector with standard ByteTrack matched 28,216 of 49,254 person boxes and recorded 225 ID switches within 30 frames. A 60-frame tracker buffer had 249 switches; BoT-SORT with appearance matching had 684. The standard buffer also produced a slightly better diagnostic crossing F1 than 60 on the longer crowd scenes. More people are tracked, but identity switches in heavy occlusion remain a limitation.

The additional tracker and short-gap recovery experiments are in [IDENTITY_CONTINUITY_FINDINGS.md](IDENTITY_CONTINUITY_FINDINGS.md). A strict identity stitcher is available with `--stitch-ids` in `demo_video.py` or `--crowd-stitch-ids` in `run_alert_prototype.py`; both are **off by default**. It writes a stitch log for inspection. A looser setting produced incorrect identity joins in crowded footage, so the selected run keeps standard ByteTrack.

The optional TrackEval metric script and its dependency list are stored in
`archive\experimental_code`. See `archive\README.md` to restore that experiment.

The output gives TrackEval HOTA and IDF1 on raw published person boxes. It is a
development subset, not an official MOTChallenge score. The optional
`--crossing-interpolation adjacent` mode in the runner and demo uses the last
observed line-straddling pair to estimate crossing time. Its development
results were mixed, so the selected run keeps the default `stable` mode.

The original preprocessing aligned annotation coordinates to preview frames, kept track IDs, and fixed data splits and boundaries. That enabled both fine-tuning and measurable event/tracking comparisons. It did not denoise or otherwise change the video pixels used by inference.

The full run writes `baseline_alerts.csv`, `tracked_alerts.csv`, `run_manifest.csv`, and `run_config.json`. Use `--sequences MOT17-02 --max-frames 100 --output runs\smoke` for a smoke check; this is incomplete and cannot be scored as a holdout run. The detector uses COCO person, car, motorcycle, bus, and truck classes. The adjacent-frame rule uses only the previous frame; the track rule requires confirmed sides beyond the configured deadband. Both use the same detection and tracking output boxes, but the adjacent-frame rule ignores IDs.

For a visible working-model demo, run the same model on a video or image folder. It draws predicted boxes, track IDs, the virtual line, and crossing alerts into an MP4 while saving both alert CSVs:

```powershell
.venv\Scripts\python.exe demo_video.py --source MOT17-04-preview.mp4 --output runs\demo_person --label MOT17-04 --line-axis y --line-value 270 --class person
.venv\Scripts\python.exe demo_video.py --source data\ua_detrac\MVI_41063 --output runs\demo_vehicle --label MVI_41063 --line-axis x --line-value 480 --class vehicle --fps 25 --max-frames 500
.venv\Scripts\python.exe demo_video.py --source MOT20-05-preview.mp4 --output runs\demo_final_crowd --label MOT20-05 --line-axis y --line-value 400 --class person --model runs\person_detector\conservative\weights\best.pt --image-size 960 --max-track-gap 60 --max-frames 250
```

The command also accepts a camera index or RTSP URL as `--source`; supply `--fps` if the capture source does not report one. Choose a line position inside the frame. Outputs go in the selected `--output` directory.

## Evaluation and human review

The completed team review includes 211 candidate decisions, 17 preserved
pre-filled exclusions, ten sampled windows, nine full video scans, and 113
logged missed events. The workbook importer handles all nonempty missed-event
rows. One-to-one reconciliation matched and removed 62 of these, keeping 51
additions. The provisional reference and completed review workbook are team
artifacts held separately.

After preparing the benchmark, place the completed workbook locally at
`review_work/Crossing_Event_Review.xlsx` and use a new reproduction directory.
The tracked alert exports and run manifest are sufficient for rescoring, so
this does not require rerunning GPU inference:

```cmd
.venv\Scripts\python.exe import_review_workbook.py --workbook review_work\Crossing_Event_Review.xlsx --output-dir review_work\reproduction\imported
.venv\Scripts\python.exe build_reviewed_reference.py --review-dir review_work\reproduction\imported --output review_work\reproduction\provisional_reference.csv --provisional
.venv\Scripts\python.exe evaluate_events.py --reference review_work\reproduction\provisional_reference.csv --predictions runs\hybrid_conservative_buffer30\baseline_alerts_holdout.csv --run-manifest runs\hybrid_conservative_buffer30\run_manifest_holdout.csv --output review_work\reproduction\baseline_provisional.json --provisional
.venv\Scripts\python.exe evaluate_events.py --reference review_work\reproduction\provisional_reference.csv --predictions runs\hybrid_conservative_buffer30\tracked_alerts_holdout.csv --run-manifest runs\hybrid_conservative_buffer30\run_manifest_holdout.csv --output review_work\reproduction\tracked_provisional.json --provisional
```

The final reference builder enforces the audit threshold. Final scores require
completion of the expanded 998-candidate audit. See [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md)
for matching tolerances, excluded events, metrics, and the final scoring gate.
The rendering scripts generate panel and video evidence locally for the
[review tool](review_tool/README.md), a local web page for checking candidates,
sampled windows and full videos and for filling in the workbook. The 211
candidate decisions were recorded with it.
Human review labels must be supplied by reviewers.

## Tests

Run the alert and identity checks after installing project dependencies:

```cmd
.venv\Scripts\python.exe test_alert_logic.py
.venv\Scripts\python.exe test_identity_stitching.py
```

After preparing the listed dataset, also run:

```cmd
.venv\Scripts\python.exe test_build_reviewed_reference.py
.venv\Scripts\python.exe test_evaluate_events.py
```

The latter two tests use temporary synthetic decisions and matching examples
with the local frame and candidate manifests. They verify code behavior, not
model accuracy.

## Archive

Historical detector and tracker scripts, plus selected experiment summaries,
are in [archive](archive/README.md). The move manifest records their original
paths; many archived media and run artifacts remain local. Restore an
experimental script and the applicable dependencies to their original
locations in a scratch copy before rerunning it.

## Sources

- [MOT17 and MOT20](https://motchallenge.net/data/)
- [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac)
- [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)
