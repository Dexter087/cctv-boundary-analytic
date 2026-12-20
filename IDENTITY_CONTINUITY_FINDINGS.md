# Identity continuity experiments

The selected crowd detector is `runs/person_detector/conservative/weights/best.pt`.
Scripts and outputs for earlier experiments described below are stored under
`archive/experimental_code` and `archive/experimental_runs`; see
`archive/MOVE_MANIFEST.csv` for their original paths.
The recommended alert pipeline remains **ByteTrack with its standard 30-frame
buffer and a 60-frame alert-state gap**. All figures below are diagnostic:
published MOT tracks and provisional crossings have not been fully reviewed,
MOT20-05 was used for model selection, and the nine-sequence set has been
inspected during development.

## What was measured

`evaluate_tracking.py` matches predicted and published boxes at IoU 0.5. It
counts ID changes when the same published person receives a different predicted
ID within 30 frames. Its `diagnostic_identity_f1` is based on a global matching
of IDs after frame-level box matching; it is **not** the official TrackEval IDF1
or HOTA metric. `score_stitched_replay.py` compares line alerts with provisional
crossings, using 0.5 seconds and 4% of preview width as match tolerances.

On the first 250 frames of MOT20-05, at line y=400:

| Tracker or postprocessing | Matched box recall | ID switches | Diagnostic identity F1 | Crossing F1 |
| --- | ---: | ---: | ---: | ---: |
| ByteTrack, selected baseline | 57.3% | 225 | 0.608 | 0.851 |
| ByteTrack plus strict short-gap stitching | 57.3% | 222 | 0.608 | 0.851 |
| FastTracker | 57.2% | 242 | — | 0.825 |
| TrackTrack, 0.4 high/new threshold | 53.3% | 123 | 0.606 | 0.828 |
| TrackTrack, 0.3 high/new threshold | 57.9% | 229 | 0.621 | 0.832 |

The 0.4 TrackTrack setting reduced switches among visible tracks but lost person
coverage and missed crossings. The 0.3 setting recovered coverage and improved
the diagnostic global identity F1 slightly, while local switches and crossing
errors remained worse than ByteTrack. Generic BoT-SORT appearance matching
raised switches to 684 on this clip. TrackTrack and FastTracker are available as
tracker configuration experiments; neither replaced the selected alert setup.

The archived `evaluate_trackeval_dev.py` ran TrackEval 1.3.0 HOTA and IDF1 on the same
first 250 MOT20-05 frames and saved person detections. It uses raw published
person boxes, without MOTChallenge's full distractor and ignored-region
preprocessing, so these are TrackEval metric values on a development subset,
not official MOTChallenge leaderboard scores:

| Tracker | HOTA | DetA | AssA | IDF1 | CLEAR IDSW |
| --- | ---: | ---: | ---: | ---: | ---: |
| ByteTrack, buffer 30 | 0.472 | 0.417 | 0.537 | 0.618 | 245 |
| TrackTrack, balanced | 0.475 | 0.398 | 0.571 | 0.618 | 137 |
| FastTracker | 0.465 | 0.416 | 0.524 | 0.603 | 260 |
| BoT-SORT appearance | 0.425 | 0.414 | 0.442 | 0.531 | 609 |

TrackTrack's small HOTA advantage comes from stronger association among fewer
detected people. ByteTrack remains preferable for the crossing task because
its provisional event F1 on this clip is higher (0.851 versus 0.832 for the
balanced TrackTrack setting).

On MOT20-01, TrackTrack at 0.4 reduced ID switches from 228 to 191 and changed
provisional crossing F1 from 0.400 to 0.410. This video was part of detector
training. On the full nine-sequence diagnostic run, replacing ByteTrack on
MOT20-02 and MOT20-03 with TrackTrack changed provisional person crossing F1
from **0.799 to 0.787** (416 to 407 matched crossings).

## Short-gap stitching

`identity_stitching.py` joins a new tracker ID to a recently lost one near the
boundary only when motion, box scale, torso-color histogram, overlap, and
uniqueness checks agree. `replay_identity_stitching.py` tests it on saved
detections and writes a join log. `audit_stitches.py` checks proposed joins
against published MOT IDs. The strict setting proposed five joins across
MOT20-01 and 500 frames of MOT20-05: four were verified correct, one could not
be verified, and no provisional crossing score changed. On the first 250
MOT20-05 frames, switches fell from 225 to 222. A looser setting proposed
thirteen joins on those frames; five were verified wrong. This is why stitching
is **off by default**. It can be exercised with `--stitch-ids` in `demo_video.py`
or `--crowd-stitch-ids` in `run_alert_prototype.py`.

An opt-in `--crossing-interpolation adjacent` mode now records the last
observed pair that straddled the physical line, while waiting for the same
opposite-side deadband confirmation. It preserves the default alert rule.
On MOT20-01, a training scene, the same 17 alerts matched 10 instead of 8 of
23 provisional crossings (F1 0.500 versus 0.400). On the independent
MOT20-05 check, the same 49 alerts matched 42 instead of 43 of 52 crossings
(F1 0.832 versus 0.851). Keep the original `stable` mode as default until
reviewed events show a consistent benefit.

## Next meaningful improvement

The remaining errors are concentrated in heavy overlap and longer disappearances.
A project-specific appearance encoder trained and validated on **different
camera scenes** is the next model experiment. Evaluate it with reviewed
boundary clips and official identity/association metrics before enabling it.
Long complete occlusion can remain ambiguous from one camera; a second view or
better camera placement would be needed for reliable persistent identity there.

## Additional detector experiment with more scenes, 14 December 2026

`prepare_person_scene_expansion.py` added 279 sampled MOT17-05 frames to the
existing 300 training frames. MOT17-09 supplied 132 validation frames. MOT17-11
supplied 129 untouched test frames. `train_person_scene_expansion.py` trained a
new YOLO11s candidate for four epochs with the same conservative settings.
The nine project holdout sequences were not used for training. On the separate
MOT17-09 validation scene, box mAP50-95 rose from **0.541 to 0.581**; on the
untouched MOT17-11 test sample it rose from **0.535 to 0.560**. MOT17-11 has a
moving camera, so it is only a detector test and cannot validate a fixed
physical counting line.

For a stationary-camera crossing check on MOT17-09, a fixed vertical line at
x=480 produced 13 provisional published-track crossings. The selected model
matched 9, missed 4, and made 1 extra alert (F1 **0.783**); the expanded model
matched 10, missed 3, and made 1 extra alert (F1 **0.833**). Diagnostic ID
switches within 30 frames fell from 64 to 33, although matched box recall fell
from 0.746 to 0.725. This is a validation-scene diagnostic, not an independent
test: MOT17-09 also selected the training checkpoint, and its crossing events
have not been manually audited.

On the independent crowded MOT20-05 model-selection check (first 250 frames),
the expanded model reduced provisional crossing F1 from **0.851 to 0.804**:
the selected model matched 43 of 52 crossings with 6 extra alerts, while the
expanded model matched 41 with 9 extra alerts. Diagnostic ID switches rose
from 225 to 268. Box mAP50-95 on the 133-frame MOT20-05 sample also slipped
from 0.376 to 0.368. Keep the selected conservative detector as the default.
The expanded weights remain an opt-in experiment at
`archive/experimental_runs/person_detector/scene_expansion/weights/best.pt`. These diagnostics do
not replace the reviewed nine-sequence holdout evaluation.

See the [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)
for the installed tracker options and the [HOTA paper](https://link.springer.com/article/10.1007/s11263-020-01375-2)
for association-focused evaluation.
