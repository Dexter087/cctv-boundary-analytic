# Crossing-event audit: first pass — 18 November 2026

The source annotations remain intact. This pass added MOT's published pedestrian visibility and UA-DETRAC's truncation ratio to the normalized boxes. The 1,394 derived crossings and their IDs are unchanged.

## Findings

| Check | Count |
| --- | ---: |
| Provisional crossing candidates | 1,394 |
| Long transitions above 5 seconds | 44 |
| Pedestrian crossings below 20% published visibility | 82 |
| Flagged by both checks | 15 |
| Unique priority candidates | 111 |
| Crossings below 1% visibility, excluded from primary scoring | 19 |
| Selected event panels | 253 |
| Visual decisions still blank | 234 (211 on holdout) |

Several MOT20 candidates pass behind a sign or pillar. A ground-truth track can continue through that occlusion, so the track-derived event may be impossible to verify from the preview. The 19 crossings below 1% visibility have a documented `exclude` decision in `data/processed/audit_queue.csv`. Other low-visibility candidates remain open for visual review. Priority panels now show the last confirmed side, estimated line crossing, and opposite-side confirmation.

The scorer was updated so an alert matched to an excluded candidate is reported as an exclusion rather than a false alert. Accepted events are matched first. The reference builder and scorer passed synthetic checks, and preprocessing integrity checks still pass for all 18,367 frames and 608,017 boxes.

## Remaining review

The group should review the 234 blank rows in `audit_queue.csv`, scan the nine boundary-overlay holdout videos for omitted crossings, mark the ten sampled windows, and record reviewer names in `full_holdout_scan.csv`. The 19 automatic exclusions can also be reconsidered if a reviewer finds the source visibility value misleading. After those decisions, run `build_reviewed_reference.py` to freeze the holdout reference. Model precision and recall have not been measured.
