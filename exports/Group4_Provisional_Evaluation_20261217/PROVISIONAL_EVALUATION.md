# Group 4 provisional crossing event evaluation

**Evaluation status: provisional.** All evaluation figures below are provisional. The routine sample had 13 disputed entries out of 121 (10.7%), exceeding the 5% threshold, and 998 published candidates lack individual audit decisions. The automatic reconciliation also flagged 12 ambiguous missed-event entries.

## Method and provisional results

We scored the saved frame baseline and ByteTrack outputs against the existing provisional reference on the same nine holdout videos. Alerts were assigned one to one by sequence, class, and direction within 0.5 seconds and within 4% of preview width for people or 8% for vehicles along the line. The scorer applies the project's excluded-event rules. The rerun reproduced both existing scoring reports exactly.

| Class | Method | Provisional precision | Provisional recall | Provisional F1 | Provisional false alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Person | Frame baseline | 27.6% | 90.2% | 42.2% | 1,306 |
| Person | ByteTrack | 84.3% | 73.1% | 78.3% | 75 |
| Vehicle | Frame baseline | 96.3% | 81.8% | 88.4% | 21 |
| Vehicle | ByteTrack | 98.9% | 83.6% | 90.6% | 6 |

Precision is the share of eligible alerts that matched a reference crossing. Recall is the share of eligible reference crossings detected. False alarms are unmatched eligible alerts counted across the relevant holdout videos. See the [frame baseline scores](frame_baseline_provisional.json) and [ByteTrack scores](bytetrack_provisional.json) for per-sequence counts, confidence intervals, and the sensitivity checks.

## Limitations and final scoring

The import captured 211 candidate decisions and preserved all 17 pre-filled exclusions. All 10 sampled windows and nine full video scans were recorded. Of 113 logged missed events, the one-to-one reconciliation dropped 62 matches to published candidates, comprising one accepted and 61 unreviewed candidates. It kept 51 entries.

Crowded scenes can put different people within the same time and position tolerance. The 12 ambiguous entries include cases where multiple published candidates were eligible or manual entries competed for the same candidate. Of the 113 missed entries, 10 were logged outside the sampled windows. Only 8 of the 51 retained entries fell outside those windows, limiting what the missed-event review establishes about the rest of the footage. The review had no independent second reviewer for candidate decisions.

To produce final scores, review all 998 unaudited candidates under the expanded audit rule and resolve reference uncertainties, including the ambiguous matches. Freeze the completed reference through the normal final builder, then score both methods again against it.

## Verification

| Check | Result |
| --- | --- |
| Workbook import and pre-filled exclusions | Pass |
| Missed-event reconciliation and ambiguous entries | Pass |
| Both provisional scoring reruns match the earlier reports | Pass |
| Frozen inputs and absent final reference path | Pass |

Workbook SHA-256 before: 7a48d50257ef8049704c7ca033906296ec4157ae535975418341911b69297b86

Workbook SHA-256 after: 7a48d50257ef8049704c7ca033906296ec4157ae535975418341911b69297b86

The verification compared 24 frozen input files, including the complete data/processed directory and the existing provisional artifacts.
