# Group 4 dataset selection — 15 November 2026

## Project use

Evaluate a CCTV-style virtual-boundary alert system for people and vehicles. These are public proxy scenes. They do not support claims about performance at a real border.

## Selected sequences

| Split | Dataset and sequence | Condition | Frames | Proposed boundary | Candidate crossing tracks* |
| --- | --- | --- | ---: | --- | ---: |
| Development | MOT17-02 | Pedestrians, daytime plaza | 600 | Vertical midpoint | 16 |
| Holdout | MOT17-04 | Pedestrians, elevated night view | 1,050 | Horizontal midpoint | 17 |
| Holdout | MOT20-02 | Pedestrians, crowded indoor station | 2,782 | Horizontal midpoint | 192 |
| Holdout | MOT20-03 | Pedestrians, stadium exit at night | 2,405 | Horizontal line at y=220 | 367 |
| Development | UA-DETRAC MVI_41063 | Vehicles, sunny, stable camera | 1,505 | Vertical midpoint | 152 |
| Holdout | UA-DETRAC MVI_40752 | Vehicles, night, stable camera | 2,025 | Vertical midpoint | 178 |
| Holdout | UA-DETRAC MVI_63521 | Vehicles, rainy, stable camera | 2,055 | Horizontal midpoint | 84 |
| Holdout | UA-DETRAC MVI_40243 | Vehicles, cloudy highway, stable camera | 1,265 | Horizontal midpoint | 163 |
| Holdout | UA-DETRAC MVI_40181 | Vehicles, cloudy urban road, stable camera | 1,700 | Vertical midpoint | 80 |
| Holdout | UA-DETRAC MVI_40981 | Vehicles, night, stable camera | 1,995 | Horizontal midpoint | 115 |
| Holdout | UA-DETRAC MVI_63525 | Vehicles, rainy, stable camera | 985 | Horizontal midpoint | 30 |

*These counts come from published track footpoints changing sides of a line outside a 20-pixel deadband in the processed footage, except MOT20-03, which uses 12 pixels at 586×440. The timestamp is interpolated where the footpoint meets the line. They are **candidate events**, not audited event ground truth. Track fragmentation, annotation gaps, and jitter may change the counts. Review the crossings before reporting metrics.

## Access and inspection

- [MOT17 official archive](https://motchallenge.net/data/MOT17/) provides the full data, labels, and direct sequence preview videos. The two selected previews and label archive were downloaded here. The preview videos are 960×540; their ground-truth coordinates are 1920×1080. Scale boxes by 0.5 for overlays or evaluation against previews. Midframe overlays were visually checked.
- [MOT20 official archive](https://motchallenge.net/data/MOT20/) provides two further CCTV-style pedestrian scenes, including dense crowds. Both selected preview videos and the label archive were downloaded. MOT20-02 is 960×540; MOT20-03 is 586×440. Coordinates are scaled from the archive's original image sizes. Midframe overlays show alignment. The previews have visible benchmark text; results should be described as performance on these previews, not the full-resolution archive.
- [UA-DETRAC author page](https://sites.google.com/view/daweidu/projects/ua-detrac) provides links to images and annotations. The official Google Drive image archive was rate-limited during this check. An older public link for the training XML was accessible and downloaded here. All frames of the three selected sequences were fetched by HTTP range from a [research mirror](https://huggingface.co/datasets/abhineet123/ua_detrac); frames and original XML boxes aligned in the three midframe checks. The extracted frames passed ZIP size and CRC checks on 16 November 2026.
- The UA-DETRAC mirror stores `imageNNNNNN.jpg` frames in sequence folders; the author's XML uses the same frame numbers. Reconstruct video at the dataset's 25 frames per second if needed. Four added sequences were chosen to increase condition and camera diversity, not by model results.
- MOT17 and MOT20 are published under CC BY-NC-SA 3.0, with possible additional conditions for third-party sequences. The UA-DETRAC author page does not state a clear redistribution license. Link to the source rather than placing raw footage in a public project repository.

## Evaluation protocol

1. Keep development and holdout videos separate. Do not split random frames from the same video across both sets.
2. Define one boundary per camera view, roughly perpendicular to the dominant motion. Record coordinates before tuning the alert logic.
3. Derive preliminary crossing events from the published track annotations. Retain MOT's published pedestrian visibility and UA-DETRAC's truncation ratio. Inspect all flagged candidates, including crossings below 20% visibility, a deterministic 10% sample of routine candidates in every sequence, and the full holdout video for missing events. Record real but unscorable crossings as exclusions, then freeze the event reference before reporting metrics.
4. Compare a frame-level zone baseline with a track-confirmed crossing method. Match alerts one-to-one by sequence, class, direction, time, and position. Report event precision, event recall, raw false-alert count with video exposure and an hourly rate with uncertainty, and processing speed. Include failure examples.
5. Report people and vehicles separately. The datasets represent different scenes and should not be treated as a unified border benchmark.

## Files retained for the active workflow

- `MOT17-02-preview.mp4`, `MOT17-04-preview.mp4`, `MOT17Labels.zip`, `MOT20-02-preview.mp4`, `MOT20-03-preview.mp4`, `MOT20Labels.zip`: downloaded from the official MOTChallenge archives.
- `DETRAC-Train-Annotations-XML.zip`: public author training annotations.
- `data/ua_detrac/MVI_*/`: complete selected vehicle frame sequences.
- `data/processed/`: common frame and annotation manifests, boundary configuration, event candidates, and quality report; see `PREPROCESSING.md`.

The sampled overlays, exploratory validation JSON, and inspection scripts are in `archive/early_dataset_review` and `archive/experimental_code`. Their original paths are listed in `archive/MOVE_MANIFEST.csv`.

Sources: [MOT17](https://motchallenge.net/data/MOT17/), [MOT20](https://motchallenge.net/data/MOT20/), [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac), [UA-DETRAC paper](https://escholarship.org/uc/item/1c96760b), [UA-DETRAC image mirror](https://huggingface.co/datasets/abhineet123/ua_detrac).
