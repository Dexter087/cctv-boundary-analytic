"""Build a common, auditable index for the selected surveillance sequences.

Raw videos, images and labels are never modified. Box coordinates in the
output refer to each sequence's preview video or extracted image resolution.
"""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import configparser
import csv
import json
import xml.etree.ElementTree as ET

import cv2


ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SEQUENCES = [
    {"id": "MOT17-02", "dataset": "MOT17", "split": "development", "condition": "day", "fps": 30, "line_axis": "x", "line_value": 480, "deadband": 20},
    {"id": "MOT17-04", "dataset": "MOT17", "split": "holdout", "condition": "night", "fps": 30, "line_axis": "y", "line_value": 270, "deadband": 20},
    {"id": "MOT20-02", "dataset": "MOT20", "split": "holdout", "condition": "indoor", "fps": 25, "line_axis": "y", "line_value": 270, "deadband": 20},
    {"id": "MOT20-03", "dataset": "MOT20", "split": "holdout", "condition": "night", "fps": 25, "line_axis": "y", "line_value": 220, "deadband": 12},
    {"id": "MVI_41063", "dataset": "UA-DETRAC", "split": "development", "condition": "sunny", "fps": 25, "line_axis": "x", "line_value": 480, "deadband": 20},
    {"id": "MVI_40752", "dataset": "UA-DETRAC", "split": "holdout", "condition": "night", "fps": 25, "line_axis": "x", "line_value": 480, "deadband": 20},
    {"id": "MVI_63521", "dataset": "UA-DETRAC", "split": "holdout", "condition": "rainy", "fps": 25, "line_axis": "y", "line_value": 270, "deadband": 20},
    {"id": "MVI_40243", "dataset": "UA-DETRAC", "split": "holdout", "condition": "cloudy", "fps": 25, "line_axis": "y", "line_value": 270, "deadband": 20},
    {"id": "MVI_40181", "dataset": "UA-DETRAC", "split": "holdout", "condition": "cloudy", "fps": 25, "line_axis": "x", "line_value": 480, "deadband": 20},
    {"id": "MVI_40981", "dataset": "UA-DETRAC", "split": "holdout", "condition": "night", "fps": 25, "line_axis": "y", "line_value": 270, "deadband": 20},
    {"id": "MVI_63525", "dataset": "UA-DETRAC", "split": "holdout", "condition": "rainy", "fps": 25, "line_axis": "y", "line_value": 270, "deadband": 20},
]

frames = []
boxes = []
ignored = {}
quality = {}
dimensions = {}


def add_box(sequence, frame, track_id, category, subtype, left, top, width, height,
            source, visibility=None, truncation_ratio=None):
    media_width, media_height = dimensions[sequence]
    x1 = max(0.0, min(float(media_width), left))
    y1 = max(0.0, min(float(media_height), top))
    x2 = max(0.0, min(float(media_width), left + width))
    y2 = max(0.0, min(float(media_height), top + height))
    if x2 <= x1 or y2 <= y1:
        quality[sequence]["invalid_boxes"] += 1
        return
    if (x1, y1, x2, y2) != (left, top, left + width, top + height):
        quality[sequence]["clipped_boxes"] += 1
    boxes.append({"sequence": sequence, "frame": frame, "track_id": track_id,
                  "class": category, "subtype": subtype, "x1": round(x1, 3),
                  "y1": round(y1, 3), "x2": round(x2, 3), "y2": round(y2, 3),
                  "visibility": visibility, "truncation_ratio": truncation_ratio,
                  "source": source})


for dataset, archive_name in (("MOT17", "MOT17Labels.zip"), ("MOT20", "MOT20Labels.zip")):
  with ZipFile(ROOT / archive_name) as archive:
    for seq in SEQUENCES:
        if seq["dataset"] != dataset:
            continue
        sid = seq["id"]
        video_path = ROOT / f"{sid}-preview.mp4"
        cap = cv2.VideoCapture(str(video_path))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        media_fps = cap.get(cv2.CAP_PROP_FPS)
        media_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        media_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        prefix = f"train/{sid}-DPM/" if dataset == "MOT17" else f"MOT20Labels/train/{sid}/"
        config = configparser.ConfigParser()
        config.read_string(archive.read(prefix + "seqinfo.ini").decode())
        label_width = int(config["Sequence"]["imWidth"])
        label_height = int(config["Sequence"]["imHeight"])
        assert media_width > 0 and media_height > 0
        assert abs(media_fps - seq["fps"]) < 0.01
        assert n_frames == int(config["Sequence"]["seqLength"])
        dimensions[sid] = (media_width, media_height)
        sx, sy = media_width / label_width, media_height / label_height
        quality[sid] = {"frames": n_frames, "missing_media_frames": 0, "invalid_boxes": 0,
                        "clipped_boxes": 0, "coordinate_scale": [sx, sy]}
        for frame in range(1, n_frames + 1):
            frames.append({"sequence": sid, "dataset": seq["dataset"], "split": seq["split"],
                           "condition": seq["condition"], "frame": frame,
                           "timestamp_s": round((frame - 1) / seq["fps"], 3),
                           "media_kind": "video", "media_path": str(video_path.relative_to(ROOT)),
                           "width": media_width, "height": media_height, "fps": seq["fps"]})
        raw = archive.read(prefix + "gt/gt.txt").decode().splitlines()
        for row in csv.reader(raw):
            if len(row) < 9:
                continue
            frame, track = int(row[0]), int(row[1])
            valid, label_class = int(float(row[6])), int(float(row[7]))
            if valid != 1 or label_class != 1:
                continue
            left, top, width, height = map(float, row[2:6])
            add_box(sid, frame, track, "person", "person", left * sx, top * sy,
                    width * sx, height * sy, f"{dataset} ground truth",
                    visibility=float(row[8]))


with ZipFile(ROOT / "DETRAC-Train-Annotations-XML.zip") as archive:
    for seq in SEQUENCES:
        if seq["dataset"] != "UA-DETRAC":
            continue
        sid = seq["id"]
        image_dir = ROOT / "data" / "ua_detrac" / sid
        images = sorted(image_dir.glob("image*.jpg"))
        xml = ET.fromstring(archive.read(f"DETRAC-Train-Annotations-XML/{sid}.xml"))
        xml_frames = xml.findall("frame")
        assert len(images) == len(xml_frames)
        assert [int(p.stem.replace("image", "")) for p in images] == list(range(1, len(images) + 1))
        assert [int(f.attrib["num"]) for f in xml_frames] == list(range(1, len(images) + 1))
        sample = cv2.imread(str(images[len(images) // 2]))
        assert sample is not None and sample.shape[:2] == (540, 960)
        dimensions[sid] = (960, 540)
        quality[sid] = {"frames": len(images), "missing_media_frames": 0, "invalid_boxes": 0,
                        "clipped_boxes": 0, "coordinate_scale": [1, 1]}
        for frame_number, path in enumerate(images, 1):
            frames.append({"sequence": sid, "dataset": seq["dataset"], "split": seq["split"],
                           "condition": seq["condition"], "frame": frame_number,
                           "timestamp_s": round((frame_number - 1) / seq["fps"], 3),
                           "media_kind": "image", "media_path": str(path.relative_to(ROOT)),
                           "width": 960, "height": 540, "fps": seq["fps"]})
        ignored[sid] = [{key: float(value) for key, value in box.attrib.items()}
                        for box in xml.findall("./ignored_region/box")]
        for frame in xml_frames:
            frame_number = int(frame.attrib["num"])
            target_list = frame.find("target_list")
            if target_list is None:
                continue
            for target in target_list.findall("target"):
                box = target.find("box")
                attribute = target.find("attribute")
                if box is None or attribute is None:
                    continue
                values = {key: float(value) for key, value in box.attrib.items()}
                add_box(sid, frame_number, int(target.attrib["id"]), "vehicle",
                        attribute.attrib.get("vehicle_type", "unknown"),
                        values["left"], values["top"], values["width"], values["height"],
                        "UA-DETRAC training XML",
                        truncation_ratio=float(attribute.attrib.get("truncation_ratio", 0)))


def write_csv(path, records, fields):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


write_csv(OUT / "frames.csv", frames,
          ["sequence", "dataset", "split", "condition", "frame", "timestamp_s",
           "media_kind", "media_path", "width", "height", "fps"])
write_csv(OUT / "annotations.csv", boxes,
          ["sequence", "frame", "track_id", "class", "subtype", "x1", "y1", "x2", "y2",
           "visibility", "truncation_ratio", "source"])
(OUT / "sequences.json").write_text(json.dumps(SEQUENCES, indent=2))
(OUT / "ignored_regions.json").write_text(json.dumps(ignored, indent=2))

tracks = defaultdict(list)
for box in boxes:
    tracks[(box["sequence"], box["track_id"])].append(box)
line_by_sequence = {seq["id"]: seq for seq in SEQUENCES}
events = []
for (sid, track_id), samples in tracks.items():
    line = line_by_sequence[sid]
    samples.sort(key=lambda row: row["frame"])
    points = [((row["x1"] + row["x2"]) / 2 if line["line_axis"] == "x" else row["y2"])
              for row in samples]
    confirmed_side = None
    confirmed_index = None
    crossing_number = 0
    for index, row in enumerate(samples):
        point = points[index]
        side = -1 if point < line["line_value"] - line["deadband"] else 1 if point > line["line_value"] + line["deadband"] else 0
        if side == 0:
            continue
        if confirmed_side is not None and side != confirmed_side:
            crossing_pair = None
            for pair_index in range(index - 1, confirmed_index - 1, -1):
                first, second = points[pair_index], points[pair_index + 1]
                if (first - line["line_value"]) * (second - line["line_value"]) <= 0 and first != second:
                    crossing_pair = pair_index
                    break
            if crossing_pair is None:
                raise AssertionError(f"No crossing pair for {sid} track {track_id}")
            before, after = samples[crossing_pair], samples[crossing_pair + 1]
            fraction = (line["line_value"] - points[crossing_pair]) / (points[crossing_pair + 1] - points[crossing_pair])
            crossing_position = before["frame"] + fraction * (after["frame"] - before["frame"])
            if line["line_axis"] == "x":
                before_orthogonal, after_orthogonal = before["y2"], after["y2"]
            else:
                before_orthogonal = (before["x1"] + before["x2"]) / 2
                after_orthogonal = (after["x1"] + after["x2"]) / 2
            crossing_coordinate = before_orthogonal + fraction * (after_orthogonal - before_orthogonal)
            gap = after["frame"] - before["frame"]
            transition = (row["frame"] - samples[confirmed_index]["frame"]) / line["fps"]
            visibility = None
            if before["visibility"] is not None and after["visibility"] is not None:
                visibility = before["visibility"] + fraction * (after["visibility"] - before["visibility"])
            truncation = None
            if before["truncation_ratio"] is not None and after["truncation_ratio"] is not None:
                truncation = before["truncation_ratio"] + fraction * (after["truncation_ratio"] - before["truncation_ratio"])
            flags = []
            if gap > 2:
                flags.append("annotation_gap")
            if transition > 5:
                flags.append("long_transition")
            if visibility is not None and visibility < 0.2:
                flags.append("low_visibility")
            if truncation is not None and truncation > 0.8:
                flags.append("high_truncation")
            crossing_number += 1
            events.append({"event_id": f"{sid}:{track_id}:{crossing_number}",
                           "sequence": sid, "frame": round(crossing_position),
                           "timestamp_s": round((crossing_position - 1) / line["fps"], 3),
                           "crossing_coordinate": round(crossing_coordinate, 2),
                           "confirmation_frame": row["frame"],
                           "crossing_gap_frames": gap, "transition_s": round(transition, 3),
                           "crossing_visibility": round(visibility, 3) if visibility is not None else "",
                           "crossing_truncation_ratio": round(truncation, 3) if truncation is not None else "",
                           "review_flags": ";".join(flags),
                           "review_priority": "high" if flags else "routine",
                           "track_id": track_id, "class": row["class"],
                           "direction": f"{confirmed_side} to {side}",
                           "line_axis": line["line_axis"], "line_value": line["line_value"],
                           "review_status": "pending"})
        confirmed_side, confirmed_index = side, index

events.sort(key=lambda row: (row["sequence"], row["frame"], row["track_id"]))
write_csv(OUT / "event_candidates_for_review.csv", events,
          ["event_id", "sequence", "frame", "timestamp_s", "crossing_coordinate", "confirmation_frame",
           "crossing_gap_frames", "transition_s", "crossing_visibility", "crossing_truncation_ratio",
           "review_flags", "review_priority", "track_id",
           "class", "direction", "line_axis", "line_value", "review_status"])
quality["totals"] = {"sequences": len(SEQUENCES), "frames": len(frames),
                     "boxes": len(boxes), "event_candidates": len(events)}
(OUT / "quality_report.json").write_text(json.dumps(quality, indent=2))
print(json.dumps(quality, indent=2))
