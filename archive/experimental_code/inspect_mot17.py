from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import csv
import json
import configparser

import cv2


ROOT = Path(__file__).parent
archive = ROOT / "MOT17Labels.zip"
results = {}

with ZipFile(archive) as labels:
    for seq in ("02", "04"):
        video = ROOT / f"MOT17-{seq}-preview.mp4"
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_files = []
        for frame_index in (0, count // 2, count - 1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if ok:
                out = ROOT / f"MOT17-{seq}-frame-{frame_index + 1:04d}.jpg"
                cv2.imwrite(str(out), frame)
                frame_files.append(out.name)
        capture.release()

        label_path = f"train/MOT17-{seq}-DPM/gt/gt.txt"
        config = configparser.ConfigParser()
        config.read_string(labels.read(f"train/MOT17-{seq}-DPM/seqinfo.ini").decode("utf-8"))
        label_width = int(config["Sequence"]["imWidth"])
        label_height = int(config["Sequence"]["imHeight"])
        tracks = defaultdict(list)
        midframe_boxes = []
        class_counts = defaultdict(int)
        with labels.open(label_path) as data:
            lines = (line.decode("utf-8") for line in data)
            for row in csv.reader(lines):
                if len(row) < 9:
                    continue
                frame_id, track_id = int(row[0]), int(row[1])
                left, top, box_width, box_height = map(float, row[2:6])
                valid, category = int(float(row[6])), int(float(row[7]))
                class_counts[category] += 1
                if valid and category == 1:
                    tracks[track_id].append((frame_id, left + box_width / 2, top + box_height))
                    if frame_id == count // 2 + 1:
                        midframe_boxes.append((left, top, box_width, box_height))

        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, count // 2)
        ok, midframe = capture.read()
        capture.release()
        if ok:
            sx, sy = width / label_width, height / label_height
            for left, top, box_width, box_height in midframe_boxes:
                x1, y1 = round(left * sx), round(top * sy)
                x2, y2 = round((left + box_width) * sx), round((top + box_height) * sy)
                cv2.rectangle(midframe, (x1, y1), (x2, y2), (0, 200, 0), 1)
            cv2.line(midframe, (width // 2, 0), (width // 2, height), (0, 0, 255), 2)
            cv2.imwrite(str(ROOT / f"MOT17-{seq}-overlay.jpg"), midframe)

        crossing_ids = []
        horizontal_ids = []
        line_x = label_width / 2
        line_y = label_height / 2
        deadband = 40
        for track_id, samples in tracks.items():
            for target, coordinate, midpoint in ((crossing_ids, 1, line_x), (horizontal_ids, 2, line_y)):
                sides = [-1 if sample[coordinate] < midpoint - deadband else 1 if sample[coordinate] > midpoint + deadband else 0 for sample in samples]
                definite = [side for side in sides if side]
                if any(a != b for a, b in zip(definite, definite[1:])):
                    target.append(track_id)

        results[f"MOT17-{seq}"] = {
            "fps": fps,
            "frames_in_preview": count,
            "resolution": [width, height],
            "label_resolution": [label_width, label_height],
            "person_tracks": len(tracks),
            "candidate_distinct_crossing_tracks_at_vertical_midline": len(crossing_ids),
            "candidate_distinct_crossing_tracks_at_horizontal_midline": len(horizontal_ids),
            "sample_crossing_track_ids": crossing_ids[:10],
            "class_box_counts": dict(class_counts),
            "sample_frames": frame_files,
        }

(ROOT / "mot17_validation.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
