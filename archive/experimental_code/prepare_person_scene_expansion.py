"""Add unseen MOT17 development scenes and reserve MOT17-11 as a fresh test."""

import configparser
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2

from prepare_person_training import yolo_labels

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "data" / "person_training"
DEST = ROOT / "data" / "person_scene_expansion"
SCENES = {"MOT17-05": ("train", 3), "MOT17-09": ("val", 4),
          "MOT17-11": ("test", 7)}


def gt_by_frame(archive, sequence, width, height):
    prefix = f"train/{sequence}-DPM/"
    config = configparser.ConfigParser()
    config.read_string(archive.read(prefix + "seqinfo.ini").decode())
    sx = width / int(config["Sequence"]["imWidth"])
    sy = height / int(config["Sequence"]["imHeight"])
    records = defaultdict(list)
    for row in csv.reader(archive.read(prefix + "gt/gt.txt").decode().splitlines()):
        if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
            continue
        frame = int(row[0])
        x, y, w, h = map(float, row[2:6])
        records[frame].append((x * sx, y * sy, (x + w) * sx, (y + h) * sy))
    return records


def main():
    counts = Counter()
    for subdir in ("images", "labels"):
        target = DEST / "train" / subdir
        target.mkdir(parents=True, exist_ok=True)
        for source in (ORIGINAL / "train" / subdir).glob("*"):
            dest = target / source.name
            if not dest.exists():
                os.link(source, dest)
            counts["original_train_images" if subdir == "images" else "original_train_labels"] += 1
    with ZipFile(ROOT / "MOT17Labels.zip") as archive:
        for sequence, (split, stride) in SCENES.items():
            video = cv2.VideoCapture(str(ROOT / f"{sequence}-preview.mp4"))
            total = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = video.get(cv2.CAP_PROP_FPS)
            width = round(video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = round(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            labels = gt_by_frame(archive, sequence, width, height)
            frames = 0
            for frame in range(1, total + 1):
                ok, image = video.read()
                if not ok:
                    raise RuntimeError(f"Unable to read frame {frame} of {sequence}")
                frames += 1
                if (frame - 1) % stride:
                    continue
                lines = yolo_labels(labels.get(frame, []), width, height)
                if not lines:
                    continue
                stem = f"{sequence}_{frame:06d}"
                image_dir = DEST / split / "images"
                label_dir = DEST / split / "labels"
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(image_dir / f"{stem}.jpg"), image,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts[f"{sequence}_{split}_images"] += 1
                counts[f"{sequence}_{split}_boxes"] += len(lines)
            video.release()
            assert frames == total
            counts[f"{sequence}_frames"] = total
            counts[f"{sequence}_fps"] = fps
    (DEST / "dataset.yaml").write_text(
        f"path: '{DEST.as_posix()}'\ntrain: train/images\nval: val/images\nnames:\n  0: person\n",
        encoding="utf-8")
    (DEST / "test.yaml").write_text(
        f"path: '{DEST.as_posix()}'\ntrain: train/images\nval: test/images\nnames:\n  0: person\n",
        encoding="utf-8")
    (DEST / "manifest.json").write_text(json.dumps(dict(counts), indent=2), encoding="utf-8")
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
