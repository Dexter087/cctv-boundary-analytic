"""Create an untouched MOT20-05 person-detection evaluation sample.

The official preview is half the width and height of the MOTChallenge labels.
This script never adds these frames to the training data.
"""

import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2

from prepare_person_training import yolo_labels


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "person_external_eval"


def main():
    boxes = defaultdict(list)
    with ZipFile(ROOT / "MOT20Labels.zip") as archive:
        rows = csv.reader(archive.read("MOT20Labels/train/MOT20-05/gt/gt.txt").decode().splitlines())
        for row in rows:
            if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
                continue
            x, y, w, h = map(float, row[2:6])
            boxes[int(row[0])].append((x * 0.5, y * 0.5,
                                       (x + w) * 0.5, (y + h) * 0.5))
    capture = cv2.VideoCapture(str(ROOT / "MOT20-05-preview.mp4"))
    if not capture.isOpened():
        raise RuntimeError("Cannot open MOT20-05 preview")
    image_dir = DEST / "val" / "images"
    label_dir = DEST / "val" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    frame = 0
    saved = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frame += 1
        if frame % 25 != 1:
            continue
        height, width = image.shape[:2]
        labels = yolo_labels(boxes[frame], width, height)
        if not labels:
            continue
        stem = f"MOT20-05_{frame:06d}"
        cv2.imwrite(str(image_dir / f"{stem}.jpg"), image,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        (label_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        saved += 1
    capture.release()
    (DEST / "dataset.yaml").write_text(
        f"path: '{DEST.as_posix()}'\ntrain: val/images\nval: val/images\nnames:\n  0: person\n",
        encoding="utf-8")
    print({"decoded_frames": frame, "saved_eval_frames": saved, "path": str(DEST)})


if __name__ == "__main__":
    main()
