"""Create a small person-detection training set from development videos only.

MOT20-01 is a separate crowded development scene. The last temporal segments
of both videos are validation samples; no nine-sequence holdout frame is used.
"""

import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "person_training"


def labels_by_frame():
    annotations = defaultdict(list)
    with (ROOT / "data" / "processed" / "annotations.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["sequence"] == "MOT17-02" and row["class"] == "person":
                annotations["MOT17-02", int(row["frame"])].append(tuple(float(row[k]) for k in
                                                                       ("x1", "y1", "x2", "y2")))
    with ZipFile(ROOT / "MOT20Labels.zip") as archive:
        path = "MOT20Labels/train/MOT20-01/gt/gt.txt"
        for row in csv.reader(archive.read(path).decode().splitlines()):
            if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
                continue
            frame = int(row[0])
            x, y, w, h = map(float, row[2:6])
            annotations["MOT20-01", frame].append((x * 0.5, y * 0.5,
                                                    (x + w) * 0.5, (y + h) * 0.5))
    return annotations


def yolo_labels(boxes, width, height):
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    annotations = labels_by_frame()
    counts = defaultdict(int)
    for sequence, limit, stride in (("MOT20-01", 300, 2), ("MOT17-02", 450, 3)):
        cap = cv2.VideoCapture(str(ROOT / f"{sequence}-preview.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frame += 1
            if frame % stride != 1:
                continue
            split = "train" if frame <= limit else "val"
            image_dir = DEST / split / "images"
            label_dir = DEST / split / "labels"
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{sequence}_{frame:06d}"
            h, w = image.shape[:2]
            lines = yolo_labels(annotations.get((sequence, frame), []), w, h)
            if not lines:
                continue
            cv2.imwrite(str(image_dir / f"{stem}.jpg"), image,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts[(sequence, split)] += 1
        cap.release()
        assert frame == total
    config = (f"path: '{DEST.as_posix()}'\ntrain: train/images\nval: val/images\n"
              "names:\n  0: person\n")
    (DEST / "dataset.yaml").write_text(config, encoding="utf-8")
    print(dict(counts))
    print(DEST / "dataset.yaml")


if __name__ == "__main__":
    main()
