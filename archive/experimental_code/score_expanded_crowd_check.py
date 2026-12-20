"""Check the expanded detector on untouched MOT20-05 crowded footage."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_tracking import load_truth, score as score_identity
from run_alert_prototype import model_boxes, tracked_alerts
from score_stitched_replay import crossings, score as score_crossings

ROOT = Path(__file__).resolve().parent
SEQUENCE = "MOT20-05"
FRAMES = 250
LINE = 400


def main():
    model = YOLO(str(ROOT / "runs" / "person_detector" / "scene_expansion" / "weights" / "best.pt"))
    video = cv2.VideoCapture(str(ROOT / f"{SEQUENCE}-preview.mp4"))
    if not video.isOpened():
        raise RuntimeError("Cannot open MOT20-05 preview")
    config = {"line_axis": "y", "line_value": LINE, "deadband": 20,
              "fps": 25, "max_track_gap_frames": 60}
    states, alerts = {}, []
    detections = defaultdict(list)
    for frame_no in range(1, FRAMES+1):
        ok, image = video.read()
        if not ok:
            raise RuntimeError(f"Video ended at frame {frame_no}")
        result = model.track(image, persist=True, tracker="bytetrack.yaml", classes=[0],
                             conf=0.25, imgsz=960, device=0, verbose=False)[0]
        boxes = [box for box in model_boxes(result) if box["class"] == "person"]
        for box in boxes:
            if box["track_id"] is not None:
                detections[frame_no].append((box["track_id"], np.asarray(box["box"])))
        alerts.extend(tracked_alerts(SEQUENCE, config, states, boxes,
                                      (frame_no-1)/25, frame_no))
    video.release()
    reference = crossings(SEQUENCE, FRAMES, LINE, 20, 25)
    identity = score_identity(load_truth(SEQUENCE), detections, FRAMES)
    result = {"scene": SEQUENCE, "frames": FRAMES,
              "role": "model-selection diagnostic against provisional published tracks",
              "reference_candidates": len(reference),
              "crossing": score_crossings(alerts, reference, 960, FRAMES/25),
              "identity": identity, "alert_count": len(alerts)}
    target = ROOT / "runs" / "person_detector" / "scene_expansion_crowd_check.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
