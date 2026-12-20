"""Run the working CCTV boundary-alert model on a video or image folder.

Outputs an annotated MP4 and event CSVs. The model uses only the source frames;
published dataset annotations are never supplied to inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from run_alert_prototype import FIELDS, frame_alerts, model_boxes, position, tracked_alerts, write_csv
from identity_stitching import IdentityStitcher, STITCH_FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Video file, image folder, camera index, or RTSP URL")
    parser.add_argument("--output", type=Path, required=True, help="Directory for MP4 and CSV files")
    parser.add_argument("--label", default="demo")
    parser.add_argument("--line-axis", choices=("x", "y"), required=True)
    parser.add_argument("--line-value", type=int, required=True)
    parser.add_argument("--deadband", type=int, default=20)
    parser.add_argument("--class", dest="object_class", choices=("person", "vehicle", "both"), default="both")
    parser.add_argument("--fps", type=float, help="Required for an image folder or a camera with unknown FPS")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--max-track-gap", type=int, default=15)
    parser.add_argument("--crossing-interpolation", choices=("stable", "adjacent"),
                        default="stable", help="Experimental adjacent-observation crossing time")
    parser.add_argument("--stitch-ids", action="store_true",
                        help="Experimental short-gap identity recovery near the boundary")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    source = Path(args.source)
    image_paths = sorted([*source.glob("*.jpg"), *source.glob("*.jpeg"), *source.glob("*.png")]) if source.is_dir() else []
    capture = None
    if image_paths:
        if not args.fps:
            parser.error("--fps is required for an image folder")
        first = cv2.imread(str(image_paths[0]))
        if first is None:
            raise RuntimeError(f"Cannot read {image_paths[0]}")
    else:
        camera_source = int(args.source) if args.source.isdigit() else args.source
        capture = cv2.VideoCapture(camera_source)
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {args.source}")
        ok, first = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read first frame of {args.source}")
    height, width = first.shape[:2]
    if not (0 < args.line_value < (width if args.line_axis == "x" else height)):
        parser.error("The virtual line must be inside the frame")
    fps = args.fps or (capture.get(cv2.CAP_PROP_FPS) if capture else None)
    if not fps or fps <= 0:
        parser.error("Could not determine frame rate; pass --fps")
    config = {"line_axis": args.line_axis, "line_value": args.line_value,
              "deadband": args.deadband, "fps": fps,
              "max_track_gap_frames": args.max_track_gap,
              "crossing_interpolation": args.crossing_interpolation}

    from ultralytics import YOLO

    model = YOLO(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    video_path = args.output / "annotated_demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write {video_path}")
    baseline, tracked, detection_rows = [], [], []
    previous_boxes = []
    states = {}
    stitcher = IdentityStitcher(args.line_axis, args.line_value) if args.stitch_ids else None
    active = []
    frame_index = 0
    started = time.perf_counter()
    try:
        while True:
            if args.max_frames and frame_index >= args.max_frames:
                break
            if frame_index == 0:
                frame = first
            elif image_paths:
                if frame_index >= len(image_paths):
                    break
                frame = cv2.imread(str(image_paths[frame_index]))
                if frame is None:
                    raise RuntimeError(f"Cannot read {image_paths[frame_index]}")
            else:
                ok, frame = capture.read()
                if not ok:
                    break
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f"Frame {frame_index + 1} changed resolution")
            result = model.track(frame, persist=True, tracker=args.tracker,
                                 classes=[0, 2, 3, 5, 7], conf=args.confidence,
                                 imgsz=args.image_size, device=args.device,
                                 verbose=False)[0]
            boxes = model_boxes(result)
            if args.object_class != "both":
                boxes = [box for box in boxes if box["class"] == args.object_class]
            raw_boxes = boxes
            if stitcher is not None:
                boxes = stitcher.process(raw_boxes, frame, frame_index + 1)
            timestamp = frame_index / fps
            for box in boxes:
                x1, y1, x2, y2 = map(float, box["box"])
                detection_rows.append({"sequence": args.label, "frame": frame_index + 1,
                                       "timestamp_s": round(timestamp, 4), "class": box["class"],
                                       "track_id": "" if box["track_id"] is None else box["track_id"],
                                       "raw_track_id": "" if box.get("raw_track_id") is None
                                       else box["raw_track_id"],
                                       "confidence": round(box["confidence"], 4),
                                       "x1": round(x1, 2), "y1": round(y1, 2),
                                       "x2": round(x2, 2), "y2": round(y2, 2)})
            if frame_index:
                baseline.extend(frame_alerts(args.label, config, previous_boxes, raw_boxes, timestamp))
            new_alerts = tracked_alerts(args.label, config, states, boxes, timestamp, frame_index + 1)
            tracked.extend(new_alerts)
            active.extend(new_alerts)
            active = [event for event in active if timestamp - float(event["alert_timestamp_s"]) < 0.8]
            previous_boxes = raw_boxes

            if args.line_axis == "x":
                cv2.line(frame, (args.line_value, 0), (args.line_value, height - 1), (0, 255, 255), 2)
            else:
                cv2.line(frame, (0, args.line_value), (width - 1, args.line_value), (0, 255, 255), 2)
            dense = len(boxes) > 40
            axis = 0 if args.line_axis == "x" else 1
            labeled = set(range(len(boxes)))
            if dense:
                nearest = sorted(range(len(boxes)),
                                 key=lambda i: abs(position(boxes[i])[axis] - args.line_value))
                labeled = {i for i in nearest[:6]
                           if abs(position(boxes[i])[axis] - args.line_value) <= 60}
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box["box"])
                color = (0, 200, 255) if box["class"] == "person" else (0, 220, 90)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if dense else 2)
                point = tuple(map(int, position(box)))
                cv2.circle(frame, point, 3, color, -1)
                identity = "?" if box["track_id"] is None else str(box["track_id"])
                if i in labeled:
                    cv2.putText(frame, f"{box['class']} {identity} {box['confidence']:.2f}",
                                (x1, max(52, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
            cv2.rectangle(frame, (0, 0), (width, 45), (20, 28, 38), -1)
            cv2.putText(frame, f"{args.label}   {timestamp:.1f}s   alerts: {len(tracked)}",
                        (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            for event in active:
                coordinate = round(float(event["crossing_coordinate"]))
                pt = ((args.line_value, coordinate) if args.line_axis == "x"
                      else (coordinate, args.line_value))
                cv2.circle(frame, pt, 13, (0, 0, 255), 3)
            if active:
                cv2.putText(frame, f"CROSSINGS: {len(active)} active",
                            (max(12, width - 255), 31),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            writer.write(frame)
            frame_index += 1
            if frame_index % 250 == 0:
                print(f"{frame_index} frames, {len(tracked)} tracked alerts", flush=True)
    finally:
        writer.release()
        if capture is not None:
            capture.release()
    if frame_index == 0:
        raise RuntimeError("No frames were processed")
    write_csv(args.output / "tracked_alerts.csv", tracked, FIELDS)
    write_csv(args.output / "baseline_alerts.csv", baseline, FIELDS)
    write_csv(args.output / "detections.csv", detection_rows,
              ["sequence", "frame", "timestamp_s", "class", "track_id", "raw_track_id", "confidence",
               "x1", "y1", "x2", "y2"])
    if stitcher is not None:
        write_csv(args.output / "stitches.csv", stitcher.stitches, STITCH_FIELDS)
    summary = {"source": args.source, "frames_processed": frame_index, "fps": fps,
               "model": args.model, "image_size": args.image_size,
               "confidence": args.confidence, "tracker": args.tracker,
               "line_axis": args.line_axis, "line_value": args.line_value,
               "deadband": args.deadband, "object_class": args.object_class,
               "max_track_gap": args.max_track_gap,
               "crossing_interpolation": args.crossing_interpolation,
               "tracked_alerts": len(tracked), "baseline_alerts": len(baseline),
               "elapsed_processing_s": round(time.perf_counter() - started, 2),
               "video": str(video_path),
               "identity_stitches": len(stitcher.stitches) if stitcher is not None else 0}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
