"""Train a scene-diverse person detector without touching the nine holdout videos."""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    YOLO(str(ROOT / "yolo11s.pt")).train(
        data=str(ROOT / "data" / "person_scene_expansion" / "dataset.yaml"),
        epochs=4, imgsz=960, batch=4, device=0, workers=0, seed=42,
        project=str(ROOT / "runs" / "person_detector"), name="scene_expansion",
        exist_ok=True, plots=False, amp=True, optimizer="AdamW", lr0=0.0001,
        lrf=1.0, freeze=10, mosaic=0.0, scale=0.1, translate=0.02,
        close_mosaic=0)


if __name__ == "__main__":
    main()
