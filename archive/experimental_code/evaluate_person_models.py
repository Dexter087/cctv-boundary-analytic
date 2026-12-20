"""Compare pretrained and fine-tuned person detectors on untouched MOT20-05."""

import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "person_detector"
DATA = ROOT / "data" / "person_external_eval" / "dataset.yaml"


def evaluate(model_path, name):
    result = YOLO(str(model_path)).val(
        data=str(DATA), imgsz=960, device=0, batch=4, workers=0,
        project=str(RUN), name=name, exist_ok=True, plots=False, verbose=False)
    return {key: round(float(value), 6) for key, value in result.results_dict.items()}


def main():
    baseline = evaluate(ROOT / "yolo11s.pt", "external_pretrained")
    tuned = evaluate(RUN / "finetune" / "weights" / "best.pt", "external_finetuned")
    conservative = evaluate(RUN / "conservative" / "weights" / "best.pt",
                            "external_conservative")
    comparison = {"dataset": "MOT20-05, 133 evenly sampled frames, never used for training",
                  "role": "additional model-selection validation, not a final test",
                  "pretrained": baseline, "finetuned_12_epochs": tuned,
                  "conservative_4_epochs": conservative}
    path = RUN / "external_comparison.json"
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
