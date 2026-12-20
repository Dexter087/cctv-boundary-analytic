"""Compare selected and expanded detectors on distinct validation/test scenes."""

import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "runs" / "person_detector"
DATA = ROOT / "data" / "person_scene_expansion"


def evaluate(model, dataset, name):
    result = YOLO(str(model)).val(
        data=str(dataset), imgsz=960, device=0, batch=4, workers=0,
        project=str(BASE), name=name, exist_ok=True, plots=False, verbose=False)
    return {key: round(float(value), 6) for key, value in result.results_dict.items()}


def main():
    selected = BASE / "conservative" / "weights" / "best.pt"
    expanded = BASE / "scene_expansion" / "weights" / "best.pt"
    results = {
        "selection_rule": "Choose by MOT17-09 validation, then examine unseen MOT17-11 and prior MOT20-05 crowd check before changing the selected model.",
        "training": "Existing 300 frames plus 279 MOT17-05 frames; no MOT17-09, MOT17-11 or nine-sequence holdout training frames.",
        "MOT17-09_validation": {
            "selected": evaluate(selected, DATA / "dataset.yaml", "scene_expansion_val_selected"),
            "expanded": evaluate(expanded, DATA / "dataset.yaml", "scene_expansion_val_expanded"),
        },
        "MOT17-11_fresh_test": {
            "selected": evaluate(selected, DATA / "test.yaml", "scene_expansion_test_selected"),
            "expanded": evaluate(expanded, DATA / "test.yaml", "scene_expansion_test_expanded"),
        },
        "MOT20-05_prior_check": {
            "selected": json.loads((BASE / "external_comparison.json").read_text())["conservative_4_epochs"],
            "expanded": evaluate(expanded, ROOT / "data" / "person_external_eval" / "dataset.yaml",
                                 "scene_expansion_crowd_expanded"),
        },
    }
    output = BASE / "scene_expansion_comparison.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
