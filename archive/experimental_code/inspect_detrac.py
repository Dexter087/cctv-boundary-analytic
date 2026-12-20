from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import xml.etree.ElementTree as ET


ROOT = Path(__file__).parent
zip_path = ROOT / "DETRAC-Train-Annotations-XML.zip"
results = []

with ZipFile(zip_path) as archive:
    for entry in archive.namelist():
        if not entry.endswith(".xml"):
            continue
        root = ET.fromstring(archive.read(entry))
        meta = root.find("sequence_attribute")
        tracks = defaultdict(list)
        types = defaultdict(int)
        frames = root.findall("frame")
        for frame in frames:
            frame_number = int(frame.attrib["num"])
            targets = frame.find("target_list")
            if targets is None:
                continue
            for target in targets.findall("target"):
                box = target.find("box")
                attr = target.find("attribute")
                if box is None or attr is None:
                    continue
                y = float(box.attrib["top"]) + float(box.attrib["height"])
                x = float(box.attrib["left"]) + float(box.attrib["width"]) / 2
                tracks[int(target.attrib["id"])].append((frame_number, x, y))
                types[attr.attrib.get("vehicle_type", "unknown")] += 1

        candidates = {"horizontal_midline": [], "vertical_midline": []}
        for tid, samples in tracks.items():
            for key, coordinate, midpoint in (("horizontal_midline", 2, 270), ("vertical_midline", 1, 480)):
                sides = [-1 if s[coordinate] < midpoint - 20 else 1 if s[coordinate] > midpoint + 20 else 0 for s in samples]
                definite = [v for v in sides if v]
                if any(a != b for a, b in zip(definite, definite[1:])):
                    candidates[key].append(tid)

        results.append({
            "sequence": root.attrib["name"],
            "camera_state": meta.attrib.get("camera_state") if meta is not None else None,
            "weather": meta.attrib.get("sence_weather") if meta is not None else None,
            "frames": len(frames),
            "tracks": len(tracks),
            "vehicle_box_counts": dict(types),
            "horizontal_midline_crossing_tracks": len(candidates["horizontal_midline"]),
            "vertical_midline_crossing_tracks": len(candidates["vertical_midline"]),
        })

results.sort(key=lambda r: (r["weather"] or "", -r["horizontal_midline_crossing_tracks"]))
(ROOT / "detrac_validation.json").write_text(json.dumps(results, indent=2))
for r in results:
    print(r["sequence"], r["camera_state"], r["weather"], r["frames"], r["tracks"], r["horizontal_midline_crossing_tracks"], r["vertical_midline_crossing_tracks"])
