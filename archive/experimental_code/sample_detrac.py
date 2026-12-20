from pathlib import Path
from remotezip import RemoteZip
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import cv2


ROOT = Path(__file__).parent
URL = "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_training_set.zip"
SELECTED = ("MVI_41063", "MVI_40752", "MVI_63521")

with RemoteZip(URL) as archive:
    names = archive.namelist()
    for sequence in SELECTED:
        images = sorted(name for name in names if f"_{sequence}/image" in name and name.endswith(".jpg"))
        if not images:
            print(sequence, "missing")
            continue
        for index in (0, len(images) // 2, len(images) - 1):
            source = images[index]
            destination = ROOT / f"{sequence}-{index + 1:04d}.jpg"
            destination.write_bytes(archive.read(source))
        print(sequence, "images", len(images), "sampled", [images[i] for i in (0, len(images) // 2, len(images) - 1)])

with ZipFile(ROOT / "DETRAC-Train-Annotations-XML.zip") as annotations:
    for sequence, frame_number in (("MVI_41063", 753), ("MVI_40752", 1013), ("MVI_63521", 1028)):
        xml = ET.fromstring(annotations.read(f"DETRAC-Train-Annotations-XML/{sequence}.xml"))
        frame = next(f for f in xml.findall("frame") if int(f.attrib["num"]) == frame_number)
        image = cv2.imread(str(ROOT / f"{sequence}-{frame_number:04d}.jpg"))
        for target in frame.find("target_list").findall("target"):
            box = target.find("box")
            x1, y1 = round(float(box.attrib["left"])), round(float(box.attrib["top"]))
            x2 = round(x1 + float(box.attrib["width"]))
            y2 = round(y1 + float(box.attrib["height"]))
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 1)
        cv2.line(image, (0, 270), (960, 270), (0, 0, 255), 2)
        cv2.imwrite(str(ROOT / f"{sequence}-overlay.jpg"), image)
