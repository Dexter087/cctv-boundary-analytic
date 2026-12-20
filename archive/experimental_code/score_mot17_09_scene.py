"""Diagnostic fixed-camera crossing and identity comparison on MOT17-09.

MOT17-09 is a validation scene for the expanded detector. Published crossings
here are provisional; this script does not produce a final holdout score.
"""

import configparser
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_events import match_group, summarize
from evaluate_tracking import score as score_identity
from run_alert_prototype import model_boxes, tracked_alerts

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "MOT17-09-preview.mp4"
OUT = ROOT / "runs" / "person_detector" / "scene_expansion_crossing"
SEQ = "MOT17-09"
LINE = 480
DEADBAND = 20
FPS = 30


def truth_tracks():
    with ZipFile(ROOT / "MOT17Labels.zip") as archive:
        prefix = f"train/{SEQ}-DPM/"
        config = configparser.ConfigParser()
        config.read_string(archive.read(prefix + "seqinfo.ini").decode())
        sx = 960 / int(config["Sequence"]["imWidth"])
        sy = 540 / int(config["Sequence"]["imHeight"])
        tracks = defaultdict(list)
        per_frame = defaultdict(list)
        for row in csv.reader(archive.read(prefix + "gt/gt.txt").decode().splitlines()):
            if len(row) < 9 or int(float(row[6])) != 1 or int(float(row[7])) != 1:
                continue
            frame, identity = int(row[0]), int(row[1])
            x, y, w, h = map(float, row[2:6])
            box = np.array([x*sx, y*sy, (x+w)*sx, (y+h)*sy])
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            foot = ((box[0]+box[2])/2, box[3])
            tracks[identity].append((frame, foot[0], foot[1], float(row[8])))
            per_frame[frame].append((identity, box))
    events = []
    for identity, samples in tracks.items():
        samples.sort()
        stable = None
        stable_index = None
        number = 0
        for i, sample in enumerate(samples):
            side = -1 if sample[1] < LINE-DEADBAND else (1 if sample[1] > LINE+DEADBAND else 0)
            if not side:
                continue
            if stable is not None and side != stable:
                pair = next((j for j in range(i-1, stable_index-1, -1)
                             if (samples[j][1]-LINE)*(samples[j+1][1]-LINE) <= 0
                             and samples[j][1] != samples[j+1][1]), None)
                if pair is not None:
                    a,b = samples[pair:pair+2]
                    fraction=(LINE-a[1])/(b[1]-a[1])
                    crossing_frame=a[0]+fraction*(b[0]-a[0])
                    crossing_y=a[2]+fraction*(b[2]-a[2])
                    number += 1
                    events.append({"event_id":f"{SEQ}:{identity}:{number}","sequence":SEQ,
                                   "class":"person","direction":f"{stable} to {side}",
                                   "timestamp_s":round((crossing_frame-1)/FPS,3),
                                   "crossing_coordinate":round(crossing_y,2),
                                   "visibility":round(a[3]+fraction*(b[3]-a[3]),3)})
            stable, stable_index=side,i
    return events,per_frame


def model_run(path, label, truth_by_frame):
    config={"line_axis":"x","line_value":LINE,"deadband":DEADBAND,
            "fps":FPS,"max_track_gap_frames":60}
    model=YOLO(str(path))
    video=cv2.VideoCapture(str(VIDEO))
    if not video.isOpened():
        raise RuntimeError("Cannot open MOT17-09 preview")
    alerts=[]
    detections=defaultdict(list)
    states={}
    frames=round(video.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_no in range(1,frames+1):
        ok,image=video.read()
        if not ok:
            raise RuntimeError(f"Video ended at frame {frame_no}")
        result=model.track(image,persist=True,tracker="bytetrack.yaml",classes=[0],
                           conf=0.25,imgsz=960,device=0,verbose=False)[0]
        boxes=[b for b in model_boxes(result) if b["class"]=="person"]
        for box in boxes:
            if box["track_id"] is not None:
                detections[frame_no].append((box["track_id"],np.asarray(box["box"])))
        alerts.extend(tracked_alerts(SEQ,config,states,boxes,(frame_no-1)/FPS,frame_no))
        if frame_no%250==0:
            print(f"{label}: {frame_no}/{frames}",flush=True)
    video.release()
    identity=score_identity(truth_by_frame,detections,frames)
    identity.pop("switches_within_90px_of_y400", None)
    return alerts,identity


def crossing_score(alerts, events, frames):
    tp=fp=fn=0
    latencies=[]
    for direction in ("-1 to 1","1 to -1"):
        pred=[r for r in alerts if r["direction"]==direction]
        ref=[r for r in events if r["direction"]==direction]
        matches=match_group(pred,ref,0.5,960*0.04)
        tp+=len(matches)
        fp+=len(pred)-len(matches)
        fn+=len(ref)-len(matches)
        latencies.extend(float(pred[i]["alert_timestamp_s"])-float(ref[j]["timestamp_s"])
                         for i,j in matches)
    return summarize(tp,fp,fn,frames/FPS,latencies)


def main():
    events, truth_by_frame=truth_tracks()
    frames=round(cv2.VideoCapture(str(VIDEO)).get(cv2.CAP_PROP_FRAME_COUNT))
    if not events:
        raise RuntimeError("Chosen fixed line produced no published crossings")
    models={"selected":ROOT/"runs"/"person_detector"/"conservative"/"weights"/"best.pt",
            "expanded":ROOT/"runs"/"person_detector"/"scene_expansion"/"weights"/"best.pt"}
    result={"scene":SEQ,"line_axis":"x","line_value":LINE,"deadband":DEADBAND,
            "role":"validation diagnostic, provisional published events",
            "published_candidates":len(events),"models":{}}
    for label,path in models.items():
        alerts,identity=model_run(path,label,truth_by_frame)
        result["models"][label]={"crossing":crossing_score(alerts,events,frames),
                                 "identity":identity,"alert_count":len(alerts)}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
