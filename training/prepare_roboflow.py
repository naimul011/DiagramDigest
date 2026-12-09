"""Download the Roboflow 'estima-zza1m/architectural-blueprint' dataset and merge it into
the CubiCasa YOLO dataset, remapping its class names onto app.detector.CLASSES.

usage: ROBOFLOW_API_KEY=... python training/prepare_roboflow.py data/yolo_cubicasa [--version 1]
(Roboflow requires a free account API key: https://app.roboflow.com/settings/api)
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.detector import CLASSES  # noqa: E402

SYN = {  # substring in Roboflow class name -> our class
    "wall": "wall", "door": "door", "window": "window", "stair": "stairs", "rail": "railing",
    "toilet": "toilet", "wc": "toilet", "sink": "sink", "basin": "sink", "bath": "bathtub", "tub": "bathtub",
    "shower": "shower", "closet": "closet", "wardrobe": "closet", "fridge": "appliance", "stove": "appliance",
    "oven": "appliance", "washer": "appliance", "appliance": "appliance", "fireplace": "fireplace",
    "bedroom": "room_bedroom", "living": "room_living", "kitchen": "room_kitchen", "bathroom": "room_bath",
}


def map_name(n):
    n = n.lower().replace("_", " ").replace("-", " ")
    for k in sorted(SYN, key=len, reverse=True):
        if k in n:
            return SYN[k]
    return None


ap = argparse.ArgumentParser()
ap.add_argument("dst")
ap.add_argument("--version", type=int, default=1)
ap.add_argument("--workspace", default="estima-zza1m")
ap.add_argument("--project", default="architectural-blueprint")
a = ap.parse_args()

key = os.getenv("ROBOFLOW_API_KEY")
if not key:
    sys.exit("set ROBOFLOW_API_KEY (free at https://app.roboflow.com/settings/api)")
from roboflow import Roboflow  # pip install roboflow

raw = Path(a.dst).parent / "raw" / "roboflow_blueprint"
ds = Roboflow(api_key=key).workspace(a.workspace).project(a.project).version(a.version).download("yolov8", location=str(raw))
names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
names = names if isinstance(names, list) else [names[i] for i in sorted(names)]
remap = {i: (CLASSES.index(m) if (m := map_name(n)) else None) for i, n in enumerate(names)}
print("class mapping:", {names[i]: (CLASSES[j] if j is not None else "DROPPED") for i, j in remap.items()})

dst = Path(a.dst)
n = 0
for split_rf, split in (("train", "train"), ("valid", "val"), ("test", "test")):
    for img in (raw / split_rf / "images").glob("*"):
        lbl = raw / split_rf / "labels" / (img.stem + ".txt")
        out = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) == 5 and remap.get(int(p[0])) is not None:
                    out.append(" ".join([str(remap[int(p[0])])] + p[1:]))
        shutil.copy(img, dst / "images" / split / f"rf_{img.name}")
        (dst / "labels" / split / f"rf_{img.stem}.txt").write_text("\n".join(out))
        n += 1
print(f"merged {n} Roboflow images into {dst}")
