"""Train the floor-plan element detector.

usage: python training/train_yolo.py data/yolo_cubicasa/data.yaml [--model yolo26m.pt] [--epochs 80]
Copies the best weights to models/floorplan_yolo.pt, which the app picks up automatically.
Augmentation (flips/scale/HSV/perspective/mosaic) follows the CubiCasa5K-ScanShift finding that
clean-CAD-only training breaks on scanned or photographed plans.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--model", default="yolo26m.pt")
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--name", default="floorplan")
a = ap.parse_args()

try:
    model = YOLO(a.model)
except Exception as e:
    print(f"could not load {a.model} ({e}); falling back to yolo11m.pt")
    model = YOLO("yolo11m.pt")

model.train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=12,
    project=str(ROOT / "runs"), name=a.name, exist_ok=True, patience=20, cos_lr=True,
    max_det=1500, close_mosaic=10,
    # drawings: no colour semantics, no vertical flip issues (plans are orientation-free)
    hsv_h=0.0, hsv_s=0.2, hsv_v=0.3, degrees=0.0, fliplr=0.5, flipud=0.5,
    translate=0.1, scale=0.4, perspective=0.0002, mosaic=0.8, mixup=0.0,
)
best = ROOT / "runs" / a.name / "weights" / "best.pt"
(ROOT / "models").mkdir(exist_ok=True)
shutil.copy(best, ROOT / "models" / "floorplan_yolo.pt")
metrics = YOLO(str(best)).val(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=0,
                              project=str(ROOT / "runs"), name=a.name + "_test", exist_ok=True, max_det=1500)
print("test mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
print("saved", ROOT / "models" / "floorplan_yolo.pt")
