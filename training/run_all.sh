#!/usr/bin/env bash
# Full detector pipeline: unzip CubiCasa5K -> YOLO labels -> train -> models/floorplan_yolo.pt
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
if [ ! -d data/raw/cubicasa5k ]; then
  unzip -q data/raw/cubicasa5k.zip -d data/raw/
fi
if [ ! -f data/yolo_cubicasa/data.yaml ]; then
  $PY training/prepare_cubicasa.py data/raw/cubicasa5k data/yolo_cubicasa
fi
if [ -n "${ROBOFLOW_API_KEY:-}" ]; then
  $PY training/prepare_roboflow.py data/yolo_cubicasa || echo "roboflow merge failed, continuing"
fi
$PY training/train_yolo.py data/yolo_cubicasa/data.yaml --epochs "${EPOCHS:-80}" --model "${MODEL:-models/yolo26m.pt}"
