"""Compare element counts from the VLM and the trained detector against CubiCasa5K ground truth.

usage: python training/eval_counts.py data/yolo_cubicasa --n 15 [--model M] [--out data/eval_counts.json] [--workers 5]
Writes data/eval_counts.json. Metric: mean absolute error per element and exact-match rate.
"""
import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config, detector  # noqa: E402
from app.agents import vision_agent  # noqa: E402

KEYS = {  # metric -> (gt classes, VLM component key(s) or room count, detector classes)
    "doors": (["door"], ["doors_interior", "doors_exterior"], ["door"]),
    "windows": (["window"], ["windows"], ["window"]),
    "toilets": (["toilet"], ["toilets"], ["toilet"]),
    "sinks": (["sink"], ["sinks"], ["sink"]),
    "rooms": ([c for c in detector.CLASSES if c.startswith("room_") and c != "room_outdoor"], "ROOMS",
              [c for c in detector.CLASSES if c.startswith("room_") and c != "room_outdoor"]),
}

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--n", type=int, default=15)
ap.add_argument("--out", default=str(ROOT / "data" / "eval_counts.json"))
ap.add_argument("--workers", type=int, default=5)
ap.add_argument("--model", default=config.provider()["vision"])
a = ap.parse_args()

imgs = sorted((Path(a.data) / "images" / "test").glob("*.png"))
random.Random(1).shuffle(imgs)
imgs = imgs[: a.n]


def gt_counts(img):
    lbl = Path(a.data) / "labels" / "test" / (img.stem + ".txt")
    c = Counter(detector.CLASSES[int(l.split()[0])] for l in lbl.read_text().splitlines() if l.strip())
    return {k: sum(c[x] for x in v[0]) for k, v in KEYS.items()}


def one(img):
    im = Image.open(img).convert("RGB")
    out = {"image": img.name, "gt": gt_counts(img)}
    try:
        v, _ = vision_agent.run(im, a.model)
        comp = v.get("components", {})
        out["vlm"] = {k: (len([r for r in v.get("rooms", []) if r.get("type") != "outdoor"]) if s == "ROOMS"
                          else sum(comp.get(x) or 0 for x in s)) for k, (_, s, _) in KEYS.items()}
    except Exception as e:
        out["vlm_error"] = str(e)
    if detector.available():
        d = detector.detect(im)
        out["det"] = {k: sum(d["counts"].get(x, 0) for x in dc) for k, (_, _, dc) in KEYS.items()}
    return out


with ThreadPoolExecutor(a.workers) as ex:
    rows = list(ex.map(one, imgs))

summary = {}
for src in ("vlm", "det"):
    s = {}
    for k in KEYS:
        pairs = [(r["gt"][k], r[src][k]) for r in rows if src in r]
        if pairs:
            s[k] = {"MAE": round(sum(abs(g - p) for g, p in pairs) / len(pairs), 2),
                    "exact": round(sum(g == p for g, p in pairs) / len(pairs), 2),
                    "mean_gt": round(sum(g for g, _ in pairs) / len(pairs), 1)}
    summary[src] = s
print(json.dumps(summary, indent=1))
Path(a.out).write_text(json.dumps({"model": a.model, "summary": summary, "rows": rows}, indent=1))
