"""YOLO floor-plan element detector + geometric post-processing.

Trained by training/train_yolo.py on CubiCasa5K (optionally + Roboflow blueprints).
Gives element counts and pixel geometry (wall lengths, footprint, perimeter)
that the quantity agent turns into metric quantities once the scale is known.
"""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box as sbox
from shapely.ops import unary_union

from . import config

CLASSES = [
    "wall", "door", "window", "railing", "stairs",
    "toilet", "sink", "bathtub", "shower", "closet", "appliance", "fireplace", "sauna_bench", "chimney",
    "room_living", "room_bedroom", "room_kitchen", "room_bath", "room_entry",
    "room_storage", "room_outdoor", "room_garage", "room_other",
]

PALETTE = {
    "wall": (40, 40, 40), "door": (220, 90, 30), "window": (30, 120, 220), "railing": (120, 120, 120),
    "stairs": (150, 80, 160),
}
ROOM_COLOR = (20, 160, 110)
ICON_COLOR = (200, 40, 120)


def _weights():
    """Prefer the PyTorch checkpoint (GPU, via ultralytics); fall back to the ONNX export
    (CPU, onnxruntime only) — the packaged desktop build ships just the ONNX file."""
    pt, onnx = config.DETECTOR_WEIGHTS, config.DETECTOR_WEIGHTS.with_suffix(".onnx")
    if pt.suffix == ".pt" and pt.exists():
        try:
            import ultralytics  # noqa: F401
            return pt
        except ImportError:
            pass
    return onnx if onnx.exists() else None


def available() -> bool:
    return _weights() is not None


@lru_cache
def _model():
    w = _weights()
    if w.suffix == ".onnx":
        return _OnnxYolo(w)
    from ultralytics import YOLO
    return YOLO(str(w))


class _OnnxYolo:
    """Minimal YOLO inference: letterbox -> onnxruntime -> per-class NMS (numpy)."""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
        self.inp = self.sess.get_inputs()[0]
        self.size = int(self.inp.shape[-1])

    def predict(self, img, conf=0.25, iou=0.7, max_det=1500):
        w0, h0 = img.size
        r = self.size / max(w0, h0)
        nw, nh = round(w0 * r), round(h0 * r)
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {self.inp.name: x})[0][0].T  # (N, 4 + nc)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        sc = scores.max(1)
        keep = sc >= conf
        xywh, cls, sc = out[keep, :4], cls[keep], sc[keep]
        boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        sel = _nms(boxes + cls[:, None] * 4096.0, sc, iou)[:max_det]  # class offset => per-class NMS
        boxes = (boxes[sel] - [px, py, px, py]) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)
        return boxes, cls[sel], sc[sel]


def _nms(b, s, thr):
    order, keep = s.argsort()[::-1], []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx0 = np.maximum(b[i, 0], b[rest, 0]); yy0 = np.maximum(b[i, 1], b[rest, 1])
        xx1 = np.minimum(b[i, 2], b[rest, 2]); yy1 = np.minimum(b[i, 3], b[rest, 3])
        inter = (xx1 - xx0).clip(0) * (yy1 - yy0).clip(0)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= thr]
    return np.array(keep, dtype=int)


def detect(img: Image.Image, conf: float = 0.25, imgsz: int = 1280):
    if not available():
        return None
    m = _model()
    if isinstance(m, _OnnxYolo):
        boxes, cls, sc = m.predict(img.convert("RGB"), conf=conf)
        names = CLASSES
    else:
        res = m.predict(img.convert("RGB"), conf=conf, imgsz=imgsz, verbose=False, max_det=1500)[0]
        names = res.names
        boxes, cls, sc = (res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy())
    dets = [{"cls": names[int(c)], "conf": round(float(s), 3), "box": [round(float(v), 1) for v in b]}
            for b, c, s in zip(boxes, cls, sc)]
    return {"detections": dets, "image_size": list(img.size), **geometry(dets)}


def geometry(dets):
    from shapely.geometry import LineString, Polygon
    wall_dets = [d for d in dets if d["cls"] == "wall"]
    walls = [d["box"] for d in wall_dets]
    counts = {}
    for d in dets:
        counts[d["cls"]] = counts.get(d["cls"], 0) + 1
    out = {"counts": counts}
    if not walls:
        return out
    w = np.array(walls)
    dims = np.stack([w[:, 2] - w[:, 0], w[:, 3] - w[:, 1]], 1)
    thickness = float(np.median(dims.min(1)))
    total_len = float(dims.max(1).sum())
    # Building outline: union of walls + openings + indoor rooms (openings close the gaps
    # wall boxes leave at doors/windows), grown, holes filled, shrunk back, balconies removed.
    grow = thickness * 0.75
    parts = [d["box"] for d in dets if d["cls"] in ("wall", "door", "window")
             or (d["cls"].startswith("room_") and d["cls"] != "room_outdoor")]
    u = unary_union([sbox(*b).buffer(grow, join_style=2) for b in parts])
    polys = sorted(u.geoms if u.geom_type == "MultiPolygon" else [u], key=lambda p: -p.area)
    outdoor = unary_union([sbox(*d["box"]).buffer(-thickness, join_style=2)
                           for d in dets if d["cls"] == "room_outdoor"] or [Polygon()])
    floors = []
    for p in polys:
        if p.area < 0.3 * polys[0].area:
            break  # small blobs (labels, stray symbols) are not floors
        f = Polygon(p.exterior).buffer(-grow, join_style=2).difference(outdoor)
        if f.geom_type == "MultiPolygon":
            f = max(f.geoms, key=lambda g: g.area)
        floors.append(f.simplify(thickness * 0.5))
    main = floors[0]
    boundary = unary_union([f.exterior for f in floors])
    # A wall is exterior if its centre line runs along an outline; interior otherwise.
    int_len = ext_len_walls = 0.0
    for d, (x0, y0, x1, y1), (bw, bh) in zip(wall_dets, walls, dims):
        cl = LineString([(x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)]) if bw >= bh else \
            LineString([((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)])
        near = cl.intersection(boundary.buffer(thickness * 1.5)).length
        ext_len_walls += near
        int_len += max(cl.length - near, 0.0)
        d["ext"] = int(near > 0.5 * cl.length)  # for the UI: exterior vs interior wall
    for d in dets:
        if d["cls"] in ("door", "window"):
            d["ext"] = int(sbox(*d["box"]).distance(boundary) < thickness * 1.5)
    ext_doors = sum(1 for d in dets if d["cls"] == "door" and d["ext"])
    out.update({
        "wall_thickness_px": round(thickness, 1),
        "wall_total_length_px": round(total_len, 1),
        "floors_detected": len(floors),
        "footprint_area_px": round(float(main.area), 1),
        "footprint_perimeter_px": round(float(main.length), 1),
        "footprint_bbox_px": [round(v, 1) for v in main.bounds],
        "footprint_polygon_px": [[round(x, 1), round(y, 1)] for x, y in main.exterior.coords],
        "interior_wall_length_px": round(int_len, 1),  # all floors drawn on the sheet
        "exterior_doors": ext_doors,
    })
    return out


def annotate(img: Image.Image, dets) -> Image.Image:
    im = img.convert("RGB").copy()
    dr = ImageDraw.Draw(im, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, im.width // 110))
    except Exception:
        font = ImageFont.load_default()
    for d in sorted(dets, key=lambda d: not d["cls"].startswith("room_")):
        x0, y0, x1, y1 = d["box"]
        c = d["cls"]
        if c.startswith("room_"):
            dr.rectangle([x0, y0, x1, y1], outline=ROOM_COLOR + (255,), fill=ROOM_COLOR + (28,), width=2)
            dr.text((x0 + 4, y0 + 2), c[5:], fill=ROOM_COLOR + (255,), font=font)
        elif c == "wall":
            dr.rectangle([x0, y0, x1, y1], fill=(255, 200, 0, 90))
        else:
            col = PALETTE.get(c, ICON_COLOR)
            dr.rectangle([x0, y0, x1, y1], outline=col + (255,), width=3)
            if c not in ("door", "window"):
                dr.text((x0, y1 + 1), c, fill=col + (255,), font=font)
    return im
