"""Convert CubiCasa5K (model.svg polygons) into a YOLO detection dataset.

usage: python training/prepare_cubicasa.py data/raw/cubicasa5k data/yolo_cubicasa
The SVG coordinates match F1_scaled.png, so that image is used.
"""
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.detector import CLASSES  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
NS = "{http://www.w3.org/2000/svg}"
CID = {c: i for i, c in enumerate(CLASSES)}

ICON_MAP = [  # (substring in FixedFurniture class, our class)
    ("toilet", "toilet"), ("sink", "sink"), ("bathtub", "bathtub"), ("shower", "shower"),
    ("closet", "closet"), ("electricalappliance", "appliance"), ("fireplace", "fireplace"),
    ("saunabench", "sauna_bench"), ("chimney", "chimney"),
]
ROOM_MAP = [
    ("living", "room_living"), ("dining", "room_living"), ("bedroom", "room_bedroom"),
    ("kitchen", "room_kitchen"), ("bath", "room_bath"), ("sauna", "room_bath"), ("toilet", "room_bath"),
    ("entry", "room_entry"), ("hall", "room_entry"), ("corridor", "room_entry"), ("draughtlobby", "room_entry"),
    ("storage", "room_storage"), ("closet", "room_storage"), ("walkin", "room_storage"),
    ("outdoor", "room_outdoor"), ("balcony", "room_outdoor"), ("terrace", "room_outdoor"),
    ("garage", "room_garage"), ("carport", "room_garage"),
]


def parse_points(s):
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", s or "")]
    return list(zip(v[0::2], v[1::2]))


def parse_transform(t):
    """Return a function mapping (x, y) for matrix()/translate() transforms."""
    if not t:
        return None
    m = re.search(r"matrix\(([^)]+)\)", t)
    if m:
        a, b, c, d, e, f = [float(x) for x in re.split(r"[ ,]+", m.group(1).strip())]
        return lambda x, y: (a * x + c * y + e, b * x + d * y + f)
    m = re.search(r"translate\(([^)]+)\)", t)
    if m:
        p = [float(x) for x in re.split(r"[ ,]+", m.group(1).strip())]
        tx, ty = p[0], (p[1] if len(p) > 1 else 0)
        return lambda x, y: (x + tx, y + ty)
    return None


def first_polygon(g, cls_name=None):
    for el in g.iter(NS + "polygon"):
        if cls_name is None or el.get("class") == cls_name:
            return parse_points(el.get("points"))
    return None


def classify(g):
    cls = (g.get("class") or "").strip()
    gid = (g.get("id") or "").strip()
    low = cls.lower().replace(" ", "")
    if gid == "Wall" or cls.startswith("Wall"):
        return "wall"
    if gid == "Railing" or cls.startswith("Railing"):
        return "railing"
    if gid == "Door" or cls.startswith("Door"):
        return "door"
    if gid == "Window" or cls.startswith("Window"):
        return "window"
    if cls.startswith("Stairs") or gid == "Stairs":
        return "stairs"
    if cls.startswith("FixedFurniture"):
        for k, v in ICON_MAP:
            if k in low:
                return v
        return None
    if cls.startswith("Space"):
        for k, v in ROOM_MAP:
            if k in low:
                return v
        return "room_other"
    return None


def boxes_for(svg_path, stats):
    root = ET.parse(svg_path).getroot()
    out = []
    # Walk with parent transforms (CubiCasa usually has none on the main groups, icons sometimes do).
    def walk(node, tf):
        t = parse_transform(node.get("transform"))
        if t and tf:
            cur = (lambda f, g: (lambda x, y: f(*g(x, y))))(tf, t)
        else:
            cur = t or tf
        if node.tag == NS + "g":
            c = classify(node)
            raw = (node.get("class") or node.get("id") or "").strip()
            if raw:
                stats["raw"][raw] += 1
            if c:
                pts = first_polygon(node, "BoundaryPolygon") if c in dict(ICON_MAP).values() else None
                pts = pts or first_polygon(node)
                if pts:
                    if cur:
                        pts = [cur(x, y) for x, y in pts]
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    out.append((c, min(xs), min(ys), max(xs), max(ys)))
                if c in ("door", "window", "wall", "railing", "stairs") or c.startswith("room_") or c in dict(ICON_MAP).values():
                    # doors/windows nest inside walls in CubiCasa: keep walking children for those
                    if c == "wall":
                        for ch in node:
                            walk(ch, cur)
                    return
        for ch in node:
            walk(ch, cur)
    walk(root, None)
    return out


def main(src, dst, max_side=1600):
    src, dst = Path(src), Path(dst)
    splits = {}
    for s in ("train", "val", "test"):
        f = src / f"{s}.txt"
        splits[s] = [l.strip().strip("/") for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    if not any(splits.values()):  # no split files: random 85/10/5
        dirs = [str(p.parent.relative_to(src)) for p in src.rglob("model.svg")]
        random.Random(0).shuffle(dirs)
        n = len(dirs)
        splits = {"train": dirs[: int(.85 * n)], "val": dirs[int(.85 * n): int(.95 * n)], "test": dirs[int(.95 * n):]}
    stats = {"raw": Counter(), "cls": Counter(), "images": Counter(), "skipped": 0}
    for s, dirs in splits.items():
        (dst / "images" / s).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / s).mkdir(parents=True, exist_ok=True)
        for d in dirs:
            folder = src / d
            img_p, svg_p = folder / "F1_scaled.png", folder / "model.svg"
            if not img_p.exists() or not svg_p.exists():
                stats["skipped"] += 1
                continue
            try:
                im = Image.open(img_p)
                W, H = im.size
                bxs = boxes_for(svg_p, stats)
            except Exception as e:
                print("skip", d, e)
                stats["skipped"] += 1
                continue
            name = d.replace("/", "_")
            lines = []
            for c, x0, y0, x1, y1 in bxs:
                x0, x1 = max(0, x0), min(W, x1)
                y0, y1 = max(0, y0), min(H, y1)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                lines.append(f"{CID[c]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                stats["cls"][c] += 1
            (dst / "labels" / s / f"{name}.txt").write_text("\n".join(lines))
            out_img = dst / "images" / s / f"{name}.png"
            if max(W, H) > max_side:
                k = max_side / max(W, H)
                im.convert("RGB").resize((round(W * k), round(H * k)), Image.LANCZOS).save(out_img)
            else:
                shutil.copy(img_p, out_img)
            stats["images"][s] += 1
    (dst / "data.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    stats["raw"] = dict(stats["raw"].most_common(80))
    (dst / "stats.json").write_text(json.dumps(stats, indent=1, default=dict))
    print(json.dumps({"images": stats["images"], "cls": stats["cls"], "skipped": stats["skipped"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
