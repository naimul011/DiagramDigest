"""Quantity takeoff: fuse the VLM reading with detector geometry into metric quantities.

Deterministic rules (see kb/knowledge.md "Quantity takeoff rules"). The LLM
reconciler (reconcile_agent) may later override individual fields with reasons.
"""
import math
import statistics

FINISH_BY_ROOM = {
    "bath": "tile", "wc": "tile", "sauna": "tile", "utility": "tile", "kitchen": "tile",
    "living": "wood", "bedroom": "wood", "dining": "wood", "entry": "wood", "corridor": "wood",
    "closet": "wood", "office": "wood", "other": "wood", "stairs": "wood",
    "storage": "concrete", "garage": "concrete", "technical": "concrete",
    "outdoor": "deck",
}
WET = {"bath", "wc", "sauna", "utility"}
DOOR_WIDTH_M = 0.85


def _scale_candidates(vision, det, user_area=None):
    """Each candidate is pixels-per-metre at the ORIGINAL image resolution."""
    cands = []
    n = max(1, int(vision.get("storeys_shown") or 1))  # the detected footprint is ONE storey
    if user_area and det and det.get("footprint_area_px"):
        cands.append(("user-entered floor area vs detected footprint", math.sqrt(det["footprint_area_px"] / (user_area / n)), 1.0))
    W, H = det["image_size"] if det else (None, None)
    rooms = vision.get("rooms", [])
    net_label = sum(r["area_m2"] for r in rooms if r.get("area_m2") and r.get("type") != "outdoor"
                    and r.get("area_source") in ("label", "dimensions"))
    stated = vision.get("stated_total_area_m2")
    gross = vision.get("stated_gross_area_m2")
    if det and det.get("footprint_area_px"):
        if gross:
            cands.append(("stated gross floor area vs detected footprint", math.sqrt(det["footprint_area_px"] / (gross / n)), 0.95))
        if stated:
            cands.append(("stated total area vs detected footprint", math.sqrt(det["footprint_area_px"] / (stated * 1.12 / n)), 0.9))
        indoor_rooms = [r for r in rooms if r.get("type") != "outdoor"]
        labelled = [r for r in indoor_rooms if r.get("area_m2") and r.get("area_source") in ("label", "dimensions")]
        if net_label > 5 and len(labelled) >= 0.7 * max(len(indoor_rooms), 1):  # only if most rooms are labelled
            cands.append(("labelled room areas vs detected footprint", math.sqrt(det["footprint_area_px"] / (net_label * 1.15 / n)), 0.85))
        od = vision.get("overall_dimensions_m") or {}
        bb = det.get("footprint_bbox_px")
        if bb and od.get("width") and od.get("source") == "dimension string":
            cands.append(("overall dimension string vs footprint width", (bb[2] - bb[0]) / od["width"], 0.95))
    if det:
        doors = [max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) for d in det["detections"] if d["cls"] == "door"]
        if len(doors) >= 3:
            cands.append(("median door width (0.85 m standard)", statistics.median(doors) / DOOR_WIDTH_M, 0.5))
    # VLM room boxes vs labelled areas (no detector needed)
    if W:
        ratios = []
        for r in rooms:
            bb, a = r.get("bbox_norm"), r.get("area_m2")
            if bb and a and r.get("area_source") == "label" and len(bb) == 4:
                apx = (bb[2] - bb[0]) / 1000 * W * (bb[3] - bb[1]) / 1000 * H
                if apx > 0:
                    ratios.append(math.sqrt(apx / a))
        if len(ratios) >= 3:
            cands.append(("VLM room boxes vs labelled areas", statistics.median(ratios), 0.4))
    return cands


def compute(vision, det, storey_height=2.7, user_area=None):
    rooms = [r for r in vision.get("rooms", []) if r.get("area_m2")]
    comp = vision.get("components", {})
    notes = []

    cands = _scale_candidates(vision, det, user_area)
    px_per_m, scale_method = None, "none"
    if cands:
        # Strong evidence (user input, stated areas, labelled rooms, dimension strings) is never outvoted
        # by weak estimates (door widths, VLM boxes): weak ones decide only when nothing strong exists.
        strong = [c for c in cands if c[2] >= 0.85]
        pool = strong or cands
        for c in cands:
            if c not in pool:
                notes.append(f"Weak scale estimate not used: {c[0]} ({c[1]:.1f} px/m)")
        considered = pool
        if len(considered) >= 3:  # consensus: drop estimates >25% away from the median
            med = statistics.median(c[1] for c in considered)
            pool = [c for c in considered if abs(c[1] / med - 1) <= 0.25] or considered
            for c in considered:
                if c not in pool:
                    notes.append(f"Scale outlier ignored: {c[0]} ({c[1]:.1f} px/m vs median {med:.1f})")
        best = max(pool, key=lambda c: c[2])
        px_per_m, scale_method = best[1], best[0]
        spread = [c[1] for c in pool]
        if len(spread) > 1:
            cv = statistics.pstdev(spread) / statistics.mean(spread)
            notes.append(f"{len(pool)} scale estimates agree within ±{cv * 100:.0f}%")

    # Floor areas
    indoor = [r for r in rooms if r.get("type") != "outdoor"]
    net_area = sum(r["area_m2"] for r in indoor)
    stated = vision.get("stated_total_area_m2")
    gross = vision.get("stated_gross_area_m2")
    storeys = max(1, int(vision.get("storeys_shown") or 1))
    footprint_m2 = None
    if det and det.get("footprint_area_px") and px_per_m:
        footprint_m2 = det["footprint_area_px"] / px_per_m ** 2
    if user_area:
        gfa, gfa_source = float(user_area), "user-entered floor area"
    elif gross:  # printed gross floor area beats footprint × storeys (upper floors are often smaller)
        gfa, gfa_source = float(gross), "stated gross floor area on the drawing"
    elif footprint_m2:
        gfa_source = f"detected footprint ({scale_method})" + (f" × {storeys} storeys" if storeys > 1 else "")
        gfa = footprint_m2 * storeys
    elif stated:
        gfa, gfa_source = stated * 1.12, "stated (net) area × 1.12"
    elif net_area:
        gfa, gfa_source = net_area * 1.15, "sum of room areas × 1.15"
    else:
        gfa, gfa_source = 80.0, "default assumption (no area could be read)"
        notes.append("No area could be read: assumed 80 m². Enter the floor area manually for a real estimate.")
    footprint = gfa / storeys  # ground-floor footprint (slab, roof)

    # If room areas don't add up to the GFA, scale finish areas proportionally.
    finish = {"tile": 0.0, "wood": 0.0, "concrete": 0.0, "deck": 0.0}
    wet_perimeter = 0.0
    for r in rooms:
        finish[FINISH_BY_ROOM.get(r["type"], "wood")] += r["area_m2"]
        if r["type"] in WET:
            wet_perimeter += 4 * math.sqrt(r["area_m2"])
    indoor_finish = finish["tile"] + finish["wood"] + finish["concrete"]
    target_net = gfa / 1.12
    if indoor_finish > 0:
        k = target_net / indoor_finish
        if abs(k - 1) > 0.15:
            notes.append(f"Room areas scaled ×{k:.2f} so they match the detected net area")
        for key in ("tile", "wood", "concrete"):
            finish[key] *= k
    else:
        finish["wood"], finish["tile"] = target_net * 0.8, target_net * 0.2

    # Walls
    if det and det.get("footprint_perimeter_px") and px_per_m:
        ext_len = det["footprint_perimeter_px"] / px_per_m
        # wall boxes cover every floor drawn on the sheet; express interior walls per storey
        int_len = det["interior_wall_length_px"] / px_per_m / max(det.get("floors_detected", 1), 1)
        wall_source = "detector geometry"
        lo, hi = 0.25 * footprint, 0.9 * footprint
        if not lo <= int_len <= hi:
            notes.append(f"Detected interior wall length {int_len:.0f} m looks off for {gfa:.0f} m²; clamped")
            int_len = min(max(int_len, lo), hi)
    else:
        ext_len = 4 * math.sqrt(footprint) * 1.15
        int_len = 0.55 * footprint
        wall_source = "rule of thumb from floor area"

    def pick(key, det_key):
        v_vlm = comp.get(key) or 0
        v_det = det["counts"].get(det_key, 0) if det else None
        return (v_det if v_det else v_vlm), v_vlm, v_det

    counts, agreement = {}, {}
    for key, dk in [("windows", "window"), ("toilets", "toilet"), ("sinks", "sink"), ("bathtubs", "bathtub"),
                    ("showers", "shower"), ("closets", "closet"), ("appliances", "appliance"),
                    ("fireplaces", "fireplace"), ("stairs", "stairs")]:
        counts[key], v, d = pick(key, dk)
        agreement[key] = {"vlm": v, "detector": d}
    if det and px_per_m:  # detector finds closet modules: convert to ~1.2 m wardrobe units
        run = sum(max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) for d in det["detections"] if d["cls"] == "closet")
        if run:
            counts["closets"] = max(1, round(run / px_per_m / 1.2))
            notes.append(f"Closets: {run / px_per_m:.1f} m of detected closet modules = {counts['closets']} units of 1.2 m")
    total_doors_vlm = (comp.get("doors_interior") or 0) + (comp.get("doors_exterior") or 0)
    total_doors_det = det["counts"].get("door", 0) if det else None
    total_doors = total_doors_det or total_doors_vlm
    ext_doors = (det or {}).get("exterior_doors") or comp.get("doors_exterior") or 1
    ext_doors = max(1, min(ext_doors, total_doors or 1))
    counts["doors_exterior"] = ext_doors
    counts["doors_interior"] = max(0, (total_doors or 0) - ext_doors)
    agreement["doors"] = {"vlm": total_doors_vlm, "detector": total_doors_det}
    counts["saunas"] = comp.get("saunas") or sum(1 for r in rooms if r["type"] == "sauna")
    kitchens = comp.get("kitchens") or sum(1 for r in rooms if r["type"] == "kitchen") or 1
    counts["kitchen_run_m"] = comp.get("kitchen_run_m") or 4.0 * kitchens
    if not counts["toilets"]:
        counts["toilets"] = max(1, sum(1 for r in rooms if r["type"] in ("bath", "wc")))
        notes.append("No toilets found: assumed one per bathroom")
    if not counts["sinks"]:
        counts["sinks"] = counts["toilets"]

    ext_wall_area = max(ext_len * storey_height * storeys - counts["windows"] * 1.4 - ext_doors * 2.0, 0)
    int_wall_area = max(int_len * storey_height * storeys - counts["doors_interior"] * 1.8, 0)
    wet_wall_tile = wet_perimeter * 2.1
    paint = max(int_wall_area * 2 + ext_wall_area + gfa * 0.9 - wet_wall_tile, 0)

    q = {
        "gfa_m2": gfa, "footprint_m2": footprint, "storeys": storeys, "storey_height_m": storey_height,
        "ext_wall_length_m": ext_len, "int_wall_length_m": int_len,
        "ext_wall_area_m2": ext_wall_area, "int_wall_area_m2": int_wall_area,
        "floor_tile_m2": finish["tile"], "floor_wood_m2": finish["wood"], "floor_concrete_m2": finish["concrete"],
        "deck_m2": finish["deck"], "wall_tile_m2": wet_wall_tile, "ceiling_m2": gfa * 0.9, "paint_m2": paint,
        "roof_m2": footprint, "slab_m2": footprint, **counts,
    }
    q = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in q.items()}
    meta = {
        "px_per_m": round(px_per_m, 2) if px_per_m else None,
        "scale_method": scale_method,
        "scale_candidates": [{"method": m, "px_per_m": round(v, 2), "weight": w} for m, v, w in cands],
        "gfa_source": gfa_source, "wall_source": wall_source,
        "net_room_area_m2": round(net_area, 1), "count_agreement": agreement, "notes": notes,
    }
    return q, meta
