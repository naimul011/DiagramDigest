"""Takeoff reconciler: an LLM quantity surveyor checks the fused quantities and
may override individual fields, with a stated reason. Overrides are bounded."""
import json

from .. import config, kb, llm

SYSTEM = """You are the Quantity Takeoff Agent (a senior quantity surveyor) in a multi-agent estimating system.
You receive (a) the Vision Agent's reading of a floor plan, (b) the object detector's counts and geometry,
and (c) quantities computed by deterministic rules. Check them for consistency and against the rules.
Only override a field when the evidence clearly supports a different value. Reply with ONE JSON object."""

PROMPT = """Estimating rules from the knowledge base:
{rules}

Vision Agent reading (rooms, components):
{vision}

Detector counts (null = detector not available): {det_counts}
Count agreement VLM vs detector: {agreement}
Scale: {scale}
Measured accuracy of each source (mean absolute count error per plan; lower is better): {accuracy}
Where the detector is more accurate, keep its count unless the detector clearly missed or doubled an element.
Footprint, floor area and wall lengths were measured from the drawing's geometry at the derived scale: do not replace
them with rules of thumb or with width × depth of the bounding box (plans are rarely rectangular). Treat dimensions the
Vision Agent marks as "estimated" as weak evidence.

Computed quantities:
{quantities}

Return:
{{"overrides": {{"<quantity field>": {{"value": number, "reason": "why"}}}},
  "checks": ["one line per consistency check you made"]}}
Use only field names that exist in the computed quantities. Return an empty overrides object if all is consistent.
Keep every string under 30 words and give at most 8 checks."""

LIMIT = 3.0  # an override may not change a value by more than this factor
AREA_FIELDS = {"gfa_m2", "footprint_m2", "slab_m2", "roof_m2"}
WALL_FIELDS = {"ext_wall_length_m", "int_wall_length_m", "ext_wall_area_m2", "int_wall_area_m2"}


def _geom_limit(field, meta, det):
    """How far the LLM may move a measured geometric quantity (None = only the ×3 guard).
    A user-entered floor area is fixed. With detector geometry, the floor area may move 10% when
    2+ independent scale estimates agree (within 10%), 25% otherwise; wall quantities 25%."""
    if field in ("gfa_m2",) and meta.get("gfa_source", "").startswith(("user", "stated gross")):
        return 0.0
    if not det or field not in AREA_FIELDS | WALL_FIELDS:
        return None
    if field in WALL_FIELDS:
        return 0.25
    px = meta.get("px_per_m")
    agree = sum(1 for c in meta.get("scale_candidates") or [] if px and abs(c["px_per_m"] - px) / px <= 0.10)
    return 0.10 if agree >= 2 else 0.25


COUNT_METRIC = {"doors_interior": "doors", "doors_exterior": "doors", "windows": "windows", "toilets": "toilets", "sinks": "sinks"}


def _detector_better(metric, vision_model):
    det = config.COUNT_MAE["detector"].get(metric)
    vlm = (config.COUNT_MAE.get(vision_model) or {}).get(metric)
    return det is not None and (vlm is None or det <= vlm)  # unknown vision model: trust the measured detector


def run(vision, det, quantities, meta, model, vision_model=None):
    rules = "\n\n".join(c["text"] for c in kb.search("quantity takeoff rules wall area perimeter scale doors windows", k=3, source="knowledge.md"))
    slim_vision = {k: vision.get(k) for k in ("rooms", "components", "stated_total_area_m2", "stated_gross_area_m2", "overall_dimensions_m", "storeys_shown", "uncertainties")}
    data, usage = llm.chat_json(SYSTEM, PROMPT.format(
        rules=rules, vision=json.dumps(slim_vision)[:8000],
        det_counts=json.dumps(det["counts"]) if det else "null",
        agreement=json.dumps(meta["count_agreement"]),
        scale=json.dumps({k: meta[k] for k in ("px_per_m", "scale_method", "scale_candidates", "gfa_source", "wall_source")}),
        quantities=json.dumps(quantities),
        accuracy=json.dumps({"detector": config.COUNT_MAE["detector"],
                             "vision model": config.COUNT_MAE.get(vision_model) or "not measured"}) if det else "detector not used"),
        model=model, max_tokens=2500)
    applied, rejected = [], []
    q = dict(quantities)
    for field, o in (data.get("overrides") or {}).items():
        try:
            new = float(o["value"])
        except Exception:
            continue
        old = q.get(field)
        if old is None or new < 0:
            rejected.append({"field": field, "value": o.get("value"), "reason": "unknown field or negative"})
            continue
        if old and not (old / LIMIT <= new <= old * LIMIT) and old > 2:
            rejected.append({"field": field, "value": new, "reason": f"change from {old} exceeds ×{LIMIT} guard"})
            continue
        metric = COUNT_METRIC.get(field)
        if det and metric and old and _detector_better(metric, vision_model) and abs(new - old) > 0:
            d, v = config.COUNT_MAE["detector"][metric], (config.COUNT_MAE.get(vision_model) or {}).get(metric, "not measured")
            rejected.append({"field": field, "value": new, "reason": f"detector is the more accurate source for {metric} (error {d} vs {v} per plan)"})
            continue
        lim = _geom_limit(field, meta, det)
        if lim is not None and old and abs(new - old) / old > lim:
            why = ("user-entered floor area is fixed" if lim == 0 else
                   f"measured from the drawing; overrides limited to ±{round(lim * 100)}%")
            rejected.append({"field": field, "value": new, "reason": why})
            continue
        q[field] = round(new, 1) if isinstance(old, float) else int(round(new))
        applied.append({"field": field, "from": old, "to": q[field], "reason": o.get("reason", "")})
    return q, {"applied": applied, "rejected": rejected, "checks": data.get("checks", [])}, usage
