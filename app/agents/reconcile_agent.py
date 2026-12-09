"""Takeoff reconciler: an LLM quantity surveyor checks the fused quantities and
may override individual fields, with a stated reason. Overrides are bounded."""
import json

from .. import kb, llm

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

Computed quantities:
{quantities}

Return:
{{"overrides": {{"<quantity field>": {{"value": number, "reason": "why"}}}},
  "checks": ["one line per consistency check you made"]}}
Use only field names that exist in the computed quantities. Return an empty overrides object if all is consistent.
Keep every string under 30 words and give at most 8 checks."""

LIMIT = 3.0  # an override may not change a value by more than this factor


def run(vision, det, quantities, meta, model):
    rules = "\n\n".join(c["text"] for c in kb.search("quantity takeoff rules wall area perimeter scale doors windows", k=3, source="knowledge.md"))
    slim_vision = {k: vision.get(k) for k in ("rooms", "components", "stated_total_area_m2", "overall_dimensions_m", "storeys_shown", "uncertainties")}
    data, usage = llm.chat_json(SYSTEM, PROMPT.format(
        rules=rules, vision=json.dumps(slim_vision)[:8000],
        det_counts=json.dumps(det["counts"]) if det else "null",
        agreement=json.dumps(meta["count_agreement"]),
        scale=json.dumps({k: meta[k] for k in ("px_per_m", "scale_method", "scale_candidates", "gfa_source", "wall_source")}),
        quantities=json.dumps(quantities)), model=model, max_tokens=2500)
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
        q[field] = round(new, 1) if isinstance(old, float) else int(round(new))
        applied.append({"field": field, "from": old, "to": q[field], "reason": o.get("reason", "")})
    return q, {"applied": applied, "rejected": rejected, "checks": data.get("checks", [])}, usage
