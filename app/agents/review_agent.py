"""Reviewer agent: sanity-checks the estimate against benchmarks and writes the summary."""
import json

from .. import kb, llm

SYSTEM = """You are the Review Agent (chief estimator) in a multi-agent construction estimating system.
Check the estimate for errors and plausibility against the benchmarks, rate the confidence, and write a short
summary for a client. Be specific and honest about uncertainty. Reply with ONE JSON object."""

PROMPT = """Benchmarks and estimate classes:
{bench}

Drawing reading: {vision}
Scale and takeoff notes: {meta}
Reconciler changes: {recon}
Key quantities: {q}
Cost summary: {cost}
Cost per m² GFA: {per_m2}

Return {{"confidence": "low | medium | high",
         "estimate_class": "Class 4 | Class 5",
         "range_low_pct": -30, "range_high_pct": 50,
         "issues": ["specific problems or risks, most important first"],
         "recommendations": ["what information would tighten the estimate"],
         "summary": "3-5 sentences for the client"}}
Keep issues and recommendations to at most 6 items each, under 30 words per item."""


def run(vision, meta, recon, q, cost, model):
    bench = "\n\n".join(c["text"] for c in kb.search("cost structure markups benchmark per m2 estimate class accuracy", k=2, source="knowledge.md"))
    per_m2 = cost["total"] / q["gfa_m2"] if q.get("gfa_m2") else None
    slim_cost = {k: cost[k] for k in ("by_category", "direct", "general_conditions", "overhead_profit", "contingency", "total", "region", "tier")}
    slim_cost["note"] = (f"All unit rates were already multiplied by the regional factor ×{cost['region_factor']} "
                         "before summing, so direct cost and total include it. Total = direct + general conditions + O&P + contingency.")
    data, usage = llm.chat_json(SYSTEM, PROMPT.format(
        bench=bench,
        vision=json.dumps({k: vision.get(k) for k in ("drawing_type", "building_type", "stated_total_area_m2", "stated_gross_area_m2", "uncertainties", "observations")})[:4000],
        meta=json.dumps({k: meta[k] for k in ("scale_method", "scale_candidates", "gfa_source", "wall_source", "notes", "count_agreement")}),
        recon=json.dumps(recon)[:3000], q=json.dumps(q), cost=json.dumps(slim_cost),
        per_m2=f"{per_m2:.0f} USD" if per_m2 else "n/a"), model=model, max_tokens=3500)
    lo = float(data.get("range_low_pct", -30))
    hi = float(data.get("range_high_pct", 50))
    lo, hi = max(min(lo, -10), -50), min(max(hi, 15), 100)
    data["range_low"] = round(cost["total"] * (1 + lo / 100))
    data["range_high"] = round(cost["total"] * (1 + hi / 100))
    data["cost_per_m2"] = round(per_m2) if per_m2 else None
    return data, usage
