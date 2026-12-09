"""Cost agent (deterministic): prices the bill of quantities from the knowledge base."""
from .. import kb


def price(lines, tier, region):
    m = kb.materials()
    factor = m["regions"].get(region, 1.0)
    waste = m["markups"]["waste_factor_pct"]
    boq, by_cat = [], {}
    for l in lines:
        it = kb.item(l["item_id"])
        rate = it["tiers"][tier]
        w = waste.get(it["category"], 0) / 100
        mat = l["qty"] * rate["material"] * (1 + w) * factor
        lab = l["qty"] * rate["labor"] * factor
        row = {**l, "unit": it["unit"], "category": it["category"], "item_name": it["name"],
               "unit_material": round(rate["material"] * factor, 2), "unit_labor": round(rate["labor"] * factor, 2),
               "waste_pct": round(w * 100), "material": round(mat), "labor": round(lab), "total": round(mat + lab)}
        boq.append(row)
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + row["total"]
    direct = sum(r["total"] for r in boq)
    mk = m["markups"]
    gc = direct * mk["general_conditions_pct"] / 100
    op = (direct + gc) * mk["overhead_profit_pct"] / 100
    cont = (direct + gc + op) * mk["contingency_pct"] / 100
    total = direct + gc + op + cont
    return {
        "boq": boq,
        "by_category": {k: round(v) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        "direct": round(direct), "material_total": sum(r["material"] for r in boq), "labor_total": sum(r["labor"] for r in boq),
        "general_conditions": round(gc), "overhead_profit": round(op), "contingency": round(cont),
        "total": round(total), "region_factor": factor, "tier": tier, "region": region,
        "markup_pcts": {k: mk[k] for k in ("general_conditions_pct", "overhead_profit_pct", "contingency_pct")},
    }
