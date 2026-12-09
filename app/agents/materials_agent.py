"""Materials agent: maps each quantity line to a knowledge-base assembly (RAG) and
writes a short material specification for it."""
import json

from .. import kb, llm

# quantity field -> (line label, candidate KB item ids)
LINES = [
    ("slab_m2", "Foundation / ground slab", ["slab_foundation"]),
    ("ext_wall_area_m2", "Exterior walls (net of openings)", ["ext_wall_woodframe", "ext_wall_masonry"]),
    ("int_wall_area_m2", "Interior partitions (net of doors)", ["int_wall_partition"]),
    ("roof_m2", "Roof", ["roof_pitched"]),
    ("ceiling_m2", "Ceilings", ["ceiling_drywall"]),
    ("floor_wood_m2", "Floor finish, dry rooms", ["floor_wood"]),
    ("floor_tile_m2", "Floor finish, wet rooms and kitchen", ["floor_tile"]),
    ("floor_concrete_m2", "Floor finish, storage/garage/technical", ["floor_concrete_sealed"]),
    ("deck_m2", "Balconies / terraces", ["deck_outdoor"]),
    ("wall_tile_m2", "Wall tiling, wet rooms", ["wall_tile"]),
    ("paint_m2", "Painting walls and ceilings", ["paint_walls"]),
    ("doors_interior", "Interior doors", ["door_interior"]),
    ("doors_exterior", "Exterior doors", ["door_exterior"]),
    ("windows", "Windows", ["window"]),
    ("toilets", "Toilets", ["fx_toilet"]),
    ("sinks", "Sinks / basins", ["fx_sink"]),
    ("bathtubs", "Bathtubs", ["fx_bathtub"]),
    ("showers", "Showers", ["fx_shower"]),
    ("kitchen_run_m", "Kitchen cabinets and worktop", ["fx_kitchen"]),
    ("appliances", "Appliances", ["fx_appliance"]),
    ("closets", "Built-in closets", ["fx_closet"]),
    ("fireplaces", "Fireplaces", ["fx_fireplace"]),
    ("saunas", "Sauna fit-out", ["fx_sauna"]),
    ("stairs", "Staircases", ["stairs"]),
    ("gfa_m2", "Electrical installation", ["mep_electrical"]),
    ("gfa_m2", "Plumbing installation", ["mep_plumbing"]),
    ("gfa_m2", "HVAC installation", ["mep_hvac"]),
]

SYSTEM = """You are the Materials Agent in a multi-agent construction estimating system.
For each bill-of-quantities line pick the most suitable knowledge-base assembly from the candidates given,
and write a one-line material specification appropriate to the quality tier and what the drawing shows.
Never invent item ids. Reply with ONE JSON object."""

PROMPT = """Quality tier: {tier}. Region: {region}.
Drawing construction clues: {construction}
Building: {building}

Knowledge-base excerpts:
{kb}

Lines (index, label, quantity, unit-candidates):
{lines}

Return {{"lines": [{{"index": 0, "item_id": "...", "spec": "materials, thickness, product grade"}}],
         "assumptions": ["material assumptions that matter for cost"]}}"""


def lines_for(q):
    out = []
    for field, label, cands in LINES:
        qty = q.get(field) or 0
        if qty > 0:
            out.append({"field": field, "label": label, "qty": qty, "candidates": cands})
    return out


def run(q, vision, tier, region, model):
    lines = lines_for(q)
    excerpts = []
    for query in ["exterior wall masonry timber frame", vision.get("construction", {}).get("notes") or "", "floor finish tile wood"]:
        excerpts += [c["text"] for c in kb.search(query, k=2)]
    item_txt = "\n".join(f"- {it['id']}: {it['name']} [{it['unit']}]" for it in kb.materials()["items"])
    listing = "\n".join(f"{i}. {l['label']} | {l['qty']} | {l['candidates']}" for i, l in enumerate(lines))
    data, usage = llm.chat_json(SYSTEM, PROMPT.format(
        tier=tier, region=region, construction=json.dumps(vision.get("construction", {})),
        building=f"{vision.get('building_type')} ({vision.get('label_language')} labels)",
        kb="\n".join(dict.fromkeys(excerpts)) + "\n\nAll items:\n" + item_txt, lines=listing), model=model, max_tokens=3000)
    by_idx = {int(x["index"]): x for x in data.get("lines", []) if "index" in x}
    for i, l in enumerate(lines):
        pick = by_idx.get(i, {})
        l["item_id"] = pick.get("item_id") if pick.get("item_id") in l["candidates"] else l["candidates"][0]
        l["spec"] = pick.get("spec") or kb.item(l["item_id"])["name"]
    return lines, data.get("assumptions", []), usage
