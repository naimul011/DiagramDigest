"""Vision agent: a VLM reads the drawing and returns a structured breakdown."""
from .. import kb, llm

ROOM_TYPES = ["living", "bedroom", "kitchen", "dining", "bath", "wc", "sauna", "utility", "entry", "corridor",
              "closet", "storage", "garage", "technical", "outdoor", "stairs", "office", "other"]

SYSTEM = """You are the Vision Agent in a multi-agent construction cost estimating system.
You are an expert architect and quantity surveyor reading a 2D architectural drawing (floor plan / blueprint).
Extract only what the drawing shows. Read every text label, room area and dimension string carefully.
When something has to be estimated, say so in the *_source fields. Reply with ONE JSON object and nothing else."""

PROMPT = """Break this architectural drawing into its components.

Reference notes from the knowledge base:
{notes}

Return JSON with exactly this shape (use null where unknown; numbers in metres / square metres):
{{
  "drawing_type": "floor plan | site plan | elevation | section | blueprint sheet | sketch | other",
  "building_type": "apartment | detached house | townhouse | office | retail | other",
  "label_language": "e.g. Finnish, English",
  "storeys_shown": 1,
  "units_in_drawing": "metric | imperial | none",
  "stated_total_area_m2": null,
  "stated_gross_area_m2": null,
  "overall_dimensions_m": {{"width": null, "depth": null, "source": "dimension string | estimated | null"}},
  "building_bbox_norm": [x0, y0, x1, y1],
  "scale_evidence": ["quote dimension strings / area labels you used"],
  "rooms": [
    {{"label": "text on plan", "type": one of {room_types}, "area_m2": 12.5,
      "area_source": "label | dimensions | estimated", "dims_m": [w, d] or null,
      "bbox_norm": [x0, y0, x1, y1]}}
  ],
  "components": {{
    "doors_interior": 0, "doors_exterior": 0, "windows": 0, "toilets": 0, "sinks": 0,
    "bathtubs": 0, "showers": 0, "kitchens": 0, "kitchen_run_m": null, "appliances": 0,
    "closets": 0, "fireplaces": 0, "saunas": 0, "stairs": 0, "balconies": 0
  }},
  "construction": {{"exterior_wall": "masonry | woodframe | concrete | unknown", "roof_visible": false,
                    "notes": "wall thickness / hatching / anything indicating materials"}},
  "observations": ["short factual notes useful for estimating"],
  "uncertainties": ["what you could not read or had to assume"]
}}
bbox_norm values are integers 0-1000 relative to image width/height (x0,y0 = top-left).
stated_total_area_m2 is a total living/net area printed on the sheet (not a sum you computed). If two totals are printed
as "A/B m²" (Nordic listings: living area / gross floor area, e.g. "150/189 m²"), put A in stated_total_area_m2 and
B in stated_gross_area_m2; also use stated_gross_area_m2 for anything labelled gross area, kerrosala or GFA.
List every room, including balconies (type outdoor). Count every door swing and every window symbol."""


def run(image, model: str):
    notes = "\n\n".join(c["text"] for c in kb.search("reading floor plans symbols scale CubiCasa labels room", k=3, source="knowledge.md"))
    data, usage = llm.chat_json(SYSTEM, PROMPT.format(notes=notes, room_types=ROOM_TYPES), model=model,
                                images=[image], max_tokens=6000)
    data.setdefault("rooms", [])
    data.setdefault("components", {})
    for r in data["rooms"]:
        if r.get("type") not in ROOM_TYPES:
            r["type"] = "other"
    return data, usage
