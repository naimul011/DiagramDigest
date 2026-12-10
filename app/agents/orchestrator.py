"""Orchestrator: runs the agent pipeline and streams progress events.

  Vision Agent (VLM) ─┐
                      ├─> Takeoff (rules) ─> Reconciler (LLM) ─> Materials (RAG+LLM) ─> Cost ─> Reviewer (LLM)
  Detector Agent (YOLO)┘
"""
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .. import config, detector
from . import cost as cost_mod
from . import materials_agent, reconcile_agent, review_agent, takeoff, vision_agent


def run(image, emit, vision_model=None, text_model=None, tier="standard", region="US-national",
        storey_height=2.7, user_area=None, use_detector=True, scope="new build"):
    prov = config.provider()
    vision_model = vision_model if vision_model in prov["vision_choices"] else prov["vision"]
    text_model = text_model or prov["text"]
    t0 = time.time()
    usage = {}

    def step(agent, status, msg, data=None):
        emit({"agent": agent, "status": status, "message": msg, "data": data, "t": round(time.time() - t0, 1)})

    def track(name, u):
        if u:
            usage[name] = {"prompt": u.prompt_tokens, "completion": u.completion_tokens}

    # 1. Vision + detector in parallel
    step("vision", "running", f"Reading the drawing with {vision_model}")
    det_on = use_detector and detector.available()
    step("detector", "running" if det_on else "skipped",
         "Detecting walls, doors, windows, fixtures and rooms with YOLO" if det_on else
         "No trained detector weights found (models/floorplan_yolo.pt): VLM-only mode" if use_detector else "Disabled by user")
    with ThreadPoolExecutor(2) as ex:
        fv = ex.submit(vision_agent.run, image, vision_model)
        fd = ex.submit(detector.detect, image) if det_on else None
        det = None
        if fd:
            try:
                det = fd.result()
                n = len(det["detections"])
                step("detector", "done", f"{n} elements detected", det)
            except Exception as e:
                step("detector", "error", f"Detector failed: {e}")
        try:
            vision, u = fv.result()
            track("vision", u)
        except Exception as e:
            step("vision", "error", f"Vision model failed: {e}")
            raise
    step("vision", "done", f"{len(vision['rooms'])} rooms, drawing type: {vision.get('drawing_type')}", vision)

    # 2. Takeoff
    step("takeoff", "running", "Fusing VLM reading and detector geometry into metric quantities")
    q, meta = takeoff.compute(vision, det, storey_height=storey_height, user_area=user_area)
    step("takeoff", "done", f"GFA {q['gfa_m2']} m² ({meta['gfa_source']}); scale: {meta['scale_method']}", {"quantities": q, "meta": meta})

    # 3. Reconcile
    step("reconcile", "running", "Quantity-surveyor agent cross-checking quantities")
    try:
        q, recon, u = reconcile_agent.run(vision, det, q, meta, text_model, vision_model)
        track("reconcile", u)
        step("reconcile", "done", f"{len(recon['applied'])} overrides applied, {len(recon['rejected'])} rejected", recon)
    except Exception as e:
        recon = {"applied": [], "rejected": [], "checks": [], "error": str(e)}
        step("reconcile", "error", f"Reconciler failed, keeping rule-based quantities: {e}")

    if scope == "interior fit-out":
        for k in ("slab_m2", "roof_m2", "ext_wall_area_m2"):
            q[k] = 0
        step("reconcile", "done", f"Scope 'interior fit-out': slab, roof and facade excluded", recon)

    # 4. Materials
    step("materials", "running", "Matching components to knowledge-base assemblies")
    try:
        lines, assumptions, u = materials_agent.run(q, vision, tier, region, text_model)
        track("materials", u)
    except Exception as e:
        lines = materials_agent.lines_for(q)
        for l in lines:
            l["item_id"], l["spec"] = l["candidates"][0], ""
        assumptions = [f"Materials agent failed ({e}); default assemblies used"]
    step("materials", "done", f"{len(lines)} BOQ lines specified", {"assumptions": assumptions, "lines": lines})

    # 5. Cost
    step("cost", "running", f"Pricing BOQ ({tier}, {region})")
    cost = cost_mod.price(lines, tier, region)
    step("cost", "done", f"Total ${cost['total']:,}", cost)

    # 6. Review
    step("review", "running", "Chief-estimator agent reviewing the estimate")
    try:
        review, u = review_agent.run(vision, meta, recon, q, cost, text_model)
        track("review", u)
    except Exception as e:
        review = {"confidence": "low", "issues": [f"Review agent failed: {e}"], "summary": "",
                  "range_low": round(cost["total"] * 0.7), "range_high": round(cost["total"] * 1.5),
                  "cost_per_m2": round(cost["total"] / q["gfa_m2"]) if q.get("gfa_m2") else None}
    step("review", "done", f"Confidence: {review.get('confidence')}", review)

    return {
        "vision": vision, "detector": det, "quantities": q, "takeoff_meta": meta, "reconcile": recon,
        "assumptions": assumptions, "cost": cost, "review": review,
        "scope": scope, "models": {"provider": prov["name"], "vision": vision_model, "text": text_model, "detector": str(config.DETECTOR_WEIGHTS) if det else None},
        "usage": usage, "elapsed_s": round(time.time() - t0, 1),
    }
