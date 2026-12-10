"""Local web interface: uvicorn app.server:app --port 8000"""
import io
import json
import queue
import threading
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import urllib.error
import urllib.request
from pydantic import BaseModel
from PIL import Image

from . import config, detector, kb, llm
from .agents import orchestrator

app = FastAPI(title="DiagramDigest")


@app.middleware("http")
async def no_stale_ui(request, call_next):
    """Make browsers revalidate the UI files, so an updated app.js/style.css is picked up at once."""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
WEB = config.ROOT / "web"
Image.MAX_IMAGE_PIXELS = 200_000_000


def load_image(data: bytes, filename: str) -> Image.Image:
    if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        pix = doc[0].get_pixmap(dpi=150)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    img = Image.open(io.BytesIO(data))
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, "white")
        img = img.convert("RGBA")
        bg.paste(img, mask=img.split()[-1])
        img = bg
    return img.convert("RGB")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/config")
def get_config():
    m = kb.materials()
    p = config.provider()
    return {"vision_models": p["vision_choices"], "default_vision_model": p["vision"], "text_model": p["text"],
            "provider": p["id"], "provider_name": p["name"],
            "providers": {pid: {"name": v["name"], "keys_url": v["keys_url"], "key_prefix": v["key_prefix"], "key_set": bool(config.KEYS[pid])}
                          for pid, v in config.PROVIDERS.items()}, "regions": list(m["regions"]), "tiers": list(m["quality_tiers"]),
            "tier_notes": m["quality_tiers"], "detector_available": detector.available(),
            "llm_key_set": bool(p["key"])}


class KeyIn(BaseModel):
    key: str
    provider: str = "groq"


@app.post("/api/key")
def set_key(body: KeyIn):
    """Validate an API key with its provider, save it to .env next to the app and make that
    provider active (JSON body only, so a cross-site form post cannot replace it)."""
    pid, key = body.provider, body.key.strip()
    if pid not in config.PROVIDERS:
        raise HTTPException(400, "Unknown provider.")
    prov = config.PROVIDERS[pid]
    if not key or len(key) > 300 or any(c.isspace() for c in key):
        raise HTTPException(400, "That does not look like an API key.")
    req = urllib.request.Request(prov["base_url"] + prov["check_path"],
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "DiagramDigest"})
    try:
        urllib.request.urlopen(req, timeout=15).close()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise HTTPException(400, f"{prov['name']} rejected this key. Copy it again from {prov['keys_url']}.")
    except (urllib.error.URLError, OSError):
        raise HTTPException(502, f"Could not reach {prov['name']} to check the key. Check your internet connection.")
    env = config.HOME / ".env"
    drop = (prov["key_env"] + "=", "DD_PROVIDER=")
    lines = [l for l in (env.read_text(encoding="utf-8").splitlines() if env.exists() else []) if not l.startswith(drop)]
    env.write_text("\n".join(lines + [f"{prov['key_env']}={key}", f"DD_PROVIDER={pid}"]) + "\n", encoding="utf-8")
    config.KEYS[pid] = key
    config.PROVIDER = pid
    llm.reset_client()
    return {"ok": True}


@app.get("/api/samples")
def samples():
    meta_f = config.SAMPLES_DIR / "samples.json"
    meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}
    out = []
    for p in sorted(config.SAMPLES_DIR.glob("*")):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
            out.append({"name": p.name, "url": f"/samples/{p.name}", **meta.get(p.name, {})})
    return out


@app.get("/api/kb")
def kb_items():
    return kb.materials()


@app.post("/api/analyze")
async def analyze(file: UploadFile | None = File(None), sample: str = Form(""),
                  vision_model: str = Form(""), tier: str = Form("standard"), region: str = Form("US-national"),
                  storey_height: float = Form(2.7), user_area: float | None = Form(None), use_detector: bool = Form(True), scope: str = Form("new build")):
    if file is not None and file.filename:
        data, name = await file.read(), file.filename
    elif sample:
        p = (config.SAMPLES_DIR / sample).resolve()
        if p.parent != config.SAMPLES_DIR.resolve() or not p.exists():
            raise HTTPException(404, "unknown sample")
        data, name = p.read_bytes(), p.name
    else:
        raise HTTPException(400, "upload a file or choose a sample")
    try:
        img = load_image(data, name)
    except Exception as e:
        raise HTTPException(400, f"could not read image: {e}")
    if tier not in kb.materials()["quality_tiers"]:
        raise HTTPException(400, "bad tier")
    if scope not in ("new build", "interior fit-out"):
        raise HTTPException(400, "bad scope")

    run_id = uuid.uuid4().hex[:10]
    run_dir = config.RUNS_DIR / run_id
    run_dir.mkdir(parents=True)
    img.save(run_dir / "input.png")
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            res = orchestrator.run(img, q.put, vision_model=vision_model or None, tier=tier, region=region,
                                   storey_height=storey_height, user_area=user_area or None, use_detector=use_detector, scope=scope)
            if res["detector"]:
                detector.annotate(img, res["detector"]["detections"]).save(run_dir / "annotated.png")
                res["annotated_url"] = f"/runs/{run_id}/annotated.png"
            res["input_url"] = f"/runs/{run_id}/input.png"
            res["run_id"], res["source"] = run_id, name
            (run_dir / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
            q.put({"agent": "final", "status": "done", "data": res})
        except Exception as e:
            q.put({"agent": "final", "status": "error", "message": str(e)})
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        yield json.dumps({"agent": "start", "status": "done", "data": {"run_id": run_id, "input_url": f"/runs/{run_id}/input.png", "size": list(img.size)}}) + "\n"
        while (ev := q.get()) is not None:
            yield json.dumps(ev, default=str) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


app.mount("/samples", StaticFiles(directory=config.SAMPLES_DIR), name="samples")
app.mount("/runs", StaticFiles(directory=config.RUNS_DIR), name="runs")
app.mount("/static", StaticFiles(directory=WEB), name="static")
