# DiagramDigest

Upload an architectural drawing (floor plan or blueprint: PNG, JPG or PDF). A multi-agent system breaks it into components, does a quantity takeoff, matches each component to materials from a knowledge base, and prices it.

## Windows app (.exe)

Download `DiagramDigest.exe`. It is under **Actions → Build Windows exe → latest run → Artifacts**, or attached to a Release for `v*` tags. Double-click it:

1. If no key is set, the page opens with a dialog: choose **Anthropic** ([platform.claude.com/settings/keys](https://platform.claude.com/settings/keys)), **Groq** or **OpenRouter** and paste the key. It is checked with the provider and saved to `.env` next to the exe. To change it later, click the **LLM** badge.
2. It starts the server on the first free port from 8000 and opens your browser.
3. Saved runs go to `runs_app\` next to the exe.

The exe bundles the web UI, the knowledge base, the sample plans and the trained detector as ONNX. The detector runs on CPU through onnxruntime, so no Python, PyTorch or GPU is needed.

To build it yourself, on Windows (or on Linux, which gives a Linux binary):

```bash
pip install -r requirements-desktop.txt pyinstaller
pyinstaller --noconfirm DiagramDigest.spec      # -> dist/DiagramDigest(.exe)
```

## Run from source

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # install a CUDA torch first for GPU
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env   # or GROQ_API_KEY / OPENROUTER_API_KEY
./run.sh            # or: .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port 8000
# open http://localhost:8000
```

LLM provider:

The first provider whose key is set is used, in this order:

| provider | key in `.env` | vision model | text agents |
|---|---|---|---|
| **Anthropic** (official `anthropic` SDK) | `ANTHROPIC_API_KEY` | `claude-opus-5-5` (or Sonnet / Haiku 5.5) | `claude-opus-5-5` |
| Groq | `GROQ_API_KEY` | `qwen/qwen3.8-27b` | `openai/gpt-oss-120b` |
| OpenRouter | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-5.5` (or Opus, Gemini, GPT, Qwen-Max) | `anthropic/claude-haiku-5.5` |

To force one provider, set `DD_PROVIDER=anthropic|groq|openrouter`. `DD_VISION_MODEL` and `DD_TEXT_MODEL` override the models. Groq's free tier allows only a few thousand tokens per minute per model, so the client waits out rate limits instead of failing; analyses can then take a minute or two. The detector uses `models/floorplan_yolo.pt` on GPU when `ultralytics` is installed, otherwise `models/floorplan_yolo.onnx`. Each result has a permalink (`/#run=<id>`), and its full JSON is saved in `runs_app/<id>/`.

## Interface

The drawing sits in the middle of the screen, and each agent's work is animated on it as the analysis runs:

| agent | what you see on the drawing |
|---|---|
| Vision agent | a scan sweeps the sheet; room outlines and label tags (name and area) appear; dimension strings it read pop up as notes |
| Detector | walls, doors, windows, fixtures and stairs appear class by class, with live counters |
| Takeoff | the building outline is traced; walls turn red (exterior) or blue (interior); overall dimensions in metres, a scale bar and a GFA badge are drawn; scale candidates are listed |
| QS agent | each correction is shown and the affected elements flash |
| Materials | rooms are hatched by floor finish (tile, wood, concrete, deck), with a legend of areas |
| Cost engine | the total counts up while the largest cost categories light up on the plan in turn |
| Review | confidence, estimate class and range; reviewer notes |

Afterwards, hover a BOQ line, cost category, room or count to highlight the elements it refers to; click to pin it. Hovering an element shows its size in metres. Scroll to zoom, drag to pan, and use **Layers** to toggle overlays. **▶ Replay** re-runs the animation for any saved run, and `/#run=<id>&replay` links straight to a replay.

## Agents

```
             ┌─ Vision agent (VLM: Claude Opus 5.5 via Anthropic, or Groq / OpenRouter)
 drawing ────┤      reads labels, room areas, dimension strings, symbols → structured JSON
             └─ Detector agent (YOLO26m trained on CubiCasa5K)
                    boxes for walls, doors, windows, fixtures, rooms → pixel geometry
                          │
                 Takeoff (rules)     scale from labelled areas / dimensions / door widths,
                          │          GFA, wall lengths & areas, finish areas, counts
                 QS agent (LLM)      cross-checks quantities, bounded overrides with reasons
                          │
                 Materials agent     BM25 retrieval over the knowledge base, picks an assembly
                          │          per BOQ line and writes the material spec
                 Cost engine         qty × (material + labour) × waste × regional factor,
                          │          + general conditions, O&P, contingency
                 Review agent (LLM)  benchmark check ($/m²), confidence, AACE class, range, summary
```

| File | Role |
|---|---|
| `app/agents/vision_agent.py` | VLM breakdown of the drawing |
| `app/detector.py` | YOLO inference, footprint/perimeter/wall-length geometry, annotation |
| `app/agents/takeoff.py` | Fusion of VLM and detector, scale estimation, quantity rules |
| `app/agents/reconcile_agent.py` | LLM quantity-surveyor check |
| `app/agents/materials_agent.py` | RAG material selection |
| `app/agents/cost.py` | Deterministic pricing |
| `app/agents/review_agent.py` | QA and client summary |
| `app/kb/materials.json` | Unit costs (material/labour × economy/standard/premium), regional factors, markups |
| `app/kb/knowledge.md` | Plan-reading conventions, dataset taxonomy, takeoff rules, benchmarks |

**Edit `app/kb/materials.json` to use your local prices.** The shipped rates are indicative 2025-26 US averages for early-stage (Class 4/5) estimates.

## Training the detector

```bash
training/run_all.sh                  # unzip CubiCasa5K → YOLO labels → train → models/floorplan_yolo.pt
EPOCHS=120 MODEL=yolo26l.pt training/run_all.sh
ROBOFLOW_API_KEY=... training/run_all.sh   # also merges Roboflow estima-zza1m/architectural-blueprint
```

* `training/prepare_cubicasa.py` converts the `model.svg` polygons to YOLO boxes. There are 23 classes: wall, door, window, railing, stairs, 9 fixture types and 9 room types.
* `training/prepare_roboflow.py` downloads the Roboflow blueprint set and maps its class names onto the same 23 classes.
* Augmentation (flips, scale, brightness/contrast, slight perspective, mosaic) is there because CubiCasa5K-ScanShift shows that detectors trained on clean CAD rasters break on scans. For heavy scan or photo inputs, add blur, noise and JPEG augmentation (for example `pip install albumentations`, which Ultralytics then uses automatically).
* The app picks up `models/floorplan_yolo.pt` automatically. Without it, the app runs in VLM-only mode.

## Datasets

* **CubiCasa5K** (Zenodo 2613548, CC BY-NC 4.0): used for training. This is the base of CubiCasa5K-ScanShift.
* **CubiCasa5K-ScanShift, AntPlan, FloorplanQA**: the OpenConstruction catalogue pages give no download links (the files are hosted by the authors). Their findings are in the knowledge base, which is why the system converts the plan to structured JSON before reasoning (FloorplanQA) and trains with scan augmentation (ScanShift). If you get the files, put them in YOLO format and merge them like the Roboflow set.
* **Roboflow architectural-blueprint**: needs a free Roboflow API key.

The sample plans in `samples/` and the trained detector weights are derived from CubiCasa5K (Kalervo et al., 2019) and inherit its non-commercial CC BY-NC 4.0 licence.

## Accuracy

The output is a schematic-design estimate (AACE Class 4/5), not a tender price. It is most reliable when the drawing has room-area labels or dimension strings, or when you enter the known floor area.

### Measured results (Dec 2026)

**Detector:** YOLO26m fine-tuned on CubiCasa5K (23 classes, 4,200 training images, imgsz 1280). Early stopping ended training at epoch 73; the best checkpoint is from epoch 53. Training took 1.2 h on an RTX PRO 6000.
On the held-out test split it scores **mAP50 0.784** and **mAP50-95 0.605**.

**Component counts vs ground truth:** 15 test plans, from `training/eval_counts.py`. MAE is the mean absolute error, in items per plan; "exact" is the share of plans counted exactly right.

| | doors | windows | toilets | sinks | rooms |
|---|---|---|---|---|---|
| Vision LLM (Claude Sonnet 5.5): MAE / exact | 1.40 / 47% | 3.20 / 33% | 0.47 / 67% | 0.27 / 80% | 1.20 / 20% |
| Vision LLM (Qwen 3.8 27B on Groq): MAE / exact | 2.80 / 20% | 3.60 / 7% | 0.47 / 60% | 0.80 / 47% | 2.53 / 33% |
| YOLO detector: MAE / exact | 0.93 / 60% | 1.60 / 20% | 0.47 / 67% | 0.40 / 60% | 1.33 / 40% |

These measurements are in `app/config.py` (`COUNT_MAE`). The QS reconciler may not move a count away from the detector where the detector is the more accurate source. With detector geometry, it may move the floor area by at most 10% (when 2+ scale estimates agree, otherwise 25%) and wall quantities by at most 25%. A user-entered floor area is never changed.

The detector is better on doors and windows. The VLM reads labels and areas better. That is why takeoff fuses the two sources and the reconciler agent checks them against each other.

**Sample runs:** fused pipeline, standard tier, US-national rates.

| sample | GFA m² | scale method | total | $/m² |
|---|---|---|---|---|
| 01 house, dimensioned | 145.6 | dimension string | $274,749 | 1,887 |
| 02 apartment, area labels | 86.8 | stated area | $145,707 | 1,679 |
| 03 apartment, plain | 81.7 | door width | $146,999 | 1,799 |
| 04 apartment, architectural | 99.0 | door width | $154,588 | 1,561 |
| 05 apartment with stairs | 96.8 | door width | $158,556 | 1,638 |
| 06 two-storey house | 189.0 | door width | $396,555 | 2,098 |
