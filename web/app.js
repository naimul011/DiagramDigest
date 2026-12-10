// DiagramDigest UI: live, animated view of the agent pipeline on top of the drawing.
const $ = (s) => document.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const usd = (v) => v == null ? "–" : "$" + Math.round(v).toLocaleString("en-US");
const num = (v, d = 1) => v == null ? "–" : (+v).toLocaleString("en-US", { maximumFractionDigits: d });
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NS = "http://www.w3.org/2000/svg";

const AGENTS = [
  ["vision", "Vision agent", "reads labels, areas, dimensions"],
  ["detector", "Detector", "YOLO finds elements"],
  ["takeoff", "Takeoff", "scale + quantities"],
  ["reconcile", "QS agent", "cross-checks"],
  ["materials", "Materials", "knowledge-base specs"],
  ["cost", "Cost engine", "prices the BOQ"],
  ["review", "Review", "QA + range"],
];
const AGENT_NAME = Object.fromEntries(AGENTS.map(([k, n]) => [k, n]));

const FIXTURES = ["toilet", "sink", "bathtub", "shower", "closet", "appliance", "fireplace", "sauna_bench", "chimney"];
const FINISH_BY_ROOM = {
  bath: "tile", wc: "tile", sauna: "tile", utility: "tile", kitchen: "tile",
  living: "wood", bedroom: "wood", dining: "wood", entry: "wood", corridor: "wood", closet: "wood", office: "wood", other: "wood", stairs: "wood",
  storage: "concrete", garage: "concrete", technical: "concrete", outdoor: "deck",
};
const DET_ROOM_TYPE = { room_living: "living", room_bedroom: "bedroom", room_kitchen: "kitchen", room_bath: "bath", room_entry: "entry",
  room_storage: "storage", room_outdoor: "outdoor", room_garage: "garage", room_other: "other" };
const WET = new Set(["bath", "wc", "sauna", "utility"]);
const FINISH_INFO = { tile: ["Tile (wet rooms, kitchen)", "#22d3ee", "floor_tile_m2"], wood: ["Wood (dry rooms)", "#f59e0b", "floor_wood_m2"],
  concrete: ["Sealed concrete", "#64748b", "floor_concrete_m2"], deck: ["Deck / balcony", "#84cc16", "deck_m2"] };
const COLORS = { wall: "#f59e0b", ext: "#e11d48", int: "#2563eb", door: "#ea580c", window: "#0284c7", fixture: "#c026d3", stairs: "#7c3aed", room: "#0d9488", fp: "#1d4ed8" };

// What each BOQ line prices, as a selector over the drawing overlay.
const WETFX = ".det.toilet,.det.sink,.det.bathtub,.det.shower";
const SEL = {
  slab_m2: ".fp", roof_m2: ".fp", gfa_m2: ".fp",
  mep_electrical: ".fp,.det.appliance", mep_hvac: ".fp,.det.fireplace", mep_plumbing: `${WETFX},.vroom[data-wet="1"],.finish[data-wet="1"]`,
  ext_wall_area_m2: '.det.wall[data-ext="1"],.det.window,.det.door[data-ext="1"],.fp',
  int_wall_area_m2: '.det.wall:not([data-ext="1"]),.det.door:not([data-ext="1"])',
  ceiling_m2: '.vroom:not([data-finish="deck"]),.finish:not([data-finish="deck"])',
  paint_m2: '.det.wall,.vroom:not([data-finish="deck"])',
  floor_wood_m2: '[data-finish="wood"]', floor_tile_m2: '[data-finish="tile"]', floor_concrete_m2: '[data-finish="concrete"]',
  deck_m2: '[data-finish="deck"],.detroom.outdoor', wall_tile_m2: '[data-wet="1"]',
  doors_interior: '.det.door:not([data-ext="1"])', doors_exterior: '.det.door[data-ext="1"]', windows: ".det.window",
  toilets: ".det.toilet", sinks: ".det.sink", bathtubs: ".det.bathtub", showers: ".det.shower", closets: ".det.closet",
  appliances: ".det.appliance", fireplaces: ".det.fireplace,.det.chimney", saunas: '.det.sauna_bench,[data-type="sauna"]',
  stairs: ".det.stairs", kitchen_run_m: '.det.appliance,[data-type="kitchen"]',
  doors: ".det.door", rooms: ".vroom,.detroom",
};
const lineSel = (b) => SEL[b.item_id] || SEL[b.field] || "";

let cfg = null;
let chosen = { file: null, sample: null };
const S = { W: 1000, H: 1000, pxm: null, det: null, v: null, q: null, meta: null, r: null, instant: false, pinned: null, token: 0 };
let chain = Promise.resolve();
const wait = (ms) => S.instant ? Promise.resolve() : new Promise((r) => setTimeout(r, ms));

// ───────────────────────── boot ─────────────────────────
async function init() {
  cfg = await (await fetch("/api/config")).json();
  fill("#vision_model", cfg.vision_models, cfg.default_vision_model);
  fill("#tier", cfg.tiers, "standard");
  fill("#region", cfg.regions, "US-national");
  $("#tier").onchange = () => ($("#tier-note").textContent = cfg.tier_notes[$("#tier").value]);
  $("#tier").onchange();
  $("#status-pills").innerHTML =
    `<span class="${cfg.detector_available ? "on" : "off"}">YOLO detector: ${cfg.detector_available ? "trained" : "not trained"}</span>` +
    `<span id="key-pill" class="key-pill" title="Set or change the OpenRouter API key"></span>`;
  setKeyPill();
  $("#key-pill").onclick = () => openKeyModal();
  $("#key-cancel").onclick = () => ($("#key-modal").hidden = true);
  $("#key-form").onsubmit = saveKey;
  if (!cfg.llm_key_set) openKeyModal();
  if (!cfg.detector_available) { $("#use_detector").checked = false; $("#use_detector").disabled = true; }

  const samples = await (await fetch("/api/samples")).json();
  $("#samples").innerHTML = samples.map((s) =>
    `<div class="sample" data-name="${esc(s.name)}" title="${esc(s.description || s.name)}">
       <img src="${esc(s.url)}" loading="lazy"><div>${esc(s.label || s.name)}</div></div>`).join("");
  $$(".sample").forEach((el) => (el.onclick = () => pickSample(el)));

  const drop = $("#drop");
  $("#file").onchange = (e) => e.target.files[0] && pickFile(e.target.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("hover"); };
  drop.ondragleave = () => drop.classList.remove("hover");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("hover"); e.dataTransfer.files[0] && pickFile(e.dataTransfer.files[0]); };
  $("#run").onclick = run;
  $$("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
  setupStage();
  renderStepper();

  const m = location.hash.match(/run=([0-9a-f]+)/);
  if (m) {
    const r = await fetch(`/runs/${m[1]}/result.json`);
    if (r.ok) await playResult(await r.json(), !/replay/.test(location.hash));
  }
}

function fill(sel, opts, def) {
  $(sel).innerHTML = opts.map((o) => `<option ${o === def ? "selected" : ""}>${esc(o)}</option>`).join("");
}

// ───────────────────────── API key ─────────────────────────
function setKeyPill() {
  const p = $("#key-pill");
  p.className = "key-pill " + (cfg.llm_key_set ? "on" : "off");
  p.textContent = cfg.llm_key_set ? `LLM: ${cfg.provider_name} · ${cfg.default_vision_model.split("/").pop()}` : "LLM key: missing — click to add";
}
const PROVIDER_NOTE = { anthropic: "Claude Opus / Sonnet / Haiku 5.5 (recommended)", groq: "fast, open-weight models (Qwen vision + GPT-OSS)", openrouter: "Claude, Gemini, GPT and more" };
function openKeyModal() {
  $("#key-error").textContent = "";
  $("#key-input").value = "";
  $("#key-provider").innerHTML = Object.entries(cfg.providers).map(([id, p]) =>
    `<label><input type="radio" name="prov" value="${id}" ${id === cfg.provider ? "checked" : ""}>
       <span><b>${esc(p.name)}</b>${p.key_set ? ` <span class="muted">· key saved</span>` : ""}<small>${esc(PROVIDER_NOTE[id] || "")}</small></span></label>`).join("");
  const help = () => {
    const p = cfg.providers[$("input[name=prov]:checked").value];
    $("#key-input").placeholder = p.key_prefix + "…";
    $("#key-help").innerHTML = `No key yet? Create one at <a href="${esc(p.keys_url)}" target="_blank" rel="noopener">${esc(p.keys_url.replace("https://", ""))}</a>.`;
  };
  $$("input[name=prov]").forEach((r) => (r.onchange = help));
  help();
  $("#key-modal").hidden = false;
  $("#key-input").focus();
}
async function loadConfig() {
  cfg = await (await fetch("/api/config")).json();
  fill("#vision_model", cfg.vision_models, cfg.default_vision_model);
  setKeyPill();
}
async function saveKey(e) {
  e.preventDefault();
  const btn = $("#key-save");
  btn.disabled = true; btn.textContent = "Checking…"; $("#key-error").textContent = "";
  try {
    const r = await fetch("/api/key", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ key: $("#key-input").value, provider: $("input[name=prov]:checked").value }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "Could not save the key.");
    await loadConfig();
    $("#key-input").value = ""; $("#key-modal").hidden = true;
  } catch (err) {
    $("#key-error").textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Save key";
  }
}

// ───────────────────────── input ─────────────────────────
function pickFile(f) {
  chosen = { file: f, sample: null };
  $$(".sample").forEach((e) => e.classList.remove("sel"));
  $("#drop").classList.add("has");
  const isImg = f.type.startsWith("image/");
  const url = isImg ? URL.createObjectURL(f) : null;
  $("#drop-text").innerHTML = isImg ? `<img src="${url}"><br>${esc(f.name)}` : `<b>${esc(f.name)}</b><br>PDF: first page is analysed`;
  $("#run").disabled = false;
  if (url) preview(url, f.name);
}
function pickSample(el) {
  chosen = { file: null, sample: el.dataset.name };
  $$(".sample").forEach((e) => e.classList.toggle("sel", e === el));
  $("#drop").classList.remove("has");
  $("#drop-text").innerHTML = `<b>Sample selected</b><br>${esc(el.title)}`;
  $("#run").disabled = false;
  preview(el.querySelector("img").src, el.dataset.name);
}
async function preview(url, name) {
  S.token++; chain = Promise.resolve();
  const [w, h] = await imageSize(url);
  resetStage(url, w, h);
  setCap("Ready", `${name}: press “Estimate cost” to start the agents`, "idle");
  history.replaceState(null, "", location.pathname);
}
function imageSize(url) {
  return new Promise((res) => { const i = new Image(); i.onload = () => res([i.naturalWidth, i.naturalHeight]); i.onerror = () => res([1000, 1000]); i.src = url; });
}

// ───────────────────────── run ─────────────────────────
async function run() {
  if (!cfg.llm_key_set) { openKeyModal(); return; }
  const fd = new FormData();
  if (chosen.file) fd.append("file", chosen.file); else fd.append("sample", chosen.sample);
  for (const k of ["vision_model", "tier", "region", "storey_height", "user_area", "scope"]) {
    const v = $("#" + k).value; if (v !== "") fd.append(k, v);
  }
  fd.append("use_detector", $("#use_detector").checked);
  const btn = $("#run");
  btn.disabled = true; btn.textContent = "Agents working…"; btn.classList.add("busy");
  S.token++; chain = Promise.resolve(); S.instant = false;
  const token = S.token;
  clearResults();
  const steps = {};
  renderStepper(steps);
  $("#log").innerHTML = "";
  showTab("live");
  try {
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const ev = JSON.parse(buf.slice(0, i)); buf = buf.slice(i + 1);
        if (token !== S.token) return;
        onEvent(ev, steps);
      }
    }
    await chain;
  } catch (e) {
    setCap("Error", e.message, "err");
    $("#log").insertAdjacentHTML("beforeend", `<li class="error"><span class="t"></span><span class="i">✕</span><span>${esc(e.message)}</span></li>`);
  } finally {
    btn.disabled = false; btn.textContent = "Estimate cost"; btn.classList.remove("busy");
  }
}

function onEvent(ev, steps) {
  const { agent, status, data } = ev;
  if (agent === "start") { enqueue(() => stageStart(data)); return; }
  if (agent === "final") {
    if (status === "error") throw new Error(ev.message);
    enqueue(() => stageFinal(data));
    return;
  }
  steps[agent] = ev; renderStepper(steps); log(ev);
  if (status === "error") { enqueue(() => setCap(AGENT_NAME[agent], ev.message, "err")); return; }
  if (agent === "vision" && status === "running") enqueue(() => scanStart(ev.message));
  if (status !== "done") return;
  const stage = { detector: stageDetector, vision: stageVision, takeoff: stageTakeoff, reconcile: stageReconcile,
                  materials: stageMaterials, cost: stageCost, review: stageReview }[agent];
  if (stage) enqueue(() => stage(data, ev));
}

function enqueue(fn) {
  const token = S.token;
  chain = chain.then(() => (token === S.token ? fn() : null)).catch((e) => console.error(e));
}

// Replay a saved result through the same stages (instant = jump straight to the final state).
async function playResult(r, instant) {
  S.token++; chain = Promise.resolve(); S.instant = instant;
  clearResults();
  const steps = {};
  renderStepper(steps);
  if (!instant) showTab("live");
  $("#log").innerHTML = instant ? `<li class="muted">Loaded saved run ${esc(r.run_id)}. Press ▶ Replay on the drawing to watch the agents again.</li>` : "";
  const t0 = performance.now();
  const mark = (agent, status, message) => {
    const ev = { agent, status, message, t: instant ? null : (performance.now() - t0) / 1000 };
    steps[agent] = ev; renderStepper(steps);
    if (!instant) log(ev);
  };
  const play = (agent, fn, msg) => enqueue(async () => { mark(agent, "running", "replaying…"); await fn(); mark(agent, "done", msg); });
  const [w, h] = r.detector?.image_size || await imageSize(r.input_url);
  const q = r.quantities, c = r.cost, rv = r.review;
  enqueue(() => stageStart({ input_url: r.input_url, size: [w, h] }));
  if (!instant) enqueue(() => { mark("vision", "running", "reading the drawing"); scanStart("Reading labels, room areas, dimension strings and symbols"); });
  if (r.detector) play("detector", () => stageDetector(r.detector), `${r.detector.detections.length} elements detected`);
  else enqueue(() => mark("detector", "skipped", "not used"));
  enqueue(async () => { await stageVision(r.vision); mark("vision", "done", `${r.vision.rooms.length} rooms, ${r.vision.drawing_type}`); });
  play("takeoff", () => stageTakeoff({ quantities: q, meta: r.takeoff_meta }), `GFA ${num(q.gfa_m2)} m² (${r.takeoff_meta.gfa_source})`);
  play("reconcile", () => stageReconcile(r.reconcile || {}), `${(r.reconcile?.applied || []).length} overrides applied`);
  play("materials", () => stageMaterials({ lines: c.boq, assumptions: r.assumptions }), `${c.boq.length} BOQ lines specified`);
  play("cost", () => stageCost(c), `Total ${usd(c.total)}`);
  play("review", () => stageReview(rv), `Confidence: ${rv.confidence}`);
  enqueue(() => stageFinal(r));
  await chain;
  S.instant = false;
}

// ───────────────────────── stepper + log ─────────────────────────
function renderStepper(state = {}) {
  $("#stepper").innerHTML = AGENTS.map(([k, name, desc], i) => {
    const s = state[k] || {};
    const ic = { running: "●", done: "✓", error: "!", skipped: "–" }[s.status] || i + 1;
    const sub = s.status === "running" ? "working…" : s.status === "done" ? (s.t != null ? `done · ${(+s.t).toFixed(1)}s` : "done") : s.status || desc;
    return `<li class="${s.status || ""}" title="${esc(s.message || desc)}"><b><span class="ic">${ic}</span>${name}</b><span class="st">${esc(sub)}</span></li>`;
  }).join("");
}
function log(ev) {
  const ic = { running: "◔", done: "✓", error: "✕", skipped: "–" }[ev.status] || "·";
  $("#log").insertAdjacentHTML("beforeend",
    `<li class="${ev.status}"><span class="t">${ev.t != null ? ev.t.toFixed(1) + "s" : ""}</span><span class="i">${ic}</span>
     <span><b>${esc(AGENT_NAME[ev.agent] || ev.agent)}</b>${esc(ev.message || "")}</span></li>`);
  const pane = $(".panes"); pane.scrollTop = pane.scrollHeight;
}
function showTab(t) {
  $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
  $$(".pane").forEach((p) => p.classList.toggle("on", p.dataset.pane === t));
}

// ───────────────────────── stage: svg helpers ─────────────────────────
const svg = () => $("#svg");
const G = (id) => $("#g-" + id);
function mk(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const fs = () => Math.max(S.W, S.H) / 70;
function setCap(agent, msg, kind = "run") {
  const c = $("#caption");
  c.hidden = false;
  c.className = "hud hud-tl " + (kind === "idle" ? "idle" : kind === "err" ? "err" : "");
  $("#cap-agent").textContent = agent;
  $("#cap-msg").textContent = msg;
  c.classList.remove("cap-in"); void c.offsetWidth; c.classList.add("cap-in");
}
function toast(title, body = "", kind = "", ms = 4200) {
  if (S.instant) return;
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.innerHTML = `<b>${esc(title)}</b>${esc(body)}`;
  $("#toasts").appendChild(t);
  while ($("#toasts").children.length > 5) $("#toasts").firstChild.remove();
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 500); }, ms);
}
const chipState = {};
function chip(key, label, color, n, fmt = (x) => num(x, 0), big = false) {
  const isNew = !(key in chipState);
  chipState[key] = { label, color, n, fmt, big };
  let el = $(`#chips [data-k="${key}"]`);
  if (!el) {
    el = document.createElement("span");
    el.dataset.k = key;
    $("#chips").appendChild(el);
  }
  el.className = "chip" + (big ? " big" : "");
  el.innerHTML = `${color ? `<i style="background:${color}"></i>` : ""}${esc(label)} <b>0</b>`;
  countUp(el.querySelector("b"), n, fmt, isNew ? 700 : 400);
}
function countUp(el, to, fmt, ms = 800) {
  if (S.instant || !to) { el.textContent = fmt(to); return; }
  let t0 = null;
  const step = (t) => {
    if (t0 == null) t0 = t;
    const p = Math.min(1, Math.max(0, (t - t0) / ms)), e = 1 - Math.pow(1 - p, 3);
    el.textContent = fmt(to * e);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function ping(x, y, r) {
  if (S.instant) return;
  const c = mk("circle", { cx: x, cy: y, r: r || fs() * 1.6, class: "ping" }, G("fx"));
  setTimeout(() => c.remove(), 1200);
}

// ───────────────────────── stage: view (zoom / pan) ─────────────────────────
let vb = { x: 0, y: 0, w: 1000, h: 1000 };
function applyVB() { svg().setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`); }
function fit() {
  const pad = Math.max(S.W, S.H) * 0.04;
  vb = { x: -pad, y: -pad, w: S.W + 2 * pad, h: S.H + 2 * pad };
  applyVB();
}
function zoom(f, cx, cy) {
  const pt = cx == null ? { x: vb.x + vb.w / 2, y: vb.y + vb.h / 2 } : svgPoint(cx, cy);
  const nw = Math.min(Math.max(vb.w * f, S.W * 0.05), S.W * 4);
  const k = nw / vb.w;
  vb = { x: pt.x - (pt.x - vb.x) * k, y: pt.y - (pt.y - vb.y) * k, w: vb.w * k, h: vb.h * k };
  applyVB();
}
function svgPoint(cx, cy) {
  const p = svg().createSVGPoint(); p.x = cx; p.y = cy;
  return p.matrixTransform(svg().getScreenCTM().inverse());
}
function setupStage() {
  const s = svg();
  s.addEventListener("wheel", (e) => { e.preventDefault(); zoom(e.deltaY > 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY); }, { passive: false });
  let drag = null;
  s.addEventListener("pointerdown", (e) => { drag = { p: svgPoint(e.clientX, e.clientY) }; s.classList.add("panning"); s.setPointerCapture(e.pointerId); });
  s.addEventListener("pointermove", (e) => {
    if (drag) {
      const p = svgPoint(e.clientX, e.clientY);
      vb.x -= p.x - drag.p.x; vb.y -= p.y - drag.p.y; applyVB();
      return;
    }
    tooltip(e);
  });
  s.addEventListener("pointerup", () => { drag = null; s.classList.remove("panning"); });
  s.addEventListener("pointerleave", () => ($("#tooltip").hidden = true));
  $("#z-in").onclick = () => zoom(1 / 1.3);
  $("#z-out").onclick = () => zoom(1.3);
  $("#z-fit").onclick = fit;
  $("#b-replay").onclick = () => S.r && playResult(S.r, false);
  $("#b-layers").onclick = () => ($("#layers-menu").hidden = !$("#layers-menu").hidden);
  const layers = [["walls", "Walls", COLORS.wall], ["openings", "Doors & windows", COLORS.door], ["fixtures", "Fixtures & stairs", COLORS.fixture],
    ["rooms", "Rooms (vision model)", COLORS.room], ["detrooms", "Rooms (detector)", "#5eead4"], ["finish", "Floor finishes", "#f59e0b"],
    ["footprint", "Footprint", COLORS.fp], ["dims", "Dimensions & scale", "#0f172a"]];
  $("#layers-menu").innerHTML = layers.map(([id, n, c]) =>
    `<label><input type="checkbox" data-layer="${id}" ${id === "detrooms" ? "" : "checked"}><span class="sw" style="background:${c}"></span>${n}</label>`).join("");
  $$("#layers-menu input").forEach((i) => (i.onchange = () => G(i.dataset.layer).classList.toggle("off", !i.checked)));
  G("detrooms").classList.add("off");
  // results panel → drawing linking
  const panes = $(".panes");
  panes.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-sel]"); if (t) highlight(t.dataset.sel); });
  panes.addEventListener("mouseout", (e) => { const t = e.target.closest("[data-sel]"); if (t && !t.contains(e.relatedTarget)) highlight(S.pinned?.dataset.sel || ""); });
  panes.addEventListener("click", (e) => {
    const t = e.target.closest("[data-sel]"); if (!t) return;
    if (S.pinned) S.pinned.classList.remove("pinned");
    S.pinned = S.pinned === t ? null : t;
    if (S.pinned) S.pinned.classList.add("pinned");
    highlight(S.pinned?.dataset.sel || "");
  });
}

function highlight(sel) {
  const s = svg();
  $$(".hl", s).forEach((e) => e.classList.remove("hl"));
  if (!sel) { s.classList.remove("focus"); return 0; }
  let n = 0;
  try { $$(".layer " + sel.split(",").join(",.layer "), s).forEach((e) => { e.classList.add("hl"); n++; }); } catch { /* bad selector */ }
  s.classList.toggle("focus", n > 0);
  return n;
}

function tooltip(e) {
  const t = e.target.closest?.("[data-tip],[data-i],[data-ri]");
  const tip = $("#tooltip");
  if (!t) { tip.hidden = true; return; }
  let html = "";
  if (t.dataset.i != null && S.det) {
    const d = S.det.detections[+t.dataset.i];
    const [x0, y0, x1, y1] = d.box, w = x1 - x0, h = y1 - y0;
    html = `<b>${esc(d.cls.replace("_", " "))}</b> · confidence ${(d.conf * 100).toFixed(0)}%`;
    if (d.ext != null && ["wall", "door", "window"].includes(d.cls)) html += ` · ${d.ext ? "exterior" : "interior"}`;
    if (S.pxm) html += d.cls === "wall" ? `<br>length ≈ ${num(Math.max(w, h) / S.pxm, 2)} m, thickness ≈ ${num(Math.min(w, h) / S.pxm * 1000, 0)} mm`
                                        : `<br>${num(w / S.pxm, 2)} × ${num(h / S.pxm, 2)} m`;
  } else if (t.dataset.ri != null && S.v) {
    const r = S.v.rooms[+t.dataset.ri];
    html = `<b>${esc(r.label || r.type)}</b> · ${esc(r.type)}<br>${r.area_m2 ? num(r.area_m2) + " m² (" + esc(r.area_source) + ")" : "area not read"} · floor: ${esc(FINISH_BY_ROOM[r.type] || "wood")}`;
  } else if (t.dataset.tip) html = t.dataset.tip;
  if (!html) { tip.hidden = true; return; }
  tip.innerHTML = html; tip.hidden = false;
  const box = $("#stage").getBoundingClientRect();
  let x = e.clientX - box.left + 14, y = e.clientY - box.top + 14;
  if (x + tip.offsetWidth > box.width - 8) x -= tip.offsetWidth + 28;
  if (y + tip.offsetHeight > box.height - 8) y -= tip.offsetHeight + 28;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}

function resetStage(url, w, h) {
  S.W = w; S.H = h; S.pxm = null; S.det = null; S.v = null; S.q = null; S.meta = null;
  ["detrooms", "finish", "footprint", "walls", "openings", "fixtures", "rooms", "dims", "fx"].forEach((g) => (G(g).innerHTML = ""));
  scanStop();
  const s = svg();
  s.classList.remove("classified", "focus", "instant");
  const img = $("#plan");
  img.setAttribute("href", url); img.setAttribute("width", w); img.setAttribute("height", h);
  $("#stage").classList.remove("empty");
  $("#tools").hidden = false;
  $("#b-replay").hidden = true;
  $("#chips").innerHTML = ""; for (const k in chipState) delete chipState[k];
  $("#legend").hidden = true; $("#toasts").innerHTML = "";
  fit();
}

// ───────────────────────── stages (one per agent) ─────────────────────────
async function stageStart(d) {
  resetStage(d.input_url, d.size[0], d.size[1]);
  svg().classList.toggle("instant", S.instant);
  setCap("Starting", "Dispatching the drawing to the vision agent and the detector in parallel");
}

let scanTimer = null;
function scanStart(msg) {
  if (S.instant) return;
  setCap("Vision agent", msg || "Reading labels, room areas, dimension strings and symbols");
  const g = G("fx");
  const bar = mk("rect", { class: "scanbar", x: 0, y: -S.H * 0.2, width: S.W, height: S.H * 0.2 }, g);
  mk("animate", { attributeName: "y", from: -S.H * 0.2, to: S.H, dur: "2.6s", repeatCount: "indefinite" }, bar);
  bar.id = "scanbar";
  scanTimer = setInterval(() => ping(Math.random() * S.W, Math.random() * S.H, fs() * (1 + Math.random())), 450);
}
function scanStop() {
  clearInterval(scanTimer); scanTimer = null;
  $("#scanbar")?.remove();
}

async function stageDetector(det) {
  S.det = det;
  const dets = det.detections || [];
  setCap("Detector agent", `YOLO found ${dets.length} elements: walls, openings, fixtures and rooms`);
  const groups = { walls: [], openings: [], fixtures: [], detrooms: [] };
  dets.forEach((d, i) => {
    const [x0, y0, x1, y1] = d.box;
    const geo = { x: x0, y: y0, width: Math.max(x1 - x0, 1), height: Math.max(y1 - y0, 1), "data-i": i };
    if (d.cls === "wall" || d.cls === "railing") groups.walls.push(mk("rect", { ...geo, class: `det ${d.cls}`, "data-ext": d.ext ?? "" }));
    else if (d.cls === "door" || d.cls === "window") groups.openings.push(mk("rect", { ...geo, class: `det ${d.cls}`, "data-ext": d.ext ?? "" }));
    else if (FIXTURES.includes(d.cls)) groups.fixtures.push(mk("rect", { ...geo, class: `det fix ${d.cls}` }));
    else if (d.cls === "stairs") groups.fixtures.push(mk("rect", { ...geo, class: "det stairs" }));
    else if (d.cls.startsWith("room_")) {
      const t = DET_ROOM_TYPE[d.cls] || "other";
      groups.detrooms.push(mk("rect", { ...geo, class: "detroom" + (t === "outdoor" ? " outdoor" : ""), "data-type": t, "data-finish": FINISH_BY_ROOM[t], "data-wet": WET.has(t) ? 1 : 0 }));
    }
  });
  const c = det.counts || {};
  const reveal = async (name, els, ms, chipFn) => {
    const g = G(name);
    els.forEach((e, i) => {
      if (!S.instant) { e.classList.add("reveal"); e.style.animationDelay = `${Math.round((i / Math.max(els.length, 1)) * ms)}ms`; }
      g.appendChild(e);
    });
    chipFn();
    await wait(els.length ? ms + 250 : 0);
  };
  await reveal("walls", groups.walls, 900, () => chip("walls", "Walls", COLORS.wall, c.wall || 0));
  await reveal("openings", groups.openings, 700, () => { chip("doors", "Doors", COLORS.door, c.door || 0); chip("windows", "Windows", COLORS.window, c.window || 0); });
  const nfix = FIXTURES.reduce((a, k) => a + (c[k] || 0), 0);
  await reveal("fixtures", groups.fixtures, 700, () => { chip("fixtures", "Fixtures", COLORS.fixture, nfix); if (c.stairs) chip("stairs", "Stairs", COLORS.stairs, c.stairs); });
  await reveal("detrooms", groups.detrooms, 300, () => {});
  if (!S.v) G("detrooms").classList.remove("off");
  if (scanTimer) setCap("Vision agent", "Still reading the drawing: labels, areas and dimension strings…");
}

async function stageVision(v) {
  scanStop();
  S.v = v;
  const rooms = v.rooms || [];
  const dims = v.overall_dimensions_m || {};
  const dimTxt = dims.width && dims.depth ? ` · overall ${num(dims.width)} × ${num(dims.depth)} m` : "";
  setCap("Vision agent", `${rooms.length} rooms read (${v.label_language || "?"} labels), ${v.drawing_type || "plan"}, ${v.storeys_shown || 1} storey(s)${dimTxt}`);
  // vision rooms replace the detector's room boxes as the room layer
  G("detrooms").classList.add("off");
  $("#layers-menu input[data-layer=detrooms]").checked = false;
  const g = G("rooms"), f = fs();
  for (const [i, r] of rooms.entries()) {
    if (!r.bbox_norm || r.bbox_norm.length !== 4) continue;
    const [x0, y0, x1, y1] = r.bbox_norm.map((n, k) => (n / 1000) * (k % 2 ? S.H : S.W));
    const grp = mk("g", { class: "vroom" + (S.instant ? "" : " reveal"), "data-ri": i, "data-type": r.type, "data-finish": FINISH_BY_ROOM[r.type] || "wood", "data-wet": WET.has(r.type) ? 1 : 0 }, g);
    mk("rect", { x: x0, y: y0, width: Math.max(x1 - x0, 1), height: Math.max(y1 - y0, 1) }, grp);
    const name = (r.label || r.type || "").slice(0, 22);
    const area = r.area_m2 ? `${num(r.area_m2)} m²` : "";
    const w = (name.length + area.length + 1) * f * 0.56 + f;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const lbl = mk("g", { class: "lbl" }, grp);
    mk("rect", { class: "bg", x: cx - w / 2, y: cy - f * 0.8, width: w, height: f * 1.6, rx: f * 0.4 }, lbl);
    const tx = mk("text", { x: cx, y: cy + f * 0.35, "text-anchor": "middle", "font-size": f }, lbl);
    tx.textContent = name + " ";
    if (area) { const ts = mk("tspan", { class: "a" }, tx); ts.textContent = area; }
    ping(cx, cy);
    await wait(110);
  }
  chip("rooms", "Rooms", COLORS.room, rooms.length);
  for (const ev of (v.scale_evidence || []).slice(0, 2)) toast("Scale evidence read", ev, "ok", 5200);
  await wait(500);
}

async function stageTakeoff({ quantities: q, meta }) {
  S.q = q; S.meta = meta; S.pxm = meta.px_per_m || null;
  setCap("Takeoff", `Scale from ${meta.scale_method || "rules of thumb"}${S.pxm ? ` (${num(S.pxm, 1)} px/m)` : ""}; tracing the building outline`);
  // footprint: detector polygon, else the vision model's building box
  let pts = S.det?.footprint_polygon_px;
  if (!pts && S.v?.building_bbox_norm?.length === 4) {
    const [x0, y0, x1, y1] = S.v.building_bbox_norm.map((n, k) => (n / 1000) * (k % 2 ? S.H : S.W));
    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
  }
  if (pts?.length > 2) {
    const d = "M" + pts.map((p) => p.join(",")).join("L") + "Z";
    const path = mk("path", { d, class: "fp", pathLength: 1, style: `stroke-width:${fs() * 0.22}px`, "data-tip": esc(`Footprint ≈ ${num(q.footprint_m2)} m² per storey · exterior walls ${num(q.ext_wall_length_m)} m`) }, G("footprint"));
    if (!S.instant) path.classList.add("trace");
    await wait(1700);
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const bb = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    if (S.pxm) drawDims(bb);
    const f = fs() * 1.7, label = `GFA ${num(q.gfa_m2)} m²`, w = label.length * f * 0.6 + f;
    const cx = (bb[0] + bb[2]) / 2, cy = (bb[1] + bb[3]) / 2;
    const badge = mk("g", { class: "badge", "data-tip": esc(`Gross floor area ${num(q.gfa_m2)} m² (${meta.gfa_source}), ${q.storeys} storey(s)`) }, G("dims"));
    mk("rect", { x: cx - w / 2, y: cy - f, width: w, height: f * 2, rx: f * 0.5 }, badge);
    mk("text", { x: cx, y: cy + f * 0.36, "text-anchor": "middle", "font-size": f }, badge).textContent = label;
  }
  if (S.pxm) drawScaleBar();
  svg().classList.add("classified");
  chip("ext", "Ext. walls m", COLORS.ext, q.ext_wall_length_m || 0, (x) => num(x, 0));
  chip("int", "Int. walls m", COLORS.int, q.int_wall_length_m || 0, (x) => num(x, 0));
  chip("gfa", "GFA m²", COLORS.fp, q.gfa_m2 || 0, (x) => num(x, 0));
  for (const c of (meta.scale_candidates || []).slice(0, 4)) toast(`Scale candidate: ${num(c.px_per_m, 1)} px/m`, c.method, c.method === meta.scale_method ? "ok" : "", 5000);
  setCap("Takeoff", `GFA ${num(q.gfa_m2)} m² (${meta.gfa_source}) · exterior walls ${num(q.ext_wall_length_m)} m (red) · interior ${num(q.int_wall_length_m)} m (blue)`);
  await wait(1200);
}

function drawDims([x0, y0, x1, y1]) {
  const g = mk("g", { class: "dim" + (S.instant ? "" : " reveal") }, G("dims"));
  const f = fs(), off = f * 2.2;
  const line = (a, b, c, d, cls) => mk("line", { x1: a, y1: b, x2: c, y2: d, class: cls || "" }, g);
  // width, above the outline
  line(x0, y0 - off, x1, y0 - off); line(x0, y0, x0, y0 - off * 1.3, "ext"); line(x1, y0, x1, y0 - off * 1.3, "ext");
  [x0, x1].forEach((x) => line(x - f * 0.4, y0 - off + f * 0.4, x + f * 0.4, y0 - off - f * 0.4));
  mk("text", { x: (x0 + x1) / 2, y: y0 - off - f * 0.5, "text-anchor": "middle", "font-size": f * 1.05 }, g).textContent = `${num((x1 - x0) / S.pxm, 2)} m`;
  // depth, left of the outline
  line(x0 - off, y0, x0 - off, y1); line(x0, y0, x0 - off * 1.3, y0, "ext"); line(x0, y1, x0 - off * 1.3, y1, "ext");
  [y0, y1].forEach((y) => line(x0 - off - f * 0.4, y + f * 0.4, x0 - off + f * 0.4, y - f * 0.4));
  const t = mk("text", { x: x0 - off - f * 0.5, y: (y0 + y1) / 2, "text-anchor": "middle", "font-size": f * 1.05, transform: `rotate(-90 ${x0 - off - f * 0.5} ${(y0 + y1) / 2})` }, g);
  t.textContent = `${num((y1 - y0) / S.pxm, 2)} m`;
}
function drawScaleBar() {
  const target = S.W * 0.14 / S.pxm;
  const m = [0.5, 1, 2, 5, 10, 20, 50].reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));
  const len = m * S.pxm, f = fs(), x = f, y = S.H - f * 1.4, h = f * 0.45;
  const g = mk("g", { class: "scalebar dim" + (S.instant ? "" : " reveal"), "data-tip": esc(`Derived scale: ${num(S.pxm, 1)} px per metre`) }, G("dims"));
  for (let i = 0; i < 4; i++) mk("rect", { x: x + (len / 4) * i, y, width: len / 4, height: h, fill: i % 2 ? "#fff" : "#0f172a" }, g);
  mk("text", { x, y: y - f * 0.4, "font-size": f * 0.9 }, g).textContent = "0";
  mk("text", { x: x + len, y: y - f * 0.4, "font-size": f * 0.9, "text-anchor": "middle" }, g).textContent = `${m} m`;
}

async function stageReconcile(recon) {
  const ap = recon.applied || [], rj = recon.rejected || [];
  setCap("QS agent", ap.length ? `${ap.length} quantity correction(s) applied, ${rj.length} rejected by guard-rails` : "Quantities cross-checked: no corrections needed");
  if (!ap.length && !rj.length) toast("Quantities confirmed", `${(recon.checks || []).length} cross-checks passed`, "ok");
  for (const a of ap) {
    toast(`${a.field}: ${num(a.from)} → ${num(a.to)}`, a.reason || "", "", 6000);
    if (SEL[a.field] && !S.instant) { highlight(SEL[a.field]); await wait(1100); highlight(""); }
    else await wait(400);
  }
  for (const a of rj.slice(0, 2)) toast(`Rejected: ${a.field} = ${a.value}`, a.reason || "", "", 5000);
  await wait(500);
}

async function stageMaterials({ lines = [] }) {
  setCap("Materials agent", `${lines.length} BOQ lines matched to knowledge-base assemblies · floor finishes by room type`);
  const g = G("finish");
  const src = S.v?.rooms?.length ? S.v.rooms.map((r, i) => ({ r, i, box: r.bbox_norm?.length === 4 ? r.bbox_norm.map((n, k) => (n / 1000) * (k % 2 ? S.H : S.W)) : null }))
    : (S.det?.detections || []).filter((d) => d.cls.startsWith("room_")).map((d) => ({ r: { type: DET_ROOM_TYPE[d.cls] }, box: d.box }));
  for (const { r, i, box } of src) {
    if (!box) continue;
    const fin = FINISH_BY_ROOM[r.type] || "wood";
    mk("rect", { x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1], class: "finish" + (S.instant ? "" : " reveal"),
                 fill: `url(#hatch-${fin})`, "data-finish": fin, "data-type": r.type, "data-wet": WET.has(r.type) ? 1 : 0, "data-ri": i }, g);
    await wait(60);
  }
  const q = S.q || {};
  $("#legend").innerHTML = "<div><b style='margin:0;padding:0'>Floor finishes</b></div>" + Object.entries(FINISH_INFO)
    .filter(([, [, , k]]) => q[k] > 0)
    .map(([fin, [n, c, k]]) => `<div><span class="sw" style="background:${c}55;border-color:${c}"></span>${n}<b>${num(q[k])} m²</b></div>`).join("");
  $("#legend").hidden = false;
  const pick = lines.filter((l) => ["ext_wall_area_m2", "windows", "floor_wood_m2", "floor_tile_m2"].includes(l.field)).slice(0, 3);
  for (const l of pick) toast(l.label, (l.spec || l.item_id || "").slice(0, 110), "ok", 5500);
  await wait(900);
}

async function stageCost(cost) {
  setCap("Cost engine", `Pricing ${cost.boq?.length || 0} lines · ${cost.tier} tier · ${cost.region} (×${cost.region_factor}) + markups`);
  chip("total", "Total", null, cost.total, usd, true);
  countUp($("#k-total"), cost.total, usd, 1400);
  $("#kpis .main").classList.add("flash");
  // walk the largest cost categories across the drawing
  const byCat = {};
  (cost.boq || []).forEach((b) => (byCat[b.category] = byCat[b.category] || []).push(b));
  const cats = Object.entries(cost.by_category || {}).sort((a, b) => b[1] - a[1]).slice(0, 6);
  for (const [cat, val] of cats) {
    if (S.instant) break;
    const sel = (byCat[cat] || []).map(lineSel).filter(Boolean).join(",");
    setCap("Cost engine", `${cat}: ${usd(val)} (${Math.round((100 * val) / cost.direct)}% of direct cost)`);
    highlight(sel);
    await wait(900);
  }
  highlight("");
  $("#kpis .main").classList.remove("flash");
}

async function stageReview(rv) {
  setCap("Review agent", `Confidence ${rv.confidence || "?"} · ${rv.estimate_class || ""} · range ${usd(rv.range_low)}–${usd(rv.range_high)}`);
  $("#k-conf").textContent = rv.confidence || "–";
  $("#k-conf").className = "conf-" + (rv.confidence || "");
  $("#k-class").textContent = rv.estimate_class || "";
  for (const i of (rv.issues || []).slice(0, 2)) toast("Reviewer note", i, "", 6000);
  await wait(700);
}

async function stageFinal(r) {
  S.r = r;
  render(r);
  svg().classList.remove("instant");
  $("#b-replay").hidden = false;
  setCap("Estimate ready", "Hover a cost line, category or room on the right to trace it on the drawing. Scroll to zoom, drag to pan.", "idle");
  showTab("overview");
  history.replaceState(null, "", `#run=${r.run_id}`);
}

// ───────────────────────── results panel ─────────────────────────
function clearResults() {
  ["#k-total", "#k-gfa", "#k-m2", "#k-conf"].forEach((s) => ($(s).textContent = "–"));
  ["#k-range", "#k-gfa-src", "#k-tier", "#k-class", "#summary", "#cats", "#matlab", "#boq", "#rooms", "#agree",
   "#issues", "#recs", "#scale", "#recon", "#assume", "#meta"].forEach((s) => ($(s).innerHTML = ""));
  S.pinned = null;
}

function render(r) {
  const c = r.cost, q = r.quantities, rv = r.review, m = r.takeoff_meta, v = r.vision;
  $("#k-total").textContent = usd(c.total);
  $("#k-range").textContent = `${usd(rv.range_low)} – ${usd(rv.range_high)}`;
  countUp($("#k-gfa"), q.gfa_m2, (x) => num(x, 0) + " m²");
  $("#k-gfa-src").textContent = m.gfa_source;
  countUp($("#k-m2"), rv.cost_per_m2, usd);
  $("#k-tier").textContent = `${c.tier} · ${c.region} · ${r.scope || "new build"}`;
  $("#k-conf").textContent = rv.confidence || "–";
  $("#k-conf").className = "conf-" + (rv.confidence || "");
  $("#k-class").textContent = rv.estimate_class || "";
  $("#summary").textContent = rv.summary || "";

  const byCat = {};
  c.boq.forEach((b) => (byCat[b.category] = byCat[b.category] || []).push(b));
  const catSel = (cat) => esc((byCat[cat] || []).map(lineSel).filter(Boolean).join(","));
  const max = Math.max(...Object.values(c.by_category));
  $("#cats").innerHTML = Object.entries(c.by_category).sort((a, b) => b[1] - a[1]).map(([k, val]) =>
    `<div class="bar" data-sel="${catSel(k)}"><span>${esc(k)}</span><div class="track"><div class="fill" data-w="${(100 * val) / max}"></div></div><span class="v">${usd(val)}</span></div>`).join("");
  const tot = c.material_total + c.labor_total;
  $("#matlab").innerHTML = `<div class="bar"><span>Material</span><div class="track"><div class="fill" data-w="${(100 * c.material_total) / tot}"></div></div><span class="v">${usd(c.material_total)}</span></div>
    <div class="bar"><span>Labour</span><div class="track"><div class="fill" data-w="${(100 * c.labor_total) / tot}" style="background:linear-gradient(90deg,#8b5cf6,#a855f7)"></div></div><span class="v">${usd(c.labor_total)}</span></div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => $$(".fill[data-w]").forEach((f) => (f.style.width = f.dataset.w + "%"))));

  let rows = `<tr><th>Component</th><th class="n">Qty</th><th class="n">Material</th><th class="n">Labour</th><th class="n">Total</th></tr>`;
  for (const [cat, items] of Object.entries(byCat)) {
    rows += `<tr class="sub link" data-sel="${catSel(cat)}"><td colspan="4">${esc(cat)}</td><td class="n">${usd(items.reduce((a, b) => a + b.total, 0))}</td></tr>`;
    rows += items.map((b) => `<tr class="link" data-sel="${esc(lineSel(b))}"><td>${esc(b.label)}<span class="spec"><span class="tag">${esc(b.item_id)}</span> ${esc(b.spec)}</span></td>
      <td class="n">${num(b.qty)} ${b.unit}</td><td class="n" title="${usd(b.unit_material)}/${b.unit}">${usd(b.material)}</td>
      <td class="n" title="${usd(b.unit_labor)}/${b.unit}">${usd(b.labor)}</td><td class="n"><b>${usd(b.total)}</b></td></tr>`).join("");
  }
  const pc = c.markup_pcts;
  rows += `<tr class="sub"><td colspan="4">Direct cost</td><td class="n">${usd(c.direct)}</td></tr>
    <tr><td colspan="4">General conditions (${pc.general_conditions_pct}%)</td><td class="n">${usd(c.general_conditions)}</td></tr>
    <tr><td colspan="4">Overhead &amp; profit (${pc.overhead_profit_pct}%)</td><td class="n">${usd(c.overhead_profit)}</td></tr>
    <tr><td colspan="4">Contingency (${pc.contingency_pct}%)</td><td class="n">${usd(c.contingency)}</td></tr>
    <tr class="tot"><td colspan="4">Total estimate</td><td class="n">${usd(c.total)}</td></tr>`;
  $("#boq").innerHTML = rows;

  $("#rooms").innerHTML = `<tr><th>Room</th><th>Type</th><th class="n">Area m²</th><th>Source</th></tr>` +
    (v.rooms || []).map((x, i) => {
      const fin = FINISH_BY_ROOM[x.type] || "wood";
      return `<tr class="link" data-sel="${esc(`[data-ri="${i}"]`)}"><td><span class="sw" style="background:${FINISH_INFO[fin][1]}"></span>${esc(x.label)}</td><td>${esc(x.type)}</td>
        <td class="n">${num(x.area_m2)}</td><td><span class="tag">${esc(x.area_source)}</span></td></tr>`;
    }).join("") +
    `<tr class="sub"><td colspan="2">Net room area (indoor)</td><td class="n">${num(m.net_room_area_m2)}</td><td></td></tr>`;
  $("#agree").innerHTML = `<tr><th>Element</th><th class="n">Vision model</th><th class="n">Detector</th><th class="n">Used</th></tr>` +
    Object.entries(m.count_agreement || {}).map(([k, a]) => {
      const used = k === "doors" ? q.doors_interior + q.doors_exterior : q[k];
      const diff = a.detector != null && a.vlm !== a.detector;
      return `<tr class="link" data-sel="${esc(SEL[k] || `.det.${k.replace(/s$/, "")}`)}"><td>${esc(k)}</td><td class="n">${a.vlm ?? "–"}</td>
        <td class="n ${diff ? "diff" : ""}">${a.detector ?? "–"}</td><td class="n">${used ?? "–"}</td></tr>`;
    }).join("");

  const li = (arr) => (arr && arr.length ? arr.map((x) => `<li>${esc(x)}</li>`).join("") : "<li class='muted'>none</li>");
  $("#issues").innerHTML = li(rv.issues);
  $("#recs").innerHTML = li(rv.recommendations);
  $("#scale").innerHTML = li([
    `Scale: ${m.scale_method}${m.px_per_m ? ` (${m.px_per_m} px/m)` : ""}`,
    ...(m.scale_candidates || []).map((s) => `candidate: ${s.method} = ${s.px_per_m} px/m`),
    `Walls: ${m.wall_source}: exterior ${num(q.ext_wall_length_m)} m, interior ${num(q.int_wall_length_m)} m`,
    ...(m.notes || []), ...(v.uncertainties || []).map((u) => "Vision: " + u),
  ]);
  $("#recon").innerHTML = li([
    ...(r.reconcile?.applied || []).map((a) => `${a.field}: ${a.from} → ${a.to} (${a.reason})`),
    ...(r.reconcile?.rejected || []).map((a) => `rejected ${a.field} = ${a.value}: ${a.reason}`),
  ]);
  $("#assume").innerHTML = li(r.assumptions);
  $("#meta").textContent = `Models: vision ${r.models.vision}, text ${r.models.text}${r.models.detector ? ", detector YOLO" : ""} · ${r.elapsed_s}s · run ${r.run_id}`;
  $("#dl-json").href = `/runs/${r.run_id}/result.json`;
}

init();
