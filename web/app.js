const $ = (s) => document.querySelector(s);
const usd = (v) => v == null ? "–" : "$" + Math.round(v).toLocaleString("en-US");
const num = (v, d = 1) => v == null ? "–" : (+v).toLocaleString("en-US", { maximumFractionDigits: d });
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const AGENTS = [
  ["vision", "Vision agent", "VLM reads the drawing"],
  ["detector", "Detector agent", "YOLO elements"],
  ["takeoff", "Takeoff", "scale + quantities"],
  ["reconcile", "QS agent", "cross-checks quantities"],
  ["materials", "Materials agent", "KB retrieval + specs"],
  ["cost", "Cost engine", "prices the BOQ"],
  ["review", "Review agent", "QA + summary"],
];

let chosen = { file: null, sample: null };
let cfg = null;

function setKeyPill() {
  const p = $("#key-pill");
  p.className = "key-pill " + (cfg.llm_key_set ? "on" : "off");
  p.textContent = "LLM key: " + (cfg.llm_key_set ? "set" : "missing — click to add");
}

function openKeyModal() {
  $("#key-error").textContent = "";
  $("#key-input").value = "";
  $("#key-modal").hidden = false;
  $("#key-input").focus();
}

async function saveKey(e) {
  e.preventDefault();
  const btn = $("#key-save");
  btn.disabled = true; btn.textContent = "Checking…"; $("#key-error").textContent = "";
  try {
    const r = await fetch("/api/key", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ key: $("#key-input").value }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "Could not save the key.");
    cfg.llm_key_set = true; setKeyPill();
    $("#key-input").value = ""; $("#key-modal").hidden = true;
  } catch (err) {
    $("#key-error").textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = "Save key";
  }
}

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
  document.querySelectorAll(".sample").forEach((el) => (el.onclick = () => pickSample(el)));

  const drop = $("#drop");
  $("#file").onchange = (e) => e.target.files[0] && pickFile(e.target.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("hover"); };
  drop.ondragleave = () => drop.classList.remove("hover");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("hover"); e.dataTransfer.files[0] && pickFile(e.dataTransfer.files[0]); };
  $("#run").onclick = run;
  renderPipeline();
  const m = location.hash.match(/run=([0-9a-f]+)/);
  if (m) {
    const r = await fetch(`/runs/${m[1]}/result.json`);
    if (r.ok) {
      renderPipeline(Object.fromEntries(AGENTS.map(([k]) => [k, { status: "done", message: "loaded from saved run" }])));
      render(await r.json());
    }
  }
}

function fill(sel, opts, def) {
  $(sel).innerHTML = opts.map((o) => `<option ${o === def ? "selected" : ""}>${esc(o)}</option>`).join("");
}

function pickFile(f) {
  chosen = { file: f, sample: null };
  document.querySelectorAll(".sample").forEach((e) => e.classList.remove("sel"));
  const d = $("#drop");
  d.classList.add("has");
  $("#drop-text").innerHTML = f.type.startsWith("image/")
    ? `<img src="${URL.createObjectURL(f)}"><br>${esc(f.name)}` : `<b>${esc(f.name)}</b>`;
  $("#run").disabled = false;
}

function pickSample(el) {
  chosen = { file: null, sample: el.dataset.name };
  document.querySelectorAll(".sample").forEach((e) => e.classList.toggle("sel", e === el));
  $("#drop").classList.remove("has");
  $("#drop-text").innerHTML = `<img src="${el.querySelector("img").src}"><br>Sample: ${esc(el.dataset.name)}`;
  $("#run").disabled = false;
}

function renderPipeline(state = {}) {
  $("#pipeline").innerHTML = AGENTS.map(([k, name, desc]) => {
    const s = state[k] || {};
    return `<li class="${s.status || ""}"><b>${name}</b><span class="st">${s.status || "waiting"}${s.t != null ? " · " + s.t + "s" : ""}</span>
            <div class="muted">${esc(s.message || desc)}</div></li>`;
  }).join("");
}

async function run() {
  if (!cfg.llm_key_set) { openKeyModal(); return; }
  const fd = new FormData();
  if (chosen.file) fd.append("file", chosen.file); else fd.append("sample", chosen.sample);
  for (const k of ["vision_model", "tier", "region", "storey_height", "user_area", "scope"]) {
    const v = $("#" + k).value; if (v !== "") fd.append(k, v);
  }
  fd.append("use_detector", $("#use_detector").checked);
  $("#run").disabled = true; $("#run").textContent = "Agents working…";
  $("#results").hidden = true;
  document.querySelectorAll(".errbox").forEach((e) => e.remove());
  const state = {};
  renderPipeline(state);
  try {
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.statusText);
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
        if (ev.agent === "final") {
          if (ev.status === "error") throw new Error(ev.message);
          render(ev.data);
        } else if (ev.agent !== "start") {
          state[ev.agent] = ev; renderPipeline(state);
        }
      }
    }
  } catch (e) {
    $("#pipeline-card").insertAdjacentHTML("beforeend", `<div class="errbox">Error: ${esc(e.message)}</div>`);
  } finally {
    $("#run").disabled = false; $("#run").textContent = "Estimate cost";
  }
}

function render(r) {
  const c = r.cost, q = r.quantities, rv = r.review, m = r.takeoff_meta, v = r.vision;
  $("#results").hidden = false;
  $("#k-total").textContent = usd(c.total);
  $("#k-range").textContent = `Range ${usd(rv.range_low)} to ${usd(rv.range_high)}`;
  $("#k-gfa").textContent = num(q.gfa_m2, 0) + " m²";
  $("#k-gfa-src").textContent = m.gfa_source;
  $("#k-m2").textContent = usd(rv.cost_per_m2);
  $("#k-tier").textContent = `${c.tier} · ${c.region} (×${c.region_factor}) · ${r.scope || "new build"}`;
  $("#k-conf").textContent = rv.confidence || "–";
  $("#k-conf").className = "conf-" + (rv.confidence || "");
  $("#k-class").textContent = rv.estimate_class || "";
  $("#summary").textContent = rv.summary || "";

  // images
  const imgs = [["Drawing", r.input_url]];
  if (r.annotated_url) imgs.push(["Detections", r.annotated_url]);
  $("#img-tabs").innerHTML = imgs.map(([n], i) => `<button data-i="${i}" class="${i === imgs.length - 1 ? "on" : ""}">${n}</button>`).join("");
  $("#view-img").src = imgs[imgs.length - 1][1];
  document.querySelectorAll("#img-tabs button").forEach((b) => (b.onclick = () => {
    document.querySelectorAll("#img-tabs button").forEach((x) => x.classList.toggle("on", x === b));
    $("#view-img").src = imgs[b.dataset.i][1];
  }));

  // categories
  const max = Math.max(...Object.values(c.by_category));
  $("#cats").innerHTML = Object.entries(c.by_category).map(([k, val]) =>
    `<div class="bar"><span>${esc(k)}</span><div class="track"><div class="fill" style="width:${(100 * val) / max}%"></div></div><span class="v">${usd(val)}</span></div>`).join("");
  const tot = c.material_total + c.labor_total;
  $("#matlab").innerHTML = `<div class="bar"><span>Material</span><div class="track"><div class="fill" style="width:${(100 * c.material_total) / tot}%"></div></div><span class="v">${usd(c.material_total)}</span></div>
    <div class="bar"><span>Labour</span><div class="track"><div class="fill" style="width:${(100 * c.labor_total) / tot}%;background:#8b5cf6"></div></div><span class="v">${usd(c.labor_total)}</span></div>`;

  // BOQ
  let rows = `<tr><th>Component</th><th>Assembly / specification</th><th class="n">Qty</th><th>Unit</th><th class="n">Mat./unit</th><th class="n">Lab./unit</th><th class="n">Material</th><th class="n">Labour</th><th class="n">Total</th></tr>`;
  const cats = {};
  c.boq.forEach((b) => (cats[b.category] = cats[b.category] || []).push(b));
  for (const [cat, items] of Object.entries(cats)) {
    rows += `<tr class="sub"><td colspan="8">${esc(cat)}</td><td class="n">${usd(items.reduce((a, b) => a + b.total, 0))}</td></tr>`;
    rows += items.map((b) => `<tr><td>${esc(b.label)}</td><td><span class="tag">${esc(b.item_id)}</span> <span class="spec">${esc(b.spec)}</span></td>
      <td class="n">${num(b.qty)}</td><td>${b.unit}</td><td class="n">${usd(b.unit_material)}</td><td class="n">${usd(b.unit_labor)}</td>
      <td class="n">${usd(b.material)}</td><td class="n">${usd(b.labor)}</td><td class="n">${usd(b.total)}</td></tr>`).join("");
  }
  const pc = c.markup_pcts;
  rows += `<tr class="sub"><td colspan="8">Direct cost</td><td class="n">${usd(c.direct)}</td></tr>
    <tr><td colspan="8">General conditions (${pc.general_conditions_pct}%)</td><td class="n">${usd(c.general_conditions)}</td></tr>
    <tr><td colspan="8">Overhead &amp; profit (${pc.overhead_profit_pct}%)</td><td class="n">${usd(c.overhead_profit)}</td></tr>
    <tr><td colspan="8">Contingency (${pc.contingency_pct}%)</td><td class="n">${usd(c.contingency)}</td></tr>
    <tr class="tot"><td colspan="8">Total estimate</td><td class="n">${usd(c.total)}</td></tr>`;
  $("#boq").innerHTML = rows;

  // rooms
  $("#rooms").innerHTML = `<tr><th>Room (label)</th><th>Type</th><th class="n">Area m²</th><th>Source</th></tr>` +
    (v.rooms || []).map((x) => `<tr><td>${esc(x.label)}</td><td>${esc(x.type)}</td><td class="n">${num(x.area_m2)}</td><td><span class="tag">${esc(x.area_source)}</span></td></tr>`).join("") +
    `<tr class="sub"><td colspan="2">Net room area (indoor)</td><td class="n">${num(m.net_room_area_m2)}</td><td></td></tr>`;
  $("#agree").innerHTML = `<tr><th>Element</th><th class="n">Vision model</th><th class="n">Detector</th><th class="n">Used</th></tr>` +
    Object.entries(m.count_agreement).map(([k, a]) => {
      const used = k === "doors" ? q.doors_interior + q.doors_exterior : q[k];
      const diff = a.detector != null && a.vlm !== a.detector;
      return `<tr><td>${esc(k)}</td><td class="n">${a.vlm ?? "–"}</td><td class="n ${diff ? "diff" : ""}">${a.detector ?? "–"}</td><td class="n">${used}</td></tr>`;
    }).join("");

  const li = (arr) => (arr && arr.length ? arr.map((x) => `<li>${esc(x)}</li>`).join("") : "<li class='muted'>none</li>");
  $("#issues").innerHTML = li(rv.issues);
  $("#recs").innerHTML = li(rv.recommendations);
  $("#scale").innerHTML = li([
    `Scale: ${m.scale_method}${m.px_per_m ? ` (${m.px_per_m} px/m)` : ""}`,
    ...m.scale_candidates.map((s) => `candidate: ${s.method} = ${s.px_per_m} px/m`),
    `Walls: ${m.wall_source}: exterior ${num(q.ext_wall_length_m)} m, interior ${num(q.int_wall_length_m)} m`,
    ...m.notes, ...(v.uncertainties || []).map((u) => "Vision: " + u),
  ]);
  $("#recon").innerHTML = li([
    ...(r.reconcile.applied || []).map((a) => `${a.field}: ${a.from} → ${a.to} (${a.reason})`),
    ...(r.reconcile.rejected || []).map((a) => `rejected ${a.field} = ${a.value}: ${a.reason}`),
  ]);
  $("#assume").innerHTML = li(r.assumptions);
  $("#meta").textContent = `Models: vision ${r.models.vision}, text ${r.models.text}${r.models.detector ? ", detector YOLO" : ""} · ${r.elapsed_s}s · run ${r.run_id}`;
  $("#dl-json").href = `/runs/${r.run_id}/result.json`;
  history.replaceState(null, "", `#run=${r.run_id}`);
  $("#results").scrollIntoView({ behavior: "smooth" });
}

init();
