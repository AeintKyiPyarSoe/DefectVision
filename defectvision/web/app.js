const $ = (id) => document.getElementById(id);
const LEVELS = ["minor", "moderate", "severe", "critical"];
const ON_PHOTO = { minor: "#4aa3e8", moderate: "#ffb020", severe: "#ff6a33", critical: "#e8409f" };
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** Build an element. Text always goes in as text, never as HTML. */
function el(tag, props = {}, ...kids) {
  const svg = ["g", "path", "rect", "text", "image"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter((k) => k != null && k !== false));
  return node;
}

/* In the Android app a request with a body goes through the app itself, because its web view drops bodies. */
const phone = window.DefectVisionPhone;
const replies = new Map();
window.phoneReply = (id, status, text) => {
  replies.get(id)?.({ ok: status < 300, status, json: async () => JSON.parse(text) });
  replies.delete(id);
};
const asText = (file) => new Promise((done, fail) => {
  const r = new FileReader();
  r.onload = () => done(r.result.slice(r.result.indexOf(",") + 1));
  r.onerror = () => fail(new Error("The photo could not be opened."));
  r.readAsDataURL(file);
});
async function request(path, options) {
  if (!phone || !options?.method) return fetch(path, options);
  let body = options.body ?? "";
  if (body instanceof FormData) {
    const fields = Object.fromEntries(body), file = fields.photo;
    if (file.size > 30 * 1024 * 1024) throw new Error("The photo is over 30 MB.");
    body = JSON.stringify({ ...fields, photo: await asText(file), name: file.name });
  }
  const id = crypto.randomUUID();
  return new Promise((done) => { replies.set(id, done); phone.send(id, options.method, path, body); });
}

async function api(path, options) {
  let res;
  try { res = await request(path, options); } catch (e) { throw e instanceof TypeError ? new Error("The app is not running. Start it again, then retry.") : e; }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `The request failed (${res.status}).`);
  }
  return res.json();
}

/* ---------- photo viewer with millimetre rulers ---------- */
const view = { k: 1, x: 0, y: 0, w: 0, h: 0, mm: 0.1 };
let current = null, selected = null, anim = 0;
const stage = $("stage"), svg = $("svg"), world = $("world");

function fitTo([x0, y0, x1, y1], margin = 1) {
  const W = stage.clientWidth, H = stage.clientHeight;
  const k = Math.min(W / ((x1 - x0) * margin), H / ((y1 - y0) * margin), Math.max(12, minZoom()));
  return { k, x: W / 2 - ((x0 + x1) / 2) * k, y: H / 2 - ((y0 + y1) / 2) * k };
}
const minZoom = () => Math.min(stage.clientWidth / view.w, stage.clientHeight / view.h) || 1;
const whole = () => fitTo([0, 0, view.w, view.h], 1.03);

function moveTo(target, animate = true) {
  cancelAnimationFrame(anim);
  if (!animate || matchMedia("(prefers-reduced-motion: reduce)").matches) { Object.assign(view, target); return paint(); }
  const from = { k: view.k, x: view.x, y: view.y }, t0 = performance.now();
  const step = (t) => {
    const p = Math.min(1, (t - t0) / 260), e = 1 - (1 - p) ** 3;
    for (const key of ["k", "x", "y"]) view[key] = from[key] + (target[key] - from[key]) * e;
    paint();
    if (p < 1) anim = requestAnimationFrame(step);
  };
  anim = requestAnimationFrame(step);
}

function zoomBy(f, cx = stage.clientWidth / 2, cy = stage.clientHeight / 2, animate = true) {
  if (!current) return;
  const k = Math.min(Math.max(view.k * f, minZoom() * 0.8), 40), r = k / view.k;
  moveTo({ k, x: cx - (cx - view.x) * r, y: cy - (cy - view.y) * r }, animate);
}

const zoomedIn = () => view.k > minZoom() * 1.05;

function paint() {
  svg.style.touchAction = current && zoomedIn() ? "none" : "pan-y"; // at full view one finger still scrolls the page
  world.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.k})`);
  for (const tag of world.querySelectorAll(".tag")) tag.setAttribute("transform", `translate(${tag.dataset.x} ${tag.dataset.y}) scale(${1 / view.k})`);
  ruler($("ruler-x"), view.x, true);
  ruler($("ruler-y"), view.y, false);
}

function ruler(canvas, origin, across, pointer) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  if (!current) return;
  const long = across ? w : h, deep = across ? h : w, perMm = view.k / view.mm;
  const raw = 70 / perMm, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw), small = step / 10;
  c.strokeStyle = c.fillStyle = "#51606d";
  c.font = '11px Bahnschrift, "Segoe UI", sans-serif';
  c.beginPath();
  for (let i = Math.floor(-origin / perMm / small); i * small * perMm + origin <= long; i++) {
    const p = Math.round(i * small * perMm + origin) + 0.5, size = i % 10 === 0 ? 12 : i % 5 === 0 ? 8 : 4;
    across ? (c.moveTo(p, deep), c.lineTo(p, deep - size)) : (c.moveTo(deep, p), c.lineTo(deep - size, p));
    if (i % 10 === 0) {
      const label = String(+(i * small).toPrecision(6));
      if (across) c.fillText(label, p + 4, 11);
      else { c.save(); c.translate(11, p - 4); c.rotate(-Math.PI / 2); c.fillText(label, 0, 0); c.restore(); }
    }
  }
  c.stroke();
  if (pointer != null) { c.fillStyle = "#1c3f94"; across ? c.fillRect(pointer - 1, 0, 2, deep) : c.fillRect(0, pointer - 1, deep, 2); }
}

function draw(result, url) {
  Object.assign(view, { w: result.width, h: result.height, mm: result.mm_per_pixel });
  const layers = result.defects.map((d) => {
    const color = ON_PHOTO[d.severity], [x0, y0, x1, y1] = d.box, pad = 4 / Math.max(minZoom(), 0.2);
    const path = d.polygons.map((p) => `M${p.map((q) => q.join(" ")).join("L")}Z`).join("");
    const width = String(d.id).length * 8 + 12;
    return el("g", { class: "defect", "data-id": d.id, onclick: () => !dragged && select(d.id) },
      el("path", { d: path, fill: color, stroke: color }),
      el("rect", { x: x0 - pad, y: y0 - pad, width: x1 - x0 + 2 * pad, height: y1 - y0 + 2 * pad, stroke: color }),
      el("g", { class: "tag", "data-x": x0 - pad, "data-y": Math.max(y0 - pad, 0) },
        el("rect", { x: 0, y: y0 - pad > 20 / minZoom() ? -20 : 0, width, height: 20, style: `fill:${getComputedStyle(document.documentElement).getPropertyValue(`--${d.severity}`)};stroke:none` }),
        el("text", { x: width / 2, y: y0 - pad > 20 / minZoom() ? -10 : 10 }, String(d.id))));
  });
  world.replaceChildren(el("image", { href: url, width: result.width, height: result.height, style: view.w < 1200 ? "image-rendering:auto" : null }), ...layers.reverse());
}

function select(id) {
  selected = selected === id ? null : id;
  for (const g of world.querySelectorAll(".defect")) g.classList.toggle("on", +g.dataset.id === selected);
  for (const b of document.querySelectorAll(".finding")) b.setAttribute("aria-pressed", +b.dataset.id === selected);
  const d = current.defects.find((q) => q.id === selected);
  moveTo(d ? fitTo(d.box, 2.2) : whole());
  if (d) document.querySelector(`.finding[data-id="${id}"]`)?.scrollIntoView({ block: "nearest" });
}

let drag = null, dragged = false, pinch = null;
const fingers = new Map();
const spread = () => {
  const [a, b] = fingers.values(), r = stage.getBoundingClientRect();
  return { far: Math.hypot(a.x - b.x, a.y - b.y) || 1, x: (a.x + b.x) / 2 - r.left, y: (a.y + b.y) / 2 - r.top };
};
svg.addEventListener("pointerdown", (e) => {
  if (!current || e.pointerType !== "touch") return;
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (fingers.size === 2) { pinch = spread(); drag = null; dragged = true; }
});
addEventListener("pointermove", (e) => {
  if (!fingers.has(e.pointerId)) return;
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (!pinch || fingers.size !== 2 || !current) return;
  const now = spread(), k = Math.min(Math.max((view.k * now.far) / pinch.far, minZoom() * 0.8), 40), r = k / view.k;
  moveTo({ k, x: now.x - (pinch.x - view.x) * r, y: now.y - (pinch.y - view.y) * r }, false);
  pinch = now;
});
for (const end of ["pointerup", "pointercancel"]) addEventListener(end, (e) => {
  fingers.delete(e.pointerId);
  if (fingers.size < 2) pinch = null;
  if (end === "pointercancel") drag = null;
});
svg.addEventListener("pointerdown", (e) => { if (fingers.size < 2 && current && e.button === 0) { drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }; dragged = false; } });
addEventListener("pointermove", (e) => {
  if (drag && !pinch && (e.pointerType !== "touch" || zoomedIn())) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 4) { dragged = true; svg.classList.add("dragging"); }
    if (dragged) moveTo({ k: view.k, x: drag.vx + dx, y: drag.vy + dy }, false);
  }
});
addEventListener("pointerup", () => { drag = null; svg.classList.remove("dragging"); });
stage.addEventListener("pointermove", (e) => {
  if (!current) return;
  const r = stage.getBoundingClientRect();
  ruler($("ruler-x"), view.x, true, e.clientX - r.left);
  ruler($("ruler-y"), view.y, false, e.clientY - r.top);
});
stage.addEventListener("pointerleave", () => current && paint());
svg.addEventListener("wheel", (e) => {
  if (!current) return;
  e.preventDefault();
  const r = stage.getBoundingClientRect();
  zoomBy(Math.exp(-e.deltaY * 0.0016), e.clientX - r.left, e.clientY - r.top, false);
}, { passive: false });
$("zoom-in").onclick = () => zoomBy(1.5);
$("zoom-out").onclick = () => zoomBy(1 / 1.5);
$("zoom-fit").onclick = () => current && (selected ? select(selected) : moveTo(whole()));
$("show-outlines").onchange = (e) => svg.classList.toggle("no-outlines", !e.target.checked);
new ResizeObserver(() => { if (current && stage.clientWidth) moveTo(selected ? fitTo(current.defects.find((d) => d.id === selected).box, 2.2) : whole(), false); }).observe(stage);

/* ---------- result panel ---------- */
function sizeText(d) {
  const s = d.sizes;
  if (d.type === "scratch" || d.type === "crack") return `${s.length_mm} mm long, ${s.width_mm} mm wide`;
  if (d.type === "porosity") return `${plural(s.pieces, "spot")}, ${s.area_mm2} mm² in total`;
  return `${s.diameter_mm} × ${s.minor_mm} mm, ${s.area_mm2} mm²`;
}

// In a narrow window the panels stack, so bring the photo and its result up from below the samples.
const bringUp = () => { if (matchMedia("(max-width: 1000px)").matches) $("viewer").scrollIntoView({ block: "start" }); };

function showResult(r) {
  current = r; selected = null;
  stage.parentElement.classList.remove("working");
  $("stage-note").textContent = "";
  $("photo-name").textContent = r.part;
  draw(r, `/api/inspections/${r.id}/photo.jpg`);
  moveTo(whole(), false);
  const base = `/api/inspections/${r.id}/report`;
  $("findings").replaceChildren(
    el("div", { class: `verdict ${r.verdict}` }, el("strong", {}, cap(r.verdict)), el("ul", {}, r.reasons.map((t) => el("li", {}, t)))),
    el("div", { class: "downloads" }, el("a", { class: "button primary", href: `${base}.pdf` }, "Download report (PDF)"), el("a", { class: "button", href: `${base}.json` }, "Data (JSON)"),
      el("button", { type: "button", class: "delete", onclick: () => remove(r) }, "Delete")),
    notice && el("p", { class: "notice" }, notice),
    el("p", { class: "quiet" }, [r.batch && `Batch ${r.batch}`, new Date(r.created).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }), `checked in ${r.seconds} s`].filter(Boolean).join(", ")),
    r.defects.length > 0 && el("h2", { style: "margin:0" }, plural(r.defects.length, "defect")),
    el("ol", { class: "list" }, r.defects.map((d) => el("li", {},
      el("button", { type: "button", class: "finding", "data-id": d.id, "aria-pressed": "false", onclick: () => select(d.id) },
        el("span", { class: "badge", style: `background:var(--${d.severity})` }, String(d.id)),
        el("span", { class: "head" }, el("span", {}, cap(d.type)), el("span", {}, cap(d.severity))),
        el("span", { class: "gauge", title: `Severity score ${d.score} of 100` }, LEVELS.map((l) => el("i", { style: l === d.severity ? `background:var(--${l})` : null })), el("b", { style: `left:${d.score}%` })),
        el("span", { class: "rest" }, sizeText(d)),
        el("span", { class: "rest muted" }, `${cap(d.location)}, ${Math.round(d.confidence * 100)}% confidence`),
        d.needs_review && el("span", { class: "rest warn" }, `Check by eye: ${d.review_reason}`))))));
}

async function remove(r) {
  if (!confirm(`Delete the inspection of ${r.part} and its photo? This cannot be undone.`)) return;
  try { await api(`/api/inspections/${r.id}`, { method: "DELETE" }); } catch (e) { $("problem").textContent = e.message; $("problem").hidden = false; return; }
  const at = queue.findIndex((q) => q.id === r.id);
  if (at >= 0) queue.splice(at, 1);
  note("Choose a photo or a sample part to inspect it.");
  history.replaceState(null, "", "#/");
  drawQueue();
}

/* ---------- queue ---------- */
const queue = [];
let running = false, notice = "";

function drawQueue() {
  $("queue-box").hidden = !queue.length;
  const left = queue.filter((q) => q.state === "waiting" || q.state === "working").length;
  $("queue-title").textContent = left ? `Inspecting, ${left} left` : "This session";
  $("queue").replaceChildren(...queue.slice().reverse().map((q) => el("li", {},
    el("button", { type: "button", disabled: !q.id && !q.error, "aria-current": q.id && current?.id === q.id ? "true" : null, title: q.error || q.label, onclick: () => (q.id ? (location.hash = `#/i/${q.id}`) : note(q.error)) },
      el("span", {}, q.label),
      q.id ? el("span", { class: "mark", style: `--c:var(--${q.verdict})` }, cap(q.verdict)) : el("span", {}, { waiting: "Waiting", working: "Checking", failed: "Not read" }[q.state])))));
}

function note(text) {
  current = null; world.replaceChildren(); paint();
  $("viewer").classList.remove("working");
  $("photo-name").textContent = "No photo open";
  $("stage-note").textContent = text;
  $("findings").replaceChildren(el("p", { class: "quiet" }, "The result and every defect found will be listed here."));
}

function add(files) {
  const many = files.length > 1, part = $("part").value.trim();
  files.forEach((file, i) => queue.push({ file, state: "waiting", label: part ? (many ? `${part}-${i + 1}` : part) : file.name.replace(/\.[^.]+$/, ""), batch: $("batch").value, scale: $("scale").value }));
  if (location.hash && location.hash !== "#/" && !location.hash.startsWith("#/i/")) location.hash = "#/";
  run();
}

async function run() {
  if (running) return;
  running = true;
  bringUp();
  for (let q; (q = queue.find((x) => x.state === "waiting"));) {
    q.state = "working"; drawQueue();
    $("viewer").classList.add("working");
    $("stage-note").textContent = `Checking ${q.label}…`;
    const form = new FormData();
    form.append("photo", q.file); form.append("part", q.label); form.append("batch", q.batch);
    if (+q.scale > 0) form.append("mm_per_pixel", q.scale);
    try {
      const r = await api("/api/inspect", { method: "POST", body: form });
      Object.assign(q, { state: "done", id: r.id, verdict: r.verdict, file: null });
      showResult(r);
      history.replaceState(null, "", `#/i/${r.id}`);
      nav("inspect");
    } catch (e) {
      Object.assign(q, { state: "failed", error: `${q.label}: ${e.message}`, file: null });
      note(q.error);
    }
    drawQueue();
  }
  running = false;
}

$("files").onchange = (e) => { add([...e.target.files]); e.target.value = ""; };
$("camera-file").onchange = $("files").onchange;
$("intake").onsubmit = (e) => e.preventDefault();
addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); document.body.classList.add("dragging"); } });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (e) => { e.preventDefault(); document.body.classList.remove("dragging"); if (e.dataTransfer.files.length) add([...e.dataTransfer.files]); });

/* ---------- history ---------- */
let offset = 0, historyRun = 0;
async function loadHistory(more = false) {
  const mine = ++historyRun;
  offset = more ? offset + 50 : 0;
  const q = new URLSearchParams({ search: $("h-search").value, verdict: $("h-verdict").value, batch: $("h-batch").value, offset });
  const { items, total } = await api(`/api/inspections?${q}`);
  if (mine !== historyRun) return; // a newer search has started
  const rows = items.map((i) => el("tr", { onclick: (e) => { if (!e.target.closest("a")) location.hash = `#/i/${i.id}`; } },
    el("td", {}, el("img", { src: `/api/inspections/${i.id}/small.jpg`, alt: "", loading: "lazy" })),
    el("td", {}, el("a", { href: `#/i/${i.id}` }, i.part)), el("td", {}, i.batch || "–"),
    el("td", {}, new Date(i.created).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })),
    el("td", {}, el("span", { class: "mark", style: `--c:var(--${i.verdict})` }, cap(i.verdict))),
    el("td", { class: "num" }, String(i.defects)),
    el("td", {}, i.worst ? el("span", { class: "mark round", style: `--c:var(--${i.worst})` }, cap(i.worst)) : "–"),
    el("td", {}, el("a", { href: `/api/inspections/${i.id}/report.pdf` }, "PDF"))));
  const body = document.querySelector("#h-table tbody");
  more ? body.append(...rows) : body.replaceChildren(...rows);
  $("h-table").hidden = !total;
  $("h-empty").hidden = !!total;
  const filtered = $("h-search").value || $("h-verdict").value || $("h-batch").value;
  $("h-empty").textContent = filtered ? "Nothing matches these filters." : "No inspections yet. Inspect a photo and it will be saved here.";
  $("h-more").hidden = body.children.length >= total;
}
let typing;
$("h-search").oninput = () => { clearTimeout(typing); typing = setTimeout(guard(loadHistory), 200); };
$("h-verdict").onchange = $("h-batch").onchange = () => guard(loadHistory)();
$("h-more").onclick = () => guard(loadHistory)(true);

async function fillBatches(select) {
  const keep = select.value, names = await api("/api/batches");
  select.replaceChildren(el("option", { value: "" }, "All"), ...names.map((n) => el("option", { value: n }, n)));
  if (names.includes(keep)) select.value = keep;
}

/* ---------- totals ---------- */
async function loadTotals() {
  const batch = $("t-batch").value, s = await api(`/api/stats?${new URLSearchParams({ batch })}`), q = new URLSearchParams({ batch });
  for (const [id, path] of [["t-pdf", "/api/batch.pdf"], ["t-csv", "/api/export.csv"]]) { $(id).href = `${path}?${q}`; $(id).hidden = !s.total; }
  if (!s.total) return $("totals").replaceChildren(el("p", { class: "quiet" }, "No inspections yet. Totals appear after the first one."));
  const sum = (c) => LEVELS.reduce((n, l) => n + s.by_type[c][l], 0);
  const types = Object.keys(s.by_type).sort((a, b) => sum(b) - sum(a)), most = Math.max(1, ...types.map(sum));
  const figure = (value, label, color) => el("div", {}, el("strong", {}, String(value)), color ? el("span", { class: "mark", style: `--c:var(--${color})` }, label) : label);
  $("totals").replaceChildren(
    el("div", { class: "figures" }, figure(s.total, "Parts inspected"), figure(`${s.pass_rate}%`, "Pass rate"), figure(s.pass, "Passed", "pass"), figure(s.review, "To review", "review"), figure(s.fail, "Failed", "fail")),
    el("h2", {}, "Defects by type and severity"),
    el("div", { class: "legend" }, LEVELS.map((l) => el("span", { class: "mark", style: `--c:var(--${l})` }, cap(l)))),
    el("div", { class: "table-wrap" }, el("table", { class: "chart" },
      el("thead", {}, el("tr", {}, el("th", {}, "Type"), el("th", {}, el("span", { class: "sr" }, "Chart")), LEVELS.map((l) => el("th", { class: "num" }, cap(l))), el("th", { class: "num" }, "Total"))),
      el("tbody", {}, types.map((c) => el("tr", {}, el("td", {}, cap(c)),
        el("td", { class: "bar-cell" }, el("div", { class: "bar", style: `width:${(100 * sum(c)) / most}%` }, LEVELS.filter((l) => s.by_type[c][l]).map((l) =>
          el("span", { style: `flex:${s.by_type[c][l]};--c:var(--${l})`, onpointermove: (e) => tip(e, `${s.by_type[c][l]} ${l} ${c}`), onpointerleave: () => ($("tip").hidden = true) })))),
        LEVELS.map((l) => el("td", { class: "num" }, s.by_type[c][l] ? String(s.by_type[c][l]) : "–")), el("td", { class: "num" }, el("strong", {}, String(sum(c))))))))));
}
function tip(e, text) {
  const t = $("tip"); t.textContent = text; t.hidden = false;
  t.style.left = `${Math.min(e.clientX + 12, innerWidth - t.offsetWidth - 8)}px`; t.style.top = `${e.clientY - 38}px`;
}
$("t-batch").onchange = () => guard(loadTotals)();

/* ---------- limits ---------- */
const METRIC = { length_mm: ["Length", "mm"], diameter_mm: ["Longest side", "mm"], area_mm2: ["Total area", "mm²"] };
function drawLimits(s) {
  const input = (name, value, label) => el("input", { name, type: "number", min: 0, step: "any", value, required: true, "aria-label": label });
  $("limits-body").replaceChildren(
    el("div", { class: "table-wrap" }, el("table", { class: "limits" },
      el("thead", {}, el("tr", {}, el("th", {}, "Defect"), LEVELS.slice(1).map((l) => el("th", { class: "num" }, `${cap(l)} from`)))),
      el("tbody", {}, Object.entries(s.severity).map(([c, r]) => el("tr", {}, el("td", {}, cap(c), el("small", {}, METRIC[r.metric].join(", "))),
        r.limits.map((v, i) => el("td", { class: "num" }, input(`${c}.${i}`, v, `${cap(c)}, ${LEVELS[i + 1]} from`)))))))),
    el("div", { class: "rule" },
      el("label", { class: "field" }, "One defect fails the part when it is", el("select", { name: "fail_at" }, LEVELS.slice(1).map((l) => el("option", { value: l, selected: l === s.verdict.fail_at }, l === "critical" ? "Critical" : `${cap(l)} or worse`)))),
      el("label", { class: "field" }, "Moderate defects allowed", el("input", { name: "max_moderate", type: "number", min: 0, step: 1, value: s.verdict.max_moderate })),
      el("label", { class: "field" }, "Scale, mm per pixel", el("input", { name: "mm", type: "number", min: 0.0001, max: 100, step: "any", value: s.calibration.mm_per_pixel }))));
  $("scale").value = s.calibration.mm_per_pixel;
}
const say = (text, bad) => { $("limits-note").textContent = text; $("limits-note").classList.toggle("bad", !!bad); };
$("limits-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target), severity = {};
  for (const [k, v] of f) { const [c, i] = k.split("."); if (i) (severity[c] ??= { limits: [] }).limits[i] = v; }
  try {
    drawLimits(await api("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ severity, verdict: { fail_at: f.get("fail_at"), max_moderate: f.get("max_moderate") }, calibration: { mm_per_pixel: f.get("mm") } }) }));
    say("Limits saved.");
  } catch (err) { say(err.message, true); }
};
$("limits-reset").onclick = async () => { try { drawLimits(await api("/api/settings", { method: "DELETE" })); $("problem").hidden = true; say("Example values restored."); } catch (e) { say(e.message, true); } };

/* ---------- pages ---------- */
function nav(page) {
  for (const p of ["inspect", "history", "totals", "limits"]) {
    $(`view-${p}`).hidden = p !== page;
    const a = document.querySelector(`[data-nav=${p}]`);
    p === page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  }
  $("about").hidden = page === "inspect";
}
const guard = (fn) => async (...args) => { try { $("problem").hidden = true; await fn(...args); } catch (e) { $("problem").textContent = e.message; $("problem").hidden = false; } };
const route = guard(async () => {
  const [, page = "", id] = location.hash.split("/");
  $("tip").hidden = true;
  if (page === "history") { nav("history"); await fillBatches($("h-batch")); await loadHistory(); }
  else if (page === "totals") { nav("totals"); await fillBatches($("t-batch")); await loadTotals(); }
  else if (page === "limits") { nav("limits"); say(""); drawLimits(await api("/api/settings")); }
  else {
    nav("inspect");
    if (page === "i" && id && current?.id !== id) { showResult(await api(`/api/inspections/${encodeURIComponent(id)}`)); bringUp(); }
    drawQueue();
  }
});
addEventListener("hashchange", route);

guard(async () => {
  const status = await api("/api/status");
  notice = status.notice;
  for (const n of document.querySelectorAll("[data-notice]")) { n.textContent = notice; n.hidden = !notice; }
  $("version").textContent = `DefectVision ${status.version}`;
  $("source").href = status.source;
  $("licences").hidden = !status.licences;
  $("camera").hidden = !phone;
  if (phone) $("drop-hint").textContent = "from this phone";
  $("samples-box").hidden = !status.samples.length;
  $("samples").replaceChildren(...status.samples.map((name) => {
    const label = name.replace(/\.jpg$/, "").replace(/^\d+-/, "").replaceAll("-", " ");
    return el("button", { type: "button", title: `Inspect sample: ${label}`, onclick: guard(async () => {
      const blob = await (await fetch(`/samples/${name}`)).blob();
      add([new File([blob], name.replace(/^\d+-/, ""), { type: "image/jpeg" })]);
    }) }, el("img", { src: `/samples/${name}`, alt: `Sample: ${label}` }));
  }));
  await route();
  if (status.problem) throw new Error(status.problem);
  if (!location.hash.startsWith("#/limits")) drawLimits(await api("/api/settings"));
})();
