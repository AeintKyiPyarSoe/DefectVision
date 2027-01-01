// Uses the app from outside, through the debugging port that test phones give every web view.
//   node android/check.mjs PORT inspect EXPECTED PROOF   the same answers as the PC, then reports, limits, search and delete
//   node android/check.mjs PORT tap SELECTOR             a real tap, which opening files and the camera needs
//   node android/check.mjs PORT fits                     the whole width can be seen, upright or sideways
//   node android/check.mjs PORT saved                    earlier inspections are still there
import { readFile, writeFile } from "node:fs/promises";
import assert from "node:assert/strict";
const [port, what, a, b] = process.argv.slice(2), pause = (ms) => new Promise((r) => setTimeout(r, ms));
setTimeout(() => { console.error("Took too long"); process.exit(1); }, 400000).unref();

let page;
for (let i = 0; i < 60 && !page; i++) {
  try { page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((p) => p.type === "page" && p.url.includes("app.defectvision")); } catch { /* not ready yet */ }
  if (!page) await pause(1000);
}
assert(page, "The page never opened");
const ws = new WebSocket(page.webSocketDebuggerUrl), wait = new Map(), wrong = [];
let n = 0;
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id) { wait.get(d.id)(d); wait.delete(d.id); }
  else if (d.method === "Runtime.exceptionThrown") wrong.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  else if (d.method === "Log.entryAdded" && d.params.entry.level === "error") wrong.push(`${d.params.entry.text} ${d.params.entry.url ?? ""}`);
};
await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
const send = (method, params = {}) => new Promise((r) => { wait.set(++n, r); ws.send(JSON.stringify({ id: n, method, params })); });
const run = async (code) => {
  const r = (await send("Runtime.evaluate", { expression: code, awaitPromise: true, returnByValue: true })).result;
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value;
};
const until = async (code, tries = 120) => { for (let i = 0; i < tries; i++) { if (await run(code)) return; await pause(500); } throw new Error(`Waited too long for: ${code}`); };
// The page's own way of sending, with the answer given back here.
const ask = (method, path, body = "") => run(`new Promise((done) => { const own = window.phoneReply, me = "t" + Math.random();
  window.phoneReply = (id, status, text) => { if (id !== me) return own(id, status, text); window.phoneReply = own; done({ status, body: JSON.parse(text) }); };
  DefectVisionPhone.send(me, ${JSON.stringify(method)}, ${JSON.stringify(path)}, ${JSON.stringify(body)}); })`);
const get = (path) => run(`fetch(${JSON.stringify(path)}).then(async (r) => ({ status: r.status, body: await r.json() }))`);
const file = async (path) => Buffer.from(await run(`fetch(${JSON.stringify(path)}).then(async (r) => { if (!r.ok) throw new Error(r.status + " " + await r.text());
  const f = new FileReader(); f.readAsDataURL(await r.blob()); await new Promise((ok) => (f.onload = ok)); return f.result.split(",")[1]; })`), "base64");

await send("Runtime.enable"); await send("Log.enable");
await until(`!document.getElementById("samples-box").hidden`, 240);

if (what === "tap") {
  const [x, y] = await run(`(() => { const e = document.querySelector(${JSON.stringify(a)}); e.scrollIntoView({ block: "center" }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
  await pause(500);
  for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
} else if (what === "fits") {
  const s = await run("({ scale: visualViewport.scale, seen: visualViewport.width, page: document.documentElement.scrollWidth, sideways: innerWidth > innerHeight })");
  console.log(JSON.stringify(s)); assert(Math.abs(s.scale - 1) < 0.02 && s.page <= s.seen + 1, "part of the page is out of sight");
} else if (what === "saved") {
  const list = (await get("/api/inspections")).body;
  assert(list.total >= 9, `only ${list.total} inspections are left`);
  await run(`location.hash = "#/history"`); await until(`document.querySelectorAll("#h-table tbody tr").length >= 9`);
  await until(`[...document.querySelectorAll("#h-table img")].slice(0, 3).every((i) => i.complete && i.naturalWidth > 0)`);
} else if (what === "inspect") {
  const want = JSON.parse(await readFile(`${a}/expected.json`, "utf8")), ids = {}, times = [];
  const status = (await get("/api/status")).body;
  console.log(JSON.stringify(status)); assert(status.ready && status.notice && status.samples.length === 9);
  for (const [name, w] of Object.entries(want)) {
    const r = await ask("POST", "/api/inspect", JSON.stringify({ photo: (await readFile(`${a}/${name}.png`)).toString("base64"), name: `${name}.png`, part: name, batch: "check ไทย" }));
    assert.equal(r.status, 200, JSON.stringify(r.body)); const g = r.body; ids[name] = g.id; times.push(g.seconds);
    const brief = (v) => ({ verdict: v.verdict, reasons: v.reasons, width: v.width, height: v.height, defects: v.defects.map((d) => [d.type, d.severity, d.source, d.needs_review, d.review_reason]) });
    try {
      assert.deepEqual(brief(g), brief(w));
      w.defects.forEach((d, i) => {
        for (const k of ["area_mm2", "length_mm", "width_mm", "diameter_mm", "minor_mm"]) { const x = d.sizes[k], y = g.defects[i].sizes[k]; assert(Math.abs(x - y) <= 0.02 * x + 0.05, `${k} ${x} on the PC, ${y} here`); }
        assert(Math.abs(d.confidence - g.defects[i].confidence) <= 0.02, `confidence ${d.confidence} on the PC, ${g.defects[i].confidence} here`);
      });
      console.log("same as the PC:", name, g.verdict, g.defects.length, "defects", g.seconds, "s");
    } catch (e) { wrong.push(`${name}: ${e.message}`); }
  }
  const first = ids["01-cracked-casting"], at = `/api/inspections/${first}`;
  for (const [path, name] of [[`${at}/report.pdf`, "part.pdf"], [`/api/inspections/${ids["06-large-panel"]}/report.pdf`, "part-many.pdf"], ["/api/batch.pdf?batch=" + encodeURIComponent("check ไทย"), "batch.pdf"], ["/api/export.csv", "all.csv"], [`${at}/overlay.jpg`, "overlay.jpg"]])
    await writeFile(`${b}/${name}`, await file(path));
  assert((await readFile(`${b}/part.pdf`)).subarray(0, 5).equals(Buffer.from("%PDF-")));
  assert.equal((await readFile(`${b}/all.csv`, "utf8")).split("\r\n").filter((l) => l.includes("ไทย")).length, Object.values(want).reduce((s, w) => s + Math.max(1, w.defects.length), 0));
  // What the page cannot do must be refused, with words for the person.
  const quiet = wrong.length;
  assert.equal((await ask("POST", "/api/inspect", JSON.stringify({ photo: btoa("not a photo"), name: "a.jpg" }))).status, 415);
  assert.equal((await ask("PUT", "/api/settings", JSON.stringify({ severity: { dent: { limits: [9, 5, 1] } } }))).status, 422);
  assert.equal((await ask("POST", "/api/inspect", JSON.stringify({ photo: "", name: "a.jpg" }))).status, 400);
  const changed = await ask("PUT", "/api/settings", JSON.stringify({ severity: { dent: { limits: [1, 2, 3] } } }));
  assert.deepEqual(changed.body.severity.dent.limits, [1, 2, 3]); await ask("DELETE", "/api/settings");
  assert.equal((await get("/api/inspections?search=CRACKED")).body.total, 1);
  assert.equal((await get("/api/inspections/..%2f..%2fdatabases")).status, 404);
  assert.equal((await get("/../config.json")).status, 404);
  assert.equal(await run(`fetch("https://example.com/").then(() => "reached", () => "blocked")`), "blocked");
  await pause(500); wrong.length = quiet;  // the refusals above are logged as errors by the web view
  // A person's way: tap a sample, open the other pages, delete one.
  await run(`document.querySelector("#samples button").click()`); await until(`!!document.querySelector("#findings .verdict, #findings h2, #findings .downloads")`, 240);
  const before = (await get("/api/inspections")).body.total;
  assert.equal(before, 10); const extra = (await get("/api/inspections")).body.items[0].id;
  assert.equal((await ask("DELETE", `/api/inspections/${extra}`)).status, 200); assert.equal((await get("/api/inspections")).body.total, 9);
  assert(await run(`document.documentElement.scrollWidth <= innerWidth`), "the page is wider than the phone");
  await run(`location.hash = "#/i/${ids["06-large-panel"]}"`); await until(`document.getElementById("photo-name").textContent.includes("06-large") && document.querySelectorAll("#world image").length === 1`); await pause(5000);
  await send("Log.clear");  // the refusals above would be told again to the next visit
  console.log("average", (times.reduce((s, t) => s + t) / times.length).toFixed(1), "s a photo on this slow virtual phone");
}
ws.close();
if (wrong.length) { console.error("WRONG:", wrong.join("\n")); process.exit(1); }
console.log(what, a ?? "", "ok");
process.exit(0);
