#include "server/web_ui.hpp"

namespace sledge::server {

// Single self-contained page: no external fonts, scripts or images, so it
// works offline on the device. All dynamic text is inserted with textContent.
const char* index_html() {
    return R"SLEDGEHTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#0c0e12">
<title>Sledge</title>
<style>
:root{--bg:#0c0e12;--panel:#14171d;--line:#252a35;--text:#e6e9ef;--dim:#8b94a7;--acc:#ff9f1c;--good:#3ddc84;--warn:#ffcc33;--bad:#ff5c5c;--blue:#5aa9ff;--r:10px}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:13px/1.35 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%}
button,input,textarea{font:inherit;color:inherit}
button{cursor:pointer}
header{display:flex;align-items:center;gap:8px;height:36px;padding:0 10px;border-bottom:1px solid var(--line);background:#0f1217}
.brand{font-weight:800;letter-spacing:.14em;color:var(--acc)}
#dev{flex:1;min-width:0;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{width:8px;height:8px;border-radius:50%;background:var(--bad);flex:none}
.dot.on{background:var(--good)}
.tabs{display:none;gap:4px}
.tabs button{background:none;border:1px solid var(--line);border-radius:999px;padding:3px 12px;color:var(--dim)}
.tabs button.on{border-color:var(--acc);color:var(--text)}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px;padding:8px;height:calc(100% - 36px)}
.pane{min-height:0;display:flex;flex-direction:column;gap:8px}
#live{overflow:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:8px 10px}
.row{display:flex;gap:6px;align-items:center}
input,textarea{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:6px 8px;min-width:0}
input{flex:1}
.act{background:var(--acc);color:#111;border:0;border-radius:8px;padding:6px 12px;font-weight:700}
.ghost{background:none;border:1px solid var(--line);border-radius:8px;padding:6px 10px;color:var(--dim)}
.fpsline{display:flex;align-items:baseline;gap:8px;margin-top:6px;min-width:0}
.big{font-size:44px;font-weight:800;font-variant-numeric:tabular-nums;line-height:1}
.unit{color:var(--dim)}
#fpsSrc{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:right}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;margin-top:6px;text-align:center}
.stats b{display:block;font-size:16px;font-variant-numeric:tabular-nums}
.stats span,.lbl{color:var(--dim);font-size:11px}
canvas{display:block;width:100%;height:64px;margin-top:6px}
.sub{color:var(--dim);font-size:11px}
#thr{margin-top:4px;min-height:14px}
.temps{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;text-align:center}
.temps b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.clk{display:grid;grid-template-columns:minmax(64px,38%) 1fr auto;gap:6px;align-items:center;margin:3px 0}
.clk .name{color:var(--dim);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar{position:relative;height:10px;background:var(--bg);border-radius:5px;overflow:hidden}
.bar i{position:absolute;left:0;top:0;bottom:0;background:var(--blue);border-radius:5px;transition:width .3s}
.bar u{position:absolute;top:0;bottom:0;width:2px;background:var(--bad)}
.clk .v{font-variant-numeric:tabular-nums;font-size:11px;min-width:92px;text-align:right}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.log{flex:1;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:6px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;padding:6px 9px;border-radius:10px}
.msg.user{align-self:flex-end;background:#26324a;max-width:92%}
.msg.assistant{background:#1a1e27}
.msg.reason{color:var(--dim);font-size:11px;border-left:2px solid var(--line);border-radius:0;padding:2px 8px}
.think{color:var(--dim);font-size:11px;border-left:2px solid var(--line);padding:2px 8px}
.think summary{cursor:pointer;list-style:none;user-select:none}
.think summary::-webkit-details-marker{display:none}
.think summary::before{content:"\25B8  "}
.think[open] summary::before{content:"\25BE  "}
.think .body{white-space:pre-wrap;overflow-wrap:anywhere;margin-top:3px}
#log.nothink .think{display:none}
.msg.err{color:var(--bad);background:#2a1618}
.tool{font:11px/1.35 ui-monospace,Menlo,Consolas,monospace;color:var(--dim);border:1px dashed var(--line);border-radius:8px;padding:4px 8px;white-space:pre-wrap;overflow-wrap:anywhere}
.tool.ok{border-style:solid;border-color:#2b5d3f}.tool.fail{border-style:solid;border-color:#6b2b2b}
.approve{border:1px solid var(--acc);border-radius:8px;padding:6px 8px}
.approve .row{margin-top:6px}
.empty{color:var(--dim);text-align:center;margin:auto;padding:12px}
form{display:flex;gap:6px}
textarea{flex:1;resize:none;max-height:120px}
[hidden]{display:none!important}
.chatbar{display:flex;gap:6px;align-items:center;overflow-x:auto;scrollbar-width:none}
.chatbar>*{flex:none}
.chatbar .grow{flex:1}
.chatbar .pill{flex:0 1 auto;min-width:0}
.chatbar .ghost,.chatbar select{padding:4px 9px;font-size:12px}
.chatbar .ghost.on{border-color:var(--acc);color:var(--text)}
select{background:var(--bg);border:1px solid var(--line);border-radius:8px;color:var(--text)}
.pill{max-width:58%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;border:1px solid var(--line);border-radius:999px;padding:3px 10px;background:none;color:var(--dim);font-size:12px}
.pill.live{border-color:var(--acc);color:var(--text)}
.pill.fin{border-color:#2b5d3f;color:var(--good)}
.todo{display:flex;flex-direction:column;gap:3px;max-height:34%;overflow:auto}
.todo div{display:flex;gap:6px;align-items:baseline;overflow-wrap:anywhere}
.todo .st{flex:none;width:1.2em;text-align:center}
.todo .done{color:var(--dim);text-decoration:line-through}
.todo .doing{color:var(--acc);font-weight:600}
.sess{display:flex;flex-direction:column;gap:2px;max-height:40%;overflow:auto}
.sess .item{display:flex;gap:8px;align-items:center;padding:4px 0;border-bottom:1px solid var(--line)}
.sess .item:last-child{border-bottom:0}
.sess .meta{flex:1;min-width:0}
.sess .meta b{display:block;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sess .item.cur .meta b{color:var(--acc)}
.chips{display:flex;gap:6px;overflow-x:auto;padding-bottom:2px;scrollbar-width:none}
.chips button{flex:none;background:none;border:1px solid var(--line);border-radius:999px;padding:3px 10px;color:var(--dim);font-size:12px}
@media (max-width:760px){
 .tabs{display:flex}
 main{grid-template-columns:1fr}
 .pane{display:none}
 .pane.on{display:flex}
}
@media (max-height:520px){.big{font-size:34px}canvas{height:48px}.temps b{font-size:17px}.card{padding:6px 8px}}
</style>
</head>
<body>
<header>
 <span class="dot" id="dot"></span><span class="brand">SLEDGE</span><span id="dev">connecting...</span>
 <nav class="tabs"><button type="button" data-tab="live" class="on">Live</button><button type="button" data-tab="chat">Chat</button></nav>
</header>
<main>
 <section class="pane on" id="live">
  <div class="card">
   <div class="row"><input id="pkg" list="pkgs" placeholder="package (auto-detect)" autocomplete="off" autocapitalize="off" spellcheck="false"><datalist id="pkgs"></datalist><button type="button" class="act" id="fpsBtn">Start</button></div>
   <div class="fpsline"><span class="big" id="fps">--</span><span class="unit">fps</span><span class="sub" id="fpsSrc"></span></div>
   <div class="stats">
    <div><b id="p50">--</b><span>p50 ms</span></div><div><b id="p95">--</b><span>p95 ms</span></div><div><b id="p99">--</b><span>p99 ms</span></div><div><b id="j8">--</b><span>&gt;8.33 ms</span></div><div><b id="j16">--</b><span>&gt;16.67 ms</span></div>
   </div>
   <canvas id="ft"></canvas>
  </div>
  <div class="card">
   <div class="temps">
    <div><b id="tcpu">--</b><span class="lbl">CPU &deg;C</span></div><div><b id="tgpu">--</b><span class="lbl">GPU &deg;C</span></div><div><b id="tskin">--</b><span class="lbl">Skin &deg;C</span></div><div><b id="tbat">--</b><span class="lbl" id="tbatl">Battery</span></div>
   </div>
   <canvas id="tc"></canvas>
   <div class="sub" id="thr"></div>
  </div>
  <div class="card" id="clocks"><div class="sub">waiting for telemetry...</div></div>
 </section>
 <section class="pane" id="chat">
  <div class="chatbar">
   <button type="button" class="pill" id="todoPill" hidden title="Task checklist">0/0</button>
   <span class="grow"></span>
   <select id="effort" title="How hard the model thinks"><option value="">effort: default</option><option value="low">effort: low</option><option value="medium">effort: medium</option><option value="high">effort: high</option><option value="xhigh">effort: xhigh</option></select>
   <button type="button" class="ghost on" id="thinkBtn" title="Show or hide the model's thinking">Thinking</button>
   <button type="button" class="ghost" id="compactBtn" title="Shrink the conversation to free context">Compact</button>
   <button type="button" class="ghost" id="sessionsBtn" title="Saved conversations">Sessions</button>
   <button type="button" class="ghost" id="reset" title="Start a new conversation">Clear</button>
  </div>
  <div class="card todo" id="todoPanel" hidden></div>
  <div class="card sess" id="sessionsPanel" hidden></div>
  <div class="card log" id="log"><div class="empty" id="empty">Ask about frame pacing, heat, crashes or your native code.</div></div>
  <div class="chips" id="chips">
   <button type="button">Measure the game on screen for 10 s</button><button type="button">Is it thermal throttling?</button><button type="button">Why is it stuttering?</button><button type="button">Check logcat for crashes</button><button type="button">Probe this device</button>
  </div>
  <form id="form"><textarea id="msg" rows="1" placeholder="Ask Sledge..." enterkeyhint="send"></textarea><button class="act" id="send" type="submit">Send</button></form>
 </section>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const TOKEN = (() => {
  const m = location.hash.match(/token=([0-9a-fA-F]+)/);
  if (m) {
    sessionStorage.setItem("sledge-token", m[1]);
    history.replaceState(null, "", location.pathname);
  }
  return sessionStorage.getItem("sledge-token") || "";
})();

async function api(path, opts) {
  opts = opts || {};
  const headers = { "X-Sledge-Token": TOKEN };
  let body;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, { method: opts.method || "GET", headers, body, cache: "no-store" });
  if (!res.ok) {
    let msg = "HTTP " + res.status;
    try { msg = (await res.json()).error || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return res;
}
const getJSON = async (path) => (await api(path)).json();
const post = (path, json) => api(path, { method: "POST", json: json || {} });
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d) => (v === null || v === undefined || isNaN(v)) ? "--" : Number(v).toFixed(d);

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x.dataset.tab === name));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("on", p.id === name));
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

function canvas2d(el) {
  const dpr = window.devicePixelRatio || 1;
  const w = el.clientWidth, h = el.clientHeight;
  if (el.width !== Math.round(w * dpr) || el.height !== Math.round(h * dpr)) {
    el.width = Math.round(w * dpr);
    el.height = Math.round(h * dpr);
  }
  const c = el.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  return { c, w, h };
}

let lastFrames = [];
function drawFrames(times) {
  lastFrames = times || [];
  const { c, w, h } = canvas2d($("ft"));
  if (!lastFrames.length || !w) return;
  const top = Math.max(34, ...lastFrames);
  const y = (ms) => h - Math.min(ms, top) / top * (h - 2);
  const bw = w / lastFrames.length;
  lastFrames.forEach((ms, i) => {
    c.fillStyle = ms > 17.17 ? css("--bad") : ms > 8.83 ? css("--warn") : css("--good");
    const barTop = y(ms);
    c.fillRect(i * bw, barTop, Math.max(1, bw - 0.5), h - barTop);
  });
  c.strokeStyle = "rgba(255,255,255,.3)";
  c.setLineDash([3, 3]);
  for (const ms of [8.33, 16.67]) {
    const ly = Math.round(y(ms)) + 0.5;
    c.beginPath(); c.moveTo(0, ly); c.lineTo(w, ly); c.stroke();
  }
  c.setLineDash([]);
}

const hist = { cpu: [], gpu: [], skin: [] };
const HIST = 120;
function drawTemps() {
  const { c, w, h } = canvas2d($("tc"));
  const all = [].concat(hist.cpu, hist.gpu, hist.skin).filter((v) => v !== null && v !== undefined);
  if (!all.length || !w) return;
  let lo = Math.min(...all) - 2, hi = Math.max(...all) + 2;
  if (hi - lo < 10) hi = lo + 10;
  for (const [key, color] of [["skin", css("--blue")], ["gpu", css("--acc")], ["cpu", css("--bad")]]) {
    const arr = hist[key];
    c.strokeStyle = color;
    c.lineWidth = 1.5;
    c.beginPath();
    let started = false;
    arr.forEach((v, i) => {
      if (v === null || v === undefined) return;
      const x = w - (arr.length - 1 - i) * (w / (HIST - 1));
      const py = h - (v - lo) / (hi - lo) * h;
      if (started) c.lineTo(x, py); else c.moveTo(x, py);
      started = true;
    });
    c.stroke();
  }
  c.fillStyle = css("--dim");
  c.font = "10px system-ui, sans-serif";
  c.fillText(hi.toFixed(0) + "\u00b0", 2, 10);
  c.fillText(lo.toFixed(0) + "\u00b0", 2, h - 2);
}

function setTemp(id, v) {
  const el = $(id);
  if (v === null || v === undefined) { el.textContent = "--"; el.className = ""; return; }
  el.textContent = v.toFixed(1);
  el.className = v >= 80 ? "bad" : v >= 65 ? "warn" : "good";
}

const mhz = (v) => (v === null || v === undefined) ? "?" : v >= 1000 ? (v / 1000).toFixed(2) + " GHz" : v + " MHz";
function clockRow(name, cur, cap, hw, extra) {
  const row = document.createElement("div");
  row.className = "clk";
  const label = document.createElement("div");
  label.className = "name";
  label.textContent = name;
  label.title = name;
  const bar = document.createElement("div");
  bar.className = "bar";
  const fill = document.createElement("i");
  const ref = hw || cap || cur || 1;
  fill.style.width = Math.min(100, (cur || 0) / ref * 100) + "%";
  bar.appendChild(fill);
  const capped = cap && hw && cap < hw;
  if (capped) {
    const mark = document.createElement("u");
    mark.style.left = (cap / hw * 100) + "%";
    bar.appendChild(mark);
  }
  const val = document.createElement("div");
  val.className = "v" + (capped ? " warn" : "");
  val.textContent = mhz(cur) + (extra || "");
  row.append(label, bar, val);
  return row;
}

async function telemetry() {
  try {
    const t = await getJSON("/api/telemetry");
    $("dot").classList.add("on");
    setTemp("tcpu", t.cpu_c);
    setTemp("tgpu", t.gpu_c);
    setTemp("tskin", t.skin_c);
    const b = t.battery || {};
    $("tbat").textContent = b.level_pct !== undefined ? b.level_pct + "%" : fmt(t.battery_c, 1);
    $("tbatl").textContent = t.battery_c !== null && t.battery_c !== undefined
      ? "Batt " + t.battery_c.toFixed(1) + "\u00b0" + (/charg/i.test(b.status || "") && !/dis|not/i.test(b.status) ? " +" : "")
      : "Battery";
    for (const k of ["cpu", "gpu", "skin"]) {
      hist[k].push(t[k + "_c"]);
      if (hist[k].length > HIST) hist[k].shift();
    }
    drawTemps();
    const box = $("clocks");
    box.textContent = "";
    for (const cl of t.clusters || []) {
      box.appendChild(clockRow((cl.label || "cpu") + " \u00b7 " + cl.cpus, cl.cur_mhz, cl.max_mhz, cl.hw_max_mhz));
    }
    if (t.gpu) {
      box.appendChild(clockRow(t.gpu.model || "GPU", t.gpu.cur_mhz, t.gpu.max_mhz, t.gpu.hw_max_mhz,
        t.gpu.busy_pct !== null && t.gpu.busy_pct !== undefined ? " \u00b7 " + t.gpu.busy_pct + "%" : ""));
    }
    if (!box.childElementCount) {
      const d = document.createElement("div");
      d.className = "sub";
      d.textContent = "no cpufreq/GPU clock access from this user (try --privilege rish)";
      box.appendChild(d);
    }
    const caps = (t.clusters || []).filter((c) => c.capped).map((c) => (c.label || "cpu" + c.cpus) + " " + c.max_mhz + "/" + c.hw_max_mhz);
    if (t.gpu && t.gpu.capped) {
      caps.push("GPU " + t.gpu.max_mhz + "/" + t.gpu.hw_max_mhz + (t.gpu.thermal_pwrlevel ? " lvl " + t.gpu.thermal_pwrlevel : ""));
    }
    for (const d of t.cooling_active || []) caps.push(d.type + " " + d.state + "/" + d.max_state);
    $("thr").textContent = caps.length ? "Clock caps: " + caps.join(", ") : "No clock caps";
    $("thr").className = "sub" + (t.throttled ? " warn" : "");
  } catch (e) {
    $("dot").classList.remove("on");
    $("thr").textContent = "telemetry: " + e.message;
  }
  setTimeout(telemetry, document.hidden ? 4000 : 1000);
}

let fpsOn = false;
let autoPkg = "";
async function foreground() {
  try {
    const f = await getJSON("/api/foreground");
    const list = $("pkgs");
    list.textContent = "";
    for (const p of f.packages || []) {
      const o = document.createElement("option");
      o.value = p;
      list.appendChild(o);
    }
    if (f.suggested) $("pkg").placeholder = f.suggested + " (auto)";
    return f.suggested || "";
  } catch (_) {
    return "";
  }
}
function judge(el, ms) { el.className = ms > 16.67 ? "bad" : ms > 8.83 ? "warn" : "good"; }
async function pollFps() {
  if (!fpsOn) return;
  try {
    let pkg = $("pkg").value.trim() || autoPkg;
    if (!pkg) { autoPkg = await foreground(); pkg = autoPkg; }
    if (pkg) {
      const r = await getJSON("/api/fps?window=3&pkg=" + encodeURIComponent(pkg));
      const live = r.frames > 1 && !r.idle;
      $("fps").textContent = live ? fmt(r.fps, r.fps >= 100 ? 0 : 1) : "--";
      $("p50").textContent = fmt(r.p50_ms, 1); judge($("p50"), r.p50_ms);
      $("p95").textContent = fmt(r.p95_ms, 1); judge($("p95"), r.p95_ms);
      $("p99").textContent = fmt(r.p99_ms, 1); judge($("p99"), r.p99_ms);
      $("j8").textContent = fmt(r.jank_8_pct, 1) + "%";
      $("j16").textContent = fmt(r.jank_16_pct, 1) + "%";
      $("fpsSrc").textContent = pkg + " \u00b7 " + r.source + (r.refresh_hz ? " \u00b7 " + Math.round(r.refresh_hz) + " Hz" : "") + (r.idle ? " \u00b7 idle" : "");
      drawFrames(r.frame_times_ms);
    } else {
      $("fpsSrc").textContent = "no foreground app found";
    }
  } catch (e) {
    $("fpsSrc").textContent = "fps: " + e.message;
  }
  setTimeout(pollFps, 500);
}
$("fpsBtn").addEventListener("click", async () => {
  fpsOn = !fpsOn;
  $("fpsBtn").textContent = fpsOn ? "Stop" : "Start";
  if (fpsOn) {
    autoPkg = "";
    try { await post("/api/fps/reset"); } catch (_) { /* ignore */ }
    pollFps();
  }
});

const log = $("log");
function nearBottom() { return log.scrollHeight - log.scrollTop - log.clientHeight < 60; }
function add(cls, text) {
  const empty = $("empty");
  if (empty) empty.remove();
  const stick = nearBottom();
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text || "";
  log.appendChild(d);
  if (stick) log.scrollTop = log.scrollHeight;
  return d;
}
function append(el, text) {
  const stick = nearBottom();
  el.textContent += text;
  if (stick) log.scrollTop = log.scrollHeight;
}

// The model's thinking: a collapsible block that stays open while it streams and folds once the answer starts.
function addThinking(text, open) {
  const empty = $("empty");
  if (empty) empty.remove();
  const stick = nearBottom();
  const d = document.createElement("details");
  d.className = "think";
  d.open = open;
  const head = document.createElement("summary");
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text || "";
  d.append(head, body);
  head.textContent = "thinking";
  log.appendChild(d);
  if (stick) log.scrollTop = log.scrollHeight;
  return d;
}
function appendThinking(d, text) { append(d.lastChild, text); }
function foldThinking(d) {
  if (!d) return;
  d.open = false;
  d.firstChild.textContent = "thinking \u00b7 " + d.lastChild.textContent.length + " chars";
}

let showThinking = true;
function applyThinking() {
  log.classList.toggle("nothink", !showThinking);
  $("thinkBtn").classList.toggle("on", showThinking);
}
$("thinkBtn").addEventListener("click", () => {
  showThinking = !showThinking;
  localStorage.setItem("sledge-thinking", showThinking ? "on" : "off");
  applyThinking();
});

// The agent's task checklist (todo_list): a pill with progress and the task in flight, expandable to the list.
function renderTodos(list) {
  const pill = $("todoPill"), panel = $("todoPanel");
  const items = list && Array.isArray(list.items) ? list.items : [];
  if (!items.length) {
    pill.hidden = true;
    panel.hidden = true;
    panel.textContent = "";
    return;
  }
  const done = items.filter((i) => i.status === "done").length;
  const doing = items.find((i) => i.status === "in_progress");
  pill.hidden = false;
  pill.textContent = "\u2630 " + done + "/" + items.length + (doing ? " \u00b7 " + doing.text : "");
  pill.classList.toggle("live", !!doing);
  pill.classList.toggle("fin", done === items.length);
  panel.textContent = "";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = it.status === "done" ? "done" : it.status === "in_progress" ? "doing" : "";
    const mark = document.createElement("span");
    mark.className = "st";
    mark.textContent = it.status === "done" ? "\u2713" : it.status === "in_progress" ? "\u25B6" : "\u25CB";
    const label = document.createElement("span");
    label.textContent = it.text;
    row.append(mark, label);
    panel.appendChild(row);
  }
}
$("todoPill").addEventListener("click", () => { $("todoPanel").hidden = !$("todoPanel").hidden; });

// Rebuilds the log from a saved transcript (a resumed session or a page reload).
function renderTranscript(messages) {
  log.textContent = "";
  if (!messages.length) {
    const e = document.createElement("div");
    e.className = "empty";
    e.id = "empty";
    e.textContent = "Ask about frame pacing, heat, crashes or your native code.";
    log.appendChild(e);
    return;
  }
  for (const m of messages) {
    if (m.role === "thinking") foldThinking(addThinking(m.text, false));
    else if (m.role === "user") add("msg user", m.text);
    else if (m.role === "tool") add("tool " + (m.ok === false ? "fail" : "ok"), (m.ok === false ? "\u2717 " : "\u2713 ") + m.text);
    else if (m.role === "error") add("msg err", m.text);
    else add("msg assistant", m.text);
  }
  log.scrollTop = log.scrollHeight;
}

let running = false;
function setRunning(on) {
  running = on;
  $("send").textContent = on ? "Stop" : "Send";
}

function showApproval(d) {
  const box = add("approve");
  const text = document.createElement("div");
  text.textContent = "Allow " + d.tool + "? " + d.action;
  const row = document.createElement("div");
  row.className = "row";
  const make = (label, allow, always, cls) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    b.addEventListener("click", async () => {
      row.remove();
      text.textContent += allow ? (always ? "  (always allowed)" : "  (allowed)") : "  (denied)";
      try { await post("/api/chat/approve", { id: d.id, allow, always }); } catch (e) { add("msg err", e.message); }
    });
    return b;
  };
  row.append(make("Allow", true, false, "act"), make("Always", true, true, "ghost"), make("Deny", false, false, "ghost"));
  box.append(text, row);
}

async function send(text) {
  text = text.trim();
  if (!text || running) return;
  add("msg user", text);
  setRunning(true);
  let bubble = null;
  let thinking = null;
  const toolEls = new Map();
  try {
    const res = await api("/api/chat", { method: "POST", json: { message: text } });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        let event = "message";
        let data = "";
        for (const line of raw.split("\n")) {
          if (line.startsWith("event: ")) event = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (!data) continue;
        const d = JSON.parse(data);
        if (event === "content") {
          foldThinking(thinking);
          thinking = null;
          if (!bubble) bubble = add("msg assistant");
          append(bubble, d.text);
        } else if (event === "reasoning") {
          if (!thinking) thinking = addThinking("", true);
          bubble = null;
          appendThinking(thinking, d.text);
        } else if (event === "tool_start") {
          foldThinking(thinking);
          bubble = null;
          thinking = null;
          toolEls.set(d.id, add("tool", "\u2699 " + d.name + " " + JSON.stringify(d.args)));
        } else if (event === "tool_end") {
          const el = toolEls.get(d.id) || add("tool");
          el.textContent = (d.ok ? "\u2713 " : "\u2717 ") + d.name + " \u00b7 " + (d.elapsed_ms / 1000).toFixed(1) + " s\n" + d.summary;
          el.classList.add(d.ok ? "ok" : "fail");
        } else if (event === "todo") {
          renderTodos(d);
        } else if (event === "approval") {
          showApproval(d);
        } else if (event === "notice") {
          add("msg reason", d.text);
        } else if (event === "error") {
          add("msg err", d.message);
        } else if (event === "done") {
          foldThinking(thinking);
          thinking = null;
          if (d.cancelled) add("msg reason", "stopped");
          if (d.max_turns) add("msg reason", "stopped after the turn limit; send another message to continue");
        }
      }
    }
  } catch (e) {
    add("msg err", e.message);
  }
  setRunning(false);
}

const msg = $("msg");
function autosize() { msg.style.height = "auto"; msg.style.height = Math.min(120, msg.scrollHeight) + "px"; }
msg.addEventListener("input", autosize);
msg.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("form").requestSubmit();
  }
});
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (running) {
    post("/api/chat/cancel").catch((err) => add("msg err", err.message));
    return;
  }
  const text = msg.value;
  msg.value = "";
  autosize();
  send(text);
});
$("reset").addEventListener("click", async () => {
  try {
    await post("/api/chat/reset");
    renderTranscript([]);
    renderTodos(null);
    $("sessionsPanel").hidden = true;
  } catch (e) {
    add("msg err", e.message);
  }
});
const kchars = (n) => n >= 10000 ? (n / 1000).toFixed(1) + "k" : String(n);
$("compactBtn").addEventListener("click", async () => {
  try {
    const r = await (await post("/api/chat/compact")).json();
    add("msg reason", r.changed
      ? "compacted: " + kchars(r.before_chars) + " \u2192 " + kchars(r.after_chars) + " chars, " + r.before_messages + " \u2192 " + r.after_messages + " messages"
      : "nothing to compact (" + kchars(r.before_chars) + " chars, " + r.before_messages + " messages)");
  } catch (e) {
    add("msg err", e.message);
  }
});
$("effort").addEventListener("change", async () => {
  try {
    await post("/api/chat/reasoning", { effort: $("effort").value });
  } catch (e) {
    add("msg err", e.message);
    status();
  }
});
$("sessionsBtn").addEventListener("click", async () => {
  const panel = $("sessionsPanel");
  if (!panel.hidden) { panel.hidden = true; return; }
  try {
    const r = await getJSON("/api/sessions");
    panel.textContent = "";
    if (!r.saving) {
      const note = document.createElement("div");
      note.className = "sub";
      note.textContent = "Saving is off for this run; these are the conversations already on disk.";
      panel.appendChild(note);
    }
    if (!r.sessions.length) {
      const none = document.createElement("div");
      none.className = "sub";
      none.textContent = "No saved conversations yet.";
      panel.appendChild(none);
    }
    for (const s of r.sessions) {
      const item = document.createElement("div");
      item.className = "item" + (s.id === r.current ? " cur" : "");
      const meta = document.createElement("div");
      meta.className = "meta";
      const title = document.createElement("b");
      title.textContent = s.first_prompt || s.id;
      const info = document.createElement("span");
      info.className = "sub";
      info.textContent = s.updated.replace("T", " ").replace("Z", " UTC") + " \u00b7 " + (s.model || s.provider) + " \u00b7 " + s.turns + " turns \u00b7 " + s.tool_calls + " tool calls";
      meta.append(title, info);
      const open = document.createElement("button");
      open.type = "button";
      open.className = "ghost";
      open.textContent = s.id === r.current ? "Current" : "Resume";
      open.disabled = s.id === r.current;
      open.addEventListener("click", async () => {
        try {
          const loaded = await (await post("/api/chat/resume", { id: s.id })).json();
          panel.hidden = true;
          renderTranscript(loaded.messages || []);
          renderTodos(loaded.todos);
        } catch (e) {
          add("msg err", e.message);
        }
      });
      item.append(meta, open);
      panel.appendChild(item);
    }
    panel.hidden = false;
  } catch (e) {
    add("msg err", e.message);
  }
});
document.querySelectorAll("#chips button").forEach((b) => b.addEventListener("click", () => {
  showTab("chat");
  send(b.textContent);
}));

async function status() {
  try {
    const s = await getJSON("/api/status");
    $("dev").textContent = s.device + " \u00b7 " + s.privilege + " \u00b7 " + s.provider + (s.model ? " " + s.model : "");
    $("dev").title = s.privilege_detail + " | " + s.endpoint + " | " + s.workspace +
      (s.context_files.length ? " | context: " + s.context_files.join(", ") : "") + (s.session ? " | session " + s.session : "");
    if (document.activeElement !== $("effort")) $("effort").value = s.reasoning_effort || "";
    if (localStorage.getItem("sledge-thinking") === null) { showThinking = !!s.show_reasoning; applyThinking(); }
  } catch (e) {
    $("dev").textContent = e.message;
  }
}
async function loadHistory() {
  try {
    const h = await getJSON("/api/chat/history");
    if ((h.messages || []).length) renderTranscript(h.messages);
    renderTodos(h.todos);
  } catch (_) { /* first load */ }
}
window.addEventListener("resize", () => { drawTemps(); drawFrames(lastFrames); });
showThinking = localStorage.getItem("sledge-thinking") !== "off";
applyThinking();
status();
telemetry();
loadHistory();
foreground();
</script>
</body>
</html>
)SLEDGEHTML";
}

}  // namespace sledge::server
