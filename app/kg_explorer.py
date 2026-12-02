"""Self-contained HTML5 canvas Knowledge Graph Explorer for Streamlit.

Uses pure inline CSS and vanilla JS (zero external CDN requests) so it works
reliably inside Streamlit Community Cloud and institutional firewalls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SNAPSHOT_PATH = Path(__file__).with_name("kg_snapshot.json")


def load_kg_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, Any]:
    """Load the bundled knowledge-graph snapshot JSON."""
    return dict(json.loads(path.read_text(encoding="utf-8")))


def render_kg_explorer_html(snapshot: dict[str, Any]) -> str:
    """Return a self-contained HTML document rendering the interactive KG."""
    data_json = json.dumps(snapshot, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #18222c; color: #f4f7f9; font-size: 13px;
  }}
  .app {{ display: flex; flex-direction: column; height: 100vh; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 8px 12px; background: #22303d; border-bottom: 1px solid #3a556a;
  }}
  .title-group {{ display: flex; align-items: center; gap: 10px; }}
  .title {{ font-weight: 600; font-size: 14px; }}
  .pill {{
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: #2e4254; color: #a2c4d4; font-family: ui-monospace, monospace;
  }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
  input, select, button {{
    font-size: 12px; padding: 5px 8px; border-radius: 6px;
    border: 1px solid #3a556a; background: #18222c; color: #f4f7f9;
  }}
  input {{ width: 195px; }}
  select {{ max-width: 210px; }}
  button {{ cursor: pointer; background: #2e4254; }}
  button:hover {{ background: #3a556a; }}
  .typebar {{
    display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 12px;
    background: #22303d; border-bottom: 1px solid #3a556a;
  }}
  .type-btn {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px;
    background: #18222c; border: 1px solid #3a556a; color: #e8f0f4;
    cursor: pointer; transition: opacity 0.15s;
  }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .main {{ flex: 1; min-height: 0; display: flex; position: relative; overflow: hidden; }}
  .canvas-wrap {{ flex: 1; position: relative; min-width: 0; height: 100%; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hint {{
    position: absolute; bottom: 10px; left: 10px; pointer-events: none;
    background: rgba(30, 41, 59, 0.9); border: 1px solid #334155;
    border-radius: 6px; padding: 4px 8px; font-size: 11px; color: #94a3b8;
  }}
  .tooltip {{
    display: none; position: absolute; z-index: 20; pointer-events: none;
    background: #1e293b; border: 1px solid #475569; border-radius: 6px;
    padding: 6px 9px; font-size: 12px; max-width: 240px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
  }}
  .inspector {{
    width: 290px; flex-shrink: 0; background: #22303d; border-left: 1px solid #3a556a;
    display: flex; flex-direction: column; min-height: 0;
  }}
  .inspector-hdr {{
    padding: 8px 12px; border-bottom: 1px solid #3a556a;
    display: flex; align-items: center; justify-content: space-between;
    font-size: 11px; font-weight: 600; text-transform: uppercase; color: #a2c4d4;
  }}
  .link-btn {{ background: none; border: none; color: #36bffa; font-size: 11px; padding: 0; }}
  .link-btn:hover {{ background: none; text-decoration: underline; }}
  .inspector-body {{ flex: 1; overflow-y: auto; padding: 12px; font-size: 12px; line-height: 1.45; }}
  .hub-btn {{
    width: 100%; text-align: left; display: flex; align-items: center; justify-content: space-between;
    gap: 8px; padding: 5px 7px; margin-bottom: 3px; border: none; border-radius: 5px;
    background: transparent; color: #e8f0f4;
  }}
  .hub-btn:hover {{ background: #2e4254; }}
  .hub-name {{ display: flex; align-items: center; gap: 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .muted {{ color: #a2c4d4; }}
  .mono {{ font-family: ui-monospace, monospace; }}
  .card {{
    background: #18222c; border: 1px solid #3a556a; border-radius: 6px;
    padding: 8px; margin: 8px 0;
  }}
  .section-title {{ font-weight: 600; margin: 10px 0 5px; padding-top: 8px; border-top: 1px solid #3a556a; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 11px; font-weight: 600; color: #ffffff;
  }}
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="title-group">
      <span class="title">BioCirV Knowledge Graph</span>
      <span id="stats-pill" class="pill"></span>
    </div>
    <div class="controls">
      <input id="search-input" type="text" placeholder="Search entity (almond, CARB, GREET)..." />
      <select id="comm-select"><option value="-1">All communities</option></select>
      <select id="rel-select"><option value="ALL">All relations</option></select>
      <button id="btn-reset">Reset</button>
    </div>
  </div>
  <div id="type-bar" class="typebar"></div>
  <div class="main">
    <div id="canvas-wrap" class="canvas-wrap">
      <canvas id="kg-canvas"></canvas>
      <div id="hover-tip" class="tooltip"></div>
      <div class="hint">Scroll to zoom · Drag background to pan · Drag nodes · Click node to inspect</div>
    </div>
    <aside class="inspector">
      <div class="inspector-hdr">
        <span>Inspector</span>
        <button id="btn-clear-sel" class="link-btn" style="display:none;">Clear</button>
      </div>
      <div id="inspector-body" class="inspector-body"></div>
    </aside>
  </div>
</div>
<script>
const GRAPH = {data_json};
const TYPE_COLORS = {{
  Feedstock: "#669f2a", Process: "#36bffa", Product: "#f38744",
  Policy: "#ef4444", Organization: "#8b5cf6", Location: "#456e87",
  Metric: "#ec4899", Component: "#16b364", Model: "#f59e0b",
  Protocol: "#14b8a6", Equipment: "#6366f1",
}};

const nodes = GRAPH.nodes.map((n, i) => {{
  const angle = (i / GRAPH.nodes.length) * Math.PI * 2;
  const ring = 95 + (i % 6) * 48;
  return {{
    idx: i, label: n[0], type: n[1], degree: n[2], docs: n[3], comm: n[4], desc: n[5],
    r: Math.max(5.5, Math.min(21, 4 + Math.sqrt(n[2]) * 0.68)),
    x: Math.cos(angle) * ring, y: Math.sin(angle) * ring, vx: 0, vy: 0,
  }};
}});
const edges = GRAPH.edges.map((e) => ({{ s: e[0], t: e[1], rel: e[2], w: e[3] }}));

document.getElementById("stats-pill").textContent =
  `Top ${{nodes.length}} of ${{GRAPH.stats[0].toLocaleString()}} entities · ${{edges.length}} of ${{GRAPH.stats[1].toLocaleString()}} edges · ${{GRAPH.stats[2]}} communities`;

const commSel = document.getElementById("comm-select");
GRAPH.comms.forEach((c, idx) => {{
  const opt = document.createElement("option");
  opt.value = String(idx);
  opt.textContent = `${{c[0].slice(0, 42)}} (${{c[1]}})`;
  commSel.appendChild(opt);
}});

const relSel = document.getElementById("rel-select");
[...new Set(edges.map((e) => e.rel))].sort().forEach((r) => {{
  const opt = document.createElement("option");
  opt.value = r; opt.textContent = r; relSel.appendChild(opt);
}});

const activeTypes = new Set(Object.keys(TYPE_COLORS));
const typeCounts = {{}};
nodes.forEach((n) => (typeCounts[n.type] = (typeCounts[n.type] || 0) + 1));
const typeBar = document.getElementById("type-bar");
Object.entries(TYPE_COLORS).forEach(([t, color]) => {{
  if (!typeCounts[t]) return;
  const btn = document.createElement("button");
  btn.className = "type-btn";
  btn.innerHTML = `<span class="dot" style="background:${{color}}"></span><span>${{t}}</span><span class="muted">${{typeCounts[t]}}</span>`;
  btn.addEventListener("click", () => {{
    if (activeTypes.has(t)) {{ activeTypes.delete(t); btn.style.opacity = "0.35"; }}
    else {{ activeTypes.add(t); btn.style.opacity = "1"; }}
    draw();
  }});
  typeBar.appendChild(btn);
}});

const wrap = document.getElementById("canvas-wrap");
const canvas = document.getElementById("kg-canvas");
const ctx = canvas.getContext("2d");
const hoverTip = document.getElementById("hover-tip");
const inspectorBody = document.getElementById("inspector-body");
const clearBtn = document.getElementById("btn-clear-sel");

let W = 700, H = 560, dpr = window.devicePixelRatio || 1;
let cam = {{ x: 0, y: 0, k: 0.78 }};
let selectedIdx = -1, hoveredIdx = -1, dragNode = null, isPanning = false;
let panStart = {{ x: 0, y: 0, cx: 0, cy: 0 }};
let searchQuery = "", selectedComm = -1, selectedRel = "ALL", alpha = 1.0;

function esc(s) {{
  return String(s || "").replace(/[&<>"']/g, (c) => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[c]));
}}

function renderDefaultInspector() {{
  let html = `<p class="muted" style="margin-top:0;">Click any node or choose a community above to inspect descriptions, document counts, and typed relationships.</p>`;
  html += `<div class="section-title">Top Hubs</div>`;
  nodes.slice(0, 14).forEach((n) => {{
    html += `<button class="hub-btn" data-jump="${{n.idx}}"><span class="hub-name"><span class="dot" style="background:${{TYPE_COLORS[n.type] || '#888'}}"></span><span>${{esc(n.label)}}</span></span><span class="mono muted">${{n.degree}}</span></button>`;
  }});
  inspectorBody.innerHTML = html;
  bindJumps();
}}

function bindJumps() {{
  inspectorBody.querySelectorAll("[data-jump]").forEach((btn) => {{
    btn.addEventListener("click", () => selectNode(nodes[Number(btn.getAttribute("data-jump"))]));
  }});
}}

function selectNode(n) {{
  selectedIdx = n.idx;
  clearBtn.style.display = "inline";
  const outE = edges.filter((e) => e.s === n.idx).sort((a, b) => b.w - a.w);
  const inE = edges.filter((e) => e.t === n.idx).sort((a, b) => b.w - a.w);
  const comm = n.comm >= 0 ? GRAPH.comms[n.comm] : null;
  let html = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px;">
      <div style="font-size:14px;font-weight:600;">${{esc(n.label)}}</div>
      <span class="badge" style="background:${{TYPE_COLORS[n.type] || '#666'}}">${{esc(n.type)}}</span>
    </div>
    <div class="mono muted" style="margin-bottom:8px;">Degree: <strong style="color:#f1f5f9">${{n.degree}}</strong> · Docs: <strong style="color:#f1f5f9">${{n.docs}}</strong></div>
    <p style="margin:0 0 8px;">${{esc(n.desc || "No description recorded.")}}</p>
  `;
  if (comm) {{
    html += `<div class="card"><div class="muted" style="font-weight:600;margin-bottom:3px;">Community (${{comm[1]}} entities)</div><div style="font-weight:600;margin-bottom:4px;">${{esc(comm[0])}}</div><div class="muted">${{esc(comm[2])}}</div></div>`;
  }}
  if (outE.length) {{
    html += `<div class="section-title">Outgoing (${{outE.length}})</div>`;
    outE.slice(0, 16).forEach((e) => {{
      const tgt = nodes[e.t];
      html += `<button class="hub-btn" data-jump="${{tgt.idx}}"><span class="hub-name"><span class="mono muted">${{esc(e.rel)}}</span> &rarr; ${{esc(tgt.label)}}</span><span class="mono muted">&times;${{e.w}}</span></button>`;
    }});
  }}
  if (inE.length) {{
    html += `<div class="section-title">Incoming (${{inE.length}})</div>`;
    inE.slice(0, 16).forEach((e) => {{
      const src = nodes[e.s];
      html += `<button class="hub-btn" data-jump="${{src.idx}}"><span class="hub-name">${{esc(src.label)}} <span class="mono muted">${{esc(e.rel)}}</span> &rarr;</span><span class="mono muted">&times;${{e.w}}</span></button>`;
    }});
  }}
  inspectorBody.innerHTML = html;
  bindJumps();
  draw();
}}

function showCommunityInspector(cid) {{
  const c = GRAPH.comms[cid];
  if (!c) return;
  const members = nodes.filter((n) => n.comm === cid);
  let html = `
    <div class="muted" style="font-weight:600;text-transform:uppercase;font-size:11px;">Community (${{c[1]}} entities)</div>
    <div style="font-size:14px;font-weight:600;margin:4px 0 6px;">${{esc(c[0])}}</div>
    <p style="margin:0 0 8px;">${{esc(c[2])}}</p>
    <div class="section-title">Hubs in View (${{members.length}})</div>
  `;
  members.forEach((m) => {{
    html += `<button class="hub-btn" data-jump="${{m.idx}}"><span class="hub-name"><span class="dot" style="background:${{TYPE_COLORS[m.type] || '#888'}}"></span><span>${{esc(m.label)}}</span></span><span class="mono muted">${{m.degree}}</span></button>`;
  }});
  inspectorBody.innerHTML = html;
  bindJumps();
}}

function resize() {{
  const rect = wrap.getBoundingClientRect();
  W = Math.max(300, rect.width); H = Math.max(300, rect.height);
  dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr; canvas.height = H * dpr;
  draw();
}}
window.addEventListener("resize", resize);

function screenToWorld(sx, sy) {{
  return {{ x: (sx - W / 2) / cam.k - cam.x, y: (sy - H / 2) / cam.k - cam.y }};
}}
function isNodeVisible(n) {{
  if (!activeTypes.has(n.type)) return false;
  if (selectedComm >= 0 && n.comm !== selectedComm) return false;
  return true;
}}
function getNeighborhood(idx) {{
  const nb = new Set([idx]);
  edges.forEach((e) => {{
    if (selectedRel !== "ALL" && e.rel !== selectedRel) return;
    if (e.s === idx) nb.add(e.t);
    if (e.t === idx) nb.add(e.s);
  }});
  return nb;
}}

function tick() {{
  if (alpha < 0.004) return;
  for (let i = 0; i < nodes.length; i++) {{
    const a = nodes[i];
    a.vx += -a.x * 0.007 * alpha;
    a.vy += -a.y * 0.007 * alpha;
    for (let j = i + 1; j < nodes.length; j++) {{
      const b = nodes[j];
      const dx = a.x - b.x, dy = a.y - b.y;
      const d2 = dx * dx + dy * dy + 0.01;
      const d = Math.sqrt(d2);
      const minDist = a.r + b.r + 16;
      let f = (2400 / d2) * alpha;
      if (d < minDist) f += (minDist - d) * 0.14;
      const fx = (dx / d) * f, fy = (dy / d) * f;
      a.vx += fx; a.vy += fy; b.vx -= fx; b.vy -= fy;
    }}
  }}
  for (const e of edges) {{
    const a = nodes[e.s], b = nodes[e.t];
    const dx = b.x - a.x, dy = b.y - a.y;
    const d = Math.sqrt(dx * dx + dy * dy) || 1;
    const target = a.comm === b.comm && a.comm >= 0 ? 95 : 165;
    const f = (d - target) * 0.01 * Math.min(2.2, 0.7 + Math.log1p(e.w) * 0.35) * alpha;
    const fx = (dx / d) * f, fy = (dy / d) * f;
    a.vx += fx; a.vy += fy; b.vx -= fx; b.vy -= fy;
  }}
  for (const n of nodes) {{
    if (dragNode === n) {{ n.vx = 0; n.vy = 0; continue; }}
    n.vx *= 0.82; n.vy *= 0.82; n.x += n.vx; n.y += n.vy;
  }}
  alpha *= 0.99;
}}

function draw() {{
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.translate(W / 2, H / 2);
  ctx.scale(cam.k, cam.k);
  ctx.translate(cam.x, cam.y);

  const focusIdx = selectedIdx >= 0 ? selectedIdx : hoveredIdx;
  const focusNb = focusIdx >= 0 ? getNeighborhood(focusIdx) : null;
  const q = searchQuery.trim().toLowerCase();

  for (const e of edges) {{
    if (selectedRel !== "ALL" && e.rel !== selectedRel) continue;
    const a = nodes[e.s], b = nodes[e.t];
    if (!isNodeVisible(a) || !isNodeVisible(b)) continue;
    const inFocus = !focusNb || (e.s === focusIdx || e.t === focusIdx);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = inFocus && focusIdx >= 0 ? "#cbd5e1" : "#475569";
    ctx.globalAlpha = inFocus ? (focusIdx >= 0 ? 0.65 : 0.24) : 0.04;
    ctx.lineWidth = Math.max(0.6, Math.min(3.2, 0.4 + Math.log1p(e.w) * 0.65)) / Math.sqrt(cam.k);
    ctx.stroke();
    if (focusIdx >= 0 && inFocus) {{
      ctx.save();
      ctx.globalAlpha = 0.85;
      ctx.font = `${{9.5 / Math.sqrt(cam.k)}}px sans-serif`;
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "center";
      ctx.fillText(e.rel, (a.x + b.x) / 2, (a.y + b.y) / 2 - 2);
      ctx.restore();
    }}
  }}

  for (const n of nodes) {{
    if (!isNodeVisible(n)) continue;
    const hitSearch = q && n.label.toLowerCase().includes(q);
    const inFocus = (!focusNb || focusNb.has(n.idx)) && (!q || hitSearch);
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fillStyle = TYPE_COLORS[n.type] || "#94a3b8";
    ctx.globalAlpha = inFocus ? 0.92 : 0.14;
    ctx.fill();
    ctx.lineWidth = (n.idx === selectedIdx || hitSearch ? 2.4 : 1) / cam.k;
    ctx.strokeStyle = n.idx === selectedIdx || hitSearch ? "#f8fafc" : "#0f172a";
    ctx.globalAlpha = inFocus ? 0.95 : 0.14;
    ctx.stroke();

    const showLabel = n.degree >= 85 || n.idx === selectedIdx || n.idx === hoveredIdx || hitSearch || (focusNb && focusNb.has(n.idx)) || cam.k > 1.45;
    if (showLabel) {{
      ctx.font = `${{(n.idx === selectedIdx ? 12 : 10.5) / Math.pow(cam.k, 0.35)}}px sans-serif`;
      ctx.fillStyle = "#f1f5f9";
      ctx.globalAlpha = inFocus ? 0.95 : 0.12;
      ctx.textAlign = "center";
      ctx.fillText(n.label, n.x, n.y + n.r + 11 / Math.pow(cam.k, 0.35));
    }}
  }}
  ctx.restore();
}}

function loop() {{ tick(); draw(); requestAnimationFrame(loop); }}

function hitTest(sx, sy) {{
  const w = screenToWorld(sx, sy);
  for (let i = nodes.length - 1; i >= 0; i--) {{
    const n = nodes[i];
    if (!isNodeVisible(n)) continue;
    const dx = w.x - n.x, dy = w.y - n.y;
    if (dx * dx + dy * dy <= (n.r + 4) * (n.r + 4)) return n;
  }}
  return null;
}}

canvas.addEventListener("mousedown", (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const hit = hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
  if (hit) {{ dragNode = hit; alpha = Math.max(alpha, 0.2); }}
  else {{ isPanning = true; panStart = {{ x: ev.clientX, y: ev.clientY, cx: cam.x, cy: cam.y }}; }}
}});

window.addEventListener("mousemove", (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
  if (dragNode) {{
    const w = screenToWorld(sx, sy);
    dragNode.x = w.x; dragNode.y = w.y; draw(); return;
  }}
  if (isPanning) {{
    cam.x = panStart.cx + (ev.clientX - panStart.x) / cam.k;
    cam.y = panStart.cy + (ev.clientY - panStart.y) / cam.k;
    draw(); return;
  }}
  if (sx >= 0 && sy >= 0 && sx <= W && sy <= H) {{
    const hit = hitTest(sx, sy);
    hoveredIdx = hit ? hit.idx : -1;
    if (hit) {{
      hoverTip.style.display = "block";
      hoverTip.style.left = `${{Math.min(W - 220, sx + 14)}}px`;
      hoverTip.style.top = `${{Math.max(8, sy - 10)}}px`;
      hoverTip.innerHTML = `<div style="font-weight:600">${{esc(hit.label)}}</div><div class="muted">${{esc(hit.type)}} · degree ${{hit.degree}} · ${{hit.docs}} docs</div>`;
    }} else {{
      hoverTip.style.display = "none";
    }}
  }}
}});

window.addEventListener("mouseup", (ev) => {{
  if (dragNode) {{
    const rect = canvas.getBoundingClientRect();
    const hit = hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
    if (hit && hit === dragNode) selectNode(hit);
    dragNode = null;
  }}
  isPanning = false;
}});

canvas.addEventListener("wheel", (ev) => {{
  ev.preventDefault();
  cam.k = Math.max(0.22, Math.min(4.5, cam.k * (ev.deltaY < 0 ? 1.12 : 0.89)));
  draw();
}}, {{ passive: false }});

document.getElementById("search-input").addEventListener("input", (ev) => {{
  searchQuery = ev.target.value;
  const q = searchQuery.trim().toLowerCase();
  if (q) {{
    const first = nodes.find((n) => n.label.toLowerCase().includes(q) && isNodeVisible(n));
    if (first) {{ cam.x = -first.x; cam.y = -first.y; }}
  }}
  draw();
}});

commSel.addEventListener("change", () => {{
  selectedComm = Number(commSel.value);
  selectedIdx = -1;
  if (selectedComm >= 0) {{ clearBtn.style.display = "inline"; showCommunityInspector(selectedComm); }}
  else {{ clearBtn.style.display = "none"; renderDefaultInspector(); }}
  draw();
}});

relSel.addEventListener("change", () => {{ selectedRel = relSel.value; draw(); }});

document.getElementById("btn-reset").addEventListener("click", () => {{
  cam = {{ x: 0, y: 0, k: 0.78 }};
  selectedIdx = -1; selectedComm = -1; selectedRel = "ALL"; searchQuery = "";
  document.getElementById("search-input").value = "";
  commSel.value = "-1"; relSel.value = "ALL";
  clearBtn.style.display = "none";
  alpha = 0.5;
  renderDefaultInspector();
  draw();
}});

clearBtn.addEventListener("click", () => {{
  selectedIdx = -1; selectedComm = -1; commSel.value = "-1";
  clearBtn.style.display = "none";
  renderDefaultInspector();
  draw();
}});

renderDefaultInspector();
resize();
loop();
</script>
</body>
</html>"""
