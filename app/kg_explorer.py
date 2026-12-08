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


def _safe_json(obj: Any) -> str:
    """Serialize JSON safely for inline <script> embedding."""
    return json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")


def _sanitize_snapshot(
    snapshot: dict[str, Any],
    *,
    suppress_descriptions: bool,
) -> dict[str, Any]:
    """Return a copy of the snapshot, stripping LLM text when open-scope is active."""
    if not suppress_descriptions:
        return snapshot
    return {
        "stats": snapshot.get("stats", []),
        "comms": [[c[0], c[1], ""] for c in snapshot.get("comms", [])],
        "nodes": [[n[0], n[1], n[2], n[3], n[4], ""] for n in snapshot.get("nodes", [])],
        "edges": snapshot.get("edges", []),
    }


def render_kg_explorer_html(
    snapshot: dict[str, Any],
    *,
    suppress_descriptions: bool = False,
    tour_steps: list[dict[str, Any]] | None = None,
) -> str:
    """Return a self-contained HTML document rendering the interactive KG."""
    clean_snapshot = _sanitize_snapshot(snapshot, suppress_descriptions=suppress_descriptions)
    data_json = _safe_json(clean_snapshot)
    tour_json = _safe_json(tour_steps or [])
    suppress_flag = "true" if suppress_descriptions else "false"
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
    background: #ffffff; color: #1c2b22; font-size: 13px;
  }}
  .app {{ display: flex; flex-direction: column; height: 100%; max-height: 100vh; overflow: hidden; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 8px 12px; background: #f6f8f5; border-bottom: 1px solid #dbe3dc;
    flex-shrink: 0;
  }}
  .title-group {{ display: flex; align-items: center; gap: 10px; }}
  .title {{ font-weight: 700; font-size: 14px; color: #1c2b22; }}
  .pill {{
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: #ffffff; border: 1px solid #dbe3dc; color: #5d6f64; font-family: ui-monospace, monospace;
  }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
  input, select, button {{
    font-size: 12px; padding: 5px 8px; border-radius: 6px;
    border: 1px solid #dbe3dc; background: #ffffff; color: #1c2b22;
  }}
  input {{ width: 175px; }}
  select {{ max-width: 195px; }}
  button {{ cursor: pointer; background: #ffffff; }}
  button:hover {{ background: #eef5ee; border-color: #2f6b3a; }}
  button.active {{ background: #2f6b3a; border-color: #2f6b3a; color: #ffffff; }}
  .story-wrap {{
    background: #f6f8f5; color: #1c2b22; padding: 10px 12px 12px;
    border-bottom: 1px solid #d5d7da; flex-shrink: 0;
  }}
  .story-wrap.hidden {{ display: none; }}
  .story-hdr {{
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
    gap: 8px; margin-bottom: 10px;
  }}
  .story-title {{
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #3f621a;
  }}
  .story-sub {{ font-size: 12px; color: #535862; }}
  .story-strip {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;
  }}
  .sbox {{
    position: relative; text-align: left; padding: 9px 10px; border-radius: 10px;
    background: #ffffff; border: 1.5px solid #dbe3dc; color: #1c2b22;
    display: flex; flex-direction: column; gap: 3px; transition: 0.15s;
  }}
  .sbox:hover {{ border-color: #98b09d; background: #ffffff; transform: translateY(-1px); }}
  .sbox.on {{
    border-color: var(--c, #669f2a); background: #fbfdfb;
    box-shadow: 0 3px 10px rgba(47, 107, 58, 0.14);
  }}
  .sbox .st {{ font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; color: var(--c, #535862); }}
  .sbox .sq {{ font-size: 12px; font-weight: 600; line-height: 1.3; color: #181d27; }}
  .almond-badge {{
    position: absolute; top: -11px; right: 8px; width: 24px; height: 24px;
    background: #ffffff; border: 2px solid var(--c, #8b5a2b); border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.16);
  }}
  .typebar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 5px; padding: 6px 12px;
    background: #f6f8f5; border-bottom: 1px solid #dbe3dc; flex-shrink: 0;
  }}
  .type-act {{
    font-size: 11px; padding: 2px 7px; border-radius: 6px;
    background: #ffffff; border: 1px solid #cbd5ce; color: #415247;
  }}
  .type-btn {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px;
    background: #ffffff; border: 1px solid #dbe3dc; color: #1c2b22;
    cursor: pointer; transition: opacity 0.15s;
  }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .main {{ flex: 1; min-height: 0; display: flex; position: relative; overflow: hidden; background: #ffffff; }}
  .canvas-wrap {{ flex: 1; position: relative; min-width: 0; height: 100%; background: #ffffff; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hint {{
    position: absolute; bottom: 10px; left: 10px; pointer-events: none;
    background: rgba(246, 248, 245, 0.94); border: 1px solid #dbe3dc;
    border-radius: 6px; padding: 4px 8px; font-size: 11px; color: #5d6f64;
  }}
  .tooltip {{
    display: none; position: absolute; z-index: 20; pointer-events: none;
    background: #ffffff; border: 1px solid #dbe3dc; border-radius: 8px;
    padding: 6px 9px; font-size: 12px; max-width: 240px; color: #1c2b22;
    box-shadow: 0 4px 14px rgba(28, 43, 34, 0.12);
  }}
  .inspector {{
    width: 300px; flex-shrink: 0; height: 100%; max-height: 100%; overflow: hidden;
    background: #fafbfa; border-left: 1px solid #dbe3dc;
    display: flex; flex-direction: column; min-height: 0;
  }}
  .inspector-hdr {{
    padding: 8px 12px; border-bottom: 1px solid #dbe3dc; background: #f6f8f5;
    display: flex; align-items: center; justify-content: space-between; flex-shrink: 0;
    font-size: 11px; font-weight: 700; text-transform: uppercase; color: #5d6f64;
  }}
  .link-btn {{ background: none; border: none; color: #2f6b3a; font-size: 11px; font-weight: 600; padding: 0; }}
  .link-btn:hover {{ background: none; text-decoration: underline; }}
  .inspector-body {{
    flex: 1 1 auto; min-height: 0; overflow-y: auto; overflow-x: hidden;
    overscroll-behavior: contain; -webkit-overflow-scrolling: touch;
    scrollbar-gutter: stable; scrollbar-width: thin; scrollbar-color: #b7c8bc #fafbfa;
    padding: 12px; font-size: 12px; line-height: 1.45; color: #1c2b22;
    overflow-wrap: anywhere;
  }}
  .inspector-body::-webkit-scrollbar {{ width: 7px; }}
  .inspector-body::-webkit-scrollbar-track {{ background: #fafbfa; }}
  .inspector-body::-webkit-scrollbar-thumb {{ background: #b7c8bc; border-radius: 999px; }}
  .inspector-body::-webkit-scrollbar-thumb:hover {{ background: #8fa996; }}
  .hub-btn {{
    width: 100%; text-align: left; display: flex; align-items: center; justify-content: space-between;
    gap: 8px; padding: 5px 7px; margin-bottom: 3px; border: none; border-radius: 6px;
    background: transparent; color: #1c2b22;
  }}
  .hub-btn:hover {{ background: #eef5ee; }}
  .hub-name {{ display: flex; align-items: center; gap: 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .muted {{ color: #5d6f64; }}
  .mono {{ font-family: ui-monospace, monospace; }}
  .card {{
    background: #ffffff; border: 1px solid #dbe3dc; border-radius: 8px;
    padding: 8px; margin: 8px 0;
  }}
  .tour-card {{
    background: #ffffff; border: 1.5px solid #2f6b3a; border-radius: 8px;
    padding: 9px 10px; margin: 0 0 10px 0; box-shadow: 0 2px 8px rgba(47, 107, 58, 0.08);
  }}
  .tour-nav {{ display: flex; gap: 6px; margin-top: 8px; }}
  .tour-nav button {{ flex: 1; }}
  .draft-btn {{
    width: 100%; margin: 2px 0 8px; padding: 6px 10px; font-weight: 600;
    background: #2f6b3a; border: 1px solid #2f6b3a; color: #ffffff; border-radius: 7px;
  }}
  .draft-btn:hover {{ background: #24562e; border-color: #24562e; color: #ffffff; }}
  .section-title {{ font-weight: 700; margin: 10px 0 5px; padding-top: 8px; border-top: 1px solid #dbe3dc; color: #1c2b22; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 11px; font-weight: 600; color: #ffffff;
  }}
</style>
</head>
<body>
<div class="app">
  <div id="story-wrap" class="story-wrap hidden">
    <div class="story-hdr">
      <span class="story-title">Follow the almond shell &middot; 5-step story</span>
      <span class="story-sub">Click any step to follow an almond shell from composition and Valley logistics to conversion, carbon accounting, and policy incentives.</span>
    </div>
    <div id="story-strip" class="story-strip"></div>
  </div>
  <div class="topbar">
    <div class="title-group">
      <span class="title">BioCirV Knowledge Graph</span>
      <span id="stats-pill" class="pill"></span>
    </div>
    <div class="controls">
      <input id="search-input" type="text" placeholder="Search entity (almond, CARB, GREET)..." />
      <select id="color-select" title="Color nodes by">
        <option value="theme">Color: Theme (by entity type, approx.)</option>
        <option value="type">Color: Entity type</option>
        <option value="comm">Color: Community</option>
      </select>
      <select id="layout-select" title="Graph layout">
        <option value="force">Layout: Free</option>
        <option value="map">Layout: Theme map (approx.)</option>
      </select>
      <select id="comm-select"><option value="-1">All communities</option></select>
      <select id="rel-select"><option value="ALL">All relations</option></select>
      <button id="btn-bridges" title="Ring nodes connecting 5+ entity-type groups (approximate)">Bridges (by entity type)</button>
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
const TOUR_STEPS = {tour_json};
const SUPPRESS_DESC = {suppress_flag};
const TYPE_COLORS = {{
  Feedstock: "#669f2a", Process: "#36bffa", Product: "#f38744",
  Policy: "#ef4444", Organization: "#8b5cf6", Location: "#456e87",
  Metric: "#ec4899", Component: "#16b364", Model: "#f59e0b",
  Protocol: "#14b8a6", Equipment: "#6366f1",
}};
const THEME_META = {{
  feedstock_supply: {{ label: "Feedstock supply", color: "#669f2a" }},
  ag_logistics: {{ label: "Ag logistics", color: "#f38744" }},
  biomass_characterization: {{ label: "Feedstock composition", color: "#16b364" }},
  conversion_bioprocessing: {{ label: "Conversion & bioprocessing", color: "#36bffa" }},
  tea_lca_systems: {{ label: "Techno-economics & LCA", color: "#8b5cf6" }},
  policy_markets_infra: {{ label: "Policy, markets & infra", color: "#ef4444" }},
  methods_reference: {{ label: "Methods & reference", color: "#14b8a6" }},
}};
// Stand-in grouping by entity type (approximate until document-derived theme tags are exported).
const TYPE2THEME = {{
  Feedstock: "feedstock_supply", Location: "ag_logistics", Equipment: "ag_logistics",
  Component: "biomass_characterization", Metric: "biomass_characterization",
  Process: "conversion_bioprocessing", Product: "tea_lca_systems", Model: "tea_lca_systems",
  Policy: "policy_markets_infra", Organization: "policy_markets_infra", Protocol: "methods_reference",
}};
const COMM_PAL = ["#669f2a","#36bffa","#f38744","#ef4444","#8b5cf6","#14b8a6","#ec4899","#f59e0b","#6366f1","#16b364"];
const THEME_IDS = Object.keys(THEME_META);
const ANCH = {{}};
THEME_IDS.forEach((tid, idx) => {{
  const a = -Math.PI / 2 + (idx * 2 * Math.PI) / THEME_IDS.length;
  ANCH[tid] = [Math.cos(a) * 260, Math.sin(a) * 210];
}});
const ALMOND_SVG = `<svg width="14" height="14" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.5C7 6.5 4.8 11.4 5 15.6 5.2 19.6 8.3 22 12 22s6.8-2.4 7-6.4c.2-4.2-2-9.1-7-13.1z" fill="#c99b6b" stroke="#6f411b" stroke-width="1.5"/><circle cx="9.5" cy="12" r=".9" fill="#7a4c22"/><circle cx="13.5" cy="10.5" r=".9" fill="#7a4c22"/><circle cx="11.5" cy="15" r="1" fill="#7a4c22"/><circle cx="14.5" cy="15.5" r=".85" fill="#7a4c22"/><circle cx="9" cy="16.8" r=".85" fill="#7a4c22"/></svg>`;

const nodes = GRAPH.nodes.map((n, i) => {{
  const angle = (i / GRAPH.nodes.length) * Math.PI * 2;
  const ring = 95 + (i % 6) * 48;
  return {{
    idx: i, label: n[0], type: n[1], degree: n[2], docs: n[3], comm: n[4], desc: n[5],
    theme: TYPE2THEME[n[1]] || "methods_reference",
    r: Math.max(5.5, Math.min(21, 4 + Math.sqrt(n[2]) * 0.68)),
    x: Math.cos(angle) * ring, y: Math.sin(angle) * ring, vx: 0, vy: 0,
    bridge: 0,
  }};
}});
const edges = GRAPH.edges.map((e) => ({{ s: e[0], t: e[1], rel: e[2], w: e[3] }}));
const adj = nodes.map(() => new Set());
edges.forEach((e) => {{ adj[e.s].add(e.t); adj[e.t].add(e.s); }});
nodes.forEach((n) => {{
  const s = new Set([...adj[n.idx]].map((j) => nodes[j].theme));
  s.delete(n.theme);
  n.bridge = s.size;
}});
const BRIDGE_MIN = 5;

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
const typeButtons = [];

function syncTypeButtons() {{
  typeButtons.forEach(([t, btn]) => {{
    btn.style.opacity = activeTypes.has(t) ? "1" : "0.35";
  }});
}}

function addTypeAction(label, fn) {{
  const b = document.createElement("button");
  b.className = "type-act";
  b.textContent = label;
  b.addEventListener("click", () => {{ fn(); syncTypeButtons(); draw(); }});
  typeBar.appendChild(b);
}}
addTypeAction("Select all", () => Object.keys(TYPE_COLORS).forEach((t) => activeTypes.add(t)));
addTypeAction("Deselect all", () => activeTypes.clear());
addTypeAction("Invert", () => {{
  Object.keys(TYPE_COLORS).forEach((t) => {{
    if (activeTypes.has(t)) activeTypes.delete(t);
    else activeTypes.add(t);
  }});
}});

Object.entries(TYPE_COLORS).forEach(([t, color]) => {{
  if (!typeCounts[t]) return;
  const btn = document.createElement("button");
  btn.className = "type-btn";
  btn.innerHTML = `<span class="dot" style="background:${{color}}"></span><span>${{t}}</span><span class="muted">${{typeCounts[t]}}</span>`;
  btn.addEventListener("click", () => {{
    if (activeTypes.has(t)) activeTypes.delete(t);
    else activeTypes.add(t);
    syncTypeButtons();
    draw();
  }});
  typeBar.appendChild(btn);
  typeButtons.push([t, btn]);
}});

const wrap = document.getElementById("canvas-wrap");
const canvas = document.getElementById("kg-canvas");
const ctx = canvas.getContext("2d");
const hoverTip = document.getElementById("hover-tip");
const inspectorBody = document.getElementById("inspector-body");
const clearBtn = document.getElementById("btn-clear-sel");
const colorSel = document.getElementById("color-select");
const layoutSel = document.getElementById("layout-select");
const bridgesBtn = document.getElementById("btn-bridges");
const storyWrap = document.getElementById("story-wrap");
const storyStrip = document.getElementById("story-strip");

let W = 700, H = 560, dpr = window.devicePixelRatio || 1;
let cam = {{ x: 0, y: 0, k: 0.78 }};
let selectedIdx = -1, hoveredIdx = -1, dragNode = null, isPanning = false;
let panStart = {{ x: 0, y: 0, cx: 0, cy: 0 }};
let searchQuery = "", selectedComm = -1, selectedRel = "ALL", alpha = 1.0;
let colorMode = "theme", layoutMode = "force", showBridges = false;
let activeTheme = null, tourIdx = -1;

function esc(s) {{
  return String(s || "").replace(/[&<>"']/g, (c) => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[c]));
}}

function nodeColor(n) {{
  if (colorMode === "type") return TYPE_COLORS[n.type] || "#94a3b8";
  if (colorMode === "comm") return COMM_PAL[(n.comm < 0 ? 0 : n.comm) % COMM_PAL.length];
  return (THEME_META[n.theme] && THEME_META[n.theme].color) || "#94a3b8";
}}

function renderStoryStrip() {{
  if (!TOUR_STEPS.length) {{
    storyWrap.classList.add("hidden");
    return;
  }}
  storyWrap.classList.remove("hidden");
  storyStrip.innerHTML = "";
  TOUR_STEPS.forEach((step, idx) => {{
    const meta = THEME_META[step.theme_id] || {{ label: step.theme_id, color: "#669f2a" }};
    const btn = document.createElement("button");
    btn.className = "sbox" + (tourIdx === idx ? " on" : "");
    btn.style.setProperty("--c", meta.color);
    const badge = tourIdx === idx ? `<span class="almond-badge" title="Current step">${{ALMOND_SVG}}</span>` : "";
    btn.innerHTML = `${{badge}}<div class="st">${{esc(step.step_label)}}</div><div class="sq">${{esc(step.title)}}</div>`;
    btn.addEventListener("click", () => {{
      if (tourIdx === idx) {{
        tourIdx = -1;
        activeTheme = null;
        selectedIdx = -1;
        renderStoryStrip();
        renderDefaultInspector();
        draw();
      }} else {{
        activateTourStep(idx);
      }}
    }});
    storyStrip.appendChild(btn);
  }});
}}

function activateTourStep(idx) {{
  tourIdx = idx;
  const step = TOUR_STEPS[idx];
  layoutMode = "map";
  layoutSel.value = "map";
  colorMode = "theme";
  colorSel.value = "theme";
  activeTheme = step.theme_id;
  alpha = 0.85;
  renderStoryStrip();
  const hit = nodes.find((n) => n.label.toLowerCase() === String(step.target_entity || "").toLowerCase());
  if (hit) {{
    cam.x = -hit.x;
    cam.y = -hit.y;
    selectNode(hit);
  }} else {{
    renderDefaultInspector();
  }}
  const cardHtml = `
    <div class="tour-card">
      <div class="muted" style="font-size:11px;font-weight:700;text-transform:uppercase;">${{esc(step.step_label)}} · step ${{idx + 1}} of ${{TOUR_STEPS.length}}</div>
      <div style="font-weight:600;margin:3px 0;">${{esc(step.title)}}</div>
      <div class="muted">${{esc(step.summary)}}</div>
      <div class="tour-nav">
        <button id="tour-prev" ${{idx === 0 ? "disabled" : ""}}>← Back</button>
        <button id="tour-next" class="active">${{idx < TOUR_STEPS.length - 1 ? "Next →" : "Finish"}}</button>
      </div>
    </div>
  `;
  inspectorBody.insertAdjacentHTML("afterbegin", cardHtml);
  inspectorBody.scrollTop = 0;
  document.getElementById("tour-prev").addEventListener("click", () => activateTourStep(idx - 1));
  document.getElementById("tour-next").addEventListener("click", () => {{
    if (idx < TOUR_STEPS.length - 1) activateTourStep(idx + 1);
    else {{
      tourIdx = -1;
      activeTheme = null;
      selectedIdx = -1;
      renderStoryStrip();
      renderDefaultInspector();
      draw();
    }}
  }});
  draw();
}}

function renderDefaultInspector() {{
  let html = "";
  if (SUPPRESS_DESC) {{
    html += `<div class="card muted">Descriptions and community summaries are hidden in public scope. Enable Institutional Scope under Scope &amp; year filters to inspect them.</div>`;
  }}
  html += `<p class="muted" style="margin-top:0;">Click any node or choose a community above to inspect relationships.</p>`;
  html += `<div class="section-title">Top Hubs</div>`;
  nodes.slice(0, 14).forEach((n) => {{
    html += `<button class="hub-btn" data-jump="${{n.idx}}"><span class="hub-name"><span class="dot" style="background:${{nodeColor(n)}}"></span><span>${{esc(n.label)}}</span></span><span class="mono muted">${{n.degree}}</span></button>`;
  }});
  inspectorBody.innerHTML = html;
  inspectorBody.scrollTop = 0;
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
  const descText = SUPPRESS_DESC
    ? "Description hidden in public scope. Enable Institutional Scope under Scope & year filters to view."
    : (n.desc || "No description recorded.");
  let html = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px;">
      <div style="font-size:14px;font-weight:600;">${{esc(n.label)}}</div>
      <span class="badge" style="background:${{TYPE_COLORS[n.type] || '#666'}}">${{esc(n.type)}}</span>
    </div>
    <div class="mono muted" style="margin-bottom:8px;">Degree: <strong style="color:#1c2b22">${{n.degree}}</strong> · Docs: <strong style="color:#1c2b22">${{n.docs}}</strong></div>
    <p style="margin:0 0 8px;">${{esc(descText)}}</p>
    <button id="btn-draft-entity" class="draft-btn" title="Copy a starter question into the chat input above so you can edit before sending">Draft question in chat &uarr;</button>
  `;
  if (comm) {{
    const commDesc = SUPPRESS_DESC
      ? "Community summary hidden in public scope."
      : comm[2];
    html += `<div class="card"><div class="muted" style="font-weight:600;margin-bottom:3px;">Community (${{comm[1]}} entities)</div><div style="font-weight:600;margin-bottom:4px;">${{esc(comm[0])}}</div><div class="muted">${{esc(commDesc)}}</div></div>`;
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
  inspectorBody.scrollTop = 0;
  const draftBtn = document.getElementById("btn-draft-entity");
  if (draftBtn) {{
    draftBtn.addEventListener("click", () => {{
      const prompt = `What does the knowledge base say about ${{n.label}}?`;
      let filled = false;
      try {{
        const doc = window.parent.document;
        const ta =
          doc.querySelector('textarea[aria-label="Ask the knowledge base"]') ||
          doc.querySelector('[data-testid="stForm"] textarea');
        if (ta) {{
          const setter = Object.getOwnPropertyDescriptor(
            window.parent.HTMLTextAreaElement.prototype,
            "value"
          ).set;
          setter.call(ta, prompt);
          ta.dispatchEvent(new Event("input", {{ bubbles: true }}));
          const anchor = doc.getElementById("ask-form-anchor");
          if (anchor) anchor.scrollIntoView({{ behavior: "smooth", block: "start" }});
          ta.focus({{ preventScroll: true }});
          ta.setSelectionRange(prompt.length, prompt.length);
          filled = true;
        }}
      }} catch (_) {{}}
      if (filled) {{
        draftBtn.textContent = "Drafted in chat box above \u2191";
      }} else if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(prompt).then(() => {{
          draftBtn.textContent = "Copied prompt - paste above \u2191";
        }}).catch(() => {{
          draftBtn.textContent = "Copy prompt manually: " + n.label;
        }});
      }} else {{
        draftBtn.textContent = "Copy prompt manually: " + n.label;
      }}
    }});
  }}
  bindJumps();
  draw();
}}

function showCommunityInspector(cid) {{
  const c = GRAPH.comms[cid];
  if (!c) return;
  const members = nodes.filter((n) => n.comm === cid);
  const commDesc = SUPPRESS_DESC ? "Community summary hidden in public scope." : c[2];
  let html = `
    <div class="muted" style="font-weight:600;text-transform:uppercase;font-size:11px;">Community (${{c[1]}} entities)</div>
    <div style="font-size:14px;font-weight:600;margin:4px 0 6px;">${{esc(c[0])}}</div>
    <p style="margin:0 0 8px;">${{esc(commDesc)}}</p>
    <div class="section-title">Hubs in View (${{members.length}})</div>
  `;
  members.forEach((m) => {{
    html += `<button class="hub-btn" data-jump="${{m.idx}}"><span class="hub-name"><span class="dot" style="background:${{nodeColor(m)}}"></span><span>${{esc(m.label)}}</span></span><span class="mono muted">${{m.degree}}</span></button>`;
  }});
  inspectorBody.innerHTML = html;
  inspectorBody.scrollTop = 0;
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
    if (layoutMode === "map" && ANCH[a.theme]) {{
      const anch = ANCH[a.theme];
      const pull = (a.bridge >= BRIDGE_MIN ? 0.012 : 0.04) * alpha;
      a.vx += (anch[0] - a.x) * pull;
      a.vy += (anch[1] - a.y) * pull;
    }}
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
    const themeMatch = !activeTheme || a.theme === activeTheme || b.theme === activeTheme;
    const inFocus = (!focusNb || (e.s === focusIdx || e.t === focusIdx)) && themeMatch;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = inFocus && focusIdx >= 0 ? "#475569" : "#94a3b8";
    ctx.globalAlpha = inFocus ? (focusIdx >= 0 ? 0.65 : 0.28) : 0.06;
    ctx.lineWidth = Math.max(0.6, Math.min(3.2, 0.4 + Math.log1p(e.w) * 0.65)) / Math.sqrt(cam.k);
    ctx.stroke();
    if (focusIdx >= 0 && inFocus) {{
      ctx.save();
      ctx.globalAlpha = 0.85;
      ctx.font = `${{9.5 / Math.sqrt(cam.k)}}px sans-serif`;
      ctx.fillStyle = "#5d6f64";
      ctx.textAlign = "center";
      ctx.fillText(e.rel, (a.x + b.x) / 2, (a.y + b.y) / 2 - 2);
      ctx.restore();
    }}
  }}

  for (const n of nodes) {{
    if (!isNodeVisible(n)) continue;
    const hitSearch = q && n.label.toLowerCase().includes(q);
    const themeMatch = !activeTheme || n.theme === activeTheme;
    const inFocus = (!focusNb || focusNb.has(n.idx)) && (!q || hitSearch) && themeMatch;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fillStyle = nodeColor(n);
    ctx.globalAlpha = inFocus ? 0.92 : 0.16;
    ctx.fill();
    ctx.lineWidth = (n.idx === selectedIdx || hitSearch ? 2.4 : 1.2) / cam.k;
    ctx.strokeStyle = n.idx === selectedIdx || hitSearch ? "#1c2b22" : "#ffffff";
    ctx.globalAlpha = inFocus ? 0.95 : 0.16;
    ctx.stroke();

    if (showBridges && n.bridge >= BRIDGE_MIN) {{
      ctx.save();
      ctx.strokeStyle = "#1c2b22";
      ctx.lineWidth = 1.6 / cam.k;
      ctx.setLineDash([3 / cam.k, 2 / cam.k]);
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + 3 / cam.k, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }}

    const showLabel = n.degree >= 85 || n.idx === selectedIdx || n.idx === hoveredIdx || hitSearch || (focusNb && focusNb.has(n.idx)) || (showBridges && n.bridge >= BRIDGE_MIN && n.degree > 25) || cam.k > 1.45;
    if (showLabel) {{
      ctx.font = `${{(n.idx === selectedIdx ? 12 : 10.5) / Math.pow(cam.k, 0.35)}}px sans-serif`;
      ctx.fillStyle = "#1c2b22";
      ctx.globalAlpha = inFocus ? 0.95 : 0.15;
      ctx.textAlign = "center";
      ctx.fillText(n.label, n.x, n.y + n.r + 11 / Math.pow(cam.k, 0.35));
    }}
  }}

  if (layoutMode === "map") {{
    ctx.font = `600 ${{11 / Math.pow(cam.k, 0.35)}}px sans-serif`;
    ctx.textAlign = "center";
    THEME_IDS.forEach((tid) => {{
      const meta = THEME_META[tid];
      const ax = ANCH[tid][0], ay = ANCH[tid][1];
      const lx = ax * 1.38, ly = ay * 1.38 + (ay < 0 ? -18 : 24);
      ctx.globalAlpha = activeTheme && activeTheme !== tid ? 0.25 : 0.95;
      ctx.fillStyle = meta.color;
      ctx.fillText(meta.label.toUpperCase(), lx, ly);
    }});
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
    if (dx * dx + dy * dy <= (n.r + 4 / cam.k) ** 2) return n;
  }}
  return null;
}}

canvas.addEventListener("mousedown", (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
  const hit = hitTest(sx, sy);
  if (hit) {{ dragNode = hit; alpha = Math.max(alpha, 0.25); }}
  else {{ isPanning = true; panStart = {{ x: sx, y: sy, cx: cam.x, cy: cam.y }}; }}
}});

canvas.addEventListener("mousemove", (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
  if (dragNode) {{
    const w = screenToWorld(sx, sy);
    dragNode.x = w.x; dragNode.y = w.y;
    draw();
    return;
  }}
  if (isPanning) {{
    cam.x = panStart.cx + (sx - panStart.x) / cam.k;
    cam.y = panStart.cy + (sy - panStart.y) / cam.k;
    draw();
    return;
  }}
  const hit = hitTest(sx, sy);
  if ((hit ? hit.idx : -1) !== hoveredIdx) {{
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

inspectorBody.addEventListener("wheel", (ev) => {{
  const maxScroll = inspectorBody.scrollHeight - inspectorBody.clientHeight;
  if (maxScroll <= 0) return;
  let dy = ev.deltaY;
  if (ev.deltaMode === 1) dy *= 16;
  else if (ev.deltaMode === 2) dy *= inspectorBody.clientHeight;
  ev.preventDefault();
  ev.stopPropagation();
  inspectorBody.scrollTop = Math.max(0, Math.min(maxScroll, inspectorBody.scrollTop + dy));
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

colorSel.addEventListener("change", () => {{
  colorMode = colorSel.value;
  draw();
}});

layoutSel.addEventListener("change", () => {{
  layoutMode = layoutSel.value;
  alpha = 0.85;
  if (layoutMode === "map") cam = {{ x: 0, y: 0, k: 0.72 }};
  draw();
}});

bridgesBtn.addEventListener("click", () => {{
  showBridges = !showBridges;
  bridgesBtn.classList.toggle("active", showBridges);
  if (showBridges) {{
    const top = [...nodes].filter((n) => n.bridge >= BRIDGE_MIN).sort((a, b) => b.bridge - a.bridge || b.degree - a.degree).slice(0, 14);
    let html = `<div class="muted" style="margin-bottom:6px;">Ringed nodes connect 5+ entity-type groups (approximate until document theme tags are exported).</div>`;
    html += `<div class="section-title">Bridge Entities (by entity type)</div>`;
    top.forEach((n) => {{
      html += `<button class="hub-btn" data-jump="${{n.idx}}"><span class="hub-name"><span class="dot" style="background:${{nodeColor(n)}}"></span><span>${{esc(n.label)}}</span></span><span class="mono muted">${{n.bridge}} groups</span></button>`;
    }});
    inspectorBody.innerHTML = html;
    bindJumps();
  }} else {{
    renderDefaultInspector();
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
  activeTheme = null; tourIdx = -1; showBridges = false;
  colorMode = "theme"; layoutMode = "force";
  colorSel.value = "theme"; layoutSel.value = "force";
  bridgesBtn.classList.remove("active");
  Object.keys(TYPE_COLORS).forEach((t) => activeTypes.add(t));
  syncTypeButtons();
  document.getElementById("search-input").value = "";
  commSel.value = "-1"; relSel.value = "ALL";
  clearBtn.style.display = "none";
  alpha = 0.5;
  renderStoryStrip();
  renderDefaultInspector();
  draw();
}});

clearBtn.addEventListener("click", () => {{
  selectedIdx = -1; selectedComm = -1; commSel.value = "-1";
  clearBtn.style.display = "none";
  renderDefaultInspector();
  draw();
}});

renderStoryStrip();
renderDefaultInspector();
resize();
loop();
</script>
</body>
</html>"""
