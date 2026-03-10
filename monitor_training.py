from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Training Monitor</title>
  <style>
    :root {
      --bg: #09111f;
      --panel: rgba(11, 24, 42, 0.82);
      --panel-strong: rgba(16, 31, 54, 0.96);
      --border: rgba(141, 169, 196, 0.16);
      --text: #eef4fb;
      --muted: #93a8bf;
      --accent: #67e8f9;
      --accent-2: #f59e0b;
      --accent-3: #34d399;
      --accent-4: #fb7185;
      --danger: #f87171;
      --shadow: 0 24px 70px rgba(3, 9, 19, 0.45);
      --radius: 20px;
      --grid: rgba(255, 255, 255, 0.06);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Segoe UI", "Trebuchet MS", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(103, 232, 249, 0.14), transparent 30%),
        radial-gradient(circle at top right, rgba(245, 158, 11, 0.12), transparent 32%),
        linear-gradient(180deg, #08101c 0%, #091524 54%, #06101b 100%);
    }

    .shell {
      width: min(1440px, calc(100vw - 32px));
      margin: 20px auto 28px;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.4fr 0.8fr;
      gap: 18px;
      margin-bottom: 18px;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(14px);
    }

    .hero-main {
      padding: 28px;
      position: relative;
      overflow: hidden;
    }

    .hero-main::after {
      content: "";
      position: absolute;
      inset: auto -40px -50px auto;
      width: 220px;
      height: 220px;
      background: radial-gradient(circle, rgba(103, 232, 249, 0.24), transparent 70%);
      pointer-events: none;
    }

    .eyebrow {
      color: var(--accent);
      font-size: 12px;
      letter-spacing: 0.18em;
      text-transform: uppercase;
      margin-bottom: 10px;
    }

    h1 {
      margin: 0 0 10px;
      font-size: clamp(30px, 4.2vw, 48px);
      line-height: 0.95;
      font-weight: 700;
    }

    .subtitle {
      color: var(--muted);
      font-size: 15px;
      line-height: 1.5;
      max-width: 72ch;
    }

    .hero-side {
      padding: 22px;
      display: grid;
      gap: 12px;
      align-content: start;
    }

    .mini-stat {
      padding: 14px 16px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .mini-stat .label {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.1em;
    }

    .mini-stat .value {
      font-size: 24px;
      font-weight: 700;
    }

    .cards {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }

    .card {
      padding: 16px;
      min-height: 104px;
      position: relative;
      overflow: hidden;
    }

    .card::before {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(145deg, rgba(255,255,255,0.03), transparent 45%);
      pointer-events: none;
    }

    .card .label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      margin-bottom: 10px;
    }

    .card .value {
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.03em;
    }

    .card .hint {
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
    }

    .toolbar {
      padding: 14px 18px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .toolbar-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
    }

    .chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      color: var(--muted);
      font-size: 13px;
    }

    .chip input,
    .chip select {
      background: transparent;
      border: 0;
      color: var(--text);
      outline: none;
      font: inherit;
    }

    .grid {
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 18px;
    }

    .stack {
      display: grid;
      gap: 18px;
    }

    .chart-panel {
      padding: 18px;
    }

    .chart-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    .chart-title {
      font-size: 20px;
      font-weight: 700;
    }

    .chart-meta {
      color: var(--muted);
      font-size: 13px;
    }

    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      margin: 0 0 12px;
    }

    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }

    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 999px;
      box-shadow: 0 0 0 2px rgba(255,255,255,0.08);
    }

    svg {
      width: 100%;
      height: 320px;
      display: block;
      border-radius: 16px;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.025), rgba(255,255,255,0.01)),
        rgba(5, 13, 24, 0.82);
      border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .table-panel {
      padding: 18px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }

    th, td {
      padding: 10px 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.07);
      text-align: right;
    }

    th:first-child, td:first-child {
      text-align: left;
    }

    th {
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 11px;
      letter-spacing: 0.1em;
    }

    .status-line {
      color: var(--muted);
      font-size: 13px;
    }

    .status-line strong {
      color: var(--text);
    }

    .empty {
      color: var(--muted);
      padding: 40px 0;
      text-align: center;
    }

    @media (max-width: 1200px) {
      .cards {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
      .grid {
        grid-template-columns: 1fr;
      }
    }

    @media (max-width: 840px) {
      .hero {
        grid-template-columns: 1fr;
      }
      .cards {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 560px) {
      .shell {
        width: min(100vw - 18px, 100%);
        margin: 10px auto 18px;
      }
      .hero-main, .hero-side, .chart-panel, .table-panel {
        padding: 16px;
      }
      .cards {
        grid-template-columns: 1fr;
      }
      svg {
        height: 260px;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <section class="hero">
      <div class="panel hero-main">
        <div class="eyebrow">Live Training Telemetry</div>
        <h1>Checkpoint Monitor</h1>
        <div class="subtitle">
          Auto-refreshing graphs for the CSV history and the latest JSON snapshot.
          Leave this page open while <code>train.py</code> is running and it will keep updating.
        </div>
      </div>
      <aside class="panel hero-side">
        <div class="mini-stat">
          <div class="label">Data Source</div>
          <div class="value" id="sourceLabel">Waiting...</div>
        </div>
        <div class="mini-stat">
          <div class="label">Rows Loaded</div>
          <div class="value" id="rowCount">0</div>
        </div>
        <div class="mini-stat">
          <div class="label">Last Update</div>
          <div class="value" id="lastSeen">-</div>
        </div>
      </aside>
    </section>

    <section class="cards" id="cards"></section>

    <section class="panel toolbar">
      <div class="toolbar-group">
        <label class="chip">Refresh
          <select id="refreshInterval">
            <option value="1000">1.0s</option>
            <option value="2000" selected>2.0s</option>
            <option value="5000">5.0s</option>
            <option value="10000">10.0s</option>
          </select>
        </label>
        <label class="chip">Points
          <select id="pointLimit">
            <option value="200">200</option>
            <option value="500" selected>500</option>
            <option value="1000">1000</option>
            <option value="0">All</option>
          </select>
        </label>
        <label class="chip">Smooth
          <select id="smoothWindow">
            <option value="1">Off</option>
            <option value="5" selected>5</option>
            <option value="15">15</option>
            <option value="30">30</option>
          </select>
        </label>
      </div>
      <div class="status-line" id="statusLine">Waiting for data...</div>
    </section>

    <section class="grid">
      <div class="stack">
        <article class="panel chart-panel">
          <div class="chart-head">
            <div class="chart-title">Loss Curves</div>
            <div class="chart-meta">Training and evaluation losses over step</div>
          </div>
          <div class="legend" id="lossLegend"></div>
          <svg id="lossChart" viewBox="0 0 900 320" preserveAspectRatio="none"></svg>
        </article>

        <article class="panel chart-panel">
          <div class="chart-head">
            <div class="chart-title">Routing and Auxiliary Metrics</div>
            <div class="chart-meta">MoE and router behavior</div>
          </div>
          <div class="legend" id="routerLegend"></div>
          <svg id="routerChart" viewBox="0 0 900 320" preserveAspectRatio="none"></svg>
        </article>

        <article class="panel chart-panel">
          <div class="chart-head">
            <div class="chart-title">System Metrics</div>
            <div class="chart-meta">Learning rate, throughput, memory</div>
          </div>
          <div class="legend" id="systemLegend"></div>
          <svg id="systemChart" viewBox="0 0 900 320" preserveAspectRatio="none"></svg>
        </article>
      </div>

      <aside class="stack">
        <article class="panel table-panel">
          <div class="chart-head">
            <div class="chart-title">Latest Snapshot</div>
            <div class="chart-meta">Most recent values from the status JSON</div>
          </div>
          <table>
            <thead>
              <tr><th>Metric</th><th>Value</th></tr>
            </thead>
            <tbody id="latestTable"></tbody>
          </table>
        </article>

        <article class="panel table-panel">
          <div class="chart-head">
            <div class="chart-title">Recent Steps</div>
            <div class="chart-meta">Tail of the metrics CSV</div>
          </div>
          <table>
            <thead>
              <tr><th>Step</th><th>Loss</th><th>CE</th><th>Tok/s</th></tr>
            </thead>
            <tbody id="recentTable"></tbody>
          </table>
        </article>
      </aside>
    </section>
  </div>

  <script>
    const SERIES = {
      loss: [
        { key: "loss", label: "Loss", color: "#67e8f9" },
        { key: "ce_loss", label: "CE Loss", color: "#f59e0b" },
        { key: "ce_weighted", label: "Weighted CE", color: "#34d399" },
        { key: "train_loss", label: "Train Eval", color: "#fb7185" },
        { key: "val_loss", label: "Val Loss", color: "#a78bfa" },
        { key: "best_val_loss", label: "Best Val", color: "#f97316" }
      ],
      router: [
        { key: "router_entropy", label: "Router Entropy", color: "#67e8f9" },
        { key: "router_load_cv", label: "Router Load CV", color: "#f59e0b" },
        { key: "router_z_loss", label: "Router Z Loss", color: "#fb7185" },
        { key: "moe_aux", label: "MoE Aux", color: "#34d399" },
        { key: "planner_gain", label: "Planner Gain", color: "#a78bfa" },
        { key: "qstar_loss", label: "Q* Loss", color: "#f97316" }
      ],
      system: [
        { key: "lr", label: "LR", color: "#67e8f9" },
        { key: "tok_s", label: "Tok/s", color: "#34d399" },
        { key: "gpu_mem_gb", label: "GPU Mem GB", color: "#fb7185" },
        { key: "moe_active", label: "MoE Active", color: "#f59e0b" },
        { key: "qstar_value_last", label: "Q* Value", color: "#a78bfa" }
      ]
    };

    const CARD_METRICS = [
      ["step", "Step"],
      ["ce_loss", "CE Loss"],
      ["val_loss", "Val Loss"],
      ["best_val_loss", "Best Val"],
      ["tok_s", "Tok/s"],
      ["gpu_mem_gb", "GPU Mem GB"]
    ];

    let refreshHandle = null;

    function fmt(value, digits = 4) {
      if (value === null || value === undefined || Number.isNaN(value)) return "-";
      if (!Number.isFinite(value)) return "-";
      if (Math.abs(value) >= 1000) return value.toFixed(0);
      if (Math.abs(value) >= 100) return value.toFixed(1);
      if (Math.abs(value) >= 10) return value.toFixed(2);
      if (Math.abs(value) >= 1) return value.toFixed(3);
      return value.toFixed(digits);
    }

    function prettyTime(unixSeconds) {
      if (!unixSeconds) return "-";
      const date = new Date(unixSeconds * 1000);
      return date.toLocaleTimeString();
    }

    function rollingAverage(rows, key, windowSize) {
      if (windowSize <= 1) {
        return rows.map(r => ({ step: r.step, value: r[key] }));
      }
      const values = [];
      let sum = 0;
      let count = 0;
      const queue = [];
      for (const row of rows) {
        const v = row[key];
        queue.push(v);
        if (Number.isFinite(v)) {
          sum += v;
          count += 1;
        }
        if (queue.length > windowSize) {
          const old = queue.shift();
          if (Number.isFinite(old)) {
            sum -= old;
            count -= 1;
          }
        }
        values.push({ step: row.step, value: count > 0 ? sum / count : NaN });
      }
      return values;
    }

    function setLegend(containerId, series) {
      const host = document.getElementById(containerId);
      host.innerHTML = series.map(item =>
        `<span class="legend-item"><span class="swatch" style="background:${item.color}"></span>${item.label}</span>`
      ).join("");
    }

    function polyline(points) {
      return points.map(p => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
    }

    function renderChart(svgId, rows, series, smoothWindow) {
      const svg = document.getElementById(svgId);
      if (!rows.length) {
        svg.innerHTML = `<text x="50%" y="50%" fill="#93a8bf" text-anchor="middle" dominant-baseline="middle">Waiting for metrics...</text>`;
        return;
      }

      const width = 900;
      const height = 320;
      const pad = { top: 18, right: 24, bottom: 34, left: 60 };
      const xMin = rows[0].step;
      const xMax = rows[rows.length - 1].step;

      const prepared = series.map(item => ({
        ...item,
        points: rollingAverage(rows, item.key, smoothWindow).filter(p => Number.isFinite(p.value))
      })).filter(item => item.points.length);

      if (!prepared.length) {
        svg.innerHTML = `<text x="50%" y="50%" fill="#93a8bf" text-anchor="middle" dominant-baseline="middle">No numeric data in this series yet.</text>`;
        return;
      }

      let yMin = Infinity;
      let yMax = -Infinity;
      for (const item of prepared) {
        for (const p of item.points) {
          yMin = Math.min(yMin, p.value);
          yMax = Math.max(yMax, p.value);
        }
      }

      if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
        svg.innerHTML = `<text x="50%" y="50%" fill="#93a8bf" text-anchor="middle" dominant-baseline="middle">No finite data available.</text>`;
        return;
      }

      if (Math.abs(yMax - yMin) < 1e-12) {
        yMax += 1;
        yMin -= 1;
      }

      const yPad = (yMax - yMin) * 0.08;
      yMax += yPad;
      yMin -= yPad;

      const xScale = value => {
        if (xMax === xMin) return pad.left + (width - pad.left - pad.right) / 2;
        return pad.left + ((value - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
      };
      const yScale = value => pad.top + (1 - (value - yMin) / (yMax - yMin)) * (height - pad.top - pad.bottom);

      const hLines = 5;
      const grid = [];
      for (let i = 0; i <= hLines; i++) {
        const t = i / hLines;
        const y = pad.top + t * (height - pad.top - pad.bottom);
        const val = yMax - t * (yMax - yMin);
        grid.push(`<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="rgba(255,255,255,0.08)" stroke-width="1" />`);
        grid.push(`<text x="${pad.left - 10}" y="${y + 4}" fill="#93a8bf" text-anchor="end" font-size="11">${fmt(val, 5)}</text>`);
      }

      const xTicks = 5;
      for (let i = 0; i <= xTicks; i++) {
        const t = i / xTicks;
        const step = xMin + t * (xMax - xMin);
        const x = pad.left + t * (width - pad.left - pad.right);
        grid.push(`<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${height - pad.bottom}" stroke="rgba(255,255,255,0.05)" stroke-width="1" />`);
        grid.push(`<text x="${x}" y="${height - 10}" fill="#93a8bf" text-anchor="middle" font-size="11">${Math.round(step)}</text>`);
      }

      const lines = prepared.map(item => {
        const pts = item.points.map(p => ({ x: xScale(p.step), y: yScale(p.value) }));
        const last = pts[pts.length - 1];
        return `
          <polyline fill="none" stroke="${item.color}" stroke-width="2.4" points="${polyline(pts)}" stroke-linejoin="round" stroke-linecap="round" />
          <circle cx="${last.x}" cy="${last.y}" r="4.5" fill="${item.color}" />
        `;
      }).join("");

      svg.innerHTML = `
        <defs>
          <linearGradient id="${svgId}-fade" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stop-color="rgba(255,255,255,0.09)" />
            <stop offset="100%" stop-color="rgba(255,255,255,0.01)" />
          </linearGradient>
        </defs>
        <rect x="${pad.left}" y="${pad.top}" width="${width - pad.left - pad.right}" height="${height - pad.top - pad.bottom}" rx="12" fill="url(#${svgId}-fade)" />
        ${grid.join("")}
        ${lines}
      `;
    }

    function renderCards(status) {
      const cards = document.getElementById("cards");
      cards.innerHTML = CARD_METRICS.map(([key, label]) => `
        <article class="panel card">
          <div class="label">${label}</div>
          <div class="value">${fmt(status[key])}</div>
          <div class="hint">${key}</div>
        </article>
      `).join("");
    }

    function renderLatestTable(status) {
      const preferred = [
        "step", "loss", "ce_loss", "ce_weighted", "planner_ce", "planner_gain",
        "qstar_loss", "router_entropy", "router_load_cv", "moe_aux", "lr",
        "tok_s", "gpu_mem_gb", "val_loss", "best_val_loss"
      ];
      const body = document.getElementById("latestTable");
      body.innerHTML = preferred.map(key => `
        <tr><td>${key}</td><td>${fmt(status[key], 6)}</td></tr>
      `).join("");
    }

    function renderRecentRows(rows) {
      const body = document.getElementById("recentTable");
      const tail = rows.slice(-8).reverse();
      body.innerHTML = tail.map(row => `
        <tr>
          <td>${row.step ?? "-"}</td>
          <td>${fmt(row.loss)}</td>
          <td>${fmt(row.ce_loss)}</td>
          <td>${fmt(row.tok_s)}</td>
        </tr>
      `).join("");
    }

    async function loadData() {
      const pointLimit = document.getElementById("pointLimit").value;
      const response = await fetch(`/api/metrics?limit=${encodeURIComponent(pointLimit)}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    }

    async function refresh() {
      try {
        const payload = await loadData();
        const rows = payload.rows || [];
        const status = payload.status || {};
        const smoothWindow = Number(document.getElementById("smoothWindow").value);

        document.getElementById("sourceLabel").textContent = payload.label || "metrics";
        document.getElementById("rowCount").textContent = String(payload.row_count || 0);
        document.getElementById("lastSeen").textContent = prettyTime(status.timestamp);
        const csvNote = payload.csv_exists
          ? `<strong>${payload.csv_path}</strong>`
          : `<strong>${payload.csv_path}</strong> <span style="color:#f87171">(missing)</span>`;
        const statusNote = payload.status_exists
          ? `<strong>${payload.status_path}</strong>`
          : `<strong>${payload.status_path}</strong> <span style="color:#f87171">(missing)</span>`;
        document.getElementById("statusLine").innerHTML =
          `Tracking ${csvNote} and ${statusNote}`;

        renderCards(status);
        renderLatestTable(status);
        renderRecentRows(rows);
        renderChart("lossChart", rows, SERIES.loss, smoothWindow);
        renderChart("routerChart", rows, SERIES.router, smoothWindow);
        renderChart("systemChart", rows, SERIES.system, smoothWindow);
      } catch (error) {
        document.getElementById("statusLine").textContent = `Refresh failed: ${error.message}`;
      }
    }

    function resetTimer() {
      if (refreshHandle) clearInterval(refreshHandle);
      const interval = Number(document.getElementById("refreshInterval").value);
      refreshHandle = setInterval(refresh, interval);
    }

    document.getElementById("refreshInterval").addEventListener("change", resetTimer);
    document.getElementById("pointLimit").addEventListener("change", refresh);
    document.getElementById("smoothWindow").addEventListener("change", refresh);

    setLegend("lossLegend", SERIES.loss);
    setLegend("routerLegend", SERIES.router);
    setLegend("systemLegend", SERIES.system);
    resetTimer();
    refresh();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live dashboard for train.py metrics.")
    parser.add_argument(
        "--status-json",
        type=Path,
        default=Path("checkpoint_117m_step10k_status.json"),
        help="Path to the live status JSON written by train.py.",
    )
    parser.add_argument(
        "--monitor-csv",
        type=Path,
        default=None,
        help="Path to the metrics CSV written by train.py. If omitted, it is inferred from the status JSON name.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the local web server to.")
    parser.add_argument("--port", type=int, default=8765, help="Port for the local web server.")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the dashboard in the default browser after the server starts.",
    )
    return parser.parse_args()


def infer_csv_path(status_path: Path) -> Path:
    name = status_path.name
    if name.endswith("_status.json"):
        preferred = status_path.with_name(name.replace("_status.json", "_metrics.csv"))
        if preferred.exists():
            return preferred
        stem = status_path.stem.removesuffix("_status")
        matches = sorted(status_path.parent.glob(f"{stem}*.csv"))
        if matches:
            return matches[0]
    return status_path.with_suffix(".csv")


def to_number(value: str | None) -> Any:
    if value is None:
      return None
    text = value.strip()
    if not text:
        return None
    lower = text.lower()
    if lower in {"nan", "none", "null"}:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return text


def read_rows(csv_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for raw in reader:
            parsed: dict[str, Any] = {}
            for key, value in raw.items():
                parsed[key] = to_number(value)
            if "step" in parsed and isinstance(parsed["step"], float) and parsed["step"].is_integer():
                parsed["step"] = int(parsed["step"])
            rows.append(parsed)
    if limit and limit > 0:
        return rows[-limit:]
    return rows


def read_status(status_path: Path) -> dict[str, Any]:
    if not status_path.exists():
        return {}
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: sanitize_json_value(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    return value


class DashboardHandler(BaseHTTPRequestHandler):
    csv_path: Path
    status_path: Path

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html()
            return
        if parsed.path == "/api/metrics":
            self._send_metrics(parsed.query)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_html(self) -> None:
        body = HTML_PAGE.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_metrics(self, query: str) -> None:
        params = parse_qs(query)
        raw_limit = params.get("limit", ["500"])[0]
        try:
            limit = int(raw_limit)
        except ValueError:
            limit = 500

        rows = read_rows(self.csv_path, None if limit == 0 else limit)
        status = read_status(self.status_path)
        payload = {
            "label": self.status_path.stem.replace("_status", ""),
            "csv_path": str(self.csv_path),
            "status_path": str(self.status_path),
            "csv_exists": self.csv_path.exists(),
            "status_exists": self.status_path.exists(),
            "row_count": len(rows),
            "rows": sanitize_json_value(rows),
            "status": sanitize_json_value(status),
        }
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(status_path: Path, csv_path: Path, host: str, port: int, open_browser: bool) -> None:
    handler = type(
        "BoundDashboardHandler",
        (DashboardHandler,),
        {"csv_path": csv_path, "status_path": status_path},
    )
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"Training monitor: {url}")
    print(f"status json: {status_path}")
    print(f"metrics csv: {csv_path}")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping monitor.")
    finally:
        server.server_close()


def main() -> None:
    args = parse_args()
    status_path = args.status_json.resolve()
    csv_path = (args.monitor_csv.resolve() if args.monitor_csv else infer_csv_path(status_path).resolve())
    serve(status_path=status_path, csv_path=csv_path, host=args.host, port=args.port, open_browser=args.open_browser)


if __name__ == "__main__":
    main()
