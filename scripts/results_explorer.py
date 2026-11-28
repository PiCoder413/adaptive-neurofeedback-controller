"""Interactive browser for experiment result folders.

Run:
    python -m scripts.results_explorer

The script serves a local, dependency-free web UI for inspecting the CSV and
JSON artifacts produced by the experiment runners.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse
import webbrowser


DEFAULT_RESULTS_DIR = Path("results")
DATA_FILES = (
    "manifest.json",
    "summary_results.json",
    "summary_results.csv",
    "detailed_results.csv",
    "diagnostics_summary.json",
    "diagnostics_summary.csv",
)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Results Explorer</title>
  <style>
    :root {
      --bg: #f6f7f4;
      --panel: #ffffff;
      --ink: #18201c;
      --muted: #607069;
      --line: #d9dfd8;
      --accent: #18746a;
      --accent-2: #b64236;
      --gold: #997322;
      --blue: #285f95;
      --soft: #e8efea;
      --shadow: 0 12px 30px rgba(26, 40, 34, 0.08);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
    }
    button, input, select {
      font: inherit;
    }
    .app {
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr);
      min-height: 100vh;
    }
    aside {
      border-right: 1px solid var(--line);
      background: #eef2ed;
      padding: 18px;
      overflow: auto;
      max-height: 100vh;
      position: sticky;
      top: 0;
    }
    main {
      padding: 22px;
      min-width: 0;
    }
    h1, h2, h3 {
      margin: 0;
      letter-spacing: 0;
    }
    h1 { font-size: 1.45rem; line-height: 1.2; }
    h2 { font-size: 1.05rem; margin-bottom: 10px; }
    h3 { font-size: .92rem; margin-bottom: 8px; }
    .subtle { color: var(--muted); font-size: .88rem; }
    .toolbar {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      margin: 16px 0;
    }
    .search, select {
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 9px 10px;
      min-height: 38px;
      color: var(--ink);
    }
    .search {
      width: 100%;
    }
    .run-list {
      display: grid;
      gap: 9px;
      margin-top: 14px;
    }
    .run-button {
      width: 100%;
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 11px;
      text-align: left;
      cursor: pointer;
      color: var(--ink);
    }
    .run-button:hover, .run-button.active {
      border-color: var(--accent);
      box-shadow: inset 3px 0 0 var(--accent);
    }
    .run-title {
      font-weight: 700;
      overflow-wrap: anywhere;
      font-size: .92rem;
    }
    .run-meta {
      color: var(--muted);
      font-size: .78rem;
      margin-top: 4px;
    }
    .hero {
      display: flex;
      justify-content: space-between;
      gap: 18px;
      align-items: flex-start;
      border-bottom: 1px solid var(--line);
      padding-bottom: 18px;
      margin-bottom: 18px;
    }
    .hero-actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .button {
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--ink);
      border-radius: 8px;
      padding: 8px 10px;
      min-height: 36px;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
    }
    .button.primary {
      background: var(--accent);
      color: white;
      border-color: var(--accent);
    }
    .grid {
      display: grid;
      gap: 14px;
    }
    .cards {
      grid-template-columns: repeat(4, minmax(160px, 1fr));
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      box-shadow: var(--shadow);
      min-width: 0;
    }
    .metric-label {
      color: var(--muted);
      font-size: .78rem;
      text-transform: uppercase;
      letter-spacing: .04em;
    }
    .metric-value {
      font-size: 1.45rem;
      font-weight: 800;
      margin-top: 5px;
      overflow-wrap: anywhere;
    }
    .metric-note {
      color: var(--muted);
      font-size: .82rem;
      margin-top: 4px;
      overflow-wrap: anywhere;
    }
    .tabs {
      display: flex;
      gap: 6px;
      margin: 20px 0 12px;
      border-bottom: 1px solid var(--line);
      overflow-x: auto;
    }
    .tab {
      border: 0;
      background: transparent;
      border-bottom: 3px solid transparent;
      padding: 10px 12px;
      cursor: pointer;
      color: var(--muted);
      white-space: nowrap;
    }
    .tab.active {
      color: var(--ink);
      border-color: var(--accent);
      font-weight: 700;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .panel-head {
      padding: 14px;
      border-bottom: 1px solid var(--line);
      display: flex;
      gap: 10px;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
    }
    .table-wrap {
      overflow: auto;
      max-height: 62vh;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: .84rem;
    }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid #edf0ed;
      text-align: left;
      vertical-align: top;
      white-space: nowrap;
    }
    th {
      position: sticky;
      top: 0;
      background: #f7faf8;
      z-index: 1;
      cursor: pointer;
      color: #39433f;
      font-size: .78rem;
    }
    tbody tr:hover {
      background: #f4f8f6;
    }
    .num {
      font-variant-numeric: tabular-nums;
      text-align: right;
    }
    .good { color: var(--accent); font-weight: 700; }
    .bad { color: var(--accent-2); font-weight: 700; }
    .chip-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border: 1px solid var(--line);
      background: var(--soft);
      border-radius: 999px;
      padding: 5px 9px;
      font-size: .8rem;
      color: #2e3a35;
    }
    .split {
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(260px, .9fr);
      gap: 14px;
      align-items: start;
    }
    .bars {
      display: grid;
      gap: 10px;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 160px minmax(120px, 1fr) 76px;
      gap: 10px;
      align-items: center;
      font-size: .84rem;
    }
    .bar-track {
      height: 10px;
      background: #e5eae6;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      background: var(--blue);
      min-width: 2px;
    }
    pre {
      margin: 0;
      padding: 14px;
      overflow: auto;
      max-height: 62vh;
      font-size: .8rem;
      line-height: 1.45;
      background: #101613;
      color: #eaf2ed;
    }
    details {
      border-top: 1px solid var(--line);
    }
    summary {
      cursor: pointer;
      padding: 12px 14px;
      font-weight: 700;
      color: #33403a;
    }
    .empty {
      padding: 30px;
      text-align: center;
      color: var(--muted);
    }
    .status {
      color: var(--muted);
      font-size: .9rem;
      margin-top: 8px;
    }
    @media (max-width: 980px) {
      .app { grid-template-columns: 1fr; }
      aside {
        position: static;
        max-height: none;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }
      .cards { grid-template-columns: repeat(2, minmax(150px, 1fr)); }
      .split { grid-template-columns: 1fr; }
      .hero { flex-direction: column; }
      .hero-actions { justify-content: flex-start; }
    }
    @media (max-width: 560px) {
      main, aside { padding: 14px; }
      .cards { grid-template-columns: 1fr; }
      .bar-row { grid-template-columns: 1fr; gap: 4px; }
      th, td { padding: 8px; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <h1>Results Explorer</h1>
      <div id="rootPath" class="status"></div>
      <input id="runSearch" class="search" placeholder="Search runs..." />
      <div id="runList" class="run-list"></div>
    </aside>
    <main>
      <section class="hero">
        <div>
          <h1 id="runName">Loading...</h1>
          <div id="runMeta" class="status"></div>
          <div id="chips" class="chip-row"></div>
        </div>
        <div id="fileLinks" class="hero-actions"></div>
      </section>

      <section id="overview" class="grid cards"></section>

      <div class="tabs" id="tabs">
        <button class="tab active" data-tab="summary">Summary</button>
        <button class="tab" data-tab="detailed">Detailed Trials</button>
        <button class="tab" data-tab="diagnostics">Diagnostics</button>
        <button class="tab" data-tab="manifest">Manifest</button>
        <button class="tab" data-tab="raw">Raw JSON</button>
      </div>

      <section id="tabContent"></section>
    </main>
  </div>

  <script>
    const state = {
      runs: [],
      activeRun: null,
      data: null,
      tab: "summary",
      sort: {},
      filters: { method: "", support_mode: "", subject: "", seed: "", query: "" },
    };

    const $ = (id) => document.getElementById(id);

    function fmt(value, digits = 4) {
      if (value === null || value === undefined || value === "") return "NA";
      if (typeof value === "boolean") return value ? "true" : "false";
      if (typeof value === "number") {
        if (!Number.isFinite(value)) return "NA";
        if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
        if (Number.isInteger(value)) return String(value);
        return value.toLocaleString(undefined, { maximumSignificantDigits: digits });
      }
      return String(value);
    }

    function pct(value) {
      return typeof value === "number" && Number.isFinite(value) ? `${fmt(value * 100, 3)}%` : fmt(value);
    }

    function labelize(key) {
      return key.replace(/^mean_/, "mean ")
        .replace(/^pct_/, "% ")
        .replaceAll("_", " ")
        .replace(/\b\w/g, (c) => c.toUpperCase());
    }

    function isNumeric(value) {
      return typeof value === "number" && Number.isFinite(value);
    }

    function rowText(row) {
      return Object.values(row).map((v) => String(v ?? "")).join(" ").toLowerCase();
    }

    function filteredRows(rows) {
      const f = state.filters;
      const q = f.query.trim().toLowerCase();
      return rows.filter((row) => {
        if (f.method && row.method !== f.method) return false;
        if (f.support_mode && row.support_mode !== f.support_mode) return false;
        if (f.subject && row.test_subject !== f.subject) return false;
        if (f.seed && String(row.seed) !== f.seed) return false;
        return !q || rowText(row).includes(q);
      });
    }

    function sortRows(tab, rows) {
      const sort = state.sort[tab];
      if (!sort) return rows;
      const copy = [...rows];
      copy.sort((a, b) => {
        const av = a[sort.key];
        const bv = b[sort.key];
        const an = isNumeric(av);
        const bn = isNumeric(bv);
        let result;
        if (an && bn) result = av - bv;
        else result = String(av ?? "").localeCompare(String(bv ?? ""), undefined, { numeric: true });
        return sort.dir === "desc" ? -result : result;
      });
      return copy;
    }

    function makeCard(label, value, note, tone = "") {
      return `<article class="card">
        <div class="metric-label">${escapeHtml(label)}</div>
        <div class="metric-value ${tone}">${escapeHtml(value)}</div>
        <div class="metric-note">${escapeHtml(note || "")}</div>
      </article>`;
    }

    function escapeHtml(value) {
      return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[ch]));
    }

    function bestBy(rows, key, direction = "max", predicate = () => true) {
      const valid = rows.filter((r) => isNumeric(r[key]) && predicate(r));
      if (!valid.length) return null;
      return valid.reduce((best, row) => {
        return direction === "max"
          ? (row[key] > best[key] ? row : best)
          : (row[key] < best[key] ? row : best);
      }, valid[0]);
    }

    function renderOverview() {
      const rows = state.data?.summary || [];
      const nonMirror = rows.filter((r) => r.method !== "mirror");
      const bestSlope = bestBy(nonMirror, "mean_slope_improvement", "max");
      const bestLat = bestBy(nonMirror, "mean_laterality_improvement", "max");
      const bestWin = bestBy(nonMirror, "slope_win_rate", "max");
      const safest = bestBy(nonMirror, "mean_ood_score", "min");
      const cards = [
        bestSlope ? makeCard("Best slope gain", fmt(bestSlope.mean_slope_improvement), `${bestSlope.method} / ${bestSlope.support_mode}`, bestSlope.mean_slope_improvement >= 0 ? "good" : "bad") : makeCard("Best slope gain", "NA", ""),
        bestLat ? makeCard("Best laterality gain", fmt(bestLat.mean_laterality_improvement), `${bestLat.method} / ${bestLat.support_mode}`, bestLat.mean_laterality_improvement >= 0 ? "good" : "bad") : makeCard("Best laterality gain", "NA", ""),
        bestWin ? makeCard("Top slope win rate", pct(bestWin.slope_win_rate), `${bestWin.method} / ${bestWin.support_mode}`) : makeCard("Top slope win rate", "NA", ""),
        safest ? makeCard("Lowest mean OOD", fmt(safest.mean_ood_score), `${safest.method} / ${safest.support_mode}`) : makeCard("Lowest mean OOD", "NA", ""),
      ];
      $("overview").innerHTML = cards.join("");
    }

    function unique(rows, key) {
      return [...new Set(rows.map((r) => r[key]).filter((v) => v !== null && v !== undefined && v !== ""))]
        .sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
    }

    function renderFilterControls(rows, includeSubject = false) {
      const methods = unique(rows, "method");
      const supports = unique(rows, "support_mode");
      const subjects = unique(rows, "test_subject");
      const seeds = unique(rows, "seed");
      const select = (key, values, label) => `<select data-filter="${key}" aria-label="${label}">
        <option value="">${label}</option>
        ${values.map((v) => `<option value="${escapeHtml(v)}" ${String(state.filters[key]) === String(v) ? "selected" : ""}>${escapeHtml(v)}</option>`).join("")}
      </select>`;
      return `<div class="toolbar">
        <input class="search" data-filter="query" value="${escapeHtml(state.filters.query)}" placeholder="Search every visible field..." />
        ${select("method", methods, "All methods")}
        ${select("support_mode", supports, "All support modes")}
        ${includeSubject ? select("subject", subjects, "All subjects") : ""}
        ${includeSubject ? select("seed", seeds, "All seeds") : ""}
      </div>`;
    }

    function renderTable(rows, tab, preferred = []) {
      if (!rows.length) return `<div class="empty">No rows match the current filters.</div>`;
      const allColumns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
      const columns = [
        ...preferred.filter((col) => allColumns.includes(col)),
        ...allColumns.filter((col) => !preferred.includes(col)),
      ];
      const body = rows.map((row) => `<tr>${columns.map((col) => {
        const value = row[col];
        const cls = isNumeric(value) ? "num" : "";
        let shown = col.includes("win_rate") || col.startsWith("pct_") || col.endsWith("_win") ? (typeof value === "number" ? pct(value) : fmt(value)) : fmt(value);
        return `<td class="${cls}">${escapeHtml(shown)}</td>`;
      }).join("")}</tr>`).join("");
      const head = columns.map((col) => {
        const sort = state.sort[tab];
        const mark = sort?.key === col ? (sort.dir === "asc" ? " ▲" : " ▼") : "";
        return `<th data-sort="${escapeHtml(col)}">${escapeHtml(labelize(col) + mark)}</th>`;
      }).join("");
      return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    }

    function attachTableEvents(tab) {
      document.querySelectorAll("[data-sort]").forEach((th) => {
        th.addEventListener("click", () => {
          const key = th.getAttribute("data-sort");
          const current = state.sort[tab];
          state.sort[tab] = { key, dir: current?.key === key && current.dir === "asc" ? "desc" : "asc" };
          renderTab();
        });
      });
      document.querySelectorAll("[data-filter]").forEach((control) => {
        control.addEventListener("input", () => {
          const key = control.getAttribute("data-filter");
          state.filters[key] = control.value;
          renderTab();
        });
      });
    }

    function renderSummary() {
      const rows = filteredRows(state.data.summary || []);
      const sorted = sortRows("summary", rows);
      const preferred = ["method", "support_mode", "n", "mean_slope_improvement", "std_slope_improvement", "mean_laterality_improvement", "mean_final_laterality", "mean_final_laterality_improvement", "mean_downward_vol_improvement", "mean_ood_score", "mean_nn_distance", "mean_jump", "pct_saturated", "pct_action_support_violation", "mean_reward", "slope_win_rate", "volatility_win_rate", "both_win_rate"];
      const bars = renderBars(state.data.summary || [], "mean_slope_improvement", "Slope improvement");
      $("tabContent").innerHTML = `<div class="split">
        <section class="panel">
          <div class="panel-head">
            <div><h2>Summary Results</h2><div class="subtle">${rows.length} rows</div></div>
          </div>
          ${renderFilterControls(state.data.summary || [], false)}
          ${renderTable(sorted, "summary", preferred)}
        </section>
        <section class="panel">
          <div class="panel-head"><h2>Quick Comparison</h2></div>
          <div style="padding:14px">${bars}</div>
        </section>
      </div>`;
      attachTableEvents("summary");
    }

    function renderBars(rows, key, title) {
      const candidates = rows.filter((r) => r.method !== "mirror" && isNumeric(r[key]));
      if (!candidates.length) return `<div class="empty">No numeric ${escapeHtml(title)} values.</div>`;
      const min = Math.min(...candidates.map((r) => r[key]));
      const max = Math.max(...candidates.map((r) => r[key]));
      const span = max - min || 1;
      return `<div class="bars">${candidates
        .sort((a, b) => b[key] - a[key])
        .map((r) => {
          const width = ((r[key] - min) / span) * 88 + 8;
          return `<div class="bar-row">
            <div>${escapeHtml(r.method)} <span class="subtle">${escapeHtml(r.support_mode)}</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
            <div class="num ${r[key] >= 0 ? "good" : "bad"}">${escapeHtml(fmt(r[key]))}</div>
          </div>`;
        }).join("")}</div>`;
    }

    function renderDetailed() {
      const base = state.data.detailed || [];
      const rows = sortRows("detailed", filteredRows(base));
      const preferred = ["seed", "test_subject", "method", "support_mode", "slope_improvement", "slope_win", "downward_vol_improvement", "volatility_win", "mean_laterality_improvement", "final_laterality_improvement", "both_win"];
      $("tabContent").innerHTML = `<section class="panel">
        <div class="panel-head">
          <div><h2>Detailed Trial Rows</h2><div class="subtle">${rows.length} of ${base.length} rows</div></div>
        </div>
        ${renderFilterControls(base, true)}
        ${renderTable(rows, "detailed", preferred)}
      </section>`;
      attachTableEvents("detailed");
    }

    function renderDiagnostics() {
      const base = state.data.diagnostics || [];
      const rows = sortRows("diagnostics", filteredRows(base));
      const preferred = ["seed", "test_subject", "method", "support_mode", "mean_ood_score", "max_ood_score", "mean_nn_distance", "max_nn_distance", "pct_saturated", "pct_action_support_violation", "pct_global_fallback", "mean_jump", "max_jump", "pct_clipped_before_noise", "pct_clipped_after_noise", "mean_reward"];
      $("tabContent").innerHTML = `<section class="panel">
        <div class="panel-head">
          <div><h2>Diagnostics</h2><div class="subtle">${rows.length} of ${base.length} rows</div></div>
        </div>
        ${renderFilterControls(base, true)}
        ${renderTable(rows, "diagnostics", preferred)}
      </section>`;
      attachTableEvents("diagnostics");
    }

    function renderManifest() {
      const manifest = state.data.manifest || {};
      const environment = manifest.environment || {};
      const chips = [
        ["Created", manifest.created_at],
        ["Subjects", Array.isArray(manifest.subjects) ? manifest.subjects.length : null],
        ["Seeds", Array.isArray(manifest.seeds) ? manifest.seeds.join(", ") : null],
        ["Methods", Array.isArray(manifest.methods) ? manifest.methods.join(", ") : null],
        ["Support", Array.isArray(manifest.support_modes) ? manifest.support_modes.join(", ") : null],
        ["Python", environment.python_version_short],
      ].filter((x) => x[1] !== null && x[1] !== undefined);
      $("tabContent").innerHTML = `<section class="panel">
        <div class="panel-head"><h2>Manifest</h2></div>
        <div style="padding:14px">
          <div class="chip-row">${chips.map(([k, v]) => `<span class="chip"><strong>${escapeHtml(k)}</strong>${escapeHtml(v)}</span>`).join("")}</div>
        </div>
        <details open><summary>Full manifest JSON</summary><pre>${escapeHtml(JSON.stringify(manifest, null, 2))}</pre></details>
      </section>`;
    }

    function renderRaw() {
      const raw = {
        manifest: state.data.manifest,
        summary: state.data.summary,
        detailed: state.data.detailed,
        diagnostics: state.data.diagnostics,
      };
      $("tabContent").innerHTML = `<section class="panel">
        <div class="panel-head"><h2>Raw Parsed Data</h2><div class="subtle">Everything loaded into the viewer</div></div>
        <pre>${escapeHtml(JSON.stringify(raw, null, 2))}</pre>
      </section>`;
    }

    function renderTab() {
      document.querySelectorAll(".tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.tab === state.tab);
      });
      if (!state.data) return;
      if (state.tab === "summary") renderSummary();
      if (state.tab === "detailed") renderDetailed();
      if (state.tab === "diagnostics") renderDiagnostics();
      if (state.tab === "manifest") renderManifest();
      if (state.tab === "raw") renderRaw();
    }

    function renderRuns() {
      const q = $("runSearch").value.trim().toLowerCase();
      const runs = state.runs.filter((run) => run.name.toLowerCase().includes(q));
      $("runList").innerHTML = runs.map((run) => `<button class="run-button ${state.activeRun === run.name ? "active" : ""}" data-run="${escapeHtml(run.name)}">
        <div class="run-title">${escapeHtml(run.name)}</div>
        <div class="run-meta">${escapeHtml(run.created_at || "No manifest date")} · ${run.file_count} files · ${escapeHtml(run.modified)}</div>
      </button>`).join("") || `<div class="empty">No result runs found.</div>`;
      document.querySelectorAll("[data-run]").forEach((button) => {
        button.addEventListener("click", () => loadRun(button.getAttribute("data-run")));
      });
    }

    function renderHeader() {
      const run = state.runs.find((r) => r.name === state.activeRun) || {};
      const manifest = state.data?.manifest || {};
      $("runName").textContent = run.name || "No run selected";
      $("runMeta").textContent = run.path ? `${run.path}` : "";
      const chips = [
        ["created", manifest.created_at],
        ["subjects", Array.isArray(manifest.subjects) ? manifest.subjects.length : null],
        ["seeds", Array.isArray(manifest.seeds) ? manifest.seeds.length : null],
        ["methods", Array.isArray(manifest.methods) ? manifest.methods.length : null],
        ["rows", `${state.data?.summary?.length || 0} summary / ${state.data?.detailed?.length || 0} detailed`],
      ].filter((x) => x[1] !== null && x[1] !== undefined);
      $("chips").innerHTML = chips.map(([k, v]) => `<span class="chip"><strong>${escapeHtml(k)}</strong>${escapeHtml(v)}</span>`).join("");
      $("fileLinks").innerHTML = (run.files || []).map((file) => {
        const url = `/raw-file?name=${encodeURIComponent(run.name)}&file=${encodeURIComponent(file.name)}`;
        return `<a class="button" href="${url}" target="_blank" rel="noreferrer">${escapeHtml(file.name)}</a>`;
      }).join("");
    }

    async function loadRun(name) {
      state.activeRun = name;
      state.data = null;
      state.filters = { method: "", support_mode: "", subject: "", seed: "", query: "" };
      renderRuns();
      $("runName").textContent = "Loading...";
      $("tabContent").innerHTML = `<div class="empty">Loading ${escapeHtml(name)}...</div>`;
      const res = await fetch(`/api/run?name=${encodeURIComponent(name)}`);
      if (!res.ok) throw new Error(await res.text());
      state.data = await res.json();
      renderHeader();
      renderOverview();
      renderTab();
    }

    async function init() {
      document.querySelectorAll(".tab").forEach((tab) => {
        tab.addEventListener("click", () => {
          state.tab = tab.dataset.tab;
          renderTab();
        });
      });
      $("runSearch").addEventListener("input", renderRuns);
      const res = await fetch("/api/runs");
      if (!res.ok) throw new Error(await res.text());
      const payload = await res.json();
      state.runs = payload.runs;
      $("rootPath").textContent = payload.results_dir;
      renderRuns();
      if (state.runs.length) await loadRun(state.runs[0].name);
      else {
        $("runName").textContent = "No results found";
        $("tabContent").innerHTML = `<div class="empty">Put experiment output folders under the configured results directory.</div>`;
      }
    }

    init().catch((error) => {
      $("runName").textContent = "Explorer error";
      $("tabContent").innerHTML = `<div class="empty">${escapeHtml(error.message || error)}</div>`;
    });
  </script>
</body>
</html>
"""


def coerce_value(value: str) -> Any:
    value = value.strip()
    if value == "" or value.lower() in {"nan", "none", "null"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        as_int = int(value)
    except ValueError:
        pass
    else:
        return as_int
    try:
        as_float = float(value)
    except ValueError:
        return value
    if math.isnan(as_float) or math.isinf(as_float):
        return None
    return as_float


def sanitize_json(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    return value


def read_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    with path.open("r", encoding="utf-8") as handle:
        return sanitize_json(json.load(handle))


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key: coerce_value(value or "") for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def read_rows(run_dir: Path, json_name: str, csv_name: str) -> list[dict[str, Any]]:
    json_path = run_dir / json_name
    if json_path.exists():
        data = read_json(json_path, [])
        return data if isinstance(data, list) else []
    return read_csv(run_dir / csv_name)


def file_info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "name": path.name,
        "bytes": stat.st_size,
        "modified": stat.st_mtime,
    }


class ResultsExplorerHandler(BaseHTTPRequestHandler):
    results_dir: Path

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[results-explorer] {self.address_string()} - {fmt % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                self.send_html(INDEX_HTML)
            elif parsed.path == "/api/runs":
                self.send_json(self.list_runs())
            elif parsed.path == "/api/run":
                params = parse_qs(parsed.query)
                self.send_json(self.load_run(self.require_param(params, "name")))
            elif parsed.path == "/raw-file":
                params = parse_qs(parsed.query)
                self.send_file(
                    self.require_param(params, "name"),
                    self.require_param(params, "file"),
                )
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except ValueError as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except FileNotFoundError as exc:
            self.send_error(HTTPStatus.NOT_FOUND, str(exc))

    def require_param(self, params: dict[str, list[str]], key: str) -> str:
        values = params.get(key)
        if not values:
            raise ValueError(f"Missing query parameter: {key}")
        return unquote(values[0])

    def send_html(self, html: str) -> None:
        data = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, run_name: str, file_name: str) -> None:
        run_dir = self.resolve_run(run_name)
        if file_name not in DATA_FILES:
            raise ValueError(f"Unsupported file: {file_name}")
        path = (run_dir / file_name).resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(file_name)
        content_type = mimetypes.guess_type(path.name)[0] or "text/plain"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'inline; filename="{quote(path.name)}"')
        self.end_headers()
        self.wfile.write(data)

    def resolve_run(self, run_name: str) -> Path:
        candidate = (self.results_dir / run_name).resolve()
        root = self.results_dir.resolve()
        if root != candidate and root not in candidate.parents:
            raise ValueError("Run path escapes the results directory")
        if not candidate.exists() or not candidate.is_dir():
            raise FileNotFoundError(run_name)
        return candidate

    def list_runs(self) -> dict[str, Any]:
        runs = []
        if not self.results_dir.exists():
            return {"results_dir": str(self.results_dir), "runs": runs}

        # Status folders such as main/ and smoke/ may contain the actual runs.
        run_dirs = {
            path.parent
            for name in DATA_FILES
            for path in self.results_dir.rglob(name)
            if path.is_file()
        }
        for run_dir in sorted(
            run_dirs,
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        ):
            files = [file_info(run_dir / name) for name in DATA_FILES if (run_dir / name).exists()]
            manifest = read_json(run_dir / "manifest.json", {})
            runs.append(
                {
                    "name": run_dir.relative_to(self.results_dir).as_posix(),
                    "path": str(run_dir),
                    "modified": self.format_mtime(run_dir.stat().st_mtime),
                    "created_at": manifest.get("created_at") if isinstance(manifest, dict) else None,
                    "file_count": len(files),
                    "files": files,
                }
            )
        return {"results_dir": str(self.results_dir.resolve()), "runs": runs}

    def load_run(self, run_name: str) -> dict[str, Any]:
        run_dir = self.resolve_run(run_name)
        return {
            "name": run_dir.name,
            "path": str(run_dir),
            "manifest": read_json(run_dir / "manifest.json", {}),
            "summary": read_rows(run_dir, "summary_results.json", "summary_results.csv"),
            "detailed": read_csv(run_dir / "detailed_results.csv"),
            "diagnostics": read_rows(run_dir, "diagnostics_summary.json", "diagnostics_summary.csv"),
            "files": [file_info(run_dir / name) for name in DATA_FILES if (run_dir / name).exists()],
        }

    @staticmethod
    def format_mtime(timestamp: float) -> str:
        from datetime import datetime

        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve an interactive browser for experiment result folders.")
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory containing per-run result folders. Default: results",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind. Default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=8008, help="Port to bind. Use 0 for any free port.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    handler = type(
        "ConfiguredResultsExplorerHandler",
        (ResultsExplorerHandler,),
        {"results_dir": results_dir},
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"Results Explorer serving {results_dir}")
    print(f"Open {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Results Explorer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
