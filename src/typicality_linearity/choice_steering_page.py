"""Write the HTML page of the choice steering experiment, from a run folder.

Selectors: score (real − nonce, real, nonce), metric, ambiguous items,
category and α.

- Per category: one panel for each category and for the mean over the
  categories. The metric against α, for the probe of the category and the
  random direction. With more random directions: their 95% range and median
  (the null region), and the probe points are filled where the corrected p
  (significance.csv, p_alphas) < 0.05. The panels have the same y axis.
- Items: for the selected category, the score of each item against its Rosch
  typicality, at α = 0 and at the selected α (probe and random).
- Table: for each category, the value at α = 0 and the change at the
  smallest and largest α, for the probe and the random direction.
"""

import csv
import html
import json
import math
import warnings
from pathlib import Path

import numpy as np
import yaml

from typicality_linearity.global_probe_experiment import AMBIGUITY_LABELS
from typicality_linearity.global_probe_plot import PLOTLY_URL, STYLE

SCORE_LABELS = {
    "score": "Score (real − nonce)",
    "real": "Real category",
    "nonce": "Nonce category",
}
METRIC_LABELS = {
    "spearman": "Spearman ρ with typicality",
    "pearson": "Pearson r with typicality",
    "slope": "Slope on typicality (nats per unit)",
    "mean": "Mean score (nats)",
}
DIRECTION_LABELS = {"probe": "Category probe", "random": "Random direction"}
MEAN = "mean"


def clean(value, digits=4):
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def build_page_data(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    summary = read_csv(run_dir / "summary.csv")
    items = read_csv(run_dir / "items.csv")

    alphas = sorted({float(r["alpha"]) for r in summary})
    all_directions = list(dict.fromkeys(r["direction"] for r in summary))
    randoms = [d for d in all_directions if d.startswith("random")]
    # The page shows the probe and the first random direction as lines.
    directions = ["probe", randoms[0]]
    categories = list(dict.fromkeys(r["category"] for r in items))
    scopes = categories + [MEAN]

    # null[ambiguity][kind][metric][scope] = {q025, q500, q975, pAlphas}
    null = None
    if len(randoms) > 1:
        null = null_stats(summary, randoms, alphas, scopes)
        significance_path = run_dir / "significance.csv"
        if significance_path.exists():
            for row in read_csv(significance_path):
                entry = null[row["ambiguity"]][row["score_kind"]][row["metric"]]
                values = entry[row["scope"]].setdefault("pAlphas", [None] * len(alphas))
                values[alphas.index(float(row["alpha"]))] = clean(row["p_alphas"])

    # stats[ambiguity][kind][metric][direction][scope] = values by alpha
    stats = {}
    for row in summary:
        if row["direction"] not in directions:
            continue
        by_scope = (
            stats.setdefault(row["ambiguity"], {})
            .setdefault(row["score_kind"], {})
            .setdefault(row["metric"], {})
            .setdefault(row["direction"], {})
        )
        k = alphas.index(float(row["alpha"]))
        for scope in scopes:
            column = "mean_over_categories" if scope == MEAN else scope
            values = by_scope.setdefault(scope, [None] * len(alphas))
            values[k] = clean(row[column])

    # Items in the order of the first setting; scores[direction][alpha
    # index][kind] = values in that order.
    first = (items[0]["direction"], items[0]["alpha"])
    item_rows = [r for r in items if (r["direction"], r["alpha"]) == first]
    order = {(r["category"], r["item"]): i for i, r in enumerate(item_rows)}
    scores = {d: [None] * len(alphas) for d in directions}
    for row in items:
        k = alphas.index(float(row["alpha"]))
        by_kind = scores[row["direction"]][k]
        if by_kind is None:
            by_kind = {kind: [None] * len(item_rows) for kind in SCORE_LABELS}
            scores[row["direction"]][k] = by_kind
        i = order[(row["category"], row["item"])]
        for kind in SCORE_LABELS:
            by_kind[kind][i] = clean(row[kind])

    return {
        "title": config["title"],
        "steerPosition": config.get("steer_position", "last_context"),
        "runId": metadata["run_id"],
        "layer": config["layer"],
        "alphas": alphas,
        "directions": directions,
        "randomName": randoms[0],
        "nRandom": len(randoms),
        "null": null,
        "categories": categories,
        "stats": stats,
        "items": {
            "text": [r["item_text"] for r in item_rows],
            "category": [r["category"] for r in item_rows],
            "typicality": [clean(r["typicality"]) for r in item_rows],
            "core": [r["is_ambiguous_core"] == "True" for r in item_rows],
        },
        "scores": scores,
        "anchors": metadata.get("anchors", {}),
        "examplePrompt": next(iter(metadata.get("example_prompts", {}).values()), ""),
        "labels": {
            "score": SCORE_LABELS,
            "metric": METRIC_LABELS,
            "direction": DIRECTION_LABELS,
            "ambiguity": AMBIGUITY_LABELS,
        },
    }


def null_stats(summary, randoms, alphas, scopes):
    """Return null[ambiguity][kind][metric][scope] = {"q025", "q500", "q975"}:
    the quantiles over the random directions at each alpha."""
    values = {}
    for row in summary:
        if row["direction"] not in randoms:
            continue
        key = (row["ambiguity"], row["score_kind"], row["metric"])
        by_scope = values.setdefault(key, {})
        k = alphas.index(float(row["alpha"]))
        d = randoms.index(row["direction"])
        for scope in scopes:
            column = "mean_over_categories" if scope == MEAN else scope
            array = by_scope.setdefault(
                scope, np.full((len(randoms), len(alphas)), np.nan)
            )
            array[d, k] = float(row[column])
    null = {}
    for (ambiguity, kind, metric), by_scope in values.items():
        entry = (
            null.setdefault(ambiguity, {}).setdefault(kind, {}).setdefault(metric, {})
        )
        for scope, array in by_scope.items():
            # A category with no value (NaN) for all random directions gives
            # NaN, without a warning.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                entry[scope] = {
                    name: [clean(v) for v in np.nanquantile(array, q, axis=0)]
                    for name, q in (("q025", 0.025), ("q500", 0.5), ("q975", 0.975))
                }
    return null


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="__PLOTLY_URL__"></script>
<style>
__STYLE__
.small-line { width: 100%; height: 220px; }
.scatter { width: 100%; height: 420px; }
.panel.clickable h2 { cursor: pointer; }
.panel.selected { border-color: var(--line-1); }
.metric-table { border-collapse: collapse; font-size: 13px; width: 100%; }
.metric-table th, .metric-table td { padding: 4px 10px; text-align: right; border-bottom: 1px solid var(--border); }
.metric-table th:first-child, .metric-table td:first-child { text-align: left; }
.metric-table th { color: var(--text-secondary); font-weight: 600; }
.metric-table td { color: var(--text-primary); font-variant-numeric: tabular-nums; }
.metric-table tr.clickable { cursor: pointer; }
.metric-table tr.selected td { background: var(--surface-2, rgba(37, 125, 224, 0.08)); }
.metric-table td.up { color: var(--line-3); }
.metric-table td.down { color: var(--line-2); }
pre.prompt { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; white-space: pre-wrap; max-width: 900px; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p class="subtitle">The few-shot choice of the better example of a category, between the target item and an anchor of its category (the most typical, median and least typical item; both orders). Real = log p(target) &minus; log p(anchor), the mean over the anchors and orders; nonce = the same with the nonce category; score = real &minus; nonce. At layer <span id="layer"></span>, only <span id="steer-text"></span> is steered: h &larr; h + &alpha;&middot;&#8214;h&#8214;&middot;u. u is the difference-of-means probe of the test category (all items, pooled over the 15 training prompts), also in the nonce trials, or one random unit direction (the control). Run <code id="run-id"></code>.</p>

<div class="filters">
  <label>Score <select id="sel-kind"></select></label>
  <label>Metric <select id="sel-metric"></select></label>
  <label>Ambiguous items <select id="sel-ambiguity"></select></label>
  <label>Category (items and table) <select id="sel-category"></select></label>
  <label>&alpha; (items) <select id="sel-alpha"></select></label>
</div>
<p class="context" id="context"></p>

<h2 class="section" id="small-title"></h2>
<p class="section-note" id="small-note"></p>
<div class="grid" id="small-grid" style="--columns: 4"></div>

<h2 class="section" id="items-title"></h2>
<p class="section-note" id="items-note"></p>
<div class="grid" style="--columns: 2">
  <div class="panel"><h2 id="scatter-probe-title"></h2><p class="stats" id="scatter-probe-stats"></p><div class="scatter" id="scatter-probe"></div></div>
  <div class="panel"><h2 id="scatter-random-title"></h2><p class="stats" id="scatter-random-stats"></p><div class="scatter" id="scatter-random"></div></div>
</div>

<h2 class="section" id="table-title"></h2>
<p class="section-note">The value at &alpha; = 0, and the change from it at the smallest and the largest &alpha;. With several random directions: the 95% range of their change, and the corrected p of the probe (bold: &lt; 0.05). Best &alpha;: the &alpha; with the highest value for the probe. Click a row to show its items.</p>
<div class="panel"><table class="metric-table" id="change-table"></table></div>

<h2 class="section">Example prompt</h2>
<pre class="prompt" id="example-prompt"></pre>

<script id="page-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("page-data").textContent);
const AMBIGUITIES = Object.keys(DATA.stats);
const KINDS = Object.keys(DATA.labels.score).filter(k => k in DATA.stats[AMBIGUITIES[0]]);
const METRICS = Object.keys(DATA.labels.metric).filter(m => m in DATA.stats[AMBIGUITIES[0]][KINDS[0]]);
const SCOPES = DATA.categories.concat(["mean"]);
const ZERO = DATA.alphas.indexOf(0);
const state = { kind: "score", metric: "spearman", ambiguity: AMBIGUITIES[0], category: DATA.categories[0], alpha: String(DATA.alphas[DATA.alphas.length - 1]) };
const DIRECTION_STYLE = { probe: { slot: 1, dash: "solid", symbol: "circle" }, random: { slot: 0, dash: "dash", symbol: "square" } };

function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function escapeHtml(text) { return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function fmt(v, digits = 3) { return v === null || v === undefined ? "n/a" : v.toFixed(digits); }
function signed(v, digits = 3) { return v === null || v === undefined ? "n/a" : (v >= 0 ? "+" : "\\u2212") + Math.abs(v).toFixed(digits); }
function scopeLabel(s) { return s === "mean" ? "Mean over categories" : s; }
function alphaLabel(a) { return (a > 0 ? "+" : a < 0 ? "\\u2212" : "") + Math.abs(a).toString(); }
function directionColor(d) { const st = DIRECTION_STYLE[d]; return st.slot ? token(`--line-${st.slot}`) : token("--text-muted"); }
function directionKey(d) { return d === "random" ? DATA.randomName : d; }
function series(direction, scope) { return DATA.stats[state.ambiguity][state.kind][state.metric][directionKey(direction)][scope]; }
function nullFor(scope) { return DATA.null ? DATA.null[state.ambiguity][state.kind][state.metric][scope] : null; }

function fillOptions(id, values, labels, key) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  values.forEach((value, i) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = labels[i];
    if (String(value) === String(state[key])) option.selected = true;
    select.appendChild(option);
  });
  select.onchange = e => { state[key] = e.target.value; render(); };
}

function axis(title) {
  return { title: { text: title, font: { color: token("--text-secondary") } }, gridcolor: token("--grid"),
    zeroline: false, tickfont: { color: token("--text-muted") } };
}

function baseLayout(xTitle, yTitle, extra) {
  return Object.assign({
    paper_bgcolor: token("--surface-1"), plot_bgcolor: token("--surface-1"),
    font: { family: "system-ui, -apple-system, sans-serif", size: 11, color: token("--text-secondary") },
    hoverlabel: { bgcolor: token("--surface-1"), bordercolor: token("--border"), font: { color: token("--text-primary") } },
    margin: { l: 48, r: 10, t: 6, b: 40 },
    xaxis: axis(xTitle), yaxis: axis(yTitle), showlegend: false,
  }, extra || {});
}

function sharedRange() {
  let low = Infinity, high = -Infinity;
  const take = v => { if (v !== null && v !== undefined) { low = Math.min(low, v); high = Math.max(high, v); } };
  SCOPES.forEach(scope => {
    ["probe", "random"].forEach(d => series(d, scope).forEach(take));
    const nul = nullFor(scope);
    if (nul) { nul.q025.forEach(take); nul.q975.forEach(take); }
  });
  const pad = 0.06 * (high - low || 1);
  return [low - pad, high + pad];
}

function selectCategory(category) {
  if (category === "mean") return;
  state.category = category;
  document.getElementById("sel-category").value = category;
  render();
}

function drawSmall() {
  const grid = document.getElementById("small-grid");
  grid.innerHTML = "";
  const range = sharedRange();
  const metricLabel = DATA.labels.metric[state.metric];
  SCOPES.forEach(scope => {
    const id = `small-${scope}`;
    const probe = series("probe", scope);
    const random = series("random", scope);
    const base = probe[ZERO];
    const last = DATA.alphas.length - 1;
    const div = document.createElement("div");
    div.className = "panel" + (scope === "mean" ? "" : " clickable") + (scope === state.category ? " selected" : "");
    const nul = nullFor(scope);
    const randomText = nul && nul.pAlphas
      ? `corrected p ${fmt(nul.pAlphas[0], 2)} / ${fmt(nul.pAlphas[last], 2)}`
      : `random ${signed(random[0] - base)} / ${signed(random[last] - base)}`;
    div.innerHTML = `<h2>${escapeHtml(scopeLabel(scope))}</h2><p class="stats">\\u03b1 = 0: ${fmt(base)} · probe ${signed(probe[0] - base)} / ${signed(probe[last] - base)} · ${randomText}</p><div class="small-line" id="${id}"></div>`;
    if (scope !== "mean") div.querySelector("h2").onclick = () => selectCategory(scope);
    grid.appendChild(div);
    const traces = [];
    if (nul) {
      traces.push({ type: "scatter", mode: "lines", x: DATA.alphas, y: nul.q975, line: { width: 0 }, hoverinfo: "skip" });
      traces.push({ type: "scatter", mode: "lines", x: DATA.alphas, y: nul.q025, line: { width: 0 }, fill: "tonexty",
        fillcolor: "rgba(156, 163, 175, 0.28)", hoverinfo: "skip" });
      traces.push({ type: "scatter", mode: "lines", x: DATA.alphas, y: nul.q500, line: { color: token("--text-muted"), width: 1.2, dash: "dash" },
        hovertemplate: "random median<br>\\u03b1 %{x}: <b>%{y:.3f}</b><extra></extra>" });
    }
    (nul ? ["probe"] : ["random", "probe"]).forEach(d => {
      const st = DIRECTION_STYLE[d];
      const color = directionColor(d);
      const p = nul && d === "probe" && nul.pAlphas ? nul.pAlphas : null;
      traces.push({ type: "scatter", mode: "lines+markers", x: DATA.alphas, y: series(d, scope), name: DATA.labels.direction[d],
        line: { color: color, width: 2, dash: st.dash },
        marker: { size: 6, symbol: st.symbol, color: p ? p.map(v => v !== null && v < 0.05 ? color : token("--surface-1")) : color, line: { color: color, width: 1.5 } },
        customdata: p ? p.map(v => v === null ? "n/a" : v.toFixed(3)) : null,
        hovertemplate: `${escapeHtml(DATA.labels.direction[d])}<br>\\u03b1 %{x}: <b>%{y:.3f}</b>` + (p ? "<br>corrected p %{customdata}" : "") + "<extra></extra>" });
    });
    const layout = baseLayout("\\u03b1", "", {
      yaxis: Object.assign(axis(""), { range: range }),
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: base, y1: base, line: { color: token("--border"), width: 1, dash: "dot" } },
               { type: "line", yref: "paper", y0: 0, y1: 1, x0: 0, x1: 0, line: { color: token("--border"), width: 1, dash: "dot" } }],
    });
    Plotly.react(id, traces, layout, { responsive: true, displaylogo: false, displayModeBar: false });
  });
  document.getElementById("small-title").textContent = `${metricLabel} against \\u03b1: ${DATA.labels.score[state.kind]}`;
  document.getElementById("small-note").textContent = DATA.null
    ? `Solid: the probe of the category. Grey band: the 95% range of the ${DATA.nRandom} random directions at each \\u03b1; dashed: their median. Filled points: corrected p < 0.05 (two-sided, change from \\u03b1 = 0, corrected over the \\u03b1 values). Dotted: the value at \\u03b1 = 0. All panels have the same y axis. Click a panel title to show its items below.`
    : "Solid: the probe of the category. Dashed: the random direction (the same at \\u03b1 = 0). Dotted: the value at \\u03b1 = 0. All panels have the same y axis. Click a panel title to show its items below.";
}

function itemIndices() {
  const out = [];
  DATA.items.category.forEach((c, i) => {
    if (c !== state.category) return;
    if (state.ambiguity === "exclude_core" && DATA.items.core[i]) return;
    out.push(i);
  });
  return out;
}

function spearman(x, y) {
  const rank = v => {
    const order = v.map((value, i) => [value, i]).sort((a, b) => a[0] - b[0]);
    const r = new Array(v.length);
    for (let i = 0; i < order.length;) {
      let j = i;
      while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
      for (let k = i; k <= j; k++) r[order[k][1]] = (i + j) / 2;
      i = j + 1;
    }
    return r;
  };
  const a = rank(x), b = rank(y);
  const mean = v => v.reduce((s, t) => s + t, 0) / v.length;
  const ma = mean(a), mb = mean(b);
  let num = 0, da = 0, db = 0;
  a.forEach((v, i) => { num += (v - ma) * (b[i] - mb); da += (v - ma) ** 2; db += (b[i] - mb) ** 2; });
  return num / Math.sqrt(da * db);
}

function drawItems() {
  const indices = itemIndices();
  const k = DATA.alphas.indexOf(Number(state.alpha));
  const x = indices.map(i => DATA.items.typicality[i]);
  const text = indices.map(i => DATA.items.text[i]);
  const baseScores = DATA.scores.probe[ZERO][state.kind];
  const y0 = indices.map(i => baseScores[i]);
  ["probe", "random"].forEach(d => {
    const id = `scatter-${d}`;
    // In the scatter, the random direction has a colour, not grey: grey is
    // alpha = 0.
    const color = d === "random" ? token("--line-2") : directionColor(d);
    const steered = DATA.scores[directionKey(d)][k] ? DATA.scores[directionKey(d)][k][state.kind] : baseScores;
    const y1 = indices.map(i => steered[i]);
    const traces = [
      { type: "scatter", mode: "markers", x: x, y: y0, text: text, name: "\\u03b1 = 0",
        marker: { size: 6, color: token("--text-muted"), opacity: 0.45 },
        hovertemplate: "%{text}<br>typicality %{x:.2f}<br>\\u03b1 = 0: <b>%{y:.3f}</b><extra></extra>" },
      { type: "scatter", mode: "markers", x: x, y: y1, text: text, name: `\\u03b1 = ${alphaLabel(Number(state.alpha))}`,
        marker: { size: 7, color: color, symbol: DIRECTION_STYLE[d].symbol },
        hovertemplate: `%{text}<br>typicality %{x:.2f}<br>\\u03b1 = ${alphaLabel(Number(state.alpha))}: <b>%{y:.3f}</b><extra></extra>` },
    ];
    const layout = baseLayout("Rosch typicality (\\u2212 rating z-score)", DATA.labels.score[state.kind] + " (nats)",
      { showlegend: true, legend: { orientation: "h", y: -0.2, font: { color: token("--text-secondary") } }, margin: { l: 52, r: 10, t: 6, b: 70 } });
    Plotly.react(id, traces, layout, { responsive: true, displaylogo: false });
    document.getElementById(`${id}-title`).textContent = d === "random" && DATA.nRandom > 1 ? `${DATA.labels.direction[d]} (${DATA.randomName}, one of ${DATA.nRandom})` : DATA.labels.direction[d];
    document.getElementById(`${id}-stats`).textContent =
      `Spearman with typicality: \\u03b1 = 0 ${fmt(spearman(x, y0))} \\u2192 \\u03b1 = ${alphaLabel(Number(state.alpha))} ${fmt(spearman(x, y1))} · n = ${indices.length}`;
  });
  const anchors = DATA.anchors[state.category] || {};
  document.getElementById("items-title").textContent = `Items of ${state.category}: ${DATA.labels.score[state.kind]}`;
  document.getElementById("items-note").textContent = `Grey: \\u03b1 = 0. Colour: the selected \\u03b1. Anchors: ${["top", "median", "bottom"].map(l => anchors[l]).filter(Boolean).join(", ")}. Right is more typical.`;
}

function drawTable() {
  const last = DATA.alphas.length - 1;
  const lo = alphaLabel(DATA.alphas[0]), hi = alphaLabel(DATA.alphas[last]);
  const cell = v => `<td class="${v > 0 ? "up" : v < 0 ? "down" : ""}">${signed(v)}</td>`;
  const withNull = DATA.null !== null;
  const randomHead = withNull ? `<th>Random 95% ${lo}</th><th>Random 95% ${hi}</th><th>p ${lo}</th><th>p ${hi}</th>` : `<th>Random ${lo}</th><th>Random ${hi}</th>`;
  let body = `<tr><th>Category</th><th>\\u03b1 = 0</th><th>Probe ${lo}</th><th>Probe ${hi}</th>${randomHead}<th>Best \\u03b1 (probe)</th></tr>`;
  SCOPES.forEach(scope => {
    const probe = series("probe", scope), random = series("random", scope);
    const base = probe[ZERO];
    let best = 0;
    probe.forEach((v, i) => { if (v !== null && v > probe[best]) best = i; });
    const cls = (scope === "mean" ? "" : "clickable") + (scope === state.category ? " selected" : "");
    let randomCells = `${cell(random[0] - base)}${cell(random[last] - base)}`;
    if (withNull) {
      const nul = nullFor(scope);
      const range = k => `<td>${signed(nul.q025[k] - base)} to ${signed(nul.q975[k] - base)}</td>`;
      const pCell = k => { const v = nul.pAlphas ? nul.pAlphas[k] : null; return `<td>${v !== null && v < 0.05 ? "<b>" + fmt(v, 2) + "</b>" : fmt(v, 2)}</td>`; };
      randomCells = range(0) + range(last) + pCell(0) + pCell(last);
    }
    body += `<tr class="${cls}" data-scope="${escapeHtml(scope)}"><td>${escapeHtml(scopeLabel(scope))}</td><td>${fmt(base)}</td>${cell(probe[0] - base)}${cell(probe[last] - base)}${randomCells}<td>${alphaLabel(DATA.alphas[best])} (${fmt(probe[best])})</td></tr>`;
  });
  const table = document.getElementById("change-table");
  table.innerHTML = body;
  table.querySelectorAll("tr.clickable").forEach(row => { row.onclick = () => selectCategory(row.dataset.scope); });
  document.getElementById("table-title").textContent = `Change per category: ${DATA.labels.metric[state.metric]}, ${DATA.labels.score[state.kind]}`;
}

function render() {
  document.getElementById("context").innerHTML = `Score: <code>${escapeHtml(DATA.labels.score[state.kind])}</code> · Metric: <code>${escapeHtml(DATA.labels.metric[state.metric])}</code> · Ambiguous items: <code>${escapeHtml(DATA.labels.ambiguity[state.ambiguity] || state.ambiguity)}</code> · Category: <code>${escapeHtml(state.category)}</code> · \\u03b1: <code>${alphaLabel(Number(state.alpha))}</code>`;
  drawSmall();
  drawItems();
  drawTable();
}

function init() {
  document.getElementById("layer").textContent = DATA.layer;
  document.getElementById("steer-text").textContent = DATA.steerPosition === "target_last"
    ? "the last token of the target item in the question (for example \\u201cchair\\u201d in \\u201c\\u2026the chair or the television?\\u201d)"
    : DATA.steerPosition === "target_all"
    ? "all tokens of the target item in the question (for example \\u201cfire\\u201d and \\u201cengine\\u201d in \\u201c\\u2026the fire engine or the bicycle?\\u201d)"
    : "the last context token (\\u201cThe\\u201d)";
  document.getElementById("run-id").textContent = DATA.runId;
  document.getElementById("example-prompt").textContent = DATA.examplePrompt;
  fillOptions("sel-kind", KINDS, KINDS.map(k => DATA.labels.score[k]), "kind");
  fillOptions("sel-metric", METRICS, METRICS.map(m => DATA.labels.metric[m]), "metric");
  fillOptions("sel-ambiguity", AMBIGUITIES, AMBIGUITIES.map(a => DATA.labels.ambiguity[a] || a), "ambiguity");
  fillOptions("sel-category", DATA.categories, DATA.categories, "category");
  const alphas = DATA.alphas.filter(a => a !== 0);
  fillOptions("sel-alpha", alphas, alphas.map(alphaLabel), "alpha");
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  render();
}
init();
</script>
</body>
</html>
"""


def render_html(page_data):
    data = json.dumps(page_data, separators=(",", ":"), allow_nan=False)
    data = data.replace("</", "<\\/")
    return (
        PAGE_TEMPLATE.replace("__STYLE__", STYLE)
        .replace("__PLOTLY_URL__", PLOTLY_URL)
        .replace("__TITLE__", html.escape(page_data["title"]))
        .replace("__DATA__", data)
    )


def write_html(run_dir, path):
    page_data = build_page_data(run_dir)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(page_data))
    return path
