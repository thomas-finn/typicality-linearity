"""Write the HTML page for the few-shot typicality choice experiment.

Selectors: score (real − nonce, real, nonce), ambiguous items, metric.

- Top: the metric in each category for the three scores (one dot per score
  and category; the selected score is larger), with the mean over the
  categories in the legend.
- Below: one scatter plot per category: Rosch typicality (−rating z-score)
  against the selected score of each item. The anchors of the category are
  marked with a ring.
"""

import html
import json
import math

from typicality_linearity.global_probe_plot import PLOTLY_URL, STYLE


def clean(value):
    """Round a number for the page; NaN becomes None (null in JSON)."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, 4)


def build_page_data(
    title, items, results, categories, anchors, example_prompts, labels, nonce_category
):
    points = {
        "item": [r["item_text"] for r in items],
        "category": [r["category"] for r in items],
        "typicality": [clean(r["typicality"]) for r in items],
        "core": [r["is_ambiguous_core"] == "True" for r in items],
        "extended": [r["is_ambiguous_extended"] == "True" for r in items],
        "nAnchors": [r["n_anchors"] for r in items],
    }
    for kind in ("score", "real", "nonce"):
        points[kind] = [clean(r[kind]) for r in items]
    cleaned = {
        a: {
            k: {
                m: {c: clean(v) for c, v in values.items()}
                for m, values in by_m.items()
            }
            for k, by_m in by_k.items()
        }
        for a, by_k in results.items()
    }
    return {
        "title": title,
        "points": points,
        "results": cleaned,
        "categories": categories,
        "anchors": anchors,
        "examplePrompts": example_prompts,
        "labels": labels,
        "nonce": nonce_category,
    }


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="__PLOTLY_URL__"></script>
<style>
__STYLE__
.example { white-space: pre-wrap; font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: var(--text-secondary); background: var(--surface-1); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
.summary-plot { width: 100%; height: 420px; }
.small { width: 100%; height: 300px; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p class="subtitle">Three solved examples from other categories, then "Of the TARGET and the ANCHOR, the better example of CATEGORY is the". Real score: log p(target) − log p(anchor), the mean over both orders and three anchors (the most typical, median and least typical item of the category). Nonce score: the same with "<span id="nonce"></span>" as the category. Score: real − nonce.</p>

<div class="filters">
  <label>Score <select id="sel-score"></select></label>
  <label>Ambiguous items <select id="sel-ambiguity"></select></label>
  <label>Metric <select id="sel-metric"></select></label>
  <label>Example prompt <select id="sel-example"></select></label>
</div>
<p class="context" id="context"></p>
<div class="example" id="example"></div>

<div class="panel"><h2>Metric in each category</h2><p class="stats" id="summary-stats"></p><div class="summary-plot" id="summary"></div></div>
<div class="grid" id="grid" style="--columns: 5"></div>
<p class="note" id="note"></p>

<script id="page-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("page-data").textContent);
const P = DATA.points;
const KINDS = ["score", "real", "nonce"];
const AMBIGUITIES = Object.keys(DATA.results);
const METRICS = Object.keys(DATA.results[AMBIGUITIES[0]].score);
const state = { score: "score", ambiguity: AMBIGUITIES[0], metric: METRICS[0], example: Object.keys(DATA.examplePrompts)[0] };
const NOTE = "Typicality is −(rating z-score): higher is more typical. Each point is one Rosch item; a ring marks the anchors of the category (an anchor is compared with the other two anchors only). The metric is computed in each category; the top panel gives it for the three scores, and the legend gives the mean over the categories. With 'exclude core', the ambiguous core items are not shown and not in the metrics; the anchors do not change.";

function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function escapeHtml(text) { return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function fmt(v) { return v === null || v === undefined ? "n/a" : v.toFixed(2); }

function fillOptions(id, values, labels, key) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  values.forEach((value, i) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = labels[i];
    if (value === state[key]) option.selected = true;
    select.appendChild(option);
  });
  select.onchange = e => { state[key] = e.target.value; render(); };
}

function baseLayout() {
  return {
    paper_bgcolor: token("--surface-1"), plot_bgcolor: token("--surface-1"),
    font: { family: "system-ui, -apple-system, sans-serif", size: 11, color: token("--text-secondary") },
    hoverlabel: { bgcolor: token("--surface-1"), bordercolor: token("--border"), font: { color: token("--text-primary") } },
  };
}

function kept(i) {
  if (state.ambiguity === "exclude_core") return !P.core[i];
  if (state.ambiguity === "exclude_extended") return !P.extended[i];
  return true;
}

function meanOf(values) {
  const list = values.filter(v => v !== null);
  return list.length ? list.reduce((a, b) => a + b, 0) / list.length : null;
}

function drawSummary() {
  const byKind = DATA.results[state.ambiguity];
  const cats = DATA.categories;
  const traces = KINDS.map((kind, k) => {
    const values = cats.map(c => byKind[kind][state.metric][c]);
    const strong = kind === state.score;
    return {
      type: "scatter", mode: "markers", y: cats, x: values,
      name: `${DATA.labels.score[kind]} (mean ${fmt(meanOf(values))})`,
      marker: { size: strong ? 13 : 9, color: token(`--line-${k + 1}`), symbol: ["circle", "square", "diamond"][k],
        line: { color: token("--surface-1"), width: 2 } },
      hovertemplate: `${escapeHtml(DATA.labels.score[kind])}<br>%{y}: <b>%{x:.3f}</b><extra></extra>`,
    };
  });
  const layout = Object.assign(baseLayout(), {
    margin: { l: 90, r: 16, t: 8, b: 70 },
    showlegend: true,
    legend: { orientation: "h", y: -0.18, font: { color: token("--text-secondary") } },
    xaxis: { title: { text: DATA.labels.metric[state.metric] + " with Rosch typicality", font: { color: token("--text-secondary") } },
      gridcolor: token("--grid"), zeroline: false, tickfont: { color: token("--text-muted") } },
    yaxis: { autorange: "reversed", gridcolor: token("--grid"), tickfont: { color: token("--text-muted") } },
    shapes: [{ type: "line", yref: "paper", x0: 0, x1: 0, y0: 0, y1: 1, line: { color: token("--border"), width: 1, dash: "dot" } }],
  });
  document.getElementById("summary-stats").textContent = "One dot per score and category; the selected score is larger.";
  Plotly.react("summary", traces, layout, { responsive: true, displaylogo: false });
}

function buildPanels() {
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  DATA.categories.forEach(c => {
    const panel = document.createElement("div");
    panel.className = "panel";
    const a = DATA.anchors[c];
    panel.innerHTML = `<h2>${escapeHtml(c)}</h2><p class="formula">anchors: ${escapeHtml(a.top)} / ${escapeHtml(a.median)} / ${escapeHtml(a.bottom)}</p>` +
      `<p class="stats" id="stats-${c}"></p><div class="small" id="plot-${c.replace(/\\s/g, "-")}"></div>`;
    grid.appendChild(panel);
  });
}

function drawPanels() {
  DATA.categories.forEach(c => {
    const anchors = Object.values(DATA.anchors[c]);
    const x = [], y = [], hover = [], ring = [];
    P.item.forEach((item, i) => {
      if (P.category[i] !== c || !kept(i) || P[state.score][i] === null) return;
      x.push(P.typicality[i]); y.push(P[state.score][i]);
      ring.push(anchors.includes(item));
      hover.push(`<b>${escapeHtml(item)}</b>${anchors.includes(item) ? " (anchor)" : ""}<br>typicality ${fmt(P.typicality[i])}<br>` +
        KINDS.map(k => `${DATA.labels.score[k]} ${fmt(P[k][i])}`).join("<br>"));
    });
    const trace = {
      type: "scatter", mode: "markers", x: x, y: y, text: hover, hoverinfo: "text",
      marker: { size: ring.map(r => r ? 11 : 7), color: token("--series-1"), opacity: 0.8,
        line: { color: ring.map(r => r ? token("--text-primary") : token("--surface-1")), width: ring.map(r => r ? 2 : 1) } },
      showlegend: false,
    };
    const layout = Object.assign(baseLayout(), {
      margin: { l: 48, r: 8, t: 4, b: 40 },
      xaxis: { title: { text: "typicality", font: { color: token("--text-secondary") } }, gridcolor: token("--grid"), zeroline: false, tickfont: { color: token("--text-muted") } },
      yaxis: { gridcolor: token("--grid"), zerolinecolor: token("--border"), tickfont: { color: token("--text-muted") } },
    });
    const value = DATA.results[state.ambiguity][state.score][state.metric][c];
    document.getElementById(`stats-${c}`).textContent = `${DATA.labels.metric[state.metric]} ${fmt(value)} · ${x.length} items`;
    Plotly.react(`plot-${c.replace(/\\s/g, "-")}`, [trace], layout, { responsive: true, displaylogo: false });
  });
}

function render() {
  const n = P.item.filter((_, i) => kept(i)).length;
  document.getElementById("context").textContent =
    `${n} items in ${DATA.categories.length} categories (${DATA.labels.ambiguity[state.ambiguity] || state.ambiguity}) · vertical axis: ${DATA.labels.score[state.score]}`;
  document.getElementById("example").textContent = DATA.examplePrompts[state.example] + " …";
  document.getElementById("note").textContent = NOTE;
  drawSummary();
  drawPanels();
}

function init() {
  document.getElementById("nonce").textContent = DATA.nonce;
  fillOptions("sel-score", KINDS, KINDS.map(k => DATA.labels.score[k]), "score");
  fillOptions("sel-ambiguity", AMBIGUITIES, AMBIGUITIES.map(a => DATA.labels.ambiguity[a] || a), "ambiguity");
  fillOptions("sel-metric", METRICS, METRICS.map(m => DATA.labels.metric[m] || m), "metric");
  const examples = Object.keys(DATA.examplePrompts);
  fillOptions("sel-example", examples, examples, "example");
  buildPanels();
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


def write_html(path, **page_arguments):
    page_data = build_page_data(**page_arguments)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(page_data))
    return path
