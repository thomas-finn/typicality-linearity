"""Write the HTML page of the grading steering experiment.

Selectors: direction scope (own category or general), activation type,
category (or all), items (all or without the core ambiguous items),
typicality third, value (absolute or change from alpha 0), and alpha for the
distribution plot and the item table.

Plots, for the selected items (mean over items):
- log-prob of each score against alpha
- score distribution (normalised over the scores) at alpha 0 and at the
  selected alpha
- expected score against alpha, for the selected direction and the random
  directions
- expected score by typicality third
- score mass (total probability of the scores) against alpha
- expected score at alpha 0 against human typicality, one point per item
Then a table of the items at the selected alpha and the direction cosines.
"""

import html
import json

from typicality_linearity.global_pca_experiment import ACTIVATION_LABELS
from typicality_linearity.global_pca_plot import PLOTLY_URL
from typicality_linearity.pole_steering import CATEGORY, GENERAL
from typicality_linearity.pole_steering_plot import COMMON_JS, PAGE_STYLE

N_DECIMALS = 3

SCOPE_LABELS = {
    CATEGORY: "Own category direction",
    GENERAL: "General direction (all categories and prompts)",
}

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="__PLOTLY_URL__"></script>
__STYLE__
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p>Run <code>__RUN_ID__</code>. Prompt <code>__TEMPLATE__</code>. At layer __LAYER__, the
unit direction × α × (norm of the residual stream at the last item token) is added at the last
item token. At BLANK we read the log-prob of each score (log-softmax over the full vocabulary).
Expected score: the mean score with the probabilities normalised over the scores only. If the
direction is causal for typicality, a positive α moves the expected score to the typical end of the scale
(for a prompt with 1 = typical, the expected score goes down).</p>
<dl id="info"></dl>
<div class="controls">
  <label>Direction <select id="scope"></select></label>
  <label>Activation type <select id="type"></select></label>
  <label>Category <select id="category"></select></label>
  <label>Items <select id="items"></select></label>
  <label>Typicality third <select id="third"></select></label>
  <label>Value <select id="value"></select></label>
  <label>α for distribution and table <select id="alpha"></select></label>
</div>
<div class="grid">
  <div class="card"><h2>Log-prob of each score</h2><p id="n-scores"></p><div id="plot-scores" class="plot"></div></div>
  <div class="card"><h2>Score distribution</h2>
    <p>Mean probability of each score, normalised over the scores, at α = 0 and the selected α.</p>
    <div id="plot-dist" class="plot"></div></div>
  <div class="card"><h2>Expected score: selected direction against random directions</h2>
    <p>Grey: random unit directions with the same α.</p>
    <div id="plot-expected" class="plot"></div></div>
  <div class="card"><h2>Expected score by typicality third</h2>
    <p>Thirds in each category, by human rating (least to most typical).</p>
    <div id="plot-third" class="plot"></div></div>
  <div class="card"><h2>Score mass</h2>
    <p>Total probability of the scores (not normalised). A low mass shows that the model does not
    give a score as the next token.</p>
    <div id="plot-mass" class="plot"></div></div>
  <div class="card"><h2>Expected score at α = 0 against typicality</h2>
    <p id="rho"></p><div id="plot-scatter" class="plot"></div></div>
</div>
<section class="card">
  <h2>Items at the selected α</h2>
  <p>Expected score and score mass for each selected item. Click a column header to sort.</p>
  <div class="table-wrap"><table id="table"></table></div>
</section>
<section class="card">
  <h2>Direction cosines</h2>
  <p>Cosine between the unit directions (same activation type: own category against general; same
  scope: between activation types). Per-category values are for the selected category, or the mean
  over the categories.</p>
  <div class="table-wrap"><table id="cosines"></table></div>
</section>
</main>
<script id="page-data" type="application/json">__DATA__</script>
<script>
__COMMON_JS__
const nScores = D.scores.length;
fill("scope", Object.entries(D.scope_labels));
fill("type", D.types.map(t => [t, D.type_labels[t]]));
fill("category", [["all", "All categories"], ...D.categories.map(c => [c, c])]);
fill("items", [["all", "All items"], ["no_core", "Without core ambiguous items"]], "all");
fill("third", [["all", "All"], ["2", "Most typical"], ["1", "Middle"], ["0", "Least typical"]]);
fill("value", [["change", "Change from α = 0"], ["absolute", "Absolute"]]);
fill("alpha", D.constants.map((c, i) => [i, String(c)]), D.constants.length - 1);

function selectedItems(thirdOverride) {
  const category = el("category").value, items = el("items").value;
  const third = thirdOverride !== undefined ? thirdOverride : el("third").value;
  const rows = [];
  D.items.forEach((item, i) => {
    if (category !== "all" && item.category !== category) return;
    if (items === "no_core" && item.core) return;
    if (third !== "all" && String(item.third) !== third) return;
    rows.push(i);
  });
  return rows;
}

function logProb(direction, ci, i, s) { return D.values[direction][ci][i * nScores + s]; }

// Probabilities of the scores, normalised over the scores.
function dist(direction, ci, i) {
  const lp = D.scores.map((_, s) => logProb(direction, ci, i, s));
  const top = Math.max(...lp);
  const w = lp.map(v => Math.exp(v - top));
  const sum = w.reduce((a, b) => a + b, 0);
  return w.map(v => v / sum);
}
function expected(direction, ci, i) {
  return dist(direction, ci, i).reduce((a, p, s) => a + p * D.scores[s], 0);
}
function mass(direction, ci, i) {
  let m = 0; for (let s = 0; s < nScores; s++) m += Math.exp(logProb(direction, ci, i, s));
  return m;
}

function shown(f) {
  // Subtract the alpha 0 value when "change" is selected.
  if (el("value").value !== "change") return f;
  return (ci, i) => f(ci, i) - f(D.zero_index, i);
}
function isChange() { return el("value").value === "change"; }

function direction() {
  return el("scope").value + "/" + el("type").value;
}

function withRandoms(rows, f, dir) {
  const traces = D.randoms.map((d, k) => line("random " + k, meanCurve(rows, f(d)), css("--random"),
    {line: {color: css("--random"), width: 2, dash: "dot"}}));
  traces.push(line(D.type_labels[el("type").value], meanCurve(rows, f(dir)), css("--s1")));
  return traces;
}

// Spearman correlation (average ranks for ties).
function ranks(v) {
  const order = v.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]);
  const r = new Array(v.length);
  for (let a = 0; a < order.length;) {
    let b = a; while (b + 1 < order.length && order[b + 1][0] === order[a][0]) b++;
    for (let k = a; k <= b; k++) r[order[k][1]] = (a + b) / 2;
    a = b + 1;
  }
  return r;
}
function spearman(x, y) {
  if (x.length < 3) return NaN;
  const rx = ranks(x), ry = ranks(y), n = x.length;
  const mx = rx.reduce((a, b) => a + b, 0) / n, my = ry.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (rx[i] - mx) * (ry[i] - my); sxx += (rx[i] - mx) ** 2; syy += (ry[i] - my) ** 2;
  }
  return sxy / Math.sqrt(sxx * syy);
}

function draw() {
  const dir = direction();
  const rows = selectedItems();
  const ci = Number(el("alpha").value);

  const yTitle = isChange() ? "Δ log-prob from α = 0" : "log-prob";
  const score = s => shown((c, i) => logProb(dir, c, i, s));
  const scoreTraces = D.scores.map((v, s) => line(String(v), meanCurve(rows, score(s)), css(SERIES[s % SERIES.length])));
  el("n-scores").textContent = rows.length + " items. " + D.dir_notes[el("scope").value];
  Plotly.react("plot-scores", scoreTraces, layout(yTitle), CONFIG);

  const meanDist = c => D.scores.map((_, s) => {
    if (!rows.length) return null;
    let m = 0; for (const i of rows) m += dist(dir, c, i)[s]; return m / rows.length;
  });
  const bar = (name, y, color) => ({x: D.scores.map(String), y: y, name: name, type: "bar",
    marker: {color: color}, hovertemplate: name + ": %{y:.3f}<extra></extra>"});
  const distLayout = layout("probability");
  distLayout.xaxis = Object.assign({}, distLayout.xaxis, {title: "score", type: "category"});
  distLayout.barmode = "group";
  Plotly.react("plot-dist", [bar("α = 0", meanDist(D.zero_index), css("--t0")),
                             bar("α = " + D.constants[ci], meanDist(ci), css("--s1"))], distLayout, CONFIG);

  const expF = d => shown((c, i) => expected(d, c, i));
  const expTitle = isChange() ? "Δ expected score from α = 0" : "expected score";
  Plotly.react("plot-expected", withRandoms(rows, expF, dir), layout(expTitle), CONFIG);

  const thirdNames = ["least typical", "middle", "most typical"];
  const thirdTraces = [0, 1, 2].map(t => {
    const tr = selectedItems(String(t));
    return line(thirdNames[t] + " (" + tr.length + ")", meanCurve(tr, expF(dir)), css("--t" + t));
  });
  Plotly.react("plot-third", thirdTraces, layout(expTitle), CONFIG);

  const massF = d => (c, i) => mass(d, c, i);
  Plotly.react("plot-mass", withRandoms(rows, massF, dir), layout("score mass"), CONFIG);

  const xs = rows.map(i => D.items[i].typicality);
  const ys = rows.map(i => expected(dir, D.zero_index, i));
  el("rho").textContent = "Spearman ρ = " + spearman(xs, ys).toFixed(3) + " (" + rows.length +
    " items). α = 0 is the same for all directions.";
  const scatterLayout = layout("expected score at α = 0");
  scatterLayout.xaxis = Object.assign({}, scatterLayout.xaxis, {title: "typicality (−rating z-score)"});
  scatterLayout.hovermode = "closest";
  Plotly.react("plot-scatter", [{x: xs, y: ys, type: "scatter", mode: "markers",
    text: rows.map(i => D.items[i].item + " (" + D.items[i].category + ")"),
    marker: {size: 6, color: css("--s1"), opacity: 0.7},
    hovertemplate: "%{text}<br>typicality %{x:.2f}<br>expected %{y:.2f}<extra></extra>"}],
    scatterLayout, CONFIG);

  drawTable(dir, rows, ci);
  drawCosines();
}

let sortKey = "typicality", sortDesc = true;
function drawTable(dir, rows, ci) {
  const cols = [["item", "Item"], ["category", "Category"], ["typicality", "Typicality"],
                ["third", "Third"], ["core", "Core amb."], ["token", "Steered token"],
                ["e0", "Expected α=0"], ["e", "Expected α=" + D.constants[ci]], ["change", "Change"],
                ["m0", "Mass α=0"], ["m", "Mass α=" + D.constants[ci]]];
  const data = rows.map(i => {
    const it = D.items[i];
    const e0 = expected(dir, D.zero_index, i), e = expected(dir, ci, i);
    return {item: it.item, category: it.category, typicality: it.typicality, third: it.third,
            core: it.core ? "yes" : "", token: JSON.stringify(it.token), e0: e0, e: e, change: e - e0,
            m0: mass(dir, D.zero_index, i), m: mass(dir, ci, i)};
  });
  data.sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    const c = typeof x === "number" ? x - y : String(x).localeCompare(String(y));
    return sortDesc ? -c : c;
  });
  const table = el("table");
  table.innerHTML = "";
  const head = table.insertRow();
  for (const [k, label] of cols) {
    const th = document.createElement("th");
    th.textContent = label + (k === sortKey ? (sortDesc ? " ↓" : " ↑") : "");
    th.onclick = () => { sortDesc = sortKey === k ? !sortDesc : true; sortKey = k; draw(); };
    head.appendChild(th);
  }
  for (const d of data) {
    const tr = table.insertRow();
    for (const [k] of cols) {
      const td = tr.insertCell();
      const v = d[k];
      td.textContent = typeof v === "number" && k !== "third" ? v.toFixed(3) : v;
      if (typeof v !== "number") td.className = "left";
    }
  }
}

draw();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
</script>
</body>
</html>
"""


def build_plot_data(config, items, rows, cosines, run_id):
    """Return the page data (a JSON-serialisable dict)."""
    labels = [str(s) for s in config["scores"]]
    constants = [float(c) for c in config["steering_constants"]]
    item_index = {(item["item"], item["category"]): i for i, item in enumerate(items)}
    constant_index = {c: i for i, c in enumerate(constants)}
    directions = list(dict.fromkeys(row["direction"] for row in rows))
    n_values = len(items) * len(labels)
    values = {d: [[None] * n_values for _ in constants] for d in directions}
    for row in rows:
        i = item_index[(row["item"], row["category"])]
        ci = constant_index[float(row["constant"])]
        flat = values[row["direction"]][ci]
        for s, label in enumerate(labels):
            flat[i * len(labels) + s] = round(row[f"logprob_{label}"], N_DECIMALS)
    categories = list(dict.fromkeys(item["category"] for item in items))
    randoms = [d for d in directions if d.startswith("random/")]
    info = [
        ("Model", config["model"]),
        ("Layer", str(config["layer"])),
        ("Scores", ", ".join(labels)),
        (
            "Directions",
            (
                f"difference of means, top - bottom 1/{config['n_groups']}, "
                f"{config['position']} token of {len(config['prompt_columns'])} "
                f"training prompts, items removed: {config['direction_ambiguity']}"
            ),
        ),
        ("Random controls", str(len(randoms))),
        ("Items", str(len(items))),
    ]
    return {
        "scores": list(config["scores"]),
        "constants": constants,
        "zero_index": constant_index[0.0],
        "types": list(config["activation_types"]),
        "type_labels": {t: ACTIVATION_LABELS[t] for t in config["activation_types"]},
        "scope_labels": SCOPE_LABELS,
        "dir_notes": {
            CATEGORY: "Each item is steered with the direction of its own category.",
            GENERAL: "All items are steered with the same direction.",
        },
        "categories": categories,
        "randoms": randoms,
        "items": [
            {
                "item": item["item"],
                "category": item["category"],
                "typicality": round(item["typicality"], N_DECIMALS),
                "third": item["third"],
                "core": item["is_ambiguous_core"],
                "token": item["item_token"],
            }
            for item in items
        ],
        "values": values,
        "cosines": {
            (a + "|" + b if a < b else b + "|" + a): round(c, N_DECIMALS)
            for a, b, c in cosines
        },
        "info": info,
        "run_id": run_id,
    }


def render_html(config, data):
    page = TEMPLATE
    page = page.replace("__STYLE__", PAGE_STYLE)
    page = page.replace("__COMMON_JS__", COMMON_JS)
    page = page.replace("__PLOTLY_URL__", PLOTLY_URL)
    page = page.replace("__TITLE__", html.escape(config["title"]))
    page = page.replace("__RUN_ID__", html.escape(data["run_id"]))
    page = page.replace("__TEMPLATE__", html.escape(config["template"]))
    page = page.replace("__LAYER__", str(config["layer"]))
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return page.replace("__DATA__", text)


def write_html(config, items, rows, cosines, run_id, path):
    data = build_plot_data(config, items, rows, cosines, run_id)
    with open(path, "w") as f:
        f.write(render_html(config, data))
