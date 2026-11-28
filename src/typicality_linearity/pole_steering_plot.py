"""Write the HTML page of the pole steering experiment.

Selectors: direction scope (own category or general), activation type,
category (or all), items (all or without the core ambiguous items),
typicality third, value (log-prob or change from alpha 0), and alpha for the
item table.

Plots, for the selected items (mean over items):
- log-prob of each positive pole word against alpha
- log-prob of each negative pole word against alpha (same y range)
- pole gap (mean positive - mean negative log-prob) against alpha, for the
  selected direction and the random directions
- pole gap by typicality third
Then a table of the items at the selected alpha and the direction cosines.
"""

import html
import json

from typicality_linearity.global_pca_experiment import ACTIVATION_LABELS
from typicality_linearity.global_pca_plot import PLOTLY_URL
from typicality_linearity.pole_steering import CATEGORY, GENERAL

N_DECIMALS = 3

SCOPE_LABELS = {
    CATEGORY: "Own category direction",
    GENERAL: "General direction (all categories and prompts)",
}

PAGE_STYLE = r"""<style>
  :root {
    color-scheme: light;
    --surface: #fcfcfb; --page: #f9f9f7; --text: #0b0b0b; --muted: #52514e;
    --axis: #898781; --grid: #e1e0d9; --base: #c3c2b7;
    --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
    --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
    --random: #b5b4ae; --t0: #86b6ef; --t1: #2a78d6; --t2: #104281;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      color-scheme: dark;
      --surface: #1a1a19; --page: #0d0d0d; --text: #f0efec; --muted: #c3c2b7;
      --axis: #898781; --grid: #2c2c2a; --base: #383835;
      --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
      --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
      --random: #5f5e59; --t0: #184f95; --t1: #3987e5; --t2: #9ec5f4;
    }
  }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 16px;
         color: var(--text); background: var(--page); }
  main { max-width: 1200px; margin: 0 auto; }
  h1 { font-size: 1.4rem; margin: 0 0 4px; }
  h2 { font-size: 1.05rem; margin: 0 0 2px; }
  p, li { line-height: 1.45; color: var(--muted); }
  code { font-family: ui-monospace, monospace; }
  .controls { position: sticky; top: 0; z-index: 2; background: var(--page);
              display: flex; gap: 14px; align-items: center; flex-wrap: wrap;
              padding: 10px 0; border-bottom: 1px solid var(--grid); margin: 12px 0; }
  .controls label { font-size: 0.9rem; color: var(--muted); }
  select { font: inherit; padding: 2px 4px; color: var(--text); background: var(--surface); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 800px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--grid); border-radius: 8px; padding: 12px; }
  .card p { margin: 0 0 6px; font-size: 0.88rem; }
  .plot { width: 100%; height: 380px; }
  .table-wrap { overflow: auto; max-height: 520px; }
  table { border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }
  th, td { padding: 4px 8px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
  th { position: sticky; top: 0; background: var(--surface); cursor: pointer; }
  th:first-child, td:first-child, td.left { text-align: left; }
  dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; font-size: 0.9rem; }
  dt { color: var(--muted); } dd { margin: 0; }
  section { margin-top: 16px; }
</style>
"""

# Page data D, selectors, info list, plot helpers and the cosine table,
# shared with the grading steering page. Needs D.constants, D.info, D.types,
# D.type_labels, D.categories, D.cosines and the elements "info" and "cosines".
COMMON_JS = r"""const D = JSON.parse(document.getElementById("page-data").textContent);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
const el = id => document.getElementById(id);

function fill(id, options, value) {
  const select = el(id);
  for (const [v, label] of options) {
    const o = document.createElement("option"); o.value = v; o.textContent = label; select.appendChild(o);
  }
  if (value !== undefined) select.value = value;
  select.addEventListener("change", draw);
}
const info = el("info");
for (const [k, v] of D.info) {
  const dt = document.createElement("dt"); dt.textContent = k;
  const dd = document.createElement("dd"); dd.textContent = v;
  info.append(dt, dd);
}

// Mean over rows of f(i) at each alpha.
function meanCurve(rows, f) {
  return D.constants.map((_, ci) => {
    if (!rows.length) return null;
    let s = 0; for (const i of rows) s += f(ci, i); return s / rows.length;
  });
}

function layout(yTitle, range) {
  return {
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
    font: {family: "system-ui, sans-serif", color: css("--muted"), size: 12},
    margin: {l: 56, r: 12, t: 8, b: 44},
    xaxis: {title: "α (steering constant)", gridcolor: css("--grid"), zerolinecolor: css("--base"),
            linecolor: css("--base"), tickcolor: css("--axis")},
    yaxis: {title: yTitle, gridcolor: css("--grid"), zerolinecolor: css("--base"),
            range: range, linecolor: css("--base")},
    legend: {orientation: "h", y: -0.2, font: {color: css("--text")}},
    hovermode: "x unified",
  };
}
const CONFIG = {displaylogo: false, responsive: true};

function line(name, y, color, extra) {
  return Object.assign({
    x: D.constants, y: y, name: name, type: "scatter", mode: "lines+markers",
    line: {color: color, width: 2}, marker: {size: 8, color: color, line: {color: css("--surface"), width: 2}},
    hovertemplate: name + ": %{y:.3f}<extra></extra>",
  }, extra || {});
}

function range(traces) {
  let lo = Infinity, hi = -Infinity;
  for (const t of traces) for (const v of t.y) if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (!isFinite(lo)) return undefined;
  const pad = 0.05 * (hi - lo || 1);
  return [lo - pad, hi + pad];
}

function cosine(a, b) {
  const key = a < b ? a + "|" + b : b + "|" + a;
  return D.cosines[key];
}
function categoryCosine(f) {
  const category = el("category").value;
  const cats = category === "all" ? D.categories : [category];
  let s = 0; for (const c of cats) s += f(c); return s / cats.length;
}
function drawCosines() {
  const table = el("cosines");
  table.innerHTML = "";
  const head = table.insertRow();
  for (const label of ["Pair", "Cosine"]) {
    const th = document.createElement("th"); th.textContent = label; head.appendChild(th);
  }
  const rows = [];
  for (const t of D.types) {
    rows.push([D.type_labels[t] + ": own category against general",
      categoryCosine(c => cosine("category/" + t + "/" + c, "general/" + t))]);
  }
  for (let a = 0; a < D.types.length; a++) for (let b = a + 1; b < D.types.length; b++) {
    const ta = D.types[a], tb = D.types[b];
    const names = D.type_labels[ta] + " against " + D.type_labels[tb];
    rows.push(["General: " + names, cosine("general/" + ta, "general/" + tb)]);
    rows.push(["Own category: " + names,
      categoryCosine(c => cosine("category/" + ta + "/" + c, "category/" + tb + "/" + c))]);
  }
  for (const [label, v] of rows) {
    const tr = table.insertRow();
    const a = tr.insertCell(); a.textContent = label; a.className = "left";
    tr.insertCell().textContent = v.toFixed(3);
  }
}

"""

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
item token. The lines show the log-prob of each pole word at BLANK (log-softmax over the full
vocabulary), as the mean over the selected items. If the direction is causal for typicality, a
positive α raises the positive poles and lowers the negative poles.</p>
<dl id="info"></dl>
<div class="controls">
  <label>Direction <select id="scope"></select></label>
  <label>Activation type <select id="type"></select></label>
  <label>Category <select id="category"></select></label>
  <label>Items <select id="items"></select></label>
  <label>Typicality third <select id="third"></select></label>
  <label>Value <select id="value"></select></label>
  <label>α for table <select id="alpha"></select></label>
</div>
<div class="grid">
  <div class="card"><h2>Positive poles</h2><p id="n-pos"></p><div id="plot-pos" class="plot"></div></div>
  <div class="card"><h2>Negative poles</h2><p id="n-neg"></p><div id="plot-neg" class="plot"></div></div>
  <div class="card"><h2>Pole gap: selected direction against random directions</h2>
    <p>Mean positive log-prob − mean negative log-prob. Grey: random unit directions with the same α.</p>
    <div id="plot-gap" class="plot"></div></div>
  <div class="card"><h2>Pole gap by typicality third</h2>
    <p>Thirds in each category, by human rating (least to most typical).</p>
    <div id="plot-third" class="plot"></div></div>
</div>
<section class="card">
  <h2>Items at the selected α</h2>
  <p>Pole gap and its change from α = 0 for each selected item. Click a column header to sort.</p>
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
const nPos = D.positive.length, nPoles = D.poles.length;
fill("scope", Object.entries(D.scope_labels));
fill("type", D.types.map(t => [t, D.type_labels[t]]));
fill("category", [["all", "All categories"], ...D.categories.map(c => [c, c])]);
fill("items", [["all", "All items"], ["no_core", "Without core ambiguous items"]], "all");
fill("third", [["all", "All"], ["2", "Most typical"], ["1", "Middle"], ["0", "Least typical"]]);
fill("value", [["change", "Change from α = 0"], ["logprob", "Log-prob"]]);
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

function value(direction, ci, i, p) { return D.values[direction][ci][i * nPoles + p]; }

function gap(direction, ci, i) {
  let pos = 0, neg = 0;
  for (let p = 0; p < nPos; p++) pos += value(direction, ci, i, p);
  for (let p = nPos; p < nPoles; p++) neg += value(direction, ci, i, p);
  return pos / nPos - neg / (nPoles - nPos);
}

function shown(f) {
  // Subtract the alpha 0 value when "change" is selected.
  if (el("value").value !== "change") return f;
  return (ci, i) => f(ci, i) - f(D.zero_index, i);
}

function direction() {
  return el("scope").value + "/" + el("type").value;
}

function draw() {
  const dir = direction();
  const rows = selectedItems();
  const yTitle = el("value").value === "change" ? "Δ log-prob from α = 0" : "log-prob";
  const pole = p => shown((ci, i) => value(dir, ci, i, p));
  const pos = D.positive.map((w, p) => line(w, meanCurve(rows, pole(p)), css(SERIES[p])));
  const neg = D.negative.map((w, p) => line(w, meanCurve(rows, pole(nPos + p)), css(SERIES[p])));
  const r = range(pos.concat(neg));
  el("n-pos").textContent = rows.length + " items. " + D.dir_notes[el("scope").value];
  el("n-neg").textContent = rows.length + " items.";
  Plotly.react("plot-pos", pos, layout(yTitle, r), CONFIG);
  Plotly.react("plot-neg", neg, layout(yTitle, r), CONFIG);

  const gapF = d => shown((ci, i) => gap(d, ci, i));
  const gapTraces = D.randoms.map((d, k) => line("random " + k, meanCurve(rows, gapF(d)), css("--random"),
    {line: {color: css("--random"), width: 2, dash: "dot"}}));
  gapTraces.push(line(D.type_labels[el("type").value], meanCurve(rows, gapF(dir)), css("--s1")));
  const gapTitle = el("value").value === "change" ? "Δ pole gap from α = 0" : "pole gap";
  Plotly.react("plot-gap", gapTraces, layout(gapTitle), CONFIG);

  const thirdNames = ["least typical", "middle", "most typical"];
  const thirdTraces = [0, 1, 2].map(t => {
    const tr = selectedItems(String(t));
    return line(thirdNames[t] + " (" + tr.length + ")", meanCurve(tr, gapF(dir)), css("--t" + t));
  });
  Plotly.react("plot-third", thirdTraces, layout(gapTitle), CONFIG);

  drawTable(dir, rows);
  drawCosines();
}

let sortKey = "typicality", sortDesc = true;
function drawTable(dir, rows) {
  const ci = Number(el("alpha").value);
  const cols = [["item", "Item"], ["category", "Category"], ["typicality", "Typicality"],
                ["third", "Third"], ["core", "Core amb."], ["token", "Steered token"],
                ["gap0", "Gap α=0"], ["gap", "Gap α=" + D.constants[ci]], ["change", "Change"]];
  const data = rows.map(i => {
    const it = D.items[i];
    const g0 = gap(dir, D.zero_index, i), g = gap(dir, ci, i);
    return {item: it.item, category: it.category, typicality: it.typicality, third: it.third,
            core: it.core ? "yes" : "", token: JSON.stringify(it.token), gap0: g0, gap: g, change: g - g0};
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
    poles = list(config["positive_poles"]) + list(config["negative_poles"])
    constants = [float(c) for c in config["steering_constants"]]
    item_index = {(item["item"], item["category"]): i for i, item in enumerate(items)}
    constant_index = {c: i for i, c in enumerate(constants)}
    directions = list(dict.fromkeys(row["direction"] for row in rows))
    n_values = len(items) * len(poles)
    values = {d: [[None] * n_values for _ in constants] for d in directions}
    for row in rows:
        i = item_index[(row["item"], row["category"])]
        ci = constant_index[float(row["constant"])]
        flat = values[row["direction"]][ci]
        for p, word in enumerate(poles):
            flat[i * len(poles) + p] = round(row[f"logprob_{word}"], N_DECIMALS)
    categories = list(dict.fromkeys(item["category"] for item in items))
    randoms = [d for d in directions if d.startswith("random/")]
    info = [
        ("Model", config["model"]),
        ("Layer", str(config["layer"])),
        ("Positive poles", ", ".join(config["positive_poles"])),
        ("Negative poles", ", ".join(config["negative_poles"])),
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
        "poles": poles,
        "positive": list(config["positive_poles"]),
        "negative": list(config["negative_poles"]),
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
