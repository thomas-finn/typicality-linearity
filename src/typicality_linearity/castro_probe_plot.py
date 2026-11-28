"""Write the HTML page for the Castro scores of the Rosch global direction.

One scatter plot per Castro evaluation prompt. Horizontal axis: a Castro
stat (selector: total_all, first_all, rank_all). Vertical axis: the probe
score, z-scored in each Castro category or raw (x . direction). A category
selector shows all Castro categories or one. Other selectors: layer,
ambiguous Rosch training items, difference of means.

Each panel shows the metrics between the score and the typicality (sign x
stat): the mean over the categories with all categories, or the value in the
selected category.
"""

import html
import json

from typicality_linearity.global_probe_plot import PLOTLY_URL, STYLE, to_json_list


def build_page_data(
    title,
    axes,
    arrays,
    points,
    prompt_texts,
    prompt_formats,
    stat_signs,
    n_rosch_items,
    n_rosch_prompts,
    labels,
):
    return {
        "title": title,
        "axes": {key: [str(v) for v in values] for key, values in axes.items()},
        "labels": labels,
        "points": points,
        "texts": prompt_texts,
        "promptFormats": prompt_formats,
        "statSigns": stat_signs,
        "nRoschItems": n_rosch_items,
        "nRoschPrompts": n_rosch_prompts,
        "raw": to_json_list(arrays["scores_raw"], digits=4),
        "z": to_json_list(arrays["scores_z"], digits=4),
        "metrics": to_json_list(arrays["metrics"]),
        "metricsByCategory": to_json_list(arrays["metrics_by_category"]),
    }


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="__PLOTLY_URL__"></script>
<style>
__STYLE__</style>
</head>
<body>
<h1>__TITLE__</h1>
<p class="subtitle">One difference-of-means direction, trained on the raw activations of all Rosch items of all categories in all <span id="n-prompts"></span> training prompt formats, scores the raw activations of the Castro evaluation prompts. The Castro items are never used for training.</p>

<div class="filters">
  <label>Horizontal axis <select id="sel-stat"></select></label>
  <label>Castro category <select id="sel-category"></select></label>
  <label>Score <select id="sel-scale"><option value="z">Z-scored in each category</option><option value="raw">Raw (x · direction)</option></select></label>
  <label>Layer <select id="sel-layer"></select></label>
  <label>Ambiguous Rosch items <select id="sel-ambiguity"></select></label>
  <label>Difference of means <select id="sel-groups"></select></label>
</div>
<p class="context" id="context"></p>

<div class="grid" id="grid" style="--columns: 3"></div>
<p class="note" id="note"></p>

<script id="page-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("page-data").textContent);
const AX = DATA.axes;
const P = DATA.points;
const state = {
  stat: AX.stat[0],
  category: "all",
  scale: "z",
  layer: AX.layer.includes("15") ? "15" : AX.layer[0],
  ambiguity: AX.ambiguity[0],
  groups: AX.n_groups.includes("3") ? "3" : AX.n_groups[0],
};
const NOTE = "Each point is one Castro item in its own category. Typicality is sign × stat: total_all and first_all are higher for typical items; rank_all is lower for typical items, so its axis is reversed (typical items are on the right for all stats). The metrics are between the probe score and the typicality, computed in each Castro category; with all categories, the value is the mean over the categories (a category where the stat is constant is left out). In one category, the z-scored and raw scores have the same metrics.";

function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function escapeHtml(text) { return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function fmt(v) { return v === null || v === undefined ? "n/a" : v.toFixed(2); }
function idx(axis, value) { return AX[axis].indexOf(value); }

function fillSelect(id, values, labels, key) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  values.forEach(value => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = labels ? labels[value] : value;
    if (value === state[key]) option.selected = true;
    select.appendChild(option);
  });
  select.onchange = e => { state[key] = e.target.value; render(); };
}

function buildPanels() {
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  AX.castro_prompt.forEach(p => {
    const panel = document.createElement("div");
    panel.className = "panel";
    panel.innerHTML = `<h2>${escapeHtml(p)}</h2>` +
      `<p class="formula">${escapeHtml(DATA.promptFormats[p] || "")}</p>` +
      `<p class="stats" id="stats-${p}"></p><div class="heat" id="plot-${p}"></div>`;
    grid.appendChild(panel);
  });
}

function categoryCount(category) {
  return P.category.filter(c => c === category).length;
}

function render() {
  const a = idx("ambiguity", state.ambiguity), l = idx("layer", state.layer);
  const g = idx("n_groups", state.groups), s = idx("stat", state.stat);
  const one = state.category !== "all";
  const c = one ? idx("category", state.category) : -1;
  const shown = one ? categoryCount(state.category) : P.item.length;
  document.getElementById("context").innerHTML =
    `Training: ${DATA.nRoschItems[state.ambiguity]} Rosch items (${escapeHtml(DATA.labels.ambiguity[state.ambiguity])}), ${DATA.nRoschPrompts} prompt formats · ` +
    `Evaluation: ${shown} Castro items in ${one ? escapeHtml(state.category) : AX.category.length + " categories"}`;
  const xs = P[state.stat];
  const yName = state.scale === "z" ? "probe score (z in category)" : "probe score (x · direction)";
  AX.castro_prompt.forEach((p, pi) => {
    const scores = (state.scale === "z" ? DATA.z : DATA.raw)[a][l][g][pi];
    const texts = DATA.texts[p];
    const x = [], y = [], hover = [];
    scores.forEach((v, i) => {
      if (v === null || (one && P.category[i] !== state.category)) return;
      x.push(xs[i]); y.push(v);
      hover.push(`<b>${escapeHtml(P.item[i])}</b> (${escapeHtml(P.category[i])})<br>` +
        AX.stat.map(st => `${st} ${P[st][i].toFixed(2)}`).join(" · ") +
        `<br>score ${v.toFixed(2)}<br>${escapeHtml(texts[i])}`);
    });
    const trace = {
      type: "scattergl", mode: "markers", x: x, y: y, text: hover, hoverinfo: "text",
      marker: {
        size: one ? 9 : 6, color: token("--series-1"), opacity: one ? 0.85 : 0.4,
        line: { color: token("--surface-1"), width: 1 },
      },
      showlegend: false,
    };
    const layout = {
      paper_bgcolor: token("--surface-1"), plot_bgcolor: token("--surface-1"),
      font: { family: "system-ui, -apple-system, sans-serif", size: 11, color: token("--text-secondary") },
      margin: { l: 64, r: 16, t: 8, b: 52 },
      xaxis: { title: { text: state.stat + (DATA.statSigns[state.stat] < 0 ? " (reversed; typical on the right)" : ""), font: { color: token("--text-secondary") } },
        autorange: DATA.statSigns[state.stat] < 0 ? "reversed" : true,
        gridcolor: token("--grid"), zerolinecolor: token("--border"), tickfont: { color: token("--text-muted") } },
      yaxis: { title: { text: yName, font: { color: token("--text-secondary") } },
        gridcolor: token("--grid"), zerolinecolor: token("--border"), tickfont: { color: token("--text-muted") } },
      hoverlabel: { bgcolor: token("--surface-1"), bordercolor: token("--border"), font: { color: token("--text-primary") } },
    };
    const values = one ? AX.metric.map((m, mi) => DATA.metricsByCategory[a][l][g][pi][s][mi][c])
      : AX.metric.map((m, mi) => DATA.metrics[a][l][g][pi][s][mi]);
    const parts = AX.metric.map((m, mi) => `${DATA.labels.metric[m]} ${fmt(values[mi])}`);
    document.getElementById(`stats-${p}`).textContent =
      (one ? `In ${state.category}: ` : "Mean over categories: ") + parts.join(" · ");
    Plotly.react(`plot-${p}`, [trace], layout, { responsive: true, displaylogo: false });
  });
  document.getElementById("note").textContent = NOTE;
}

function init() {
  document.getElementById("n-prompts").textContent = DATA.nRoschPrompts;
  fillSelect("sel-stat", AX.stat, DATA.labels.stat, "stat");
  const categories = ["all"].concat(AX.category.slice().sort());
  fillSelect("sel-category", categories,
    Object.fromEntries(categories.map(c => [c, c === "all" ? "All Castro categories" : `${c} (${categoryCount(c)})`])), "category");
  fillSelect("sel-layer", AX.layer, null, "layer");
  fillSelect("sel-ambiguity", AX.ambiguity, DATA.labels.ambiguity, "ambiguity");
  fillSelect("sel-groups", AX.n_groups, DATA.labels.n_groups, "groups");
  document.getElementById("sel-scale").onchange = e => { state.scale = e.target.value; render(); };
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
    data = json.dumps(page_data, separators=(",", ":")).replace("</", "<\\/")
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
