"""Write the HTML page of the generation steering experiment.

Selectors: category and priming of the initial prompt (dropdowns), steering
layer,
direction (typicality or random control) and steer mode (final prompt token
only, or final prompt token and every generated token).

For the selection, a table with one row per alpha and one column per sample.
Sample k of each alpha uses the same seed, so a column compares the alphas
with the same random numbers. The alpha 0 row (no steering) is the same for
all layers and modes.
"""

import html
import json

from typicality_linearity.generation_steering import COMMAS, CONTINUE, FINAL

MODE_LABELS = {
    FINAL: "Final prompt token only",
    CONTINUE: "Final prompt token and every generated token",
    COMMAS: "Comma tokens only",
}

DIRECTION_LABELS = {
    "typicality": "Typicality direction",
    "random": "Random direction (control)",
}

PAGE_STYLE = r"""<style>
  :root {
    color-scheme: light;
    --surface: #fcfcfb; --page: #f9f9f7; --text: #0b0b0b; --muted: #52514e;
    --grid: #e1e0d9; --accent: #2a78d6; --neg: #eb6834; --base: #f0efe9;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      color-scheme: dark;
      --surface: #1a1a19; --page: #0d0d0d; --text: #f0efec; --muted: #c3c2b7;
      --grid: #2c2c2a; --accent: #3987e5; --neg: #d95926; --base: #24241f;
    }
  }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 16px;
         color: var(--text); background: var(--page); }
  main { max-width: 1500px; margin: 0 auto; }
  h1 { font-size: 1.4rem; margin: 0 0 4px; }
  p, li { line-height: 1.45; color: var(--muted); }
  code { font-family: ui-monospace, monospace; }
  .controls { position: sticky; top: 0; z-index: 2; background: var(--page);
              display: flex; gap: 18px; align-items: center; flex-wrap: wrap;
              padding: 10px 0; border-bottom: 1px solid var(--grid); margin: 12px 0; }
  .controls label { font-size: 0.9rem; color: var(--muted); }
  .group { display: flex; gap: 4px; align-items: center; }
  button { font: inherit; font-size: 0.9rem; padding: 4px 10px; cursor: pointer;
           border: 1px solid var(--grid); border-radius: 6px;
           background: var(--surface); color: var(--text); }
  select { font: inherit; font-size: 0.9rem; padding: 4px 8px;
           border: 1px solid var(--grid); border-radius: 6px;
           background: var(--surface); color: var(--text); }
  button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent);
                                color: #fff; }
  .prompt { font-size: 1.1rem; margin: 8px 0 2px; }
  .prompt b { color: var(--text); }
  .info { font-size: 0.85rem; color: var(--muted); margin-bottom: 10px; }
  table { border-collapse: collapse; width: 100%; table-layout: fixed;
          background: var(--surface); }
  th, td { border: 1px solid var(--grid); padding: 6px 8px; vertical-align: top;
           font-size: 0.88rem; line-height: 1.4; }
  th { color: var(--muted); font-weight: 600; text-align: left; }
  th.alpha { width: 70px; text-align: right; font-variant-numeric: tabular-nums; }
  th.alpha.pos { color: var(--accent); }
  th.alpha.neg { color: var(--neg); }
  tr.zero td, tr.zero th { background: var(--base); }
  td { white-space: pre-wrap; overflow-wrap: anywhere; }
  .eos { color: var(--muted); font-size: 0.75rem; }
</style>"""

SCRIPT = r"""<script>
const data = JSON.parse(document.getElementById("data").textContent);
const state = {
  prompt: 0, layer: data.layers[0], kind: data.kinds[0], mode: data.modes[0],
};

function buttons(containerId, values, label, key) {
  const box = document.getElementById(containerId);
  box.replaceChildren();
  for (const value of values) {
    const b = document.createElement("button");
    b.textContent = label(value);
    b.setAttribute("aria-pressed", String(state[key] === value));
    b.addEventListener("click", () => { state[key] = value; render(); });
    box.appendChild(b);
  }
}

function cell(sample) {
  const td = document.createElement("td");
  td.textContent = sample.completion;
  if (sample.stop_reason === "eos") {
    const span = document.createElement("span");
    span.className = "eos";
    span.textContent = " [end]";
    td.appendChild(span);
  }
  return td;
}

function unique(values) {
  return values.filter((v, i) => values.indexOf(v) === i);
}

function fillSelect(id, values) {
  const select = document.getElementById(id);
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
  select.addEventListener("change", selectPrompt);
  return select;
}

const categorySelect = fillSelect("category-select", unique(data.prompts.map(p => p.category)));
const primingSelect = fillSelect("priming-select", unique(data.prompts.map(p => p.priming)));

function selectPrompt() {
  const i = data.prompts.findIndex(
    p => p.category === categorySelect.value && p.priming === primingSelect.value
  );
  state.prompt = i;
  render();
}

function render() {
  buttons("layer-buttons", data.layers, l => `Layer ${l}`, "layer");
  buttons("kind-buttons", data.kinds, k => data.kind_labels[k], "kind");
  buttons("mode-buttons", data.modes, m => data.mode_labels[m], "mode");

  const promptBox = document.getElementById("prompt");
  promptBox.replaceChildren();
  const body = document.getElementById("rows");
  body.replaceChildren();
  if (state.prompt < 0) {
    promptBox.textContent = "No prompt for this category and priming.";
    document.getElementById("info").textContent = "";
    return;
  }
  const p = data.prompts[state.prompt];
  const bold = document.createElement("b");
  bold.textContent = p.prompt;
  promptBox.append("Initial prompt: ", bold, " …");
  document.getElementById("info").textContent =
    `Final prompt token: "${p.final_token}". Norm of the unsteered residual stream ` +
    `there at layer ${state.layer}: ${p.norms[state.layer].toFixed(1)}. ` +
    `Seed ${p.seed} for every alpha.`;

  const generations = data.generations[state.prompt];
  data.alphas.forEach((alpha, i) => {
    const key = alpha === 0
      ? "base"
      : `${state.layer}|${state.kind}|${state.mode}|${data.alpha_keys[i]}`;
    const tr = document.createElement("tr");
    if (alpha === 0) tr.className = "zero";
    const th = document.createElement("th");
    th.className = "alpha" + (alpha > 0 ? " pos" : alpha < 0 ? " neg" : "");
    th.textContent = (alpha > 0 ? "+" : "") + alpha;
    tr.appendChild(th);
    for (const sample of generations[key]) tr.appendChild(cell(sample));
    body.appendChild(tr);
  });
}
selectPrompt();
</script>"""


def build_plot_data(config, infos, rows, run_id):
    """Return the data of the page (JSON-serialisable)."""
    alphas = sorted(float(c) for c in config["steering_constants"])
    layers = list(config["steering_layers"])
    prompts = []
    for info in infos:
        prompts.append(
            {
                "prompt": info["prompt"],
                "category": info["category"],
                "priming": info["priming"],
                "final_token": info["final_token"],
                "norms": {layer: info[f"norm_layer_{layer}"] for layer in layers},
                "seed": config["seed"] + info["prompt_index"],
            }
        )
    generations = [{} for _ in infos]
    for row in sorted(rows, key=lambda r: r["sample"]):
        if float(row["alpha"]) == 0:
            key = "base"
        else:
            key = (
                f"{row['layer']}|{row['direction']}|{row['mode']}|"
                f"{float(row['alpha'])!s}"
            )
        sample = {
            "completion": row["completion"],
            "stop_reason": row["stop_reason"],
        }
        generations[row["prompt_index"]].setdefault(key, []).append(sample)
    return {
        "title": config["title"],
        "run_id": run_id,
        "layers": layers,
        "kinds": list(config["direction_kinds"]),
        "kind_labels": DIRECTION_LABELS,
        "modes": list(config["steer_modes"]),
        "mode_labels": MODE_LABELS,
        "alphas": alphas,
        "alpha_keys": [str(alpha) for alpha in alphas],
        "n_samples": config["n_samples"],
        "prompts": prompts,
        "generations": generations,
    }


def render_html(config, data):
    title = html.escape(config["title"])
    payload = json.dumps(data).replace("</", "<\\/")
    sample_headers = "".join(
        f"<th>Sample {k + 1}</th>" for k in range(config["n_samples"])
    )
    stop_text = (
        ", stop at the first token with a period" if config["stop_at_period"] else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
{PAGE_STYLE}
</head>
<body>
<main>
<h1>{title}</h1>
<p>Run <code>{html.escape(data["run_id"])}</code>. Model <code>{html.escape(config["model"])}</code>.
Steering: h &larr; h + &alpha;&middot;||h||&middot;u at <code>hidden_states[layer]</code>, where u is
the general typicality direction (raw activations, period token, pooled over all
categories and training prompts) of that layer, or a random unit direction (control).
Positive &alpha; is to the typical end.
Sampling: temperature {config["temperature"]}, top-p {config["top_p"]},
{config["max_new_tokens"]} new tokens at most{stop_text}. [end]: the model gave the end token.</p>
<div class="controls">
  <div class="group"><label for="category-select">Category</label>
    <select id="category-select"></select></div>
  <div class="group"><label for="priming-select">Priming</label>
    <select id="priming-select"></select></div>
  <div class="group" id="layer-buttons"></div>
  <div class="group" id="kind-buttons"></div>
  <div class="group" id="mode-buttons"></div>
</div>
<div class="prompt" id="prompt"></div>
<div class="info" id="info"></div>
<table>
<thead><tr><th class="alpha">&alpha;</th>{sample_headers}</tr></thead>
<tbody id="rows"></tbody>
</table>
</main>
<script type="application/json" id="data">{payload}</script>
{SCRIPT}
</body>
</html>
"""


def write_html(config, infos, rows, run_id, path):
    data = build_plot_data(config, infos, rows, run_id)
    with open(path, "w") as f:
        f.write(render_html(config, data))
