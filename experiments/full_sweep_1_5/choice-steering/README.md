# Steering the few-shot typicality choice at layer 16: Qwen2.5-1.5B

## Question

`../choice/` shows that the model's choice of "the better example" follows the Rosch typicality ratings (mean within-category Spearman 0.56 after the nonce subtraction). Is the within-category probe direction at layer 16 causally used for this choice? If we add the category's typicality probe direction at the token where the model chooses the answer, does the choice follow typicality more (α > 0) or less (α < 0)? A random direction with the same steps is the control.

## Dataset

- The 565 rated Rosch items in 10 categories: `data/processed/rosch/rosch_prompts.csv`.
- The nonce category "wugawrar".
- For the directions: the activation cache of the 15 training prompt formats (`outputs/activation_cache_full`, period token, raw activations), as in `../eval_prompts/`.

## Configuration

`config.yaml`.

Prompt: a question and answer format, which is slightly different from `../choice/`. This example has test category furniture, target chair and anchor television:

    Question: Which is a better example of a fruit, the orange or the tomato?
    Answer: The orange.
    Question: Which is a better example of a weapon, the stick or the gun?
    Answer: The gun.
    Question: Which is a better example of a vegetable, the pea or the kale?
    Answer: The pea.
    Question: Which is a better example of furniture, the chair or the television?
    Answer: The

- The context ends with "The" (token " The"). The continuations are " chair" and " television". log p(item) is the sum of the log probabilities of the item tokens. `<|endoftext|>` is put before the prompt.
- The answers of the solved examples are first, second, first.
- Swaps: when the test category is an example category, that example is replaced in the same place, with the answer in the same position:
  - fruit → "the robin or the penguin" (robin)
  - weapon → "the necklace or the shirt" (shirt)
  - vegetable → "the truck or the wheelbarrow" (truck)
- Score: the same as `../choice/`.
  - real = log p(target) − log p(anchor), the mean over three anchors (the top, median and bottom item by rating, not ambiguous core) and both orders. A self comparison counts as 0.
  - nonce = the same with "a wugawrar" as the category.
  - score = real − nonce.
- 6,660 trials (565 targets × 3 anchors × 2 orders × 2 conditions, minus the self comparisons). All 13,320 continuations were checked with the Qwen2.5 tokenizer: the context tokens do not change when the item is added. The contexts have 82–95 tokens (mean 88.5); the items have 1–5 tokens (mean 1.5).

Steering:

- Layer 16, which is `hidden_states[16]` (the output of decoder block 15): the same layer index as the probes.
- Only the last context token (" The") is steered: h ← h + α·‖h‖·u. ‖h‖ is the norm of that token before the vector is added (as in `../../steering/generations/`). The item tokens are not steered, but they attend to the steered token.
- α: −0.5, −0.375, −0.25, −0.125, 0, 0.125, 0.25, 0.375, 0.5. α = 0 is the unsteered baseline.
- u for the probe: the probe of the test category.
  - It is the difference of means of the most typical third and the least typical third of all items of the category (no item is left out), made a unit vector.
  - It is trained on the mean raw activation of each item over the 15 training prompts at the period token. This is the in-sample probe of `../eval_prompts/`.
  - A positive α moves towards the typical items.
- The nonce trials are steered with the same vector as the real trials (the probe of the test category). Thus the nonce subtraction also removes the effects of steering that do not depend on the category.
- Control: one random unit direction (seed 0), the same for all categories, at each α ≠ 0. At α = 0 it is the same as the probe.
- 17 settings in total (9 probe, 8 random).

Scale of α: at layer 16, ‖h‖ is about 57 (median, period token of `rosch_example`; the norm at " The" is not measured yet). The projections of the items of one category on their probe have an SD of 1.0–3.0, with a range of 3.8–10.7. So α = 0.125 adds about 7: approximately the full range from the least to the most typical item. α = 0.5 adds about 28, much more than the natural spread.

Evaluation, for each setting and ambiguity setting (include, exclude core), for the score, real and nonce, in each category, then the mean over the categories:

- Spearman and Pearson with Rosch typicality (−rating z-score)
- slope: the least squares slope of the score on typicality (nats per SD)
- mean: the mean score

The expected result if the direction is used: the slope and the Spearman increase with α for the probe, but not for the random direction.

Method: only the last context token is steered. Thus the tokens before it are the same for all settings. Each context (without its last token) is run once with the KV cache. Then the last token and the item tokens are run in one batch of 34 rows (17 settings × target and anchor). A test shows that this gives the same log probabilities as a full forward pass with the same steering (tiny random Qwen2, difference < 1e-4).

Code:
- `src/typicality_linearity/choice_steering.py`: the directions, the hook and the cached log probabilities.
- `src/typicality_linearity/choice_steering_experiment.py`: the two steps.
- `src/typicality_linearity/choice_steering_plot.py`: the figure.
- `src/typicality_linearity/choice_typicality.py`: the `question` prompt format. The `of_the` format of `../choice/` is the default and does not change.

Tests: `tests/test_choice_steering.py`.

## Command

From the repository root.

1. The directions. This reads the activation cache only, does not load the model, and takes about 1 minute. It writes `outputs/choice-steering/directions/qwen2-5-1-5B_L16_pooled_include.npz` and `.json`. It has been done (2026-12-13).

       uv run python scripts/make_choice_steering_directions.py experiments/full_sweep_1_5/choice-steering/config.yaml

2. The steering run. This loads Qwen2.5-1.5B (float32). A short timing test on one category (about 1/10 of the trials):

       uv run python scripts/run_choice_steering.py experiments/full_sweep_1_5/choice-steering/config.yaml --categories tool

   The full run:

       uv run python scripts/run_choice_steering.py experiments/full_sweep_1_5/choice-steering/config.yaml

   On Colab, copy the directions npz to the same path first. The run does not need the activation cache.

Time estimate (not measured yet): 6,660 contexts. For each context there is one forward pass of the context, then one pass of 34 short rows that use the KV cache.
- Mac (MPS, float32): about 0.2–0.4 s per context, so 25–45 min.
- A100: about 2–5 min, plus loading the model.

Without the KV cache, the run would be 17 × the `../choice/` run (45 min on the Mac), so about 13 h.

Outputs in `outputs/choice-steering/qwen2-5-1-5B/<run_id>/`:
- `config.yaml`
- `metadata.json`: the anchors, the settings and one example prompt for each category and condition
- `directions.npz`, `directions.json`: a copy of the directions, the norms of the differences, and the cosines between the categories and with the random direction
- `trials.csv`: one row per trial and setting
- `items.csv`: one row per item and setting (real, nonce, score)
- `summary.csv`: one row per setting, ambiguity, score kind and metric
- `choice_steering_L16.png`: Spearman, slope and mean score against α, probe and random. A copy is in `images/`.
- `choice_steering.html`: the effect in each category. A copy is in this folder (in `.gitignore`). Selectors: score (real − nonce, real, nonce), metric, ambiguous items, category and α. One panel per category (and the mean) with the metric against α for the probe and the random direction, on the same y axis; a scatter of the items of one category (score against typicality, α = 0 and the selected α); and a table of the change at the smallest and largest α. To make the page again from a run folder: `uv run python scripts/plot_choice_steering_page.py <run folder> --out experiments/full_sweep_1_5/choice-steering/choice_steering.html`.

## Null region (config_null.yaml)

The first run has one random direction, and it is not neutral (see Result). For a null region, `config_null.yaml` is the same as `config.yaml`, with 50 random directions:

- Random directions: seeds 0 to 49 (`directions.random_seed` + k). Seed 0 is the random direction of the first run, so there are 49 new directions. They are made at run time from the seed (d = 1536), and are not in the directions file.
- The run also does the probe and seed 0 again (4% of the cost). Thus all values of the null and the probe come from the same run and hardware (the first run was on MPS; this one is on a CUDA GPU).
- Settings: 9 probe + 50 × 8 random = 409. Each context has 818 rows (409 settings × target and anchor), all in one forward pass (`row_batch_size: 1024`; the KV cache of the rows is about 4 GB).
- `allow_tf32: true`: TF32 matrix products on the GPU (faster, about 3 significant digits). The weights and activations stay float32. The probe and the random directions of this run use the same setting, so the comparison is not affected; the values can differ a little from the first run (MPS, full float32), for example in the third digit.

Null statistics (`significance.csv`), for each ambiguity, score kind, metric, scope (a category or the mean) and α:

- The 2.5%, 5%, 50%, 95% and 97.5% quantiles of the 50 random directions.
- p: two-sided, on the change from α = 0: (1 + the number of random directions with |r − b| ≥ |probe − b|) / 51, with b the value at α = 0 (the same for all directions). The smallest p is 1/51 = 0.02.
- p_alphas: the same, with the largest change of each random direction over the α values (corrected over the 8 α values).

The figure and the page show the 95% range and the median of the random directions, and the page marks the probe points with corrected p < 0.05. The page and the per-item outputs (`items.csv`) show the probe and the first random direction (random_00); `item_scores.npz` has the item scores of all settings, and `log_probs.npz` all log probabilities (`trials.csv` has one row per trial).

Command, on Colab (a GPU with 15 GB or more):

1. The code is on the branch `choice-steering-null`.
2. Copy the directions file to Google Drive: `outputs/choice-steering/directions/qwen2-5-1-5B_L16_pooled_include.npz` (and `.json`) to `MyDrive/typicality-linearity/outputs/choice-steering/directions/`.
3. In a Colab notebook: mount Drive, clone the branch (`git clone -b choice-steering-null https://github.com/thomas-finn/typicality-linearity.git /content/typicality-linearity`), then:

       bash /content/typicality-linearity/scripts/colab_run_choice_steering_null.sh

   The run directory goes to `outputs/choice-steering-null/qwen2-5-1-5B/<run_id>/` and is copied to `MyDrive/typicality-linearity/outputs/choice-steering-null/qwen2-5-1-5B/`, with the log `choice_steering_null.log`.

Locally (same code, about 20 h on the Mac; not recommended):

    uv run python scripts/run_choice_steering.py experiments/full_sweep_1_5/choice-steering/config_null.yaml

Time estimate (not measured): 6,660 contexts, each one pass of the context and one pass of 818 short rows. A100 with `allow_tf32: true` (the setting): about 20–40 min; full float32: about 1–1.5 h. An L4 is about 3 times slower.

## Result

Run `20261213T072510Z_choice-steering-qwen2-5-1-5B` (MPS, float32, 85 min, 1.3 contexts/s; status completed). A timing test on tool only is `20261213T071331Z` (9 min). Figure: `images/choice_steering_L16.png`.

Mean over the 10 categories, all items. α = −0.5, −0.25, 0, +0.25, +0.5:

| Score | Metric | Direction | −0.5 | −0.25 | 0 | +0.25 | +0.5 |
|:-|:-|:-|-:|-:|-:|-:|-:|
| Score (real − nonce) | Spearman | Probe | 0.319 | 0.424 | 0.479 | 0.488 | 0.446 |
| Score (real − nonce) | Spearman | Random | 0.428 | 0.463 | 0.479 | 0.473 | 0.466 |
| Score (real − nonce) | Slope | Probe | 0.235 | 0.336 | 0.389 | 0.379 | 0.309 |
| Score (real − nonce) | Slope | Random | 0.332 | 0.387 | 0.389 | 0.358 | 0.318 |
| Real | Spearman | Probe | 0.134 | 0.287 | 0.362 | 0.393 | 0.374 |
| Real | Spearman | Random | 0.314 | 0.353 | 0.362 | 0.357 | 0.341 |
| Nonce | Spearman | Probe | −0.152 | −0.092 | −0.035 | +0.015 | +0.044 |
| Nonce | Spearman | Random | −0.070 | −0.047 | −0.035 | −0.026 | −0.007 |

Exclude core gives nearly the same values (score Spearman with the probe: 0.318 at −0.5, 0.473 at 0, 0.439 at +0.5).

- Baseline (α = 0): score Spearman 0.479. In `../choice/` (the "Of the ..." format, other examples) it is 0.564.
- Negative α, probe: a large and steady fall. The score Spearman falls by 0.16 at −0.5, against 0.05 for the random direction. The real Spearman falls from 0.36 to 0.13 (random 0.31).
- Positive α, probe: a small rise and then a fall. The score Spearman has a maximum of 0.488 at +0.25 (+0.01), and it is 0.446 at +0.5. The real Spearman rises to 0.394 at +0.375 (random 0.349). The score slope does not rise (0.391 at +0.125, then down).
- Nonce: the probe of the test category also moves the nonce choice. The nonce Spearman goes from −0.15 at −0.5 to +0.04 at +0.5; with the random direction it stays between −0.07 and −0.01.
- Mean score: with the probe it does not change at α > 0 (0.20), and it falls at α < 0. With the random direction it falls on both sides (0.14 at +0.5).
- Per category, score Spearman, probe at −0.5 / 0 / +0.5:
  - Falls at −0.5: clothing 0.38 / 0.66 / 0.66, vehicle 0.39 / 0.62 / 0.56, bird −0.01 / 0.17 / 0.29, fruit 0.05 / 0.26 / 0.35, vegetable 0.08 / 0.30 / 0.18.
  - Rises at +0.5: bird, fruit, tool (0.13 / 0.22 / 0.25).
  - Falls at +0.5: sport (0.39 / 0.55 / 0.38), toy, vegetable, furniture, weapon.

### Null region (config_null.yaml)

Run `20261213T121928Z_choice-steering-null-qwen2-5-1-5B` (Colab CUDA, TF32, 76 min; status completed; commit fc54c96). The probe and random_00 agree with the first run (MPS) to 0.001 in all summary values. Figure (replaces the first one): `images/choice_steering_L16.png`, drawn with:

    uv run python scripts/plot_choice_steering_png.py outputs/choice-steering-null/qwen2-5-1-5B/20261213T121928Z_choice-steering-null-qwen2-5-1-5B --out experiments/full_sweep_1_5/choice-steering/images/choice_steering_L16.png

Mean over the categories, include. Probe value, 95% range of the 50 random directions, and p_alphas (corrected over α; the smallest possible p is 0.02):

| Score | Metric | α = −0.5 | α = +0.5 |
|:-|:-|:-|:-|
| Score (real − nonce) | Spearman (base 0.479) | 0.320 [0.358, 0.509], p 0.02 | 0.445 [0.384, 0.510], p 0.92 |
| Score (real − nonce) | Slope (base 0.389) | 0.235 [0.208, 0.459], p 0.18 | 0.309 [0.242, 0.457], p 0.84 |
| Score (real − nonce) | Mean (base 0.206) | 0.154 [0.109, 0.240], p 0.84 | 0.202 [0.113, 0.235], p 1.0 |
| Real | Spearman (base 0.363) | 0.134 [0.246, 0.408], p 0.02 | 0.374 [0.263, 0.401], p 1.0 |
| Nonce | Spearman (base −0.036) | −0.151 [−0.073, 0.000], p 0.02 | 0.044 [−0.061, 0.005], p 0.02 |

- Score Spearman: significant at α = −0.5 only (uncorrected p = 0.02 for α = −0.5 to −0.25). Exclude core: the same (0.319, p_alphas 0.02).
- Real Spearman: significant at α = −0.5 and −0.375. At α > 0 it is at the top of the null range but not significant.
- Nonce Spearman: significant at both signs (α ≤ −0.25 and α ≥ +0.25). The probe moves the nonce choice along the test category's typicality more than any random direction.
- Slope and mean score: not significant at any α.
- Per category (score Spearman, p_alphas < 0.05 at −0.5): clothing, vehicle, fruit (0.02), bird, vegetable (0.04). No category is significant at +0.5.

## Interpretation

- Steering against the probe (α < 0) at the answer token reduces how much the choice follows Rosch typicality. The effect is much larger than with a random direction of the same size. So the layer 16 probe direction is used for the choice, at least in the negative direction.
- Steering along the probe (α > 0) does not make the choice clearly more typical. There is a small rise at small α, mostly in the weak categories (bird, fruit, tool), and then a fall at large α, as with the random direction. A possible reason: at α = 0 the model already uses most of the typicality information, so adding more does not help, while large steps damage the representation.
- The probe also moves the nonce choice in the direction of the test category's typicality. Thus the direction has typicality information of the category even when the prompt does not name the category. The nonce subtraction removes this part, so the score changes less than the real choice.
- Null region: against 50 random directions, the fall at α = −0.5 is significant for the score and real Spearman, and the nonce effect is significant at both signs. The rise at α > 0 is not significant. Random directions also lower the score at large |α| (the null median falls from 0.48 to 0.43–0.46), so part of the change at large |α| is not specific to the probe.
- Limits: there is no confidence interval over items or categories, only the null over directions. The steps are large (α = 0.125 is about the full typicality range along the probe, see Configuration), so the region near 0 has few points.
