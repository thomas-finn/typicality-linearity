# Probes per category and prompt with a nonce baseline: Qwen2.5-1.5B

## Question

Does subtracting the activation of the same prompt with a nonce word as the category ("A doll is an example of a wugawrar.") remove the parts of the activation that do not depend on the category, as the mean category contrast does? How do difference-of-means probes on the nonce contrast compare with raw activations and the mean category contrast, within a category and in transfer between categories and between prompt formats?

The mean category contrast subtracts the mean over the 9 other real categories, so it can also remove some of the item–category relation. The nonce baseline has the same sentence and item but a category word with no meaning, so it removes the item and the prompt format but not the real category.

## Dataset

- `data/processed/rosch/rosch_mean_cat_contrast.csv` (raw activations from the 565 target rows, and the mean category contrast).
- `data/processed/rosch/rosch_nonce_category.csv`: the same 565 items and 15 prompt formats, with each of the 3 nonce words "wugawrar", "njonjobura" and "duplambi" as the category (1,695 rows; see `data/processed/rosch/README.md`). The nonce words are count nouns in all prompts, also for clothing and furniture items. The tokenizer splits them into 4, 4 and 3 tokens (` w ug aw rar`, ` n jon job ura`, ` dup l ambi`); the period is a separate, last token in all 25,425 nonce prompts (checked with the tokenizer).
- `data/processed/rosch/rosch_mean_item_contrast.csv` is read for the point check only; the item contrast types are not used.
- The 15 training prompt formats.
- Ambiguous items: 34 core, 41 extended.
- Nonce prompt change (2026-11-18): for the 28 plural items, the nonce prompts now say "Marbles are typical wugawrars." in place of "Marbles are a typical wugawrar." (84 rows in `rosch_typ_frame_1`, `rosch_typ_frame_3`, `rosch_hedge_1` to `rosch_hedge_3`, `rosch_eval_3`). See `data/processed/rosch/README.md`. Runs before this change used the old prompts. The cache key includes the prompt texts, so the next run extracts the changed nonce columns again.

## Configuration

`config.yaml`. The same as `../qwen2-5-1-5B/config.yaml`, with these changes:

- `activation_types: [raw, cat_contrast, nonce_contrast, cat_projection, nonce_projection]` (the projection types since 2026-11-25, see below). Nonce contrast = a(i, c) − mean_w a(i, w): the raw activation minus the mean activation of the same prompt format over the 3 nonce words w. The nonce rows are matched to the point by (item, rated category).
- `nonce_csv: data/processed/rosch/rosch_nonce_category.csv`.
- Projection removal types (added 2026-11-25): `cat_projection` and `nonce_projection`. These remove only the component of the activation along the baseline b, in place of all of b. For each point, prompt and layer: ã = a(i, c) − μ, b̃ = b − μ, result = ã − (ã · b̂) b̂ with b̂ = b̃ / |b̃|. b is E_c′[a(i, c′)] (category) or the mean over the 3 nonce words of a(i, w) (nonce). μ is the mean raw activation over all 565 points of the prompt (also in the settings that exclude ambiguous items); it uses no labels. The centring is necessary: without it, b has cosine 0.98 (category) and 0.92 (nonce) with μ at L15, so the projection would remove almost the same direction for all points. On `rosch_example` (cache), the mean cosine of ã and b̃ is 0.30 (category) and 0.09 (nonce) at L15, against 0.98 and 0.91 without centring. The page has a "Baseline removal" selector (subtract / project out, centred) that changes the two contrast panels; the raw panel stays. As for the other types, the probes are trained on the projection types and scored on raw activations.
- `experiment`, `title`, `output_dir` and `html_name` (`qwen2-5-1-5B-nonce.html`).

All other settings are the same: layers 10, 15, 20, 25, period token, float32, prefix token `<|endoftext|>`; ambiguity include / exclude core / exclude extended; halves / thirds / quarters; Spearman, Pearson, Wilcoxon AUC; 5 folds (seed 0); `cv_aggregate: fold_zscored`. 3 × 5 × 4 × 3 = 180 settings (108 before the projection types). See `../qwen2-5-1-5B/README.md` for the probes, metrics and the four matrices.

- `diagonal: full` (added 2026-11-18): the diagonal cells of the transfer matrices use the probe trained on all items, evaluated on the same items (in-sample, not cross-validated). The off-diagonal cells do not change. Runs before `20261118T162404Z` used a CV diagonal (`diagonal: cv`, the default when the key is not set).

The page has the same four tabs and selectors as `../qwen2-5-1-5B-probes-01.html`, with the three activation types side by side in one row (and the dendrograms under them on the cosine tabs).


**Scoring change (2026-11-20).** Baselines are now used only to train the probes. All scores (transfer cells, held-out items, in-sample diagonals and evaluation prompts) are x_raw · direction. Before, a probe was scored on activations of its own type (for example a category contrast probe on category contrast activations). The results below use raw scoring. The raw rows do not change.

## Command

From the repository root:

    uv run python scripts/run_global_probes_rosch.py experiments/probes/per-category-prompt/qwen2-5-1-5B-nonce/config.yaml

The raw and category contrast activations are in the cache. The nonce activations (15 entries, 25,425 prompts) are not, so the first run loads `Qwen/Qwen2.5-1.5B` and puts them in `outputs/activation_cache/Qwen2.5-1.5B/` (about 625 MB: 25,425 prompts × 4 layers × 1536 × 4 bytes). Later runs use the cache.

Outputs in `outputs/probes/global-direction/per-category-prompt/qwen2-5-1-5B-nonce/<run_id>/`: `config.yaml`, `metadata.json`, `summary.csv`, `matrices.npz`, `axes.json` and `qwen2-5-1-5B-nonce.html`. A copy of the page goes to `experiments/probes/per-category-prompt/qwen2-5-1-5B-nonce.html` (in `.gitignore`).

## Result

Run `20261125T200721Z` (2026-11-25, 6 min 56 s, MPS), status completed, `score_activation_type: raw`. All activations came from the cache. Git commit `ee3f73c` with uncommitted changes (the projection code; `git_diff.patch` is in the run directory). `within_method` = `in_sample` (`diagonal: full`). The raw, cat contrast and nonce contrast rows are the same as in run `20261124T153715Z` (largest difference 0). That run was the first with raw scoring. The matched scoring run before it was `20261118T162404Z`.

Thirds, include, Spearman, L15. Category within is in-sample, scored on raw activations. Matched scoring values (`20261118T162404Z`) in brackets.

| Activation type | Category within | Between categories | Between prompts | Cosine between categories |
|:-|:-|:-|:-|:-|
| raw | 0.673 | 0.277 | 0.405 | 0.198 |
| cat contrast | 0.632 (0.698) | 0.363 (0.392) | 0.361 (0.443) | 0.292 |
| cat projection | 0.676 | 0.296 | 0.389 | 0.190 |
| nonce contrast | 0.637 (0.682) | 0.311 (0.284) | 0.334 (0.392) | 0.197 |
| nonce projection | 0.682 | 0.283 | 0.407 | 0.201 |

Between categories by layer, L10 / L15 / L20 / L25:

| Activation type | Between categories | Between prompts |
|:-|:-|:-|
| raw | 0.19 / 0.28 / 0.25 / 0.17 | 0.40 / 0.41 / 0.33 / 0.46 |
| cat contrast | 0.30 / 0.36 / 0.31 / 0.22 | 0.35 / 0.36 / 0.26 / 0.22 |
| cat projection | 0.25 / 0.30 / 0.27 / 0.23 | 0.38 / 0.39 / 0.31 / 0.26 |
| nonce contrast | 0.24 / 0.31 / 0.28 / 0.20 | 0.34 / 0.33 / 0.24 / 0.19 |
| nonce projection | 0.20 / 0.28 / 0.26 / 0.20 | 0.40 / 0.41 / 0.33 / 0.41 |

Between categories without ambiguous items, L15 (core / extended): raw 0.297 / 0.307, cat contrast 0.388 / 0.401, cat projection 0.325 / 0.331, nonce contrast 0.334 / 0.344, nonce projection 0.300 / 0.310.

The order of the types between categories at L15 is the same for halves, thirds and quarters, and for the Wilcoxon AUC (thirds: raw 0.671, cat projection 0.683, nonce projection 0.675, nonce contrast 0.691, cat contrast 0.722).

## Interpretation

With raw scoring, the nonce contrast direction transfers between categories better than the raw direction at all layers (L15 0.31 against 0.28), but less well than the mean category contrast (0.36). The gap to the category contrast is smaller than with matched scoring (L15 0.05 against 0.11). So part of the earlier category contrast gain came from the subtraction at evaluation, which used the activations of the item in the other real categories. With matched scoring the nonce contrast was the same as raw. With raw scoring it gives a small gain.

The cosine between categories of the nonce directions is the same as for raw (0.20), but the nonce directions score raw activations of other categories better. So the nonce subtraction removes some components that give bad scores on other categories, but it does not make the directions of the categories more similar. The category contrast does both (cosine 0.29).

Projection removal (centred) gives values near raw. Nonce projection is almost the same as raw at all layers and on all four measures (L15 between categories 0.28 against 0.28). Category projection gives a small gain between categories (L15 0.30 against 0.28), which is less than a third of the gain from subtracting the category baseline (0.36). Its cosine between categories (0.19) is the same as raw. So the gain of the subtraction does not come from removing the direction of the baseline in each point. It comes from the other components of the baseline vector: subtraction removes b and projection removes only (ã · b̂) b̂. This agrees with the explanation that the category baseline adds information: the item in the other real categories has a typicality-related difference that the subtraction puts into the direction. Projection removal also keeps the transfer between prompts and the within-category values near raw (L25 between prompts: nonce projection 0.41, raw 0.46, nonce contrast 0.19). So the loss between prompts for the subtracted types also comes from the subtracted baseline vector, not from one removed direction.

Between prompts, both subtracted contrasts are below raw at all layers (L15 0.36 and 0.33 against 0.41; L25 0.22 and 0.19 against 0.46). Within a category, both subtracted contrasts are below raw (L15 0.63 and 0.64 against 0.67). This is expected: the directions are trained on contrast activations but scored on raw activations, and the in-sample raw direction fits the raw activations best.

A nonce baseline gives part of the transfer gain of the mean category contrast between categories, but not all of it. Removing only the projection onto either baseline gives almost none of the gain.
