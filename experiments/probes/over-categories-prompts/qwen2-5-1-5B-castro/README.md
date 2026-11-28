# Rosch global direction on the Castro evaluation prompts: Qwen2.5-1.5B

## Question

Does the typicality direction trained on all Rosch items, categories and prompt formats transfer to new items, new categories and new prompt formats? Does its score on the Castro (2021) evaluation prompts follow the Castro production stats (`total_all`, `first_all`, `rank_all`) inside each Castro category?

## Dataset

- Training: the 565 rated Rosch pairs, raw activations (the target rows of `data/processed/rosch/rosch_mean_cat_contrast.csv`), the 15 training prompt formats, layers 10, 15, 20, 25, period token. These activations are already in the cache.
- Evaluation: the 1,561 Castro items in 70 categories, `data/processed/castro/castro_eval.csv`, prompts `castro_eval_1` to `castro_eval_3` (the Rosch evaluation templates). See `data/processed/castro/README.md`. These activations are not yet in the cache: the first run extracts them with the model (3 × 1,561 prompts).

## Configuration

`config.yaml`.

- Only raw activations, for training and for scoring. No baselines.
- Direction: the page 3 direction of `../qwen2-5-1-5B/`. For each training prompt, the difference of means pooled over categories (`over_categories_groups: per_category`: the most and least typical 1/n of the items of each Rosch category, put together), then the mean over the 15 prompts. Trained on all Rosch items (not cross-validated); the Castro items are never used for training.
- Score: x_raw · direction on each Castro prompt, raw and z-scored in each Castro category.
- Castro typicality = sign × stat: `total_all` +1, `first_all` +1, `rank_all` −1 (a low mean output position is typical). An empty `first_all` is 0 (see the data README).
- Metrics: Spearman and Pearson between the score and the typicality, in each Castro category, then the mean over the 70 categories. A category where the stat is constant gives NaN and is left out of the mean (`n_categories` in `summary.csv`). No Wilcoxon AUC: its extreme groups are not well defined with the many ties of `first_all`.
- Settings: ambiguity of the Rosch training items (include / exclude core / exclude extended; the Castro items are all kept) × layer (4) × difference of means (halves / thirds / quarters) = 36 directions.

## Command

From the repository root:

    uv run python scripts/run_castro_probes.py experiments/probes/over-categories-prompts/qwen2-5-1-5B-castro/config.yaml

The first run loads Qwen2.5-1.5B to extract the Castro activations (batch 16, the device from `device: auto`); later runs read them from the cache.

Outputs in `outputs/probes/global-direction/over-categories-prompts/qwen2-5-1-5B-castro/<run_id>/`: `config.yaml`, `metadata.json`, `scores.npz` and `axes.json` (`scores_raw`, `scores_z`, `metrics_by_category`, `metrics`), `summary.csv` (one row per setting, Castro prompt, stat and metric) and `qwen2-5-1-5B-castro.html`, with a copy in `experiments/probes/over-categories-prompts/` (in `.gitignore`).

The page has one scatter plot per Castro prompt. Selectors: horizontal axis (`total_all`, `first_all`, `rank_all`; the `rank_all` axis is reversed so typical items are on the right), Castro category (all categories or one), score (z-scored in each category or raw), layer, ambiguous Rosch items, difference of means. Each panel shows Spearman and Pearson: the mean over the categories, or the value in the selected category.

## Result

Run `20261125T203819Z` (2026-11-25, 4 min 48 s, MPS), status completed. Rosch activations from the cache; the 3 Castro entries extracted with the model and now cached. Git `ee3f73c` with uncommitted changes (`dirty: true`: the Castro files are not yet committed). No NaN category values (no stat is constant in a category).

L15, thirds, include, Spearman, mean over the 70 Castro categories. Columns: `total_all` / `first_all` / `rank_all`.

| Prompt | Spearman | Pearson |
|:-|:-|:-|
| `castro_eval_1` ("A ITEM is a kind of CATEGORY.") | 0.20 / 0.17 / 0.15 | 0.22 / 0.16 / 0.16 |
| `castro_eval_2` ("…what comes to mind first for me is a ITEM.") | 0.32 / 0.36 / 0.35 | 0.37 / 0.38 / 0.39 |
| `castro_eval_3` (negated) | 0.11 / 0.10 / 0.04 | 0.13 / 0.11 / 0.06 |

- Layers (include, thirds, mean over the 3 prompts, `total_all` / `first_all` / `rank_all`): L10 0.18 / 0.19 / 0.17, L15 0.21 / 0.21 / 0.18, L20 0.14 / 0.16 / 0.16, L25 0.12 / 0.12 / 0.14.
- Difference of means (L15, include, mean over prompts): halves 0.23 / 0.22 / 0.20, thirds 0.21 / 0.21 / 0.18, quarters 0.26 / 0.25 / 0.22.
- Removing ambiguous Rosch items helps a little, mostly on `castro_eval_1` (`total_all`: include 0.20, exclude core 0.23, exclude extended 0.23).
- By category (L15, thirds, include, `total_all`, Spearman, mean over prompts): 58 of 70 categories (83%) are above 0. Best: color 0.57, herb 0.57, part of speech 0.57, sport 0.54, type of dance 0.48. Worst: thing that makes noise −0.19, part of the human body −0.12, four-footed animal −0.10, vegetable −0.10, relative −0.09. Categories also in Rosch: sport 0.54, carpenter's tool 0.40, bird 0.34, weapon 0.21, fruit 0.20, type of vehicle 0.20, toy 0.17, article of clothing 0.16, article of furniture 0.12, vegetable −0.10.
- Reference: the same direction on the Rosch evaluation prompts (page 3 of `../qwen2-5-1-5B/`, run `20261120T151754Z`, raw, L15, thirds, include) is 0.55, but those are the training items in new formats.

## Interpretation

The Rosch direction transfers to new items, new categories and new prompt formats, but weakly: about 0.2 mean Spearman over the 70 Castro categories at L15, against 0.55 for the Rosch items in new formats. Positive values in most categories, also in abstract categories with no Rosch counterpart (color, part of speech, science), suggest the direction is not only specific to the 10 Rosch categories. The layer profile is the same as for Rosch (L15 best, L20–25 lower).

The prompt format has a large effect. `castro_eval_2` ("what comes to mind first") is best, and is the only prompt where `first_all` and `rank_all` (order of production) are at or above `total_all`. That prompt is close to the Castro production task, so part of its signal can be availability, not only typicality. The negated `castro_eval_3` is near chance, as `rosch_eval_3` was the weakest Rosch evaluation prompt (0.27).

Caution: production frequency is not the same measure as the Rosch goodness-of-example rating, so a low value can come from the measure and not only from the direction. Categories with a negative value are mostly broad or open categories (thing that makes noise, part of the human body, relative), where production frequency follows salience more than typicality. Vegetable is negative in Castro but is a training category in Rosch; this is worth a check (item overlap and the grammar of mass items such as "broccoli").
