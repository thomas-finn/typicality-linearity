# Rosch global direction on the Castro evaluation prompts: Qwen2.5-7B

## Question

The same as `../qwen2-5-1-5B-castro/`, for Qwen2.5-7B. Does the 7B typicality direction, trained on the raw activations of all Rosch items, categories and prompt formats, grade the Castro (2021) items inside each Castro category, measured against `total_all`, `first_all` and `rank_all`? How do the results compare with 1.5B (L15, thirds, include, mean over prompts and categories: about 0.2), and is the weak result for natural kinds the same?

## Dataset

- Training: the 565 rated Rosch pairs, raw activations of Qwen2.5-7B (the target rows of `data/processed/rosch/rosch_mean_cat_contrast.csv`), the 15 training prompt formats, layers 10, 15, 20, 25, period token.
- Evaluation: the 1,561 Castro items in 70 categories, `data/processed/castro/castro_eval.csv`, prompts `castro_eval_1` to `castro_eval_3`. See `data/processed/castro/README.md`.

Activation cache (checked 2026-11-28, `outputs/activation_cache/Qwen2.5-7B/`):
- 10 of the 15 Rosch training entries are in the cache (activation run `20261110T145109Z`).
- 5 entries are not in the cache: `rosch_typ_frame_1`, `rosch_typ_frame_3`, `rosch_hedge_1`, `rosch_hedge_2`, `rosch_hedge_3`. These prompts changed on 2026-11-18 (plural agreement, see `data/processed/rosch/README.md`), so the cache key changed. The run extracts them with the model (5 × 5,650 rows).
- The 3 Castro entries are not in the cache. The run extracts them with the model (3 × 1,561 rows).

The entries that the run makes are the same entries as a rerun of `experiments/activations/qwen2-5-7B/` would make for `rosch_mean_cat_contrast.csv`, so the other 7B experiments can use them.

## Configuration

`config.yaml`. The same as `../qwen2-5-1-5B-castro/config.yaml`, with these changes:

- `model: Qwen/Qwen2.5-7B`. Layers 10, 15, 20, 25 are at the same depth as for 1.5B (both have 28 blocks).
- `batch_size: 64` (1.5B: 16), as in `experiments/activations/qwen2-5-7B/`.
- `experiment`, `title`, `output_dir`, `html_name`.

All other settings are the same: raw activations only, the page 3 direction (difference of means pooled over categories, `per_category`, mean over the 15 prompts), Castro stat signs (`total_all` +1, `first_all` +1, `rank_all` −1), Spearman and Pearson in each Castro category then the mean, 3 ambiguity settings × 4 layers × 3 group sizes, float32, prefix token `<|endoftext|>`, seed 0.

## Command

Not for the local 16 GB Mac: the float32 weights are about 30 GB. Use a CUDA GPU with 40 GB or more (A100, H100); a 22 GB L4 gave out of memory in the activation step. From the repository root, on the GPU machine, with the 10 cached Rosch entries in `outputs/activation_cache/Qwen2.5-7B/`:

    uv run python scripts/run_castro_probes.py experiments/probes/over-categories-prompts/qwen2-5-7B-castro/config.yaml

Estimated time: about 10-15 min on an A100 for the 8 new entries (32,933 prompts), and a few minutes for the probes. Disk: about 1.9 GB for the new cache entries (32,933 × 4 layers × 3584 × 4 bytes).

After the run, copy back to the local machine:
- the 8 new entries in `outputs/activation_cache/Qwen2.5-7B/` (`rosch_typ_frame_1_*`, `rosch_typ_frame_3_*`, `rosch_hedge_*`, `castro_eval_*`, the `.npz` and `.json` files)
- `outputs/probes/global-direction/over-categories-prompts/qwen2-5-7B-castro/<run_id>/`

Later runs read all activations from the cache, so they can run on the local machine without the model.

Outputs and page: the same as `../qwen2-5-1-5B-castro/` (`scores.npz`, `axes.json`, `summary.csv`, `qwen2-5-7B-castro.html`, with a copy in `experiments/probes/over-categories-prompts/`).

## Result

Not run.

## Interpretation

Not run.
