# Steering the target item along the leave-one-out period probe, layers 8 to 22 (sanity check): Qwen2.5-1.5B

## Question

The period probe is the typicality direction of the earlier probe experiments. It is fitted at the final period over the 15 Rosch prompt formats, to isolate the item–category signal. If we add this direction to the target item in the few-shot typicality choice, does the choice of the target rise with α (more typical) and fall with α < 0? Is the effect different at layers 8 to 22?

`../choice-steering-item/` used this probe at the target item only at layer 16, with steps of ±0.5 of ‖h‖. It fitted the probe on all items of the category, so the probe contained the steered target. Here the probe of each target is fitted without the target.

This first run is a sanity check: the probe only, no random directions. It shows if the probe moves the choice at all, and how much, before a run with a null region.

## Dataset

- The 565 rated Rosch items in 10 categories (`data/processed/rosch/rosch_prompts.csv`) and the nonce category "wugawrar". The choice prompts are the same as in `../choice-steering/` (question format, three solved examples, three anchors, both orders).
- For the probes: the activation cache of the 15 training prompt formats at the period token, layers 0 to 28 (`outputs/activation_cache_full`, as `../eval_prompts/`).

## Configuration

One config per layer, `config_L<layer>_target_last.yaml`. They differ only in `layer`.

- First batch: layers 10, 16 and 22.
- Second batch: layers 8, 9, 11, 12, 13, 14, 15, 17, 18, 19, 20 and 21 (all layers from 8 to 22 that are not in the first batch).

- Steered token (`steer_position: target_last`): the last token of the target item in the last question, in both orders (as `../choice-steering-item/`; " engine" for "fire engine"). The nonce trials are steered in the same way.
- Probe (`probe_source: period_loo`): for each target item i, the difference of means (most typical third minus least typical third) of the OTHER items of i's category, on the mean raw activation of each item over the 15 formats at the period token, made a unit vector. The recipe is the same as the period probe of `../choice-steering/`, but leave one out. The nonce trials use the same probe as the real trials.
- Steering: h ← h + α·‖h‖·u at `hidden_states[layer]`, at the steered token only.
- α: −0.3, −0.225, −0.15, −0.075, 0, 0.075, 0.15, 0.225, 0.3 (equal steps of 0.075).
- No random directions (`n_random_directions: 0`): 9 settings, 18 rows per context. There is no `significance.csv` and no page.
- Score and evaluation: as `../choice-steering/` (real, nonce, score = real − nonce; Spearman, Pearson, slope, mean score, for each category and the mean over the categories). Main read-out: the mean score against α (`summary.csv`, metric `mean`).

Directions: one file per layer: `outputs/choice-steering-item-fixed/directions/qwen2-5-1-5B_L<layer>_period_loo.npz` (and `.json`), not in git. Each file has the category probes (`probe`, all items: identical to `outputs/choice-steering/directions/qwen2-5-1-5B_L{layer}_pooled_include.npz`), the random direction of seed 0 (not used) and the leave-one-out probes (`item_probe`, `item_category`, `item_text`). The run finds the probe of a target by its category and item text.

Check of the directions (`item_probe_cosine_with_category_probe` in the json): the cosine of a leave-one-out probe with the probe of all items of its category is 0.97 to 1.00 (mean by category), at least 0.94. Removing one item changes the direction very little.

Code: `probe_source: period_loo` in `src/typicality_linearity/choice_steering_experiment.py` (`loo_arrays`, `period_loo_probes`), and `n_random_directions: 0`. Tests: `test_make_directions_writes_period_loo_probes`, `test_score_trials_with_period_loo_probes` and the probe-only part of `test_run_end_to_end` in `tests/test_choice_steering.py`.

## Command

1. The directions (done 2026-12-16 for all 15 layers, about a minute each, activation cache only, no model):

       for L in 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22; do uv run python scripts/make_choice_steering_directions.py experiments/full_sweep_1_5/choice-steering-item-fixed/config_L${L}_target_last.yaml; done

2. Optional quick check on the Mac, one category at layer 10 (about 1/10 of the trials):

       uv run python scripts/run_choice_steering.py experiments/full_sweep_1_5/choice-steering-item-fixed/config_L10_target_last.yaml --categories toy

3. The runs on Colab (a GPU with 15 GB or more). Copy the directions files (`.npz` and `.json`) to `MyDrive/typicality-linearity/outputs/choice-steering-item-fixed/directions/`, clone or pull the branch with this code to `/content/typicality-linearity`, mount Drive, then in a `%%bash` cell (in a `!` line, IPython changes the braces):

       %%bash
       cd /content/typicality-linearity
       bash scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-item-fixed/config_L{10,16,22}_target_last.yaml

   Second batch:

       %%bash
       cd /content/typicality-linearity
       bash scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-item-fixed/config_L{8,9,11,12,13,14,15,17,18,19,20,21}_target_last.yaml

   Or on the Mac, one config at a time:

       uv run python scripts/run_choice_steering.py experiments/full_sweep_1_5/choice-steering-item-fixed/config_L10_target_last.yaml

Each run directory goes to `outputs/choice-steering-item-fixed/qwen2-5-1-5B/L<layer>_target_last/<run_id>/` (on Colab also copied to Drive, with the log `choice-steering-item-fixed_config_L<layer>_target_last.log`).

Time estimate (not measured): 6,660 contexts per layer, each one cached pass of the context and one pass of 18 rows.
- Colab: about 9 min per layer (measured, first batch). The second batch (12 layers): about 1 h 50 min.
- Mac (MPS): the first run of `../choice-steering/` (34 rows, steered at " The") took 85 min. Here the rows are longer (from the target to the end of the context), so about 1.5 to 2 h per layer. The quick check of one category: about 10 to 15 min.

## Result

Not run yet.

## Interpretation

Not run yet.
