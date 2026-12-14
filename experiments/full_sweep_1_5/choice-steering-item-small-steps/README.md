# Steering the target item with small steps along an item-token probe: Qwen2.5-1.5B

## Question

`../choice-steering-item/` steered the last token of the target item along the period-token probe of the category, with α from −0.5 to 0.5 of ‖h‖, and found no effect beyond 50 random directions. A diagnostic at the item token (layer 16, choice prompts; see `../choice-steering-item/README.md`, Diagnostic) showed two problems with that design:

- The steps were too large. The typicality range along a probe at the item token (top third mean minus bottom third mean) is about 0.04–0.08 of ‖h‖, so α = 0.125 to 0.5 is 2 to 10 ranges, and all directions damage the choice.
- The period probe is not the item-token direction. A leave-one-out probe fitted at the item token reads typicality well (mean Spearman 0.68), but its cosine with the period probe is only about 0.18.

Here the target item is steered along a leave-one-out probe fitted at the item token, with α from −0.15 to 0.15. If the model reads the item's typicality linearly from this direction, the choice of the target (mean score) should rise with α, more than with the random directions.

## Dataset

The same as `../choice-steering/`: the 565 rated Rosch items in 10 categories (`data/processed/rosch/rosch_prompts.csv`) and the nonce category "wugawrar".

## Configuration

`config.yaml`. All settings are the same as `../choice-steering-item/config.yaml` (prompt, examples, swaps, anchors, both orders, nonce subtraction, the steered token, 50 random directions with seeds 0 to 49, `allow_tf32: true`), except:

- Probe (`probe_source: item_token_loo`): for each target item, the activation at `hidden_states[16]` of the steered token (the last token of the target in the last question) in its 6 real trials (3 anchors × 2 orders), mean over the trials. The probe of item i is the unit difference of means (most typical third minus least typical third) of the **other** items of its category. Thus the steered item is not in the fit of its own probe. The nonce trials of item i use the same probe. The probes are made at the start of the run from the same model and saved to `item_directions.npz` (directions, activations, category, item, typicality).
- α: −0.15, −0.07, −0.03, −0.01, 0, 0.01, 0.03, 0.07, 0.15 (fraction of ‖h‖). With a range of about 0.04 of ‖h‖, these are about 0.25, 0.75, 1.75 and 3.75 typicality ranges.
- The period-token probes (`directions.path`, the same file as `../choice-steering/`) are not used for steering; they give the check of the cosine between the item-token probe and the period probe.

Checks in `metadata.json` (`item_token_probe_checks`, for each category): the Spearman of the LOO projection with typicality, the typicality range along the probe of the category as a fraction of ‖h‖, the mean cosine of the LOO probes with their mean (stability), and the cosine with the period probe.

Read-outs: as `../choice-steering-item/` (score, real and nonce; Spearman, Pearson, slope and mean score; the 95% range of the random directions and p_alphas, corrected over α). The main read-out is the mean score. After the run, also compute the antisymmetric part (Δ(+α) − Δ(−α))/2 of the score from `log_probs.npz`, against the random directions; it removes the damage that is the same for both signs.

Note: the figure and the page call the probe "Category probe". Here it is the leave-one-out item-token probe of each item.

Code: `probe_source` and `item_token_probes` in `src/typicality_linearity/choice_steering_experiment.py`; `loo_probe_directions` and `token_activations` in `src/typicality_linearity/choice_steering.py`. Tests: `tests/test_choice_steering.py` (the LOO probe leaves the item out; the activations equal a full forward pass; each trial is steered with the probe of its target, the same as a full forward pass).

## Command

On Colab (a GPU with 15 GB or more). The directions file is the same as for `../choice-steering-item/` (already on Google Drive at `MyDrive/typicality-linearity/outputs/choice-steering/directions/`). After cloning or pulling the branch with this code to `/content/typicality-linearity`:

    bash /content/typicality-linearity/scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-item-small-steps/config.yaml

The run directory goes to `outputs/choice-steering-item-small-steps/qwen2-5-1-5B/<run_id>/` and is copied to `MyDrive/typicality-linearity/outputs/choice-steering-item-small-steps/qwen2-5-1-5B/`, with the log `choice-steering-item-small-steps.log`.

Time estimate: the same work as `../choice-steering-item/` (39 min on Colab) and about a minute for the item-token activations.

## Result

Not run.

## Interpretation

Not run.
