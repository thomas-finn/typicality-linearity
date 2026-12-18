# Steering all tokens of the target item along the leave-one-out period probe, with a null region of 50 random directions, layers 10, 11, 12, 15 and 22: Qwen2.5-1.5B

## Question

`../choice-steering-item-fixed/` steered the last token of the target item along the leave-one-out period probe of its category, with no random directions (sanity check). Here all tokens of the target item are steered. Does this change the choice of the target more than a random direction of the same size? At which of layers 10, 11, 12, 15 and 22?

## Dataset

The same as `../choice-steering-item-fixed/`: the 565 rated Rosch items in 10 categories (`data/processed/rosch/rosch_prompts.csv`) and the nonce category "wugawrar". The choice prompts are the same as in `../choice-steering/` (question format, three solved examples, three anchors, both orders).

## Configuration

One config per layer, `config_L<layer>.yaml` (layers 10, 11, 12, 15, 22). Layers 10 and 12 were added after the first three configs. They differ only in `layer`. Each one is the same as `../choice-steering-item-fixed/config_L<layer>_target_last.yaml`, with these changes:

- `steer_position: target_all`: each token of the target item in the last question is steered, h_t ← h_t + α·‖h_t‖·u, with the norm of each token (" fire" and " engine" for "fire engine"). The nonce trials are steered in the same way. Checked with the Qwen tokenizer on all 6,660 trials: the steered tokens decode to the target item in all trials. Tokens per target: 1 (3,724 trials, 56%; the same as `target_last`), 2 (2,144), 3 (736), 4 (44), 5 (12).
- `n_random_directions: 50`: random unit directions with seeds 0 to 49 (`directions.random_seed + k`), the same for all items, at each α that is not 0. At α = 0 all directions are the same.
- `row_batch_size: 1024`: all 818 rows of a context (9 probe + 400 random settings, × 2 items) in one forward pass (as `../choice-steering-item-small-steps/`).
- `output_dir`, `png_name`, `copy_png_to`, and a page (`html_name`, `copy_html_to`).

Not changed: probe (`period_loo`), α (−0.3 to 0.3, steps of 0.075), score (real − nonce), metrics.

Directions: the files of `../choice-steering-item-fixed/` are used again (`outputs/choice-steering-item-fixed/directions/qwen2-5-1-5B_L<layer>_period_loo.npz` and `.json`, made 2026-12-16). There is no new directions step.

Significance (all in the run directory):
- `random_directions.npz`: the 50 random vectors (`name`, `seed`, `vector` (50, 1536)), the vectors that were steered.
- `item_scores.npz`: real, nonce and score of each item for each direction and α.
- `significance.csv`: two-sided, for each metric, scope and α: the 95% range of the random directions, p and p_alphas (corrected over α).
- `one_sided.csv`: one-sided test of the mean score (the prediction: the choice of the target rises with α). p at each α, p_alphas (corrected over α) and the antisymmetric part at each |α|. Main read-out: `p_alphas` of scope `mean`.

The smallest p with 50 random directions is 1/51 ≈ 0.02.

Code: `steer_position: target_all` (`target_first_index` in `src/typicality_linearity/choice_steering_experiment.py`; `first_token_index`, `n_steered` of a job and the hook in `src/typicality_linearity/choice_steering.py`), and `n_random_directions`, `save_random_directions` and `one_sided_rows`. Tests in `tests/test_choice_steering.py`: `test_steered_log_probs_steer_several_tokens`, `test_first_token_index`, `test_score_trials_with_period_loo_probes[target_all]` (against a full forward pass) and `test_run_end_to_end`.

## Command

1. Directions: on Drive already if `../choice-steering-item-fixed/` ran on Colab. If not, copy the `.npz` and `.json` of layers 10, 11, 12, 15 and 22 to `MyDrive/typicality-linearity/outputs/choice-steering-item-fixed/directions/`.

2. On Colab (a GPU with 15 GB or more). Push the branch with this code, clone or pull it to `/content/typicality-linearity`, mount Drive, then in a `%%bash` cell (in a `!` line, IPython changes the braces):

       %%bash
       cd /content/typicality-linearity
       bash scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-lesswrong/config_L{11,15,22}.yaml

   Layers 10 and 12:

       %%bash
       cd /content/typicality-linearity
       bash scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-lesswrong/config_L{10,12}.yaml

Each run directory goes to `outputs/choice-steering-lesswrong/qwen2-5-1-5B/L<layer>/<run_id>/` and is copied to Drive, with the log `choice-steering-lesswrong_config_L<layer>.log`.

Time estimate (not measured): `../choice-steering-item-small-steps/` (818 rows per context, Colab) took 38 min. Here the rows start at the first target token, so they are 0 to 4 tokens longer: about 40 min per layer, 2 h for the three layers (layers 11, 15, 22), 80 min for layers 10 and 12. Do not run on the Mac (16 GB): 818 rows per context do not fit.

## Result

Not run yet.

## Interpretation

Not run yet.
