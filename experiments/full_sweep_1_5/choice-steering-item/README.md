# Steering the target item in the few-shot typicality choice: Qwen2.5-1.5B

## Question

`../choice-steering/` steered the last context token ("The"), where the answer is read out. That token does not stand for either item, so the steering there can only change how the model compares the items. Here the steered token is the target item itself. If the model reads typicality from the item's own representation at layer 16, adding the category's typicality direction to the target should make the model choose the target more (α > 0) or less (α < 0). The control is 50 random directions.

## Dataset

The same as `../choice-steering/`: the 565 rated Rosch items in 10 categories (`data/processed/rosch/rosch_prompts.csv`) and the nonce category "wugawrar".

## Configuration

`config.yaml`. All settings are the same as `../choice-steering/config_null.yaml`, except the steered token:

- Prompt, examples, swaps, anchors, both orders, nonce subtraction: as `../choice-steering/`. Score = real − nonce, each the mean over three anchors and both orders of log p(target) − log p(anchor).
- Probe: the same directions file as `../choice-steering/`. For each category, the unit difference of means (most typical third minus least typical third, all items), on the mean raw activation over the 15 training prompts at the **period token**. The probe is not fitted at the item token, because the activation cache has the period token only. A probe fitted at the item token is a possible next step (it needs a new extraction).
- Steering: layer 16 (`hidden_states[16]`), h ← h + α·‖h‖·u. Only the **last token of the target item** in the last question is steered (`steer_position: target_last`). For example, "chair" in "Question: Which is a better example of furniture, the chair or the television?". For a multi-token item it is the last token: " engine" for "fire engine", "outs" for "Brussels sprouts". The anchor is not steered. The target is the first item in one order and the second item in the other, so the steering affects different amounts of later text; the mean over both orders balances this.
- Nonce trials: the target is steered in the same way, with the direction of the test category. Thus the subtraction removes the effects of steering the item that do not depend on the category (for example, the item becoming more salient).
- α: −0.5, −0.375, …, 0.5 (9 values). Random directions: 50 (seeds 0 to 49, the same as `../choice-steering/config_null.yaml`), each at the 8 values of α that are not 0.
- `allow_tf32: true` (TF32 matrix products on the GPU; the probe and the random directions use the same setting).

Prediction. Steering every target by the same amount moves all item scores by about the same amount. Thus the main read-out is the **mean score** (metric `mean`): if the item's typicality is read from this direction, the mean score should rise with α for the probe and stay in the random-direction band. The within-category Spearman and slope are not expected to change much. They are still computed.

Null statistics (`significance.csv`): as `../choice-steering/README.md`, "Null region". For each metric, scope and α: the quantiles of the 50 random directions, a two-sided p on the change from α = 0, and p_alphas (corrected over the α values).

Check of the steered token: with the Qwen2.5 tokenizer, in all 6,660 trials the steered token is the last token of the target, and the tokens of the context up to the target are the first tokens of the full context. From the steered token to the end of the context there are 5–11 tokens (mean 6.7).

Method. The tokens before the target do not change with the setting. Each context is run once up to the target (KV cache). Then the target token, the rest of the context and the item tokens are run for all 409 settings × 2 items in one batch. A test shows that this gives the same log probabilities as a full forward pass with the same steering (tiny random Qwen2).

Code: `steer_position` in `src/typicality_linearity/choice_steering_experiment.py`, `steer_index` in `src/typicality_linearity/choice_steering.py`, and `target_end` (the character position where the target ends) in `make_trials` of `src/typicality_linearity/choice_typicality.py`. Tests: `tests/test_choice_steering.py`.

## Command

On Colab (a GPU with 15 GB or more). The directions file must be on Google Drive at `MyDrive/typicality-linearity/outputs/choice-steering/directions/qwen2-5-1-5B_L16_pooled_include.npz` (the same file as for `../choice-steering/config_null.yaml`). Then, after cloning the branch with this code to `/content/typicality-linearity`:

    bash /content/typicality-linearity/scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-item/config.yaml

The run directory goes to `outputs/choice-steering-item/qwen2-5-1-5B/<run_id>/` and is copied to `MyDrive/typicality-linearity/outputs/choice-steering-item/qwen2-5-1-5B/`, with the log `choice-steering-item.log`.

Time estimate (not measured): each row has about 8.2 tokens after the cached part (2.5 in `../choice-steering/`), so about 3 times the work of `../choice-steering/config_null.yaml`. A100 with TF32: about 1–2 h. L4: about 3–6 h.

Outputs: the same files as `../choice-steering/` (with `significance.csv`), and `metadata.json` has `steered_token_examples`: for each category, condition and order, the steered token with the two tokens before it. The figure `choice_steering_item_L16.png` is copied to `images/`, and the page `choice_steering_item.html` to this folder.

## Result

Run `20261213T135227Z_choice-steering-item-qwen2-5-1-5B` (Colab CUDA, TF32, 39 min; status completed; commit 6185da3). The steered tokens in `metadata.json` are correct (for example ", the doll" and " or the robin"; the steered token is the last one). Figure: `images/choice_steering_item_L16.png`. Page: `choice_steering_item.html`. Both were drawn with:

    uv run python scripts/plot_choice_steering_png.py outputs/choice-steering-item/qwen2-5-1-5B/20261213T135227Z_choice-steering-item-qwen2-5-1-5B --out experiments/full_sweep_1_5/choice-steering-item/images/choice_steering_item_L16.png
    uv run python scripts/plot_choice_steering_page.py outputs/choice-steering-item/qwen2-5-1-5B/20261213T135227Z_choice-steering-item-qwen2-5-1-5B --name choice_steering_item.html --out experiments/full_sweep_1_5/choice-steering-item/choice_steering_item.html

Mean over the categories, include. Probe value, 95% range of the 50 random directions, and p_alphas (corrected over α):

| Score | Metric | Base (α = 0) | α = −0.5 | α = +0.5 |
|:-|:-|-:|:-|:-|
| Score (real − nonce) | Spearman | 0.479 | 0.439 [0.367, 0.485], p 1.0 | 0.360 [0.327, 0.466], p 0.11 |
| Score (real − nonce) | Slope | 0.389 | 0.298 [0.227, 0.385], p 0.92 | 0.254 [0.206, 0.359], p 0.29 |
| Score (real − nonce) | Mean | 0.206 | −0.000 [−0.598, 0.563], p 0.92 | −0.093 [−0.377, 0.477], p 0.76 |
| Real | Mean | 0.274 | −0.242 [−1.067, 0.949], p 0.76 | −0.108 [−0.745, 0.659], p 0.90 |
| Nonce | Mean | 0.068 | −0.242 [−0.475, 0.405], p 0.52 | −0.014 [−0.489, 0.234], p 0.98 |

Mean score by category (one panel per category, the probe against the random-direction band): `images/choice_steering_item_L16_mean_by_category.png`, drawn with:

    uv run python scripts/plot_choice_steering_png.py outputs/choice-steering-item/qwen2-5-1-5B/20261213T135227Z_choice-steering-item-qwen2-5-1-5B --per-category mean --out experiments/full_sweep_1_5/choice-steering-item/images/choice_steering_item_L16_mean_by_category.png

In that figure no category has a significant point. The probe is at the edge of the band in toy (rises at α = +0.125 to +0.375), clothing (falls at α ≥ +0.375) and furniture (falls at α ≤ −0.375).

- No metric or score kind is significant for the mean over the categories at any α (smallest p_alphas: score Spearman at +0.5, 0.11).
- Mean score (the main read-out): it does not rise with α. With the probe it falls on both sides (0.21 at 0, 0.00 at −0.5, −0.09 at +0.5), the same as the median of the random directions. The real mean score also falls on both sides. The random directions move the mean score much more than at the last context token (95% range about ±0.6 nats at |α| = 0.5, against about ±0.07 there): a push on the target item changes how much the model prefers it, but the sign depends on the direction, and the probe is not special.
- Spearman and slope: they fall at large |α| for the probe and the random directions alike, and the probe stays in the band. The fall at α > 0 is a little larger than the random median, but not significant.
- Per category: 11 of 120 (category, score kind, metric) groups have p_alphas < 0.05 at some α (about 6 expected by chance, and the metrics of one group are correlated): toy slope at −0.5 (score and real), vegetable real at +0.5, furniture score at +0.5 (Spearman, Pearson and slope fall by about 0.22), vehicle nonce at −0.5, tool nonce mean at −0.5. No consistent pattern.
- Compared with `../choice-steering/` (the last context token, the same probe and the same random directions): there, the fall of the score Spearman at α = −0.5 was significant (0.320, p 0.02). Here, at the target item, it is 0.439 (p 1.0).

## Diagnostic: typicality at the item token

Is typicality linear along the period probe u at the steered token? Layer 16 activations at the last token of the target, in the choice prompts (median anchor, both orders, mean of the orders), for each of the 565 items. Run locally (MPS, 9 min) with a script outside the repository; not reproducible from the repository (the same computation is now `item_token_probes` in `choice_steering_experiment.py`).

| | Real | Nonce |
|:-|-:|-:|
| Spearman(projection on u, typicality), mean over categories | +0.65 | +0.41 |
| Categories with p < 0.05 against 50 random directions | 9 of 10 (not weapon) | 8 of 10 (weapon is negative, −0.53) |
| Spearman of a LOO thirds probe fitted at the item token | +0.68 | +0.61 |
| Cosine of the item-token probe (all items) with u | +0.18 | +0.11 |
| Typicality range along u (top minus bottom third), fraction of ‖h‖ | 0.01–0.08 (most 0.04–0.06) | |

The projection on u is partly in-sample (u was fitted on the same items at the period token), so +0.65 can be too high; the LOO value is not. The log-probabilities also show no implementation error: at α = 0 the log p equal those of `../choice-steering/config_null.yaml` (mean |difference| 0.001, TF32), and every direction (probe and random) lowers log p(target) and raises log p(anchor) by about 0.2 to 0.3 nats. The antisymmetric part of the choice, (Δ(+α) − Δ(−α))/2, is positive for the probe (+0.12 nats at |α| = 0.25), but the random directions give |0.14| (median) and up to 0.47 (95%), so it is not significant.

## Interpretation

- Adding the category's period-token typicality direction to the target item at layer 16 does not make the model choose the target more (α > 0) or less (α < 0) than a random direction of the same size. So there is no evidence that the model reads the item's typicality from this direction at the item token.
- The effect of the probe at the last context token (`../choice-steering/`) does not come from the item representation. It is more likely a change to how the model compares the items at the answer token.
- The diagnostic: typicality is linear along u at the item token (Spearman 0.65), but the α steps were 2 to 10 typicality ranges, so every direction damages the choice, and a probe fitted at the item token is mostly in another direction (cosine 0.18). Follow-up: `../choice-steering-item-small-steps/`.
- Possible reasons for the null result: (1) the probe was fitted at the period token after the item, not at the item token, and the item token may use a different direction; (2) the model may read typicality from the item's earlier tokens or from later positions (the period-token probe direction is a property of the full sentence); (3) only the last token of the target is steered, and later layers can partly correct it. A probe fitted at the item token (a new extraction of item-token activations) would test (1).
