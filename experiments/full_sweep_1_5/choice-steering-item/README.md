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

Not run.

## Interpretation

Not run.
