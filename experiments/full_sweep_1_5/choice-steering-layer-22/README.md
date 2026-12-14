# Steering the target item with small steps along an item-token probe at layer 22: Qwen2.5-1.5B

## Question

`../choice-steering-item-small-steps/` steered the last token of the target item at layer 16 along a leave-one-out probe fitted at that token, with α from −0.15 to 0.15. The mean score rose with α in 9 of 10 categories, at the edge of the random-direction band (directional measure p = 0.06). Is the effect the same, larger or absent at layer 22, later in the network? `../choice-steering-layer-10/` asks the same question at layer 10. Together, the three layers show where in the network the item representation can change the choice.

## Dataset

The same as `../choice-steering/`: the 565 rated Rosch items in 10 categories (`data/processed/rosch/rosch_prompts.csv`) and the nonce category "wugawrar".

## Configuration

`config.yaml`. All settings are the same as `../choice-steering-layer-10/config.yaml` and `../choice-steering-item-small-steps/config.yaml`, except the layer:

- Layer 22 (`hidden_states[22]`, the output of block 21, of 28 blocks): the item-token probes are fitted at layer 22, and the steering is at layer 22.
- Steered token, probe (`probe_source: item_token_loo`, leave one out, from the 6 real trials of each item), nonce trials, α (−0.15, −0.07, −0.03, −0.01, 0, 0.01, 0.03, 0.07, 0.15 of ‖h‖), 50 random directions (seeds 0 to 49), `allow_tf32: true`: unchanged.
- The period probes (`directions.path`) are the layer 22 probes, used only for the cosine check in `metadata.json`. Made from the activation cache (no model) with:

      uv run python scripts/make_choice_steering_directions.py experiments/full_sweep_1_5/choice-steering-layer-22/config.yaml

  Output: `outputs/choice-steering/directions/qwen2-5-1-5B_L22_pooled_include.npz` (and `.json`). This file is not in git.

Note: ‖h‖ and the typicality range along the probe are different at layer 22. α is a fraction of ‖h‖ at layer 22. `metadata.json` (`item_token_probe_checks`) gives the range as a fraction of ‖h‖ for each category; at layer 16 it was 0.21 to 0.34, so α = 0.15 was about half a range.

Check of the α range before the run (activation cache only, no model). At the period token, ‖h‖ is 41, 54 and 105 at layers 10, 16 and 22, but the typicality range along the in-category probe grows with it: the range is 0.058, 0.061 and 0.065 of ‖h‖ (mean over categories). At layer 16, the range at the item token was 4.9 times the range at the period token (0.21 to 0.34 of ‖h‖). With the same factor, the estimate at layer 22 is about 0.32 of ‖h‖, so α = 0.01 to 0.15 is about 0.03 to 0.47 ranges (layer 16: 0.04 to 0.53). Dimension 1421 has about 0.55 of ‖h‖ at all three layers, so it does not change the scale of α at layer 22 more than at layer 16. Thus the α values are not changed. `item_token_probe_checks` in `metadata.json` gives the measured range at the item token.

Read-outs: as `../choice-steering-item-small-steps/`. Main read-out: the mean score by category (`scripts/plot_choice_steering_png.py --per-category mean`) and the directional measure (Δ(+α) − Δ(−α))/2 against the random directions.

## Command

1. Copy the layer 22 directions file to Google Drive: `outputs/choice-steering/directions/qwen2-5-1-5B_L22_pooled_include.npz` and `.json` to `MyDrive/typicality-linearity/outputs/choice-steering/directions/`.
2. On Colab (a GPU with 15 GB or more), after cloning or pulling the branch with this code to `/content/typicality-linearity`:

       bash /content/typicality-linearity/scripts/colab_run_choice_steering.sh experiments/full_sweep_1_5/choice-steering-layer-22/config.yaml

The run directory goes to `outputs/choice-steering-layer-22/qwen2-5-1-5B/<run_id>/` and is copied to `MyDrive/typicality-linearity/outputs/choice-steering-layer-22/qwen2-5-1-5B/`, with the log `choice-steering-layer-22.log`.

Time estimate: less than the layer 10 run (about 40 min). The forward passes start at layer 22 and go through 6 blocks, not 12 or 18.

## Result

Not run.

## Interpretation

Not run.
