# pole-01: pole word steering, Qwen2.5-1.5B, layer 15

## Question

Is the typicality direction causal for how the model describes an item? When
we add a typicality direction at the item, does the log-prob of typical pole
words go up and the log-prob of atypical pole words go down?

## Prompt and pole words

One prompt for each Rosch item (565 items, 10 categories):

    As an example of a CATEGORY, the ITEM is fairly BLANK

`{category}` has its determiner ("a fruit", "clothing"). The item has "the"
for count nouns and plurals, no determiner for mass nouns ("spinach").
The page shows the log-prob of each pole word at BLANK (log-softmax over the
full vocabulary). Each pole word is one Qwen2.5 token (" word").

- Positive poles: common, familiar, true, typical, representative, ideal,
  standard, ordinary
- Negative poles: weird, strange, odd, poor, unusual, peculiar, rare,
  distinctive

Pole gap: mean positive log-prob − mean negative log-prob.

## Directions

Difference of means (most typical third − least typical third) on the cached
layer 15 activations of the 15 training prompts, at the **period token**.
The core ambiguous items (`is_ambiguous_core`, 34 items) are not used for
the directions (531 items remain). All items are steered; the page can hide
the core ambiguous items.

For each activation type (raw, mean category contrast, nonce contrast):

- Own category direction: for each prompt, the difference of means of the
  items of the category; then the mean over the 15 prompts, normalised. Each
  item is steered with the direction of its own category.
- General direction: for each prompt, the difference of means pooled over all
  categories (top and bottom third of each category put together, so the
  category offsets cancel); then the mean over the 15 prompts, normalised.

Controls: 3 random unit directions (seed 0).

## Steering

At layer 15 (`hidden_states[15]`, output of block 15), at the last token of
the item only:

    h <- h + alpha * ||h|| * u

`||h||` is the norm of the unsteered residual stream at that token for that
prompt. alpha in {-1, -0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5, 1}.

Forward passes: 565 items × (1 + 9 directions × 8 nonzero alphas).

## Limitation

The directions come from the period token of other prompts ("A ITEM is an
example of a CATEGORY."), but the steering is at the last item token of a
new prompt. If the item token does not carry the same direction, a null
result does not show that the direction is not causal. A next experiment can
extract item-token activations and compare.

## Configuration

`config.yaml`. Directions use the existing activation cache
(`outputs/activation_cache/Qwen2.5-1.5B`); no new extraction is needed.

## Command

    uv run python scripts/run_pole_steering.py experiments/steering/pole-01/config.yaml

Outputs: `outputs/steering/pole-01/<run_id>/` (`results.csv`, `items.csv`,
`directions.npz`, `direction_cosines.csv`, `metadata.json`, `pole-01.html`).
A copy of the page goes to `experiments/steering/pole-01/pole-01.html`
(not committed).

## Result

Not run.

## Interpretation

-
