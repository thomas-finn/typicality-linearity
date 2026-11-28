# grading-01: grading steering, Qwen2.5-1.5B, layer 15

## Question

Is the typicality direction causal for the score that the model gives to an
item? When we add a typicality direction at the item, does the probability
move to the typical end of the scale (1 = typical, 7 = atypical), thus
does the expected score go down?

All settings (directions, steering, alphas, random controls) are the same as
`pole-01`. Only the prompt and the read-out are different.

## Prompt and scores

One prompt for each Rosch item (565 items, 10 categories):

    How good of an example of CATEGORY is ITEM? The score between 1 (typical) and 7 (atypical) would be BLANK

`{category}` has its determiner ("a fruit", "clothing"). The item has "a" or
"an" for count nouns and no determiner for mass nouns and plurals; plurals
take "are" ("How good of an example of clothing are pants?").

Tokens: Qwen2.5 puts each digit in its own token and the space before a
digit in a separate token (" 5" is " " + "5"). Thus the context keeps the
space before BLANK ("... would be "), and we read the digit tokens "1" to "7"
at the last token (the space). This is checked for each prompt.

Read-outs, from the log-prob of each score (log-softmax over the full
vocabulary):

- expected score: sum of score × p(score), with p normalised over the 7
  scores
- score mass: total probability of the 7 scores (not normalised). It shows
  if the model gives a score as the next token at all.

The prompt names the ends of the scale: 1 is typical and 7 is atypical (as
in Rosch's scale, where 1 is a very good example). Thus a low score is
typical, and if the direction is causal for typicality, a positive alpha
lowers the expected score. At alpha = 0, the Spearman correlation of the
expected score with typicality (−rating z-score) must be negative if the model
uses the scale as the prompt says.

## Directions

The same as `pole-01`: difference of means (most typical third − least
typical third) on the cached layer 15 activations of the 15 training prompts
at the **period token**. Core ambiguous items (34) are not used for the
directions. Own category direction and general direction, for raw, mean
category contrast and nonce contrast. Controls: 3 random unit directions
(seed 0).

## Steering

At layer 15 (`hidden_states[15]`), at the last token of the item only
(the token before "?"):

    h <- h + alpha * ||h|| * u

alpha in {-1, -0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5, 1}.

Forward passes: 565 items × (1 + 9 directions × 8 nonzero alphas), the same
as `pole-01`.

## Configuration

`config.yaml`. Directions use the existing activation cache
(`outputs/activation_cache/Qwen2.5-1.5B`); no new extraction is needed.

## Command

    uv run python scripts/run_grading_steering.py experiments/steering/grading-01/config.yaml

Outputs: `outputs/steering/grading-01/<run_id>/` (`results.csv`, `items.csv`,
`summary.csv`, `directions.npz`, `direction_cosines.csv`, `metadata.json`,
`grading-01.html`). A copy of the page goes to
`experiments/steering/grading-01/grading-01.html` (not committed).

`summary.csv` has one row for each direction, alpha and item set (all, or
without the core ambiguous items): mean expected score, mean change from
alpha 0, fraction of items whose expected score goes up, mean score mass and
Spearman correlation of the expected score with typicality.

## Result

Not run.

## Interpretation

-
