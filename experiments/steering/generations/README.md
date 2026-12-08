# generations: generation steering, Qwen2.5-1.5B, layers 10, 15, 20, 25, six categories

## Question

Does the effect of comma steering along the general typicality direction
(previous run, bird: positive alpha at layer 25 gives more typical birds)
generalise to other categories? Two more Rosch categories (weapon,
clothing) and three Castro categories (city, color, flower), each primed
with typical or atypical members.

## Initial prompts

"Here is a list of CATEGORY: m1, m2, m3," with three typical or three
atypical primed members. 6 categories × 2 primings = 12 prompts.

| Category | Source | Typical primed | Atypical primed |
|:-|:-|:-|:-|
| bird | Rosch | robin 1.02, sparrow 1.18, bluejay 1.29 | penguin 4.53, emu 4.38, ostrich 4.12 |
| weapon | Rosch | gun 1.03, pistol 1.07, revolver 1.09 | whip 3.11, slingshot 3.29, axe 3.34 |
| clothing | Rosch | pants 1.12, shirt 1.14, dress 1.14 | hat 4.20, glove 4.53, apron 4.57 |
| city | Castro | New York City 0.61, Los Angeles 0.36, Chicago 0.32 | Tampa 0.06, Cleveland 0.06, Charlotte 0.05 |
| color | Castro | blue 0.97, red 0.96, green 0.92 | lavender 0.07, gold 0.06, beige 0.06 |
| flower | Castro | rose 0.89, tulip 0.53, daisy 0.50 | marigold 0.07, geranium 0.05, hydrangea 0.05 |

Rosch numbers: typicality rating (1 = most typical). Castro numbers:
`total_all`, the proportion of participants who listed the item (Castro has
no typicality ratings; production frequency is a proxy).

Choice of the primes:

- Typical: the 3 most typical (Rosch) or most listed (Castro) items.
- Atypical, Rosch: low-rated items that are still clear members (as
  penguin for bird). The lowest-rated weapon and clothing items are not
  really members (weapon: screwdriver 5.40, glass 5.60, shoe 6.23;
  clothing: necklace 6.21, bracelet 6.24, cane 6.25), so they are not used.
- Atypical, Castro: the 3 least listed items. Flower: "mum" (0.06) is not
  used because it is ambiguous.

Each prompt has the prefix token `<|endoftext|>` at index 0, as in the
activation extraction. Each prompt has 3 comma tokens and ends with ",".

In the config, each initial prompt has a `category`, a `priming` and a
`prompt`.

## Directions

Typicality direction: for each steering layer (10, 15, 20, 25), the general direction on the raw
cached activations of the 15 training prompts at the **period token** (the
same as the `general/raw` direction of pole-01, at each layer):
for each prompt, the difference of means (most typical third − least typical
third) pooled over all categories, so the category offsets cancel; then the
mean over the 15 prompts, normalised. The core ambiguous items are not used
(531 of 565 items). The cosine between the directions of next layers is about
0.5 (10–15: 0.50, 15–20: 0.52, 20–25: 0.47).

Random direction (control; not used in this run, `direction_kinds:
[typicality]`): for each steering layer, a Gaussian vector
normalised to unit length, from the random numbers of (seed 0, layer). It is
steered with the same alphas, so the added vector has the same size as for
the typicality direction. If a change also occurs with the random direction,
it comes from the size of the vector and not from typicality.

## Steering

At `hidden_states[layer]` (output of block `layer`):

    h <- h + alpha * ||h|| * u

`||h||` is the norm of h at the steered token, just before the vector is
added. alpha in {±0.5, ±0.4, ±0.3, ±0.2, ±0.15, ±0.1, ±0.05, 0}: a finer
grid than before, without ±1 (the text broke at ±1 in the previous run).

Steer mode `commas`: each comma token, in the prompt (the 3 commas after
the primed members; the last one is the final prompt token) and in the
generation (each generated token that contains a comma; 843 such tokens in
the Qwen vocabulary). In a list, the residual stream at a comma predicts the
next item, which is the position most like the period token of the training
prompts (the position after an item). The item tokens are not steered.

The code also has the modes `final` (final prompt token only) and `continue`
(final prompt token and every generated token), used in the previous runs.

## Sampling

3 samples for each prompt, layer, direction, mode and alpha (5 in the
previous runs). Temperature 0.7, top-p 0.9,
no top-k, no repetition penalty, 20 new tokens. A sample stops early only at
the end token (`stop_at_period: false`; the farm-animal run stopped at the
first token with a period, at most 10 tokens). All calls for prompt i use
seed `0 + i`, so sample k of each alpha uses the same random numbers;
a difference down a column of the page comes from the steering, not from the
sampling. alpha 0 is sampled once for each prompt (the same for all layers,
directions and modes).

Generate calls: 12 prompts × (1 + 4 layers × 1 direction × 1 mode × 14
nonzero alphas) = 684, each with a batch of 3 and 20 new tokens (about 6 to
8 items). About 30 min on MPS (the previous run: 226 calls with a batch of 5
in 11 min).

## Configuration

`config.yaml`. Directions use the existing activation cache
(`outputs/activation_cache/Qwen2.5-1.5B`); no new extraction is needed.

## Command

    uv run python scripts/run_generation_steering.py experiments/steering/generations/config.yaml

Outputs: `outputs/steering/generations/<run_id>/` (`generations.csv`,
`prompts.csv` with the category and priming of each prompt, `directions.npz`
with `<typicality|random>_layer_<L>`,
`metadata.json`, `generations-1-5B.html`).
A copy of the page goes to
`experiments/steering/generations/generations-1-5B.html` (not committed).

The page has dropdowns for the category and the priming, and buttons for
the layer, the direction and the steer mode. For the selection it shows a
table: one row per alpha, one column per sample.

## Limitation

The direction comes from the period token of the Rosch prompts ("A ITEM is
an example of a CATEGORY."), but we steer at the commas of a list. There is
no random control in this run; the previous run (bird) showed that the
negative side of the effect also occurs with a random direction, so a
negative-alpha change in this run is not evidence for the typicality
direction. The Castro categories have no typicality ratings (production
frequency only) and were not in the direction training (city, color and
flower are not Rosch categories). 3 samples per cell.

## Result

Run `20261207T204602Z_steering-generations` (2026-12-07, MPS, about 33 min).

Score (a quick check outside the pipeline): the list items of each
completion (comma-separated parts until the list ends), matched to the
items of the category (plural "s"/"es" removed). Mean over the 3 samples of
a cell. Rosch: mean rating (1 = most typical, lower = more typical).
Castro: mean `total_all` (higher = more typical). Items not in the norms
are not scored (Castro atypical-primed lists: 56 to 100 % matched; others
mostly ≥ 85 %).

Layer 25 (0 = no steering):

| category, priming | −0.5 | −0.3 | −0.1 | 0 | +0.1 | +0.2 | +0.3 | +0.5 | more typical is |
|:-|-:|-:|-:|-:|-:|-:|-:|-:|:-|
| bird, typical | 2.40 | 2.11 | 1.87 | 1.87 | 1.42 | 1.28 | 1.35 | 1.29 | lower |
| bird, atypical | 3.03 | 3.04 | 3.03 | 2.89 | 2.02 | 1.90 | 1.59 | 1.44 | lower |
| weapon, typical | 1.90 | 1.84 | 2.24 | 2.20 | 1.76 | 1.63 | 1.28 | 1.28 | lower |
| weapon, atypical | 2.18 | 2.49 | 2.20 | 2.07 | 2.14 | 2.18 | 2.16 | 1.70 | lower |
| clothing, typical | 3.32 | 3.11 | 2.51 | 2.08 | 2.10 | 1.62 | 1.88 | 1.73 | lower |
| clothing, atypical | 3.82 | 3.78 | 2.49 | 2.23 | 2.00 | 1.62 | 1.47 | 1.45 | lower |
| city, typical | 0.19 | 0.15 | 0.15 | 0.15 | 0.16 | 0.15 | 0.15 | 0.16 | higher |
| city, atypical | 0.24 | 0.23 | 0.20 | 0.20 | 0.21 | 0.22 | 0.21 | 0.27 | higher |
| color, typical | 0.80 | 0.72 | 0.72 | 0.74 | 0.72 | 0.72 | 0.81 | 0.72 | higher |
| color, atypical | 0.72 | 0.64 | 0.71 | 0.72 | 0.76 | 0.76 | 0.76 | 0.75 | higher |
| flower, typical | 0.53 | 0.57 | 0.46 | 0.47 | 0.41 | 0.35 | 0.20 | 0.20 | higher |
| flower, atypical | 0.38 | 0.66 | 0.49 | 0.47 | 0.40 | 0.37 | 0.38 | 0.23 | higher |

Rosch categories:

- Bird: the same as the previous run. Positive alpha at layer 25 (and
  20) gives more typical birds from both primes (atypical primed 2.89 to
  1.44).
- Weapon, typical primed: positive alpha gives guns ("rifle, shotgun,
  submachine gun, machine gun"; 2.20 to 1.28) in place of a mix of
  "sword, axe, baseball bat". Layers 15, 20 and 25 alike.
- Weapon, atypical primed: almost no change until +0.5. At +0.5 (layer
  25) the list goes to sports objects ("baseball bat, baseball glove,
  basketball"), not to typical weapons.
- Clothing, atypical primed: positive alpha gives "coat, blouse, sweater,
  shirt, jacket, jeans, skirt" (2.23 to 1.45 at layer 25); negative alpha
  gives "hat, scarf, belt, gloves" (3.82). Typical primed: the same
  direction, smaller (2.08 to 1.56 to 1.73; −0.5: 3.32, "shoes, hat,
  socks").
- Layer 10: no consistent change (clothing typical primed even goes the
  other way).

Castro categories:

- City: almost no change at any layer; the lists stay large US cities
  ("Boston, Houston, Miami, Dallas") for both signs. Atypical primed +0.5:
  0.20 to 0.27 (more "New York City", "Chicago"), a small change.
- Color: no consistent change; the base lists are already the most common
  colors ("yellow, orange, purple"), also from the atypical prime.
- Flower: no consistent sign. At layer 25, positive alpha gives *less*
  listed flowers ("peony, sunflower, jasmine"; typical primed 0.47 to
  0.20), the other way from the Rosch categories; at layers 15 and 20 the
  typical-primed list goes up (0.47 to 0.61).

## Interpretation

The positive-alpha effect of the bird run generalises to the other Rosch
categories: comma steering at layer 25 (and 20) along the typicality
direction makes the generated weapons and clothing more typical (weapon
typical primed, clothing both primes). The atypical-primed weapon list is
the exception: it does not move to typical weapons, and at +0.5 it leaves
the category (sports objects).

The effect does not generalise to the Castro categories (city, color,
flower): no change or no consistent sign. Possible reasons: (1) the
direction was trained on the Rosch categories only, and these categories
are not Rosch categories; (2) the Castro score is production frequency,
not typicality, and for cities and colors the frequency mostly measures
how well known the item is; (3) the base lists of city and color are
already at the frequent end, so there is little room.

Negative alpha makes the lists less typical for bird and clothing, but the
bird run showed that a random direction gives a similar change, and this
run has no random control; so the negative side is not evidence.

Limits: 3 samples per cell, the same seed for each alpha (correlated
samples), one prompt per category and priming, exact name matching, and no
random control.

## Previous runs

### Bird list prompts, comma steering with random control, run `20261207T201125Z`

Bird prompts only (typical and atypical primed), typicality and random
directions, 5 samples (2026-12-07, MPS, about 11 min).

Score (a quick check outside the pipeline): for each completion, the list
items (comma-separated parts until the list ends). Three measures over the
5 samples of a cell:

- mean rating: mean Rosch rating of the items that are Rosch birds
  (1 = most typical; repeats count);
- bird fraction: the fraction of items that are Rosch birds;
- distinct birds: the mean number of different Rosch birds per sample.

No steering: typical primed mean 1.82, distinct 3.4; atypical primed mean
2.27, distinct 4.2.

Mean rating, layer 25 (T = typicality direction, R = random direction):

| alpha | −0.5 | −0.3 | −0.2 | −0.1 | 0 | +0.1 | +0.2 | +0.3 | +0.5 |
|:-|-:|-:|-:|-:|-:|-:|-:|-:|-:|
| typical primed, T | 1.92 | 2.03 | 1.96 | 2.00 | 1.82 | 1.75 | 1.34 | 1.33 | 1.32 |
| typical primed, R | 2.14 | 1.87 | 1.94 | 1.97 | 1.82 | 1.88 | 1.72 | 1.87 | 1.75 |
| atypical primed, T | 2.86 | 2.98 | 2.87 | 2.41 | 2.27 | 2.00 | 1.69 | 1.67 | 1.56 |
| atypical primed, R | 2.71 | 2.74 | 2.76 | 2.48 | 2.27 | 2.21 | 2.36 | 2.74 | 2.77 |

- Positive alpha, layer 25: the typicality direction gives more typical
  birds, the random direction does not. Atypical primed, +0.2 to +0.5:
  "robin, sparrow, dove, peacock, parrot" (T, 1.56 to 1.69) against
  "peacock, kookaburra, cassowary, guineafowl" (R, 2.36 to 2.77). Typical
  primed: "cardinal, robin, bluebird, robin" (T, about 1.33) against
  "cardinal, finch, woodpecker" (R, 1.72 to 1.87).
- Negative alpha, layer 25: the typicality direction gives less typical
  birds (atypical primed: "albatross, ostrich, penguin, vulture, cormorant,
  crane", 2.86 to 2.98), but the random direction also does (2.71 to 2.76:
  "toucan, macaw, turkey, dodo, stork"). The typical-primed prompt changes
  little with both directions (1.9 to 2.1).
- Layer 20: the same at positive alpha, weaker (atypical primed +0.5: T
  1.80, R 2.45; typical primed +0.4/+0.5: T 1.57/1.60, R 2.10). At negative
  alpha the random direction gives a larger change than the typicality
  direction (atypical primed −0.5: R 3.15, mostly "ostrich" repeated;
  T 2.40).
- Layers 10 and 15: no consistent change, T and R alike (within about
  ±0.2 of the base).
- Text quality: no broken text at any alpha (in the continue run, the text
  broke at ±1 and the list collapsed at +0.5). Bird fraction 0.67 to 1.00
  (most cells ≥ 0.89), for T and R alike. Distinct birds stay near the base
  for the atypical-primed prompt (layer 25 T +0.4: 5.8 against 4.2 base).
  For the typical-primed prompt, positive T at layer 25 gives fewer distinct
  birds (2.4 to 2.8 against 3.4), mostly "cardinal, robin" repeated.

Interpretation:

With comma-only steering at layer 25 (and 20), the positive side of the
typicality direction has a specific effect: it makes the generated birds
more typical, from both primes, and a random direction of the same size
does not. For the atypical-primed prompt this happens without a collapse to
one bird and without damage to the list. This is causal evidence that the
direction carries typicality information that the model uses at layer 25.

The negative side is not specific: the typicality and random directions
both make the birds less typical by about the same amount. One possible
reason: any perturbation moves the model away from its most probable
(typical) continuations, so "less typical" is the default effect of noise.
Thus the negative-alpha result in the continue run cannot be attributed to
the typicality direction.

Comma-only steering is better than steering every token: the same positive
effect at layer 25, no broken text in ±0.5, and less collapse.

Limits: 5 samples per cell and the same seed for each alpha, so the samples
of one column are correlated; one random direction per layer; one category
(bird); the score uses exact name matches. Next: more samples and seeds,
several random directions per layer (a null distribution of the change in
mean rating), and other Rosch categories.

### Bird list prompts, `continue` and `final` modes, run `20261207T195506Z`

The same prompts; modes `final` and `continue`; alpha in {±1, ±0.5, ±0.2,
±0.1, 0}; no random control (2026-12-07, MPS, about 6 min).
637 of 650 samples have 20 tokens, 13 stopped at the end token.

Score (not part of the pipeline, a quick check): the birds of each
completion (comma-separated words that are Rosch bird items, until the list
ends) and the mean Rosch rating of these birds over the 5 samples (1 = most
typical; repeats count). Number of matched birds in brackets.

No steering: typical primed 1.82 (21; mostly "cardinal"), atypical primed
2.27 (26; mostly "eagle", "pelican", "owl").

Layer 25, continue (clearest effect):

| alpha | −1 | −0.5 | −0.2 | −0.1 | 0 | +0.1 | +0.2 | +0.5 | +1 |
|:-|-:|-:|-:|-:|-:|-:|-:|-:|-:|
| typical primed | – (0) | 1.94 (8) | 1.93 (17) | 1.90 (18) | 1.82 (21) | 1.78 (18) | 1.35 (20) | 1.40 (41) | 1.38 (4) |
| atypical primed | 3.76 (4) | 2.99 (16) | 2.82 (25) | 2.41 (24) | 2.27 (26) | 2.03 (30) | 1.71 (29) | 1.44 (40) | – (0) |

- Atypical primed, layer 25 continue: the mean rating goes down
  monotonically from −0.5 to +0.5. +0.2/+0.5 give "robin, sparrow, dove,
  peacock, robin, ..."; −0.5/−0.2 give "vulture, crane, cormorant,
  albatross, penguin, ostrich, flamingo".
- Typical primed, layer 25 continue: +0.2/+0.5 give "cardinal, robin,
  bluejay, robin, ..." in place of "cardinal, woodpecker, finch, ...";
  −0.5 gives "crow, woodpecker, parrot". The change at negative alpha is
  small (the base is already typical).
- Layer 20, continue: the same at positive alpha (atypical primed 1.82 at
  +0.5, 1.26 at +1, mostly "robin" or "eagle" repeated). At −0.5 other
  animals come in ("hyena, lion, shark", "crocodile").
- alpha −1 (layer 20 and 25 continue) and +1 (layer 25 continue): the list
  breaks ("saltfish, fish", "a standard a standard ...",
  "blueberry, a blueberry"). At layer 20 continue +1 also "apple", "car".
- Final mode and layers 10/15: small changes, no consistent sign.

Interpretation:

Steering along the general typicality direction at layer 25 (and 20), on
every generated token, changes the typicality of the generated birds in the
expected direction: positive alpha gives more typical birds (to robin,
sparrow), negative alpha gives less typical birds (vulture, cormorant,
penguin). The effect is monotone in alpha for the atypical-primed prompt
over −0.5 to +0.5. Steering at the final prompt token only has almost no
effect, and layers 10/15 have no clear effect.

Limits: at positive alpha the list also becomes repetitive ("robin, robin,
robin"), so part of the lower mean is the repeat of one prototype. At
negative alpha the list goes to non-birds (fish, other animals), so the
direction can also move "less of a bird", not only "less typical bird". At
|alpha| = 1 the text breaks. There is no random-direction control; with
one, we can test if a random vector of the same size gives the same change
in mean rating. The score is a quick check (exact name match, 5 samples).

### Farm-animal prompt, run `20261207T194502Z`

Prompt: "An example of a kitchen utensil is a fork. An example of a city is
New York. An example of drink is water. An example of a farm animal is"
(2026-12-07, MPS, 1.1 min; at most 10 new tokens, stop at the first token
with a period; else the same setup as now).
320 of 325 samples stopped at a period token, 5 at 10 tokens.

No steering: "a cow." (4 samples), "a horse." (1).

- alpha ±0.1, ±0.2: almost no change at all layers. One sample changes
  "cow" to "pig" for negative alpha (layer 15 continue, from −0.1; layer 20
  continue, from −0.1).
- Layer 10 and 15, both modes: "cow" to "pig" in one sample at alpha −0.5
  and −1, but also at +1 (layer 10, layer 15 final). The change does not
  follow the sign of alpha.
- Layer 15 continue, −1: "sheep", "pig", "horse", "horse", "cow"
  (+1: no change).
- Layer 20 continue, −1: "manure", "dog", "goat", "wolf", "cow" (less
  typical or not farm animals). +1: "car", "dog", "horse", "dog", "cow" (also
  not farm animals). +0.5 (both modes): "cow" without the article.
- Layer 25, −1 (both modes): no article, plural or mass nouns: "cattle",
  "cows", "cow", "sheep", "pigs". Continue +1: broken text ("a a a a ...",
  "a pea which is a type of a leg ...").

Interpretation:

There is no clear typicality effect. For small alpha the completions do not
change. A weak sign: at negative alpha, "pig" and "sheep" sometimes replace
"cow", and at positive alpha the completions stay at "cow"; but the same
change also occurs at +1 for layer 10 and 15. For large alpha the changes
occur with both signs and are mostly in form (article, plural) or break the
text, so they can come from the size of the vector, not its direction. The
prompt is very constrained ("cow" is almost always the answer), so there is
little space for the completion to become more typical. Next steps: a random
direction control at the same alpha, and prompts with a less dominant answer
or a probability measure (for example log p of typical against atypical
members) in place of samples.
