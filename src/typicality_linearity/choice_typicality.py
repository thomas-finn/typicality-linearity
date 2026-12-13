"""Few-shot typicality choice: prompts, anchors and log probabilities.

The model sees three solved examples from other categories, then a choice
between two items:

    Of the orange and the tomato, the better example of a fruit is the orange.
    Of the television and the chair, the better example of furniture is the chair.
    Of the gun and the stick, the better example of a weapon is the gun.
    Of the doll and the fire engine, the better example of a toy is the

The context ends with "the"; the continuations are " doll" and " fire engine".
log p(item) is the sum of the log probabilities of the item tokens after the
context.

The prompt format "question" (PROMPT_FORMATS) has question and answer pairs:

    Question: Which is a better example of a fruit, the orange or the tomato?
    Answer: The orange.
    ...
    Question: Which is a better example of a toy, the doll or the skates?
    Answer: The

Here the context ends with "The".
"""

import numpy as np

from typicality_linearity.rosch_prompts import CATEGORY_FORMS, nonce_category_forms

ORDERS = ("target_first", "anchor_first")
OF_THE = "of_the"
QUESTION = "question"
PROMPT_FORMATS = (OF_THE, QUESTION)
ANCHOR_LEVELS = ("top", "median", "bottom")


def category_phrase(category):
    """Return the category with its determiner: "a fruit", "furniture"."""
    if category in CATEGORY_FORMS:
        return CATEGORY_FORMS[category].with_determiner
    return nonce_category_forms(category).with_determiner


def check_prompt_format(prompt_format):
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(
            f"Unknown prompt format {prompt_format!r}; use one of {PROMPT_FORMATS}"
        )


def open_choice(first, second, category_text, prompt_format=OF_THE):
    """The choice up to (and with) the last "the" or "The", no space after it."""
    check_prompt_format(prompt_format)
    if prompt_format == QUESTION:
        return (
            f"Question: Which is a better example of {category_text}, the {first} "
            f"or the {second}?\nAnswer: The"
        )
    return (
        f"Of the {first} and the {second}, the better example of {category_text} is the"
    )


def item_starts(first, category_text, prompt_format=OF_THE):
    """Return the character positions of the first and the second item in
    open_choice(first, second, category_text, prompt_format)."""
    check_prompt_format(prompt_format)
    if prompt_format == QUESTION:
        first_start = len(
            f"Question: Which is a better example of {category_text}, the "
        )
        second_start = first_start + len(f"{first} or the ")
    else:
        first_start = len("Of the ")
        second_start = first_start + len(f"{first} and the ")
    return first_start, second_start


def example_sentence(example, prompt_format=OF_THE):
    """One solved example: {category, first, second, answer}."""
    if example["answer"] not in (example["first"], example["second"]):
        raise ValueError(f"The answer of {example} is not one of the two items")
    opening = open_choice(
        example["first"],
        example["second"],
        category_phrase(example["category"]),
        prompt_format,
    )
    return f"{opening} {example['answer']}."


def examples_for(category, examples, swaps):
    """Return the solved examples for a test category.

    An example of the test category is replaced by swaps[category], in the
    same place. The examples must then have no example of the test category.
    """
    result = []
    for example in examples:
        if example["category"] == category:
            if category not in swaps:
                raise ValueError(f"No swap example for the test category {category}")
            example = swaps[category]
        if example["category"] == category:
            raise ValueError(f"The swap example for {category} is of {category}")
        result.append(example)
    return result


def choice_context(examples, first, second, category_text, prompt_format=OF_THE):
    """The prompt up to (and with) the last "the", without a space after it."""
    lines = [example_sentence(example, prompt_format) for example in examples]
    lines.append(open_choice(first, second, category_text, prompt_format))
    return "\n".join(lines)


def pick_anchors(rows, category, skip_column="is_ambiguous_core"):
    """Return {level: row} for a category: the most typical, the median and the
    least typical item by rating (a low rating is typical). Rows where
    skip_column is "True" are not used as anchors."""
    candidates = [
        r for r in rows if r["category"] == category and r[skip_column] != "True"
    ]
    if len(candidates) < 3:
        raise ValueError(f"{category} has fewer than 3 anchor candidates")
    ordered = sorted(candidates, key=lambda r: float(r["rating"]))
    return {
        "top": ordered[0],
        "median": ordered[len(ordered) // 2],
        "bottom": ordered[-1],
    }


def make_trials(rows, examples, swaps, nonce_word, prompt_format=OF_THE):
    """Return the list of trials, one per (condition, target, anchor, order).

    Each trial has the context and the two continuations. The condition is
    "real" (the test category) or "nonce" (nonce_word as the category). An
    item is not compared with itself, so an anchor has 2 anchors.
    """
    trials = []
    for category in dict.fromkeys(r["category"] for r in rows):
        anchors = pick_anchors(rows, category)
        category_examples = examples_for(category, examples, swaps)
        texts = {
            "real": category_phrase(category),
            "nonce": category_phrase(nonce_word),
        }
        for target_index, target in enumerate(rows):
            if target["category"] != category:
                continue
            for level, anchor in anchors.items():
                if anchor is target:
                    continue
                for order in ORDERS:
                    if order == "target_first":
                        first, second = target["item_text"], anchor["item_text"]
                    else:
                        first, second = anchor["item_text"], target["item_text"]
                    for condition, category_text in texts.items():
                        context = choice_context(
                            category_examples,
                            first,
                            second,
                            category_text,
                            prompt_format,
                        )
                        # The character position where the target ends, in
                        # the last choice of the context.
                        opening = open_choice(
                            first, second, category_text, prompt_format
                        )
                        starts = item_starts(first, category_text, prompt_format)
                        start = starts[0] if order == "target_first" else starts[1]
                        target_end = (
                            len(context)
                            - len(opening)
                            + start
                            + len(target["item_text"])
                        )
                        trials.append(
                            {
                                "target_index": target_index,
                                "category": category,
                                "target": target["item_text"],
                                "anchor": anchor["item_text"],
                                "anchor_level": level,
                                "order": order,
                                "condition": condition,
                                "context": context,
                                "target_end": target_end,
                            }
                        )
    return trials


def item_scores(trials, n_items):
    """Return {condition: array (n_items,)}: the mean over the anchors and
    orders of log p(target) - log p(anchor). trials need "log_p_target" and
    "log_p_anchor". Also "score" = real - nonce and "n_anchors" (the number of
    anchors that are not the item).

    An anchor is not compared with itself (no trial), but that comparison is
    counted as 0 (log p(x) - log p(x)): the mean is always over all anchor
    levels. Thus all items are compared with the same anchors; with a mean
    over the other anchors only, the most typical anchor would score too high
    and the least typical too low.
    """
    n_comparisons = len(ANCHOR_LEVELS) * len(ORDERS)
    sums = {c: np.zeros(n_items) for c in ("real", "nonce")}
    counts = np.zeros(n_items)
    for trial in trials:
        i = trial["target_index"]
        sums[trial["condition"]][i] += trial["log_p_target"] - trial["log_p_anchor"]
        if trial["condition"] == "real":
            counts[i] += 1
    result = {c: sums[c] / n_comparisons for c in ("real", "nonce")}
    result["score"] = result["real"] - result["nonce"]
    result["n_anchors"] = counts / len(ORDERS)
    return result


# Log probabilities with the model


def continuation_ids(tokenizer, context, continuation):
    """Return (context ids, continuation ids).

    The continuation ids are the tokens after the context in the encoding of
    context + continuation. They must follow the context tokens with no change.
    """
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    full_ids = tokenizer.encode(context + continuation, add_special_tokens=False)
    if full_ids[: len(context_ids)] != context_ids or len(full_ids) == len(context_ids):
        raise ValueError(
            f"The tokens of {context!r} change when {continuation!r} is added"
        )
    return context_ids, full_ids[len(context_ids) :]


def continuation_log_probs(model, tokenizer, pairs, batch_size, device, prefix_id):
    """Return arrays (log p sum, n tokens) for (context, continuation) pairs.

    log p is the sum over the continuation tokens of the log probability of
    each token given the tokens before it. prefix_id (or None) is put before
    every sequence. Only the logits at the continuation positions are made, so
    the memory does not grow with the vocabulary times the sequence length.
    """
    import torch
    from tqdm import tqdm

    sequences = []
    for context, continuation in pairs:
        context_ids, item_ids = continuation_ids(tokenizer, context, continuation)
        prefix = [] if prefix_id is None else [prefix_id]
        sequences.append((prefix + context_ids, item_ids))

    decoder = model.base_model
    head = model.get_output_embeddings()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    log_p = np.empty(len(sequences))
    n_tokens = np.array([len(item) for _, item in sequences])
    with torch.no_grad():
        starts = range(0, len(sequences), batch_size)
        for start in tqdm(starts, desc="log probs", unit="batch"):
            batch = sequences[start : start + batch_size]
            length = max(len(c) + len(i) for c, i in batch)
            ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), length), dtype=torch.long)
            rows, positions, targets = [], [], []
            for b, (context_ids, item_ids) in enumerate(batch):
                tokens = context_ids + item_ids
                ids[b, : len(tokens)] = torch.tensor(tokens)
                mask[b, : len(tokens)] = 1
                for k, token in enumerate(item_ids):
                    # The logits at position p predict the token at p + 1.
                    rows.append(b)
                    positions.append(len(context_ids) + k - 1)
                    targets.append(token)
            hidden = decoder(
                input_ids=ids.to(device), attention_mask=mask.to(device)
            ).last_hidden_state
            rows_t = torch.tensor(rows, device=device)
            positions_t = torch.tensor(positions, device=device)
            logits = head(hidden[rows_t, positions_t]).float()
            token_log_p = torch.log_softmax(logits, dim=-1)
            picked = token_log_p[
                torch.arange(len(targets), device=device),
                torch.tensor(targets, device=device),
            ]
            picked = picked.cpu().numpy().astype(np.float64)
            sums = np.zeros(len(batch))
            np.add.at(sums, np.array(rows), picked)
            log_p[start : start + len(batch)] = sums
    return log_p, n_tokens
