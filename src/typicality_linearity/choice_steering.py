"""Steering of the few-shot typicality choice.

Directions: for each category, the difference-of-means probe on all items of
the category (most typical third minus least typical third), trained on the
mean raw activation of each item over the training prompt formats (as the
"in_sample" probe of eval_prompt_experiment.py). The direction is the unit
vector of the probe, so a positive alpha moves towards the typical items.

Steering: at layer L, which is hidden_states[L] (the output of decoder block
L - 1), at one token of the context: by default the last context token (the
"The" or "the" before the item), or another token (steer_index), for
example the last token of the target item in the question. Optional
"n_steered" (default 1): the steered token and the n_steered - 1 tokens
after it, for example all tokens of the target item. At each steered token:

    h <- h + alpha * ||h|| * u

||h|| is the norm of h at that token before the vector is added (as in
generation_steering.py).

The tokens before the first steered token do not change with the
setting. Each context is run once up to that token (with the KV cache), and
then the steered token, the rest of the context and the item tokens are run
once for each setting and continuation, in one batch.
"""

import numpy as np

from typicality_linearity.choice_typicality import continuation_ids
from typicality_linearity.probes import extreme_groups


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Cannot normalise the vector")
    return vector / norm


def probe_direction(x, typicality, n_groups):
    """Return (unit direction, norm of the difference of means).

    x: (n_items, d) activations of one category. typicality: higher is more
    typical. The probe is the mean of the most typical third minus the mean
    of the least typical third.
    """
    least, most = extreme_groups(typicality, n_groups)
    difference = x[most].mean(axis=0) - x[least].mean(axis=0)
    return unit(difference), float(np.linalg.norm(difference))


def category_directions(x, categories, typicality, n_groups):
    """Return {category: (unit direction, norm)} from x (n_items, d)."""
    categories = np.asarray(categories)
    result = {}
    for category in dict.fromkeys(categories.tolist()):
        rows = categories == category
        result[category] = probe_direction(x[rows], typicality[rows], n_groups)
    return result


def loo_probe_directions(x, categories, typicality, n_groups):
    """Return (n_items, d) unit directions: for item i, the probe of its
    category (probe_direction) fitted on the other items of the category."""
    categories = np.asarray(categories)
    result = np.zeros(x.shape, dtype=np.float64)
    for category in dict.fromkeys(categories.tolist()):
        rows = np.flatnonzero(categories == category)
        for i in rows:
            others = rows[rows != i]
            result[i] = probe_direction(x[others], typicality[others], n_groups)[0]
    return result


def token_activations(
    model, tokenizer, sequences, layer, device, prefix_id, batch_size=32
):
    """Return (n, d) float32: hidden_states[layer] at one token of each text.

    sequences: list of (context, index); index is a token index in the tokens
    of context (without the prefix token). Only the tokens up to the index
    are run (the causal mask makes the later tokens irrelevant).
    """
    import torch

    prefix = [] if prefix_id is None else [prefix_id]
    ids = []
    for context, index in sequences:
        tokens = tokenizer.encode(context, add_special_tokens=False)
        ids.append(prefix + tokens[: index + 1])
    result = np.zeros((len(ids), model.config.hidden_size), dtype=np.float32)
    pad_id = getattr(tokenizer, "pad_token_id", None) or 0
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch = ids[start : start + batch_size]
            length = max(len(row) for row in batch)
            input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), length), dtype=torch.long)
            for r, row in enumerate(batch):
                input_ids[r, : len(row)] = torch.tensor(row)
                mask[r, : len(row)] = 1
            # Right padding: the real tokens do not see the pads.
            hidden = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                output_hidden_states=True,
            ).hidden_states[layer]
            for r, row in enumerate(batch):
                result[start + r] = hidden[r, len(row) - 1].float().cpu().numpy()
    return result


def random_direction(d_model, seed):
    """A unit direction from a standard normal vector."""
    rng = np.random.default_rng(seed)
    return unit(rng.standard_normal(d_model))


class LastTokenSteeringHook:
    """Forward hook on a decoder block. When active, adds
    alpha_r * ||h_rt|| * u_r to positions t = 0 .. n_positions - 1 of each
    row r of the hidden states (||h_rt||: the norm at that position).
    """

    def __init__(self):
        self.alphas = None
        self.directions = None
        self.n_positions = 1

    def set(self, alphas, directions, n_positions=1):
        """alphas: tensor (rows,). directions: tensor (rows, d)."""
        self.alphas = alphas
        self.directions = directions
        self.n_positions = int(n_positions)

    def clear(self):
        self.alphas = None
        self.directions = None

    def __call__(self, module, inputs, output):
        if self.alphas is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[0] != self.alphas.shape[0]:
            raise ValueError("The steering rows do not match the batch")
        n = self.n_positions
        if not 1 <= n <= hidden.shape[1]:
            raise ValueError(f"Cannot steer {n} positions of {hidden.shape[1]}")
        steered = hidden[:, :n]
        norms = steered.norm(dim=-1, keepdim=True)
        added = self.alphas.to(hidden.dtype)[:, None, None] * norms
        added = added * self.directions.to(hidden.dtype)[:, None, :]
        hidden = hidden.clone()
        hidden[:, :n] = steered + added
        if isinstance(output, tuple):
            return (hidden, *output[1:])
        return hidden


def register_last_token_steering(model, layer):
    """Add a LastTokenSteeringHook at hidden_states[layer]. Return (hook,
    handle). Call handle.remove() at the end."""
    blocks = model.model.layers
    if layer < 1 or layer > len(blocks):
        raise ValueError(f"Steering layer {layer} is not in 1..{len(blocks)}")
    hook = LastTokenSteeringHook()
    handle = blocks[layer - 1].register_forward_hook(hook)
    return hook, handle


def steer_token_index(tokenizer, context, end):
    """Return the index (in the tokens of context) of the last token of
    context[:end]. The tokens of context[:end] must be the first tokens of
    context."""
    head = tokenizer.encode(context[:end], add_special_tokens=False)
    full = tokenizer.encode(context, add_special_tokens=False)
    if not head or full[: len(head)] != head:
        raise ValueError(
            f"The tokens of {context[:end]!r} are not the first tokens of the context"
        )
    return len(head) - 1


def first_token_index(tokenizer, context, start):
    """Return the index (in the tokens of context) of the token that holds
    the character context[start]. That token can also hold characters
    before it (Qwen: the space before a word)."""
    head = tokenizer.encode(context[: start + 1], add_special_tokens=False)
    full = tokenizer.encode(context, add_special_tokens=False)
    if not head or full[: len(head) - 1] != head[:-1]:
        raise ValueError(
            f"The tokens of {context[:start]!r} are not the first tokens of the context"
        )
    return len(head) - 1


def suffix_ids(context_tail, items, settings, pad_id):
    """Return the rows of the suffix pass, one row per (setting,
    continuation): (ids (n_rows, length), alphas, direction indices, and the
    lists row, position and target token of each item token).

    context_tail: the context tokens from the steered token to the end. Each
    row is context_tail + the item tokens; the steered token is at index 0.
    """
    n_continuations = len(items)
    n_rows = len(settings) * n_continuations
    length = len(context_tail) + max(len(item) for item in items)
    ids = np.full((n_rows, length), pad_id, dtype=np.int64)
    alphas = np.empty(n_rows)
    direction_index = np.empty(n_rows, dtype=np.int64)
    rows, positions, targets = [], [], []
    for s, (index, alpha) in enumerate(settings):
        for c, item_ids in enumerate(items):
            r = s * n_continuations + c
            tokens = list(context_tail) + item_ids
            ids[r, : len(tokens)] = tokens
            alphas[r] = alpha
            direction_index[r] = index
            for j, token in enumerate(item_ids):
                # The hidden state at index p predicts the token at p + 1.
                rows.append(r)
                positions.append(len(context_tail) - 1 + j)
                targets.append(token)
    return ids, alphas, direction_index, rows, positions, targets


def steered_log_probs(
    model,
    tokenizer,
    jobs,
    directions,
    layer,
    device,
    prefix_id,
    row_batch_size=None,
):
    """Return (log p, n tokens).

    jobs: list of {"context": str, "continuations": [str, ...],
    "settings": [(direction index, alpha), ...]}, and optional "steer_index"
    (the index of the first steered token in the tokens of the context;
    default the last) and "n_steered" (the number of steered tokens from
    steer_index; default 1). The direction index is a row of directions (n_directions, d),
    unit vectors. All jobs must have the same numbers of continuations and
    settings.

    row_batch_size: the most rows (settings x continuations) in one forward
    pass; None: all rows of a context in one pass.

    log p: array (n_jobs, n_settings, n_continuations), the sum over the
    continuation tokens of the log probability of each token, with the
    setting applied at the last context token. n tokens: array (n_jobs,
    n_continuations).
    """
    import copy

    import torch
    from tqdm import tqdm

    n_settings = len(jobs[0]["settings"])
    n_continuations = len(jobs[0]["continuations"])
    n_rows = n_settings * n_continuations
    chunk = n_rows if row_batch_size is None else int(row_batch_size)
    if chunk < 1:
        raise ValueError("row_batch_size must be 1 or more")
    log_p = np.empty((len(jobs), n_settings, n_continuations))
    n_tokens = np.empty((len(jobs), n_continuations), dtype=int)
    decoder = model.base_model
    head = model.get_output_embeddings()
    pad_id = getattr(tokenizer, "pad_token_id", None) or 0
    prefix = [] if prefix_id is None else [prefix_id]
    direction_matrix = torch.as_tensor(
        np.asarray(directions), dtype=torch.float32, device=device
    )
    hook, handle = register_last_token_steering(model, layer)
    try:
        with torch.no_grad():
            for k, job in enumerate(tqdm(jobs, desc="contexts", unit="context")):
                if len(job["settings"]) != n_settings:
                    raise ValueError("All jobs need the same number of settings")
                if len(job["continuations"]) != n_continuations:
                    raise ValueError("All jobs need the same number of continuations")
                items = []
                for continuation in job["continuations"]:
                    context_ids, item_ids = continuation_ids(
                        tokenizer, job["context"], continuation
                    )
                    items.append(item_ids)
                steer = job.get("steer_index", len(context_ids) - 1)
                if not 0 <= steer < len(context_ids):
                    raise ValueError(f"steer_index {steer} is not in the context")
                n_steered = job.get("n_steered", 1)
                if not 1 <= n_steered <= len(context_ids) - steer:
                    raise ValueError(
                        f"n_steered {n_steered} from {steer} is not in the context"
                    )
                start_ids = prefix + context_ids[:steer]
                if not start_ids:
                    raise ValueError("Nothing before the steered token to cache")
                n_tokens[k] = [len(item) for item in items]
                ids, alphas, direction_index, rows, positions, targets = suffix_ids(
                    context_ids[steer:], items, job["settings"], pad_id
                )
                rows = np.array(rows)
                positions = np.array(positions)
                targets = np.array(targets)

                # The context before the steered token: not steered.
                hook.clear()
                start = torch.tensor([start_ids], device=device)
                start_cache = decoder(input_ids=start, use_cache=True).past_key_values

                sums = np.zeros(n_rows)
                for first in range(0, n_rows, chunk):
                    last = min(first + chunk, n_rows)
                    size = last - first
                    # A fresh copy: the pass adds the suffix to the cache.
                    cache = copy.deepcopy(start_cache)
                    cache.batch_repeat_interleave(size)
                    # Padding is after the real tokens; with the causal mask
                    # it does not change them.
                    mask = torch.ones(
                        (size, len(start_ids) + ids.shape[1]),
                        dtype=torch.long,
                        device=device,
                    )
                    index = torch.as_tensor(direction_index[first:last], device=device)
                    hook.set(
                        torch.as_tensor(
                            alphas[first:last], dtype=torch.float32, device=device
                        ),
                        direction_matrix[index],
                        n_steered,
                    )
                    hidden = decoder(
                        input_ids=torch.as_tensor(ids[first:last], device=device),
                        attention_mask=mask,
                        past_key_values=cache,
                    ).last_hidden_state
                    hook.clear()
                    del cache

                    inside = (rows >= first) & (rows < last)
                    rows_t = torch.as_tensor(rows[inside] - first, device=device)
                    positions_t = torch.as_tensor(positions[inside], device=device)
                    targets_t = torch.as_tensor(targets[inside], device=device)
                    logits = head(hidden[rows_t, positions_t]).float()
                    token_log_p = torch.log_softmax(logits, dim=-1)
                    picked = token_log_p[torch.arange(len(targets_t)), targets_t]
                    np.add.at(sums, rows[inside], picked.cpu().numpy())
                log_p[k] = sums.reshape(n_settings, n_continuations)
    finally:
        hook.clear()
        handle.remove()
    return log_p, n_tokens
