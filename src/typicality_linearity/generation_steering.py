"""Steering during text generation.

The steering vector is added to the residual stream at layer L, which is
`hidden_states[L]` (the output of decoder block L - 1):

    h <- h + alpha * ||h|| * u

u is a unit direction. ||h|| is the norm of h at that token, just before the
vector is added, so alpha is a fraction of the norm of each steered token.

Steer modes:
- "final": the final token of the initial prompt only. The generated tokens
  are not steered, but they attend to the steered final token.
- "continue": the final token of the initial prompt and every generated token.
- "commas": each comma token, in the prompt and in the generation. In a list,
  the residual stream at a comma predicts the next item.

The generation uses the KV cache. The first forward pass (prefill) has the
full prompt; each next forward pass has one new token.

A generation can also stop at a "stop token" (for example each token that
contains a period). The stop token is kept in the completion.
"""

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

FINAL = "final"
CONTINUE = "continue"
COMMAS = "commas"
STEER_MODES = (FINAL, CONTINUE, COMMAS)


def add_steering(hidden, direction, alpha, mask):
    """Return hidden + alpha * ||h|| * direction at the masked positions.

    hidden: tensor (batch, seq, d). direction: unit tensor (d,).
    mask: bool tensor (batch, seq), True where the vector is added.
    """
    norms = hidden.norm(dim=-1, keepdim=True)
    added = alpha * norms * direction.to(hidden.dtype)
    added = added * mask.unsqueeze(-1).to(hidden.dtype)
    return hidden + added


def token_ids_containing(tokenizer, text):
    """Return the set of token ids whose decoded text contains text."""
    ids = set()
    for token_id in range(len(tokenizer)):
        if text in tokenizer.decode([token_id]):
            ids.add(token_id)
    return ids


def period_token_ids(tokenizer):
    """Return the set of token ids whose text contains a period."""
    return token_ids_containing(tokenizer, ".")


def comma_token_ids(tokenizer):
    """Return the set of token ids whose text contains a comma."""
    return token_ids_containing(tokenizer, ",")


def steering_mask(mode, input_ids, is_prefill, comma_ids):
    """Return the bool mask (batch, seq) of the positions to steer.

    input_ids: the token ids of this forward pass (batch, seq).
    comma_ids: tensor of comma token ids (mode "commas" only).
    """
    if mode == COMMAS:
        return torch.isin(input_ids, comma_ids.to(input_ids.device))
    mask = torch.zeros(input_ids.shape, dtype=torch.bool, device=input_ids.device)
    if is_prefill or mode == CONTINUE:
        mask[:, -1] = True
    return mask


class GenerationSteeringHook:
    """Forward hook on a decoder block that steers one generation.

    Call start() before each generate call and stop() after it. The token ids
    of each forward pass come from an InputIdsRecorder.
    """

    def __init__(self, recorder):
        self.recorder = recorder
        self.direction = None
        self.alpha = 0.0
        self.mode = None
        self.comma_ids = None
        self.n_calls = 0

    def start(self, direction, alpha, mode, comma_ids=None):
        if mode not in STEER_MODES:
            raise ValueError(f"Unknown steer mode {mode!r}, use one of {STEER_MODES}")
        if mode == COMMAS and not comma_ids:
            raise ValueError("Steer mode 'commas' needs comma_ids")
        self.direction = direction
        self.alpha = float(alpha)
        self.mode = mode
        self.comma_ids = None
        if comma_ids:
            self.comma_ids = torch.tensor(sorted(comma_ids), dtype=torch.long)
        self.n_calls = 0

    def stop(self):
        self.direction = None
        self.alpha = 0.0
        self.mode = None
        self.comma_ids = None
        self.n_calls = 0

    def __call__(self, module, inputs, output):
        if self.direction is None or self.alpha == 0:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        is_prefill = self.n_calls == 0
        self.n_calls += 1
        if not is_prefill and hidden.shape[1] != 1:
            raise ValueError("Generation steering needs the KV cache")
        input_ids = self.recorder.input_ids
        if input_ids is None or input_ids.shape != hidden.shape[:2]:
            raise ValueError("The recorded input ids do not match the hidden states")
        mask = steering_mask(self.mode, input_ids, is_prefill, self.comma_ids)
        hidden = add_steering(hidden, self.direction, self.alpha, mask)
        if isinstance(output, tuple):
            return (hidden, *output[1:])
        return hidden


class InputIdsRecorder:
    """Forward pre-hook on the base model: keeps the input ids of the last
    forward pass."""

    def __init__(self):
        self.input_ids = None

    def __call__(self, module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        self.input_ids = input_ids


class HandleGroup:
    """Remove several hook handles with one call."""

    def __init__(self, handles):
        self.handles = handles

    def remove(self):
        for handle in self.handles:
            handle.remove()


def register_generation_steering(model, layer):
    """Add a GenerationSteeringHook at hidden_states[layer].

    Return (hook, handle). Call handle.remove() at the end.
    """
    blocks = model.model.layers
    if layer < 1 or layer > len(blocks):
        raise ValueError(f"Steering layer {layer} is not in 1..{len(blocks)}")
    recorder = InputIdsRecorder()
    hook = GenerationSteeringHook(recorder)
    handles = [
        model.model.register_forward_pre_hook(recorder, with_kwargs=True),
        blocks[layer - 1].register_forward_hook(hook),
    ]
    return hook, HandleGroup(handles)


def encode_prompt(tokenizer, prompt, prefix_id, n_samples, device):
    """Return (input_ids, attention_mask), n_samples copies of the prompt.

    prefix_id: token id to put at index 0, or None.
    """
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if prefix_id is not None:
        ids = [prefix_id] + ids
    input_ids = torch.tensor([ids] * n_samples, device=device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


class StopTokenCriteria(StoppingCriteria):
    """Stop each row when its last token is in stop_ids."""

    def __init__(self, stop_ids):
        self.stop_ids = torch.tensor(sorted(stop_ids), dtype=torch.long)

    def __call__(self, input_ids, scores, **kwargs):
        stop_ids = self.stop_ids.to(input_ids.device)
        return torch.isin(input_ids[:, -1], stop_ids)


def cut_completion(row, eos_id, stop_ids):
    """Return (tokens, stop reason) of one generated row.

    The row ends at the first end token (not kept) or the first stop token
    (kept). Stop reason: "eos", "stop_token" or "max_tokens".
    """
    tokens = []
    for token_id in row:
        if token_id == eos_id:
            return tokens, "eos"
        tokens.append(token_id)
        if token_id in stop_ids:
            return tokens, "stop_token"
    return tokens, "max_tokens"


def sample_completions(
    model, tokenizer, input_ids, attention_mask, sampling, seed, stop_ids=None
):
    """Return a list of dicts (one per row) with the completion text, the
    number of new tokens and the stop reason ("eos", "stop_token" or
    "max_tokens").

    sampling: dict with temperature, top_p, max_new_tokens. The seed is set
    before the call, so calls with the same seed use the same random numbers.
    stop_ids: set of token ids that stop a row, or None.
    """
    stop_ids = set(stop_ids or ())
    stopping_criteria = None
    if stop_ids:
        stopping_criteria = StoppingCriteriaList([StopTokenCriteria(stop_ids)])
    torch.manual_seed(seed)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            temperature=float(sampling["temperature"]),
            top_p=float(sampling["top_p"]),
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=int(sampling["max_new_tokens"]),
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            stopping_criteria=stopping_criteria,
        )
    new_tokens = output[:, input_ids.shape[1] :].cpu()
    completions = []
    for row in new_tokens.tolist():
        tokens, stop_reason = cut_completion(row, tokenizer.eos_token_id, stop_ids)
        completions.append(
            {
                "completion": tokenizer.decode(tokens, skip_special_tokens=True),
                "n_new_tokens": len(tokens),
                "stop_reason": stop_reason,
            }
        )
    return completions
