"""Score tokens and score read-outs for grading steering.

The prompt asks for a score between 1 (typical) and 7 (atypical) and ends
with "would be ". The Qwen2.5 tokenizer puts each digit in its own token and
the space before it in a separate token (" 5" is " " + "5"). Thus the context ends with the space
and the score tokens are the digits without a space.
"""

import numpy as np


def score_token_ids(tokenizer, scores):
    """Return {str(score): token id}. Each score must be one token."""
    ids = {}
    for score in scores:
        token_ids = tokenizer.encode(str(score), add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Score {score!r} is {len(token_ids)} tokens, not 1")
        ids[str(score)] = token_ids[0]
    return ids


def check_score_context(tokenizer, context, ids):
    """Check that each score is the next token after the context tokens.

    context must end with a space. ids: {score text: token id}.
    """
    if not context.endswith(" "):
        raise ValueError(f"The context must end with a space: {context!r}")
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    for text, token_id in ids.items():
        prompt_ids = tokenizer.encode(context + text, add_special_tokens=False)
        if prompt_ids != context_ids + [token_id]:
            raise ValueError(
                f"{context!r} + {text!r} does not give the context tokens and "
                "then the score token"
            )


def score_mass(log_probs):
    """Return the total probability (n,) of the scores.

    log_probs: array (n, n_scores), log-softmax over the full vocabulary.
    """
    return np.exp(np.asarray(log_probs, dtype=np.float64)).sum(axis=1)


def expected_score(log_probs, scores):
    """Return the expected score (n,), with the probabilities normalised over
    the scores only."""
    log_probs = np.asarray(log_probs, dtype=np.float64)
    shifted = log_probs - log_probs.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ np.asarray(scores, dtype=np.float64)
