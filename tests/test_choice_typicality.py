import csv
import json
import re

import numpy as np
import pytest
import yaml

from typicality_linearity.choice_typicality import (
    choice_context,
    continuation_log_probs,
    example_sentence,
    examples_for,
    item_scores,
    make_trials,
    pick_anchors,
)
from typicality_linearity.choice_typicality_experiment import load_config, run

EXAMPLES = [
    {"category": "fruit", "first": "orange", "second": "tomato", "answer": "orange"},
    {
        "category": "furniture",
        "first": "television",
        "second": "chair",
        "answer": "chair",
    },
    {"category": "weapon", "first": "gun", "second": "stick", "answer": "gun"},
]
SWAPS = {
    "fruit": {
        "category": "bird",
        "first": "robin",
        "second": "penguin",
        "answer": "robin",
    },
    "furniture": {
        "category": "vehicle",
        "first": "wheelbarrow",
        "second": "truck",
        "answer": "truck",
    },
    "weapon": {
        "category": "clothing",
        "first": "shirt",
        "second": "necklace",
        "answer": "shirt",
    },
}


def test_example_sentences_and_context():
    assert example_sentence(EXAMPLES[0]) == (
        "Of the orange and the tomato, the better example of a fruit is the orange."
    )
    assert example_sentence(EXAMPLES[1]) == (
        "Of the television and the chair, the better example of furniture is the chair."
    )
    context = choice_context(EXAMPLES, "doll", "fire engine", "a toy")
    assert context.split("\n")[-1] == (
        "Of the doll and the fire engine, the better example of a toy is the"
    )
    assert len(context.split("\n")) == 4
    nonce = choice_context(EXAMPLES, "doll", "fire engine", "a wugawrar")
    assert nonce.endswith("the better example of a wugawrar is the")


def test_examples_for_swaps_the_test_category_in_place():
    fruit = examples_for("fruit", EXAMPLES, SWAPS)
    assert [e["category"] for e in fruit] == ["bird", "furniture", "weapon"]
    assert examples_for("toy", EXAMPLES, SWAPS) == EXAMPLES
    with pytest.raises(ValueError, match="No swap"):
        examples_for("fruit", EXAMPLES, {})


def rows():
    result = []
    for category in ("toy", "bird"):
        for k in range(7):
            result.append(
                {
                    "item": f"{category}{k}",
                    "item_text": f"{category} {k}",
                    "category": category,
                    "rating": str(1.0 + k),
                    "rating_zscore": str(k - 3.0),
                    # The most typical bird is ambiguous: it is not an anchor.
                    "is_ambiguous_core": str(category == "bird" and k == 0),
                    "is_ambiguous_extended": str(category == "bird" and k == 0),
                }
            )
    return result


def test_pick_anchors_skips_ambiguous_core():
    data = rows()
    toy = pick_anchors(data, "toy")
    assert [toy[level]["item"] for level in ("top", "median", "bottom")] == [
        "toy0",
        "toy3",
        "toy6",
    ]
    bird = pick_anchors(data, "bird")
    assert [bird[level]["item"] for level in ("top", "median", "bottom")] == [
        "bird1",
        "bird4",
        "bird6",
    ]


def test_make_trials_counts_and_self_anchors():
    data = rows()
    trials = make_trials(data, EXAMPLES, SWAPS, "wugawrar")
    # 14 items x 3 anchors x 2 orders x 2 conditions, minus the 3 anchors of
    # each category compared with themselves.
    assert len(trials) == (14 * 3 - 6) * 2 * 2
    toy0 = [t for t in trials if t["target"] == "toy 0" and t["condition"] == "real"]
    assert {t["anchor"] for t in toy0} == {"toy 3", "toy 6"}
    first = next(t for t in toy0 if t["order"] == "anchor_first")
    assert first["context"].endswith(
        f"Of the {first['anchor']} and the toy 0, the better example of a toy is the"
    )


def test_item_scores_average_and_subtract_nonce():
    trials = []
    for condition, value in (("real", 3.0), ("nonce", 1.0)):
        for order in ("target_first", "anchor_first"):
            for level in ("top", "bottom"):
                trials.append(
                    {
                        "target_index": 0,
                        "condition": condition,
                        "order": order,
                        "log_p_target": value
                        + (0.5 if order == "target_first" else -0.5),
                        "log_p_anchor": 0.0,
                    }
                )
    scores = item_scores(trials, 1)
    # Two anchors (the item is the third anchor: its self comparison is 0).
    assert scores["real"][0] == pytest.approx(3.0 * 2 / 3)
    assert scores["nonce"][0] == pytest.approx(1.0 * 2 / 3)
    assert scores["score"][0] == pytest.approx(2.0 * 2 / 3)
    assert scores["n_anchors"][0] == 2


class CharTokenizer:
    """One token per character (ids 1..), pad id 0."""

    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 200 + 1 for ch in text]


def test_continuation_log_probs_match_a_full_forward_pass():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=202,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(config).eval()
    tokenizer = CharTokenizer()
    pairs = [
        ("Of the a and the bc, is the", " bc"),
        ("short", " x"),
        ("ab", " longer one"),
    ]
    log_p, n_tokens = continuation_log_probs(model, tokenizer, pairs, 2, "cpu", 201)
    assert list(n_tokens) == [3, 2, 11]
    for (context, item), value in zip(pairs, log_p):
        ids = [201] + tokenizer.encode(context + item)
        n_context = 1 + len(context)
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
        token_log_p = torch.log_softmax(logits, dim=-1)
        expected = sum(
            token_log_p[p - 1, ids[p]].item() for p in range(n_context, len(ids))
        )
        assert value == pytest.approx(expected, abs=1e-4)


def write_rows(path, data):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def fake_scorer(config, trials, metadata):
    """log p(target) is the item's typicality (higher for the real category)."""
    for t in trials:
        k = int(t["target"].split()[-1])
        a = int(t["anchor"].split()[-1])
        gain = 1.0 if t["condition"] == "real" else 0.2
        t["log_p_target"] = -gain * k
        t["log_p_anchor"] = -gain * a
        t["n_tokens_target"] = 2
        t["n_tokens_anchor"] = 2


def test_run_end_to_end(tmp_path):
    path = tmp_path / "rosch.csv"
    write_rows(path, rows())
    config = {
        "experiment": "test-choice",
        "title": "Test",
        "model": "fake",
        "rosch_csv": str(path),
        "examples": EXAMPLES,
        "swap_examples": SWAPS,
        "nonce_category": "wugawrar",
        "ambiguity": ["include", "exclude_core"],
        "metrics": ["spearman", "pearson"],
        "target": "rating_zscore",
        "target_sign": -1,
        "batch_size": 2,
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "seed": 0,
        "output_dir": str(tmp_path / "out"),
        "html_name": "page.html",
        "copy_html_to": str(tmp_path / "copy"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run_dir = run(load_config(config_path), "config.yaml", scorer=fake_scorer)

    with open(run_dir / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 2 * 3 * 2
    by_key = {(r["ambiguity"], r["score_kind"], r["metric"]): r for r in summary}
    # A lower k is more typical and has a higher score: Spearman 1.
    assert float(by_key[("include", "score", "spearman")]["mean_over_categories"]) == (
        pytest.approx(1.0)
    )
    assert float(by_key[("include", "nonce", "spearman")]["toy"]) == pytest.approx(1.0)
    with open(run_dir / "items.csv") as f:
        items = list(csv.DictReader(f))
    assert len(items) == 14
    assert {int(r["n_anchors"]) for r in items} == {2, 3}
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["anchors"]["bird"] == {
        "top": "bird 1",
        "median": "bird 4",
        "bottom": "bird 6",
    }
    page = (run_dir / "page.html").read_text()
    data = re.search(
        r'id="page-data" type="application/json">(.*?)</script>', page, re.DOTALL
    )
    json.loads(data.group(1), parse_constant=lambda name: pytest.fail(name))
    assert (tmp_path / "copy" / "page.html").read_text() == page
    assert np.isfinite([float(r["score"]) for r in items]).all()
