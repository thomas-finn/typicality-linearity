import copy
import json

import numpy as np
import pytest
import yaml

from typicality_linearity.grading_steering import (
    check_score_context,
    expected_score,
    score_mass,
    score_token_ids,
)
from typicality_linearity.grading_steering_experiment import (
    check_config,
    read_grading_items,
    summary_rows,
)
from typicality_linearity.grading_steering_plot import build_plot_data, render_html
from typicality_linearity.pole_steering import direction_cosines
from typicality_linearity.steering_experiment import make_context

CONFIG_PATH = "experiments/steering/grading-01/config.yaml"


def load_test_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


class DigitTokenizer:
    """A tokenizer like Qwen2.5 for digits: each character is one token,
    so " 5" is " " + "5"."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_score_token_ids():
    ids = score_token_ids(DigitTokenizer(), [1, 7])
    assert ids == {"1": ord("1"), "7": ord("7")}


def test_score_token_ids_reject_multi_token_scores():
    with pytest.raises(ValueError):
        score_token_ids(DigitTokenizer(), [10])


def test_check_score_context():
    tokenizer = DigitTokenizer()
    ids = score_token_ids(tokenizer, [1, 2])
    check_score_context(tokenizer, "would be ", ids)
    with pytest.raises(ValueError):
        check_score_context(tokenizer, "would be", ids)


def test_expected_score_is_normalised_over_scores():
    # p(1) = p(3) = 0.1 of the full vocabulary: the expected score is 2.
    log_probs = np.log([[0.1, 1e-12, 0.1]])
    assert expected_score(log_probs, [1, 2, 3])[0] == pytest.approx(2.0)
    assert score_mass(log_probs)[0] == pytest.approx(0.2)
    log_probs = np.log([[0.01, 0.01, 0.98]])
    assert expected_score(log_probs, [1, 2, 3])[0] == pytest.approx(2.97)


def test_make_context_indefinite_item():
    template = "How good of an example of {category} {be} {item_indefinite}? BLANK"
    assert make_context(template, "fruit", "apple")[0] == (
        "How good of an example of a fruit is an apple?"
    )
    assert make_context(template, "clothing", "pant")[0] == (
        "How good of an example of clothing are pants?"
    )


def test_grading_items_keep_space():
    config = load_test_config()
    config["max_rows"] = 2
    items = read_grading_items(config)
    assert items[0]["context"].endswith("would be ")


def test_config_in_repo_is_valid():
    check_config(load_test_config())


@pytest.mark.parametrize(
    "change",
    [
        {"layer": 12},
        {"steering_constants": [0.5, 1.0]},
        {"scores": [1, 1]},
        {"scores": ["1", "2"]},
        {"template": "The score would be"},
    ],
)
def test_check_config_rejects_bad_values(change):
    config = load_test_config()
    config.update(change)
    with pytest.raises(ValueError):
        check_config(config)


def toy_items():
    return [
        {
            "item": "x",
            "category": "a",
            "typicality": 1.0,
            "third": 2,
            "is_ambiguous_core": False,
            "item_token": " x",
        },
        {
            "item": "y",
            "category": "b",
            "typicality": -1.0,
            "third": 0,
            "is_ambiguous_core": True,
            "item_token": " y",
        },
        {
            "item": "z",
            "category": "b",
            "typicality": 0.0,
            "third": 1,
            "is_ambiguous_core": False,
            "item_token": " z",
        },
    ]


def toy_rows(config, items):
    """The log-prob of score s is -|s - 4 - constant - typicality|."""
    rows = []
    for direction in ["category/raw", "random/0"]:
        for constant in config["steering_constants"]:
            for item in items:
                row = {
                    "direction": direction,
                    "constant": float(constant),
                    "item": item["item"],
                    "category": item["category"],
                }
                for s in config["scores"]:
                    centre = 4 + constant + item["typicality"]
                    row[f"logprob_{s}"] = -abs(s - centre)
                rows.append(row)
    return rows


def test_summary_rows():
    config = load_test_config()
    items = toy_items()
    rows = summary_rows(config, items, toy_rows(config, items))
    by_key = {(r["direction"], r["constant"], r["items"]): r for r in rows}
    zero = by_key[("category/raw", 0.0, "all")]
    assert zero["mean_change"] == 0.0
    assert zero["spearman_typicality"] == pytest.approx(1.0)
    up = by_key[("category/raw", 1.0, "all")]
    assert up["fraction_up"] == 1.0
    assert up["mean_change"] > 0
    assert by_key[("category/raw", 1.0, "no_core")]["n_items"] == 2


def test_plot_data_and_page():
    config = copy.deepcopy(load_test_config())
    items = toy_items()
    rows = toy_rows(config, items)
    directions = {"category/raw/a": np.array([1.0, 0.0])}
    directions["general/raw"] = np.array([0.0, 1.0])
    data = build_plot_data(config, items, rows, direction_cosines(directions), "run")
    n_scores = len(config["scores"])
    assert len(data["values"]["category/raw"][0]) == len(items) * n_scores
    # Item 0, alpha 0: centre 5, so the score 5 (index 4) has log-prob 0.
    assert data["values"]["category/raw"][data["zero_index"]][4] == 0.0
    assert data["randoms"] == ["random/0"]
    page = render_html(config, data)
    assert "__" not in page.split('id="page-data"')[0]
    text = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(text)["scores"] == config["scores"]
