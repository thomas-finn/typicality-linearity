import copy
import json

import numpy as np
import pytest
import torch
import yaml

from typicality_linearity.pole_steering import (
    category_directions,
    direction_cosines,
    general_direction,
    pole_log_probs,
)
from typicality_linearity.pole_steering_experiment import (
    check_config,
    steering_vectors,
)
from typicality_linearity.pole_steering_plot import build_plot_data, render_html

CONFIG_PATH = "experiments/steering/pole-01/config.yaml"


def load_test_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def toy_points(n_per_category=9, d=4, seed=0):
    """Two categories. Dimension 0 is typicality; dimension 1 is a category offset."""
    rng = np.random.default_rng(seed)
    categories = ["a"] * n_per_category + ["b"] * n_per_category
    y = rng.normal(size=len(categories))
    x = rng.normal(scale=0.01, size=(len(categories), d))
    x[:, 0] += y
    x[:, 1] += np.array([0.0 if c == "a" else 5.0 for c in categories])
    return x, y, categories


def test_category_directions_point_to_typicality():
    x, y, categories = toy_points()
    keep = np.ones(len(y), dtype=bool)
    directions = category_directions([x, 2 * x], y, categories, keep, 3)
    assert set(directions) == {"a", "b"}
    for direction in directions.values():
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        assert direction[0] > 0.99


def test_general_direction_cancels_category_offset():
    x, y, categories = toy_points()
    keep = np.ones(len(y), dtype=bool)
    direction = general_direction([x], y, categories, keep, 3)
    assert direction[0] > 0.99
    assert abs(direction[1]) < 0.05


def test_removed_items_are_not_used():
    x, y, categories = toy_points()
    keep = np.ones(len(y), dtype=bool)
    keep[0] = False
    changed = x.copy()
    changed[0] = 1000.0
    a = category_directions([x], y, categories, keep, 3)["a"]
    b = category_directions([changed], y, categories, keep, 3)["a"]
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(
        general_direction([x], y, categories, keep, 3),
        general_direction([changed], y, categories, keep, 3),
    )


def test_direction_cosines():
    rows = direction_cosines({"x": np.array([1.0, 0.0]), "y": np.array([0.0, 1.0])})
    assert rows == [("x", "y", 0.0)]


def test_pole_log_probs_use_full_vocabulary():
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    result = pole_log_probs(logits, torch.tensor([1, 3]))
    expected = torch.log_softmax(logits, dim=-1)[:, [1, 3]].numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_config_in_repo_is_valid():
    check_config(load_test_config())


@pytest.mark.parametrize(
    "change",
    [
        {"layer": 12},
        {"direction_ambiguity": "none"},
        {"steering_constants": [0.5, 1.0]},
        {"negative_poles": ["typical"]},
        {"positive_poles": [True, "common"]},
        {"template": "As an example of {category}, {item} {be} fairly"},
    ],
)
def test_check_config_rejects_bad_values(change):
    config = load_test_config()
    config.update(change)
    with pytest.raises(ValueError):
        check_config(config)


def toy_directions(config, d=4):
    directions = {}
    for t in config["activation_types"]:
        for k, c in enumerate(["a", "b"]):
            directions[f"category/{t}/{c}"] = np.eye(d)[k]
        directions[f"general/{t}"] = np.eye(d)[2]
    return directions


def test_steering_vectors_use_own_category():
    config = load_test_config()
    config["n_random_directions"] = 2
    vectors, randoms = steering_vectors(config, toy_directions(config), 4)
    assert randoms.shape == (2, 4)
    out = vectors["category/raw"](["b", "a", "b"])
    np.testing.assert_allclose(out, np.eye(4)[[1, 0, 1]])
    np.testing.assert_allclose(
        vectors["general/cat_contrast"](["a", "b"]), np.eye(4)[[2, 2]]
    )
    assert set(vectors) == {
        "category/raw",
        "general/raw",
        "category/cat_contrast",
        "general/cat_contrast",
        "category/nonce_contrast",
        "general/nonce_contrast",
        "random/0",
        "random/1",
    }


def test_plot_data_and_page():
    config = copy.deepcopy(load_test_config())
    poles = config["positive_poles"] + config["negative_poles"]
    items = [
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
    ]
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
                for p, word in enumerate(poles):
                    row[f"logprob_{word}"] = -float(p) - constant
                rows.append(row)
    cosines = direction_cosines(toy_directions(config))
    data = build_plot_data(config, items, rows, cosines, "run")
    n_constants = len(config["steering_constants"])
    assert len(data["values"]["category/raw"]) == n_constants
    assert len(data["values"]["category/raw"][0]) == len(items) * len(poles)
    assert data["values"]["random/0"][0][len(poles) + 1] == -1.0 + 1.0
    assert data["randoms"] == ["random/0"]
    assert data["constants"][data["zero_index"]] == 0.0
    page = render_html(config, data)
    assert "__" not in page.split('id="page-data"')[0]
    text = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(text)["poles"] == poles
