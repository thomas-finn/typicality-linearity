import json

import numpy as np
from test_global_probes import FakeModel, cat_rows, write_csv

from typicality_linearity import castro_probe_experiment
from typicality_linearity.castro_probe_experiment import (
    castro_typicality,
    metrics_in_categories,
    run,
)


def castro_rows():
    rows = []
    for category in ("bird", "city"):
        for i in range(6):
            item = f"{category}{i}"
            rows.append(
                {
                    "item": item,
                    "item_category": category,
                    "total_all": str(0.1 * (6 - i)),
                    "first_all": "0.0",
                    "rank_all": str(1.0 + i),
                    "item_text": item,
                    "category": category,
                    "is_item_category": "True",
                    "castro_eval_1": f"A {item} is a kind of {category}.",
                    "castro_eval_2": f"When you think about {category}s, it is {item}.",
                }
            )
    return rows


def test_typicality_sign_and_metrics_in_categories():
    rows = castro_rows()
    typicality = castro_typicality(rows, [("total_all", 1), ("rank_all", -1)])
    categories = np.array([r["item_category"] for r in rows])
    # A score that falls with rank_all is typical for both stats.
    scores = -np.array([float(r["rank_all"]) for r in rows])
    values = metrics_in_categories(
        scores, typicality, categories, ["bird", "city"], ["spearman"]
    )
    np.testing.assert_allclose(values, 1.0)


def test_constant_stat_gives_nan():
    rows = castro_rows()
    typicality = castro_typicality(rows, [("first_all", 1)])
    categories = np.array([r["item_category"] for r in rows])
    values = metrics_in_categories(
        np.arange(12.0), typicality, categories, ["bird", "city"], ["spearman"]
    )
    assert np.isnan(values).all()


def test_run_end_to_end(tmp_path, monkeypatch):
    cat_path = tmp_path / "cat.csv"
    castro_path = tmp_path / "castro.csv"
    write_csv(cat_path, cat_rows())
    write_csv(castro_path, castro_rows())
    config = {
        "experiment": "test-castro",
        "title": "Test",
        "model": "fake",
        "cat_contrast_csv": str(cat_path),
        "prompt_columns": ["rosch_example", "rosch_neg"],
        "castro_eval_csv": str(castro_path),
        "castro_prompt_columns": ["castro_eval_1", "castro_eval_2"],
        "castro_stats": {"total_all": 1, "first_all": 1, "rank_all": -1},
        "layers": [1, 2],
        "position": "period",
        "ambiguity": ["include", "exclude_core"],
        "n_groups": [2, 3],
        "over_categories_groups": "per_category",
        "metrics": ["spearman", "pearson"],
        "target": "rating_zscore",
        "target_sign": -1,
        "batch_size": 2,
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "seed": 0,
        "activation_cache_dir": str(tmp_path / "cache"),
        "output_dir": str(tmp_path / "out"),
        "html_name": "page.html",
        "copy_html_to": str(tmp_path / "copy"),
    }
    monkeypatch.setattr(castro_probe_experiment, "LazyModel", FakeModel)
    run_dir = run(config, "config.yaml")
    with np.load(run_dir / "scores.npz") as data:
        # (ambiguity, layer, groups, castro prompt, ...)
        assert data["scores_raw"].shape == (2, 2, 2, 2, 12)
        assert data["metrics_by_category"].shape == (2, 2, 2, 2, 3, 2, 2)
        assert data["metrics"].shape == (2, 2, 2, 2, 3, 2)
        assert np.isfinite(data["scores_raw"]).all()
        # first_all is constant in each category.
        assert np.isnan(data["metrics"][..., 1, :]).all()
        assert np.isfinite(data["metrics"][..., 0, :]).all()
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert (tmp_path / "copy" / "page.html").exists()
    assert "All Castro categories" in (run_dir / "page.html").read_text()
