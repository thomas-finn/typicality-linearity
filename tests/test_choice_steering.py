import csv

import numpy as np
import pytest

from typicality_linearity.choice_steering import (
    category_directions,
    probe_direction,
    random_direction,
    steered_log_probs,
)


class CharTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 200 + 1 for ch in text]

    def decode(self, ids):
        return "".join(chr(i - 1) for i in ids)


def tiny_model():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=202,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(config).eval()


def full_pass_log_p(model, ids, n_context, layer, direction, alpha, steer=None):
    """log p of ids[n_context:], with h <- h + alpha ||h|| u at index steer
    (an int or a list of ints; default n_context - 1) of
    hidden_states[layer], in one full forward pass."""
    import torch

    u = torch.tensor(direction, dtype=torch.float32)
    if steer is None:
        steer = n_context - 1
    steered = [steer] if isinstance(steer, int) else list(steer)

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.clone()
        for position in steered:
            h = hidden[0, position]
            hidden[0, position] = h + alpha * h.norm() * u
        if isinstance(output, tuple):
            return (hidden, *output[1:])
        return hidden

    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
    finally:
        handle.remove()
    token_log_p = torch.log_softmax(logits, dim=-1)
    return sum(token_log_p[p - 1, ids[p]].item() for p in range(n_context, len(ids)))


def test_steered_log_probs_match_a_full_forward_pass():
    model = tiny_model()
    tokenizer = CharTokenizer()
    directions = np.stack([random_direction(32, seed=1), random_direction(32, seed=2)])
    settings = [(0, 0.0), (0, 0.5), (1, -0.25)]
    jobs = [
        {
            "context": "Answer: The",
            "continuations": [" ab", " c"],
            "settings": settings,
        },
        {
            "context": "xy The",
            "continuations": [" dog", " longer"],
            "settings": settings,
        },
    ]
    log_p, n_tokens = steered_log_probs(
        model, tokenizer, jobs, directions, 2, "cpu", 201
    )
    assert log_p.shape == (2, 3, 2)
    assert n_tokens.tolist() == [[3, 2], [4, 7]]
    # Rows in chunks give the same values (4 rows: one chunk has 2 settings,
    # the other 1; 1 row: each row alone).
    for row_batch_size in (4, 1):
        chunked, _ = steered_log_probs(
            model,
            tokenizer,
            jobs,
            directions,
            2,
            "cpu",
            201,
            row_batch_size=row_batch_size,
        )
        assert np.allclose(chunked, log_p, atol=1e-5)
    for k, job in enumerate(jobs):
        for s, (index, alpha) in enumerate(job["settings"]):
            direction = directions[index]
            for c, continuation in enumerate(job["continuations"]):
                ids = [201] + tokenizer.encode(job["context"] + continuation)
                n_context = 1 + len(job["context"])
                expected = full_pass_log_p(model, ids, n_context, 2, direction, alpha)
                assert log_p[k, s, c] == pytest.approx(expected, abs=1e-4)
    # Steering changes the result.
    assert not np.allclose(log_p[:, 0], log_p[:, 1])


def test_probe_direction_points_to_the_typical_items():
    rng = np.random.default_rng(0)
    typicality = np.arange(9.0)
    axis = np.zeros(5)
    axis[2] = 1.0
    x = rng.normal(scale=0.01, size=(9, 5)) + typicality[:, None] * axis
    direction, norm = probe_direction(x, typicality, 3)
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    assert direction[2] > 0.99
    assert norm == pytest.approx(6.0, abs=0.1)

    directions = category_directions(
        np.vstack([x, -x]), ["a"] * 9 + ["b"] * 9, np.tile(typicality, 2), 3
    )
    assert directions["a"][0][2] > 0.99
    assert directions["b"][0][2] < -0.99


def test_random_direction_is_unit_and_fixed_by_seed():
    a = random_direction(16, seed=0)
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert np.allclose(a, random_direction(16, seed=0))
    assert not np.allclose(a, random_direction(16, seed=1))


def test_question_prompt_format():
    from typicality_linearity.choice_typicality import choice_context

    examples = [
        {"category": "fruit", "first": "orange", "second": "tomato", "answer": "orange"}
    ]
    context = choice_context(examples, "chair", "television", "furniture", "question")
    assert context == (
        "Question: Which is a better example of a fruit, the orange or the tomato?\n"
        "Answer: The orange.\n"
        "Question: Which is a better example of furniture, the chair or the "
        "television?\nAnswer: The"
    )


def test_run_end_to_end(tmp_path):
    import csv
    import json

    import yaml
    from test_choice_typicality import EXAMPLES, SWAPS, rows, write_rows

    from typicality_linearity.choice_steering_experiment import (
        load_config,
        make_directions,
        make_settings,
        run,
    )

    data = rows()
    path = tmp_path / "rosch.csv"
    write_rows(path, data)
    config = {
        "experiment": "test-choice-steering",
        "title": "Test",
        "model": "fake",
        "rosch_csv": str(path),
        "prompt_format": "question",
        "examples": EXAMPLES,
        "swap_examples": SWAPS,
        "nonce_category": "wugawrar",
        "layer": 2,
        "alphas": [-0.5, 0.0, 0.5],
        "directions": {
            "path": str(tmp_path / "dirs" / "d.npz"),
            "prompts_csv": str(path),
            "prompt_columns": ["p"],
            "layers": [0, 1, 2],
            "position": "period",
            "n_groups": 3,
            "batch_size": 2,
            "activation_cache_dir": str(tmp_path / "cache"),
            "random_seed": 0,
        },
        "ambiguity": ["include", "exclude_core"],
        "metrics": ["spearman", "pearson", "slope", "mean"],
        "target": "rating_zscore",
        "target_sign": -1,
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "seed": 0,
        "output_dir": str(tmp_path / "out"),
        "png_name": "steer.png",
        "copy_png_to": str(tmp_path / "copy"),
        "html_name": "steer.html",
        "copy_html_to": str(tmp_path / "copy"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    config = load_config(config_path)

    # Fake activations: typicality along axis 0.
    def activations(config, metadata):
        typicality = -np.array([float(r["rating_zscore"]) for r in data])
        x = np.zeros((len(data), 8))
        x[:, 0] = typicality
        x[:, 1] = np.arange(len(data)) % 2
        return data, x

    make_directions(config, config_path, activations=activations)
    summary = json.loads((tmp_path / "dirs" / "d.json").read_text())
    assert summary["categories"] == ["toy", "bird"]

    settings = make_settings(config["alphas"])
    assert settings == [
        ("probe", -0.5),
        ("probe", 0.0),
        ("probe", 0.5),
        ("random", -0.5),
        ("random", 0.5),
    ]
    typicality = {r["item_text"]: -float(r["rating_zscore"]) for r in data}

    def fake_scorer(config, trials, settings, metadata):
        # log p(item) = (1 + alpha) * typicality for the probe, typicality
        # for the random direction; 0 in the nonce trials.
        log_p = np.zeros((len(trials), len(settings), 2))
        for k, t in enumerate(trials):
            if t["condition"] != "real":
                continue
            for s, (direction, alpha) in enumerate(settings):
                gain = 1 + alpha if direction == "probe" else 1.0
                log_p[k, s, 0] = gain * typicality[t["target"]]
                log_p[k, s, 1] = gain * typicality[t["anchor"]]
        return log_p, np.ones((len(trials), 2), dtype=int)

    run_dir = run(config, config_path, scorer=fake_scorer)
    with open(run_dir / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    # 3 probe + 3 random settings, 2 ambiguity, 3 kinds, 4 metrics.
    assert len(summary) == 6 * 2 * 3 * 4
    slope = {
        (r["direction"], float(r["alpha"])): float(r["mean_over_categories"])
        for r in summary
        if r["metric"] == "slope"
        and r["ambiguity"] == "include"
        and r["score_kind"] == "score"
    }
    # The score is linear in the gain: the slope grows with alpha for the
    # probe (gain 0.5, 1, 1.5) and does not change for the random direction.
    assert slope[("probe", -0.5)] < slope[("probe", 0.0)] < slope[("probe", 0.5)]
    assert slope[("probe", 0.5)] == pytest.approx(3 * slope[("probe", -0.5)])
    assert slope[("random", -0.5)] == pytest.approx(slope[("probe", 0.0)])
    assert slope[("random", 0.0)] == pytest.approx(slope[("probe", 0.0)])
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert (run_dir / "directions.npz").exists()
    assert (tmp_path / "copy" / "steer.png").read_bytes()[:4] == b"\x89PNG"
    with open(run_dir / "trials.csv") as f:
        assert len(list(csv.DictReader(f))) == metadata["n_trials"]
    log_probs = np.load(run_dir / "log_probs.npz")
    assert log_probs["log_p"].shape == (metadata["n_trials"], len(settings), 2)
    assert not (run_dir / "significance.csv").exists()

    # The page: every setting and scope has values.
    import re

    from typicality_linearity.choice_steering_page import build_page_data

    data = build_page_data(run_dir)
    assert data["alphas"] == [-0.5, 0.0, 0.5]
    assert data["categories"] == ["toy", "bird"]
    spearman = data["stats"]["include"]["score"]["spearman"]
    for direction in ("probe", "random"):
        for scope in ("toy", "bird", "mean"):
            assert None not in spearman[direction][scope]
    assert all(x is not None for x in data["scores"]["random"])
    page = (tmp_path / "copy" / "steer.html").read_text()
    found = re.search(
        r'id="page-data" type="application/json">(.*?)</script>', page, re.DOTALL
    )
    json.loads(found.group(1), parse_constant=lambda name: pytest.fail(name))

    # Five random directions: the null region and p.
    config["n_random_directions"] = 5
    config["row_batch_size"] = 8
    # A new output directory: the run id has a resolution of one second.
    config["output_dir"] = str(tmp_path / "out_null")
    run_dir = run(config, config_path, scorer=fake_scorer)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["n_settings"] == 3 + 5 * 2
    assert metadata["random_directions"]["random_04"] == 4
    with open(run_dir / "significance.csv") as f:
        significance = list(csv.DictReader(f))
    by_alpha = {
        float(r["alpha"]): r
        for r in significance
        if r["scope"] == "mean"
        and r["metric"] == "slope"
        and r["ambiguity"] == "include"
        and r["score_kind"] == "score"
    }
    # The random directions do not change the score: their range is the
    # baseline, and the probe change is larger than all of them.
    assert float(by_alpha[0.5]["null_q025"]) == pytest.approx(
        float(by_alpha[0.5]["baseline"])
    )
    assert float(by_alpha[0.5]["p"]) == pytest.approx(1 / 6)
    assert float(by_alpha[0.5]["p_alphas"]) == pytest.approx(1 / 6)
    assert by_alpha[0.0]["p"] == "nan"
    # The random vectors are saved: the same as random_matrix.
    from typicality_linearity.choice_steering_experiment import random_matrix

    saved = np.load(run_dir / "random_directions.npz")
    assert saved["name"].tolist() == [f"random_{k:02d}" for k in range(5)]
    assert saved["seed"].tolist() == [0, 1, 2, 3, 4]
    assert np.allclose(saved["vector"], random_matrix(config, 8))
    # One-sided test of the mean score: the probe raises the score at
    # alpha 0.5 more than all 5 random directions (which do not change it).
    with open(run_dir / "one_sided.csv") as f:
        one_sided = {r["scope"]: r for r in csv.DictReader(f)}
    assert set(one_sided) == {"mean", "toy", "bird"}
    assert float(one_sided["mean"]["p_+0.5"]) == pytest.approx(1 / 6)
    data = build_page_data(run_dir)
    assert data["nRandom"] == 5
    assert data["randomName"] == "random_00"
    null = data["null"]["include"]["score"]["slope"]["mean"]
    assert null["pAlphas"][2] == pytest.approx(1 / 6, abs=1e-4)
    assert (tmp_path / "copy" / "steer.png").exists()

    # No random directions: the probe only, no page.
    config["n_random_directions"] = 0
    config["output_dir"] = str(tmp_path / "out_probe_only")
    config["html_name"] = "probe_only.html"
    run_dir = run(config, config_path, scorer=fake_scorer)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["n_settings"] == 3
    with open(run_dir / "summary.csv") as f:
        assert {r["direction"] for r in csv.DictReader(f)} == {"probe"}
    with open(run_dir / "items.csv") as f:
        assert {r["direction"] for r in csv.DictReader(f)} == {"probe"}
    assert not (run_dir / "significance.csv").exists()
    assert not (run_dir / "one_sided.csv").exists()
    assert not (run_dir / "random_directions.npz").exists()
    assert not (run_dir / "probe_only.html").exists()


def test_setting_score_arrays_match_item_scores():
    from test_choice_typicality import EXAMPLES, SWAPS, rows

    from typicality_linearity.choice_steering_experiment import setting_score_arrays
    from typicality_linearity.choice_typicality import item_scores, make_trials

    data = rows()
    trials = make_trials(data, EXAMPLES, SWAPS, "wugawrar", "question")
    rng = np.random.default_rng(0)
    log_p = rng.normal(size=(len(trials), 3, 2))
    arrays = setting_score_arrays(trials, log_p, len(data))
    for s in range(3):
        steered = [
            dict(t, log_p_target=log_p[k, s, 0], log_p_anchor=log_p[k, s, 1])
            for k, t in enumerate(trials)
        ]
        expected = item_scores(steered, len(data))
        for kind in ("real", "nonce", "score"):
            assert np.allclose(arrays[kind][s], expected[kind])


def test_null_values_two_sided_and_corrected():
    from typicality_linearity.choice_steering_experiment import null_values

    alphas = [-0.5, 0.0, 0.5]
    probe = {-0.5: 0.2, 0.0: 0.5, 0.5: 0.6}
    # Changes of the random directions from 0.5: (0.05, 0.4), (0.25, 0),
    # (0.1, 0.1).
    randoms = [
        {-0.5: 0.45, 0.0: 0.5, 0.5: 0.9},
        {-0.5: 0.75, 0.0: 0.5, 0.5: 0.5},
        {-0.5: 0.4, 0.0: 0.5, 0.5: 0.6},
    ]
    rows = {r["alpha"]: r for r in null_values(probe, randoms, alphas)}
    # alpha -0.5: probe change 0.3; no random change >= 0.3 at -0.5.
    assert rows[-0.5]["p"] == pytest.approx(1 / 4)
    # Largest changes over alpha: 0.4, 0.25, 0.1; one is >= 0.3.
    assert rows[-0.5]["p_alphas"] == pytest.approx(2 / 4)
    # alpha 0.5: probe change 0.1; 0.4 and 0.1 are >= 0.1.
    assert rows[0.5]["p"] == pytest.approx(3 / 4)
    assert np.isnan(rows[0.0]["p"])


def test_score_trials_uses_the_probe_of_each_category(tmp_path, monkeypatch):
    """score_trials with a tiny model: each setting has the probe of the
    trial's category or the right random direction."""
    from test_choice_typicality import EXAMPLES, SWAPS, rows

    from typicality_linearity import activations
    from typicality_linearity.choice_steering_experiment import (
        make_settings,
        random_matrix,
        random_names,
        score_trials,
    )
    from typicality_linearity.choice_typicality import make_trials

    model = tiny_model()
    tokenizer = CharTokenizer()
    monkeypatch.setattr(activations, "choose_device", lambda device: "cpu")
    monkeypatch.setattr(activations, "load_model", lambda *a: (tokenizer, model))
    rng = np.random.default_rng(3)
    probes = rng.normal(size=(2, 32))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    path = tmp_path / "d.npz"
    np.savez(path, categories=np.array(["toy", "bird"]), probe=probes, layer=2)
    config = {
        "model": "fake",
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "layer": 2,
        "directions": {"path": str(path), "random_seed": 0},
        "n_random_directions": 2,
        "row_batch_size": 5,
    }
    data = rows()
    trials = make_trials(data, EXAMPLES, SWAPS, "wugawrar", "question")[:4]
    trials += [
        t
        for t in make_trials(data, EXAMPLES, SWAPS, "wugawrar", "question")
        if t["category"] == "bird"
    ][:4]
    settings = make_settings([-0.5, 0.0, 0.5], random_names(config))
    metadata = {}
    log_p, _ = score_trials(config, trials, settings, metadata)
    assert log_p.shape == (8, 3 + 2 * 2, 2)
    assert metadata["allow_tf32"] is False

    randoms = random_matrix(config, 32)
    names = {"random_00": randoms[0], "random_01": randoms[1]}
    for k, trial in enumerate(trials):
        probe = probes[0 if trial["category"] == "toy" else 1]
        for s, (name, alpha) in enumerate(settings):
            direction = probe if name == "probe" else names[name]
            for c, item in enumerate((trial["target"], trial["anchor"])):
                context = trial["context"]
                ids = tokenizer.encode(context + " " + item)
                expected = full_pass_log_p(
                    model, ids, len(context), 2, direction, alpha
                )
                assert log_p[k, s, c] == pytest.approx(expected, abs=1e-4)


def test_steering_an_earlier_token_matches_a_full_forward_pass():
    model = tiny_model()
    tokenizer = CharTokenizer()
    directions = np.stack([random_direction(32, seed=4), random_direction(32, seed=5)])
    settings = [(0, 0.0), (0, 0.5), (1, -0.25)]
    context = "Which, the cat or the dog?\nAnswer: The"
    # Steer the "t" of "cat" (index 15 of the context).
    jobs = [
        {
            "context": context,
            "continuations": [" cat", " dog"],
            "settings": settings,
            "steer_index": context.index("cat") + 2,
        }
    ]
    for row_batch_size in (None, 4):
        log_p, _ = steered_log_probs(
            model,
            tokenizer,
            jobs,
            directions,
            2,
            "cpu",
            201,
            row_batch_size=row_batch_size,
        )
        for s, (index, alpha) in enumerate(settings):
            for c, continuation in enumerate(jobs[0]["continuations"]):
                ids = [201] + tokenizer.encode(context + continuation)
                n_context = 1 + len(context)
                # +1: the prefix token is before the context.
                expected = full_pass_log_p(
                    model,
                    ids,
                    n_context,
                    2,
                    directions[index],
                    alpha,
                    steer=1 + jobs[0]["steer_index"],
                )
                assert log_p[0, s, c] == pytest.approx(expected, abs=1e-4)
    assert not np.allclose(log_p[0, 0], log_p[0, 1])


def test_steered_log_probs_steer_several_tokens():
    """n_steered: the tokens from steer_index to steer_index + n_steered - 1
    are steered, each with its own norm."""
    model = tiny_model()
    tokenizer = CharTokenizer()
    directions = np.stack([random_direction(32, seed=1), random_direction(32, seed=2)])
    settings = [(0, 0.0), (0, 0.5), (1, -0.25)]
    context = "the cat or the dog?"
    job = {
        "context": context,
        "continuations": [" ab", " c"],
        "settings": settings,
        "steer_index": 4,
        "n_steered": 3,
    }
    for row_batch_size in (None, 4):
        log_p, _ = steered_log_probs(
            model,
            tokenizer,
            [job],
            directions,
            2,
            "cpu",
            201,
            row_batch_size=row_batch_size,
        )
        for s, (index, alpha) in enumerate(settings):
            for c, continuation in enumerate(job["continuations"]):
                ids = [201] + tokenizer.encode(context + continuation)
                expected = full_pass_log_p(
                    model,
                    ids,
                    1 + len(context),
                    2,
                    directions[index],
                    alpha,
                    steer=[5, 6, 7],
                )
                assert log_p[0, s, c] == pytest.approx(expected, abs=1e-4)
    with pytest.raises(ValueError, match="n_steered"):
        steered_log_probs(
            model,
            tokenizer,
            [dict(job, n_steered=len(context) - 3)],
            directions,
            2,
            "cpu",
            201,
        )


def test_first_token_index():
    from typicality_linearity.choice_steering import first_token_index

    tokenizer = CharTokenizer()
    context = "the cat or the dog?"
    assert first_token_index(tokenizer, context, context.index("cat")) == 4

    class WordTokenizer:
        """Qwen-like: a word and the space before it are one token."""

        def encode(self, text, add_special_tokens=False):
            import re

            return re.findall(r" ?[^ ]+| ", text)

    context = "the fire engine or the cat?"
    start = context.index("fire")
    first = first_token_index(WordTokenizer(), context, start)
    assert WordTokenizer().encode(context)[first] == " fire"


def test_steer_token_index():
    from typicality_linearity.choice_steering import steer_token_index

    tokenizer = CharTokenizer()
    context = "the cat or the dog?"
    assert steer_token_index(tokenizer, context, context.index("cat") + 3) == 6

    class MergingTokenizer:
        """Splits text into "ab" and the other runs of characters; the
        tokens are the parts. A cut inside "xab" gives the token "xa", which
        is not the first token "x" of "xab"."""

        def encode(self, text, add_special_tokens=False):
            return [part for part in text.replace("ab", "|ab|").split("|") if part]

    with pytest.raises(ValueError, match="not the first tokens"):
        steer_token_index(MergingTokenizer(), "xab", 2)


def test_score_trials_steers_the_last_target_token(tmp_path, monkeypatch):
    from test_choice_typicality import EXAMPLES, SWAPS, rows

    from typicality_linearity import activations
    from typicality_linearity.choice_steering_experiment import (
        make_settings,
        random_matrix,
        random_names,
        score_trials,
    )
    from typicality_linearity.choice_typicality import make_trials

    model = tiny_model()
    tokenizer = CharTokenizer()
    monkeypatch.setattr(activations, "choose_device", lambda device: "cpu")
    monkeypatch.setattr(activations, "load_model", lambda *a: (tokenizer, model))
    rng = np.random.default_rng(6)
    probes = rng.normal(size=(2, 32))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    path = tmp_path / "d.npz"
    np.savez(path, categories=np.array(["toy", "bird"]), probe=probes, layer=2)
    config = {
        "model": "fake",
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "layer": 2,
        "directions": {"path": str(path), "random_seed": 0},
        "n_random_directions": 2,
        "row_batch_size": 6,
        "steer_position": "target_last",
    }
    all_trials = make_trials(rows(), EXAMPLES, SWAPS, "wugawrar", "question")
    # Both orders and both conditions.
    trials = all_trials[:4] + [t for t in all_trials if t["category"] == "bird"][:4]
    assert {t["order"] for t in trials} == {"target_first", "anchor_first"}
    settings = make_settings([-0.5, 0.0, 0.5], random_names(config))
    metadata = {}
    log_p, _ = score_trials(config, trials, settings, metadata)
    assert metadata["steer_position"] == "target_last"

    randoms = random_matrix(config, 32)
    names = {"random_00": randoms[0], "random_01": randoms[1]}
    for k, trial in enumerate(trials):
        probe = probes[0 if trial["category"] == "toy" else 1]
        # Character tokens: the last target token is target_end - 1.
        steer = trial["target_end"] - 1
        assert trial["context"][steer] == trial["target"][-1]
        for s, (name, alpha) in enumerate(settings):
            direction = probe if name == "probe" else names[name]
            for c, item in enumerate((trial["target"], trial["anchor"])):
                context = trial["context"]
                ids = tokenizer.encode(context + " " + item)
                expected = full_pass_log_p(
                    model, ids, len(context), 2, direction, alpha, steer=steer
                )
                assert log_p[k, s, c] == pytest.approx(expected, abs=1e-4)


def test_category_figure_has_one_panel_per_category(tmp_path):
    from typicality_linearity.choice_steering_plot import (
        category_series,
        save_category_figure,
    )

    rows = []
    for scope in ("mean", "toy", "bird", "fruit"):
        for alpha in (-0.5, 0.0, 0.5):
            rows.append(
                {
                    "metric": "mean",
                    "ambiguity": "include",
                    "score_kind": "score",
                    "scope": scope,
                    "alpha": str(alpha),
                    "observed": str(1 + alpha),
                    "null_q025": str(1 - abs(alpha)),
                    "null_q500": "1.0",
                    "null_q975": str(1 + abs(alpha)),
                    "p_alphas": "nan" if alpha == 0 else "0.02",
                    "n_random": "5",
                }
            )
    alphas, values, *_, n_random = category_series(rows, "mean", "include", "bird")
    assert alphas == [-0.5, 0.0, 0.5]
    assert values == [0.5, 1.0, 1.5]
    assert n_random == 5
    path = tmp_path / "by_category.png"
    save_category_figure(rows, path, "include", "Fake", 2, n_columns=2)
    assert path.exists() and path.stat().st_size > 0


def test_loo_probe_directions_leave_the_item_out():
    from typicality_linearity.choice_steering import (
        loo_probe_directions,
        probe_direction,
    )

    rng = np.random.default_rng(7)
    x = rng.normal(size=(12, 5))
    categories = np.array(["a"] * 7 + ["b"] * 5)
    typicality = rng.normal(size=12)
    directions = loo_probe_directions(x, categories, typicality, 3)
    for i in range(12):
        inside = np.flatnonzero((categories == categories[i]) & (np.arange(12) != i))
        expected = probe_direction(x[inside], typicality[inside], 3)[0]
        assert np.allclose(directions[i], expected)
    # Changing item 0 does not change its own direction.
    x2 = x.copy()
    x2[0] += 100.0
    assert np.allclose(
        loo_probe_directions(x2, categories, typicality, 3)[0], directions[0]
    )


def test_token_activations_match_a_full_forward_pass():
    import torch

    from typicality_linearity.choice_steering import token_activations

    model = tiny_model()
    tokenizer = CharTokenizer()
    sequences = [("the cat or the dog", 6), ("a doll", 5), ("the ox", 3)]
    acts = token_activations(model, tokenizer, sequences, 2, "cpu", 201, batch_size=2)
    for (context, index), a in zip(sequences, acts):
        ids = torch.tensor([[201] + tokenizer.encode(context)])
        with torch.no_grad():
            hidden = model(input_ids=ids, output_hidden_states=True).hidden_states[2]
        assert np.allclose(a, hidden[0, index + 1].numpy(), atol=1e-5)


def test_score_trials_with_item_token_loo_probes(tmp_path, monkeypatch):
    import torch
    from test_choice_typicality import EXAMPLES, SWAPS, rows

    from typicality_linearity import activations
    from typicality_linearity.choice_steering import probe_direction
    from typicality_linearity.choice_steering_experiment import (
        make_settings,
        random_matrix,
        random_names,
        score_trials,
    )
    from typicality_linearity.choice_typicality import make_trials

    model = tiny_model()
    tokenizer = CharTokenizer()
    monkeypatch.setattr(activations, "choose_device", lambda device: "cpu")
    monkeypatch.setattr(activations, "load_model", lambda *a: (tokenizer, model))
    rng = np.random.default_rng(6)
    probes = rng.normal(size=(2, 32))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    path = tmp_path / "d.npz"
    np.savez(path, categories=np.array(["toy", "bird"]), probe=probes, layer=2)
    csv_path = tmp_path / "rosch.csv"
    data = rows()
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    config = {
        "model": "fake",
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "layer": 2,
        "rosch_csv": str(csv_path),
        "target": "rating_zscore",
        "target_sign": -1,
        "directions": {"path": str(path), "random_seed": 0, "n_groups": 3},
        "n_random_directions": 1,
        "row_batch_size": 6,
        "steer_position": "target_last",
        "probe_source": "item_token_loo",
    }
    trials = make_trials(data, EXAMPLES, SWAPS, "wugawrar", "question")
    settings = make_settings([-0.1, 0.0, 0.1], random_names(config))
    metadata = {}
    log_p, _ = score_trials(config, trials, settings, metadata)
    saved = metadata["item_directions"]
    assert set(metadata["item_token_probe_checks"]) == {"toy", "bird"}

    # The activations: the steered token (character tokens: target_end - 1)
    # in the real trials, mean over the trials of the item.
    x = np.zeros((len(data), 32))
    counts = np.zeros(len(data))
    for t in trials:
        if t["condition"] != "real":
            continue
        ids = torch.tensor([tokenizer.encode(t["context"][: t["target_end"]])])
        with torch.no_grad():
            hidden = model(input_ids=ids, output_hidden_states=True).hidden_states[2]
        x[t["target_index"]] += hidden[0, -1].numpy()
        counts[t["target_index"]] += 1
    x /= counts[:, None]
    assert np.allclose(saved["activations"], x, atol=1e-4)
    typicality = -np.array([float(r["rating_zscore"]) for r in data])
    categories = np.array([r["category"] for r in data])
    for i in range(len(data)):
        inside = np.flatnonzero(
            (categories == categories[i]) & (np.arange(len(data)) != i)
        )
        expected = probe_direction(x[inside], typicality[inside], 3)[0]
        assert np.allclose(saved["directions"][i], expected, atol=1e-3)

    # Each trial is steered with the probe of its target (real and nonce).
    random = random_matrix(config, 32)[0]
    for k in range(0, len(trials), 9):
        t = trials[k]
        steer = t["target_end"] - 1
        for s, (name, alpha) in enumerate(settings):
            direction = (
                saved["directions"][t["target_index"]] if name == "probe" else random
            )
            for c, item in enumerate((t["target"], t["anchor"])):
                ids = tokenizer.encode(t["context"] + " " + item)
                expected = full_pass_log_p(
                    model, ids, len(t["context"]), 2, direction, alpha, steer=steer
                )
                assert log_p[k, s, c] == pytest.approx(expected, abs=1e-4)


def test_one_sided_rows():
    from typicality_linearity.choice_steering_experiment import one_sided_rows

    # Two categories of 2 items; the probe raises the score with alpha in
    # category a only; random directions do nothing, except random_01, which
    # raises category b more than the probe.
    categories = ["a", "a", "b", "b"]
    direction, alpha, score = [], [], []
    for name in ["probe", "random_00", "random_01", "random_02"]:
        for a in (-0.1, 0.0, 0.1):
            if name != "probe" and a == 0:
                continue
            gain = {"probe": (5.0, 0.0), "random_01": (0.0, 9.0)}.get(name, (0.0, 0.0))
            direction.append(name)
            alpha.append(a)
            score.append([gain[0] * a] * 2 + [gain[1] * a] * 2)
    item_scores = {
        "direction": np.array(direction),
        "alpha": np.array(alpha),
        "score": np.array(score),
    }
    rows = {r["scope"]: r for r in one_sided_rows(item_scores, categories)}
    assert rows["a"]["p_alphas"] == pytest.approx(1 / 4)
    assert rows["a"]["antisym_0.1"] == pytest.approx(0.5)
    assert rows["a"]["p_antisym_0.1"] == pytest.approx(1 / 4)
    assert rows["a"]["change_+0.1"] == pytest.approx(0.5)
    assert rows["a"]["change_-0.1"] == pytest.approx(-0.5)
    # In b the probe does nothing: all random directions are >= 0 = probe.
    assert rows["b"]["p_alphas"] == pytest.approx(1.0)
    # Mean over the categories: probe 0.25, random_01 0.45.
    assert rows["mean"]["antisym_0.1"] == pytest.approx(0.25)
    assert rows["mean"]["p_antisym_0.1"] == pytest.approx(2 / 4)


def test_make_directions_writes_period_loo_probes(tmp_path):
    import json

    from test_choice_typicality import rows

    from typicality_linearity.choice_steering import loo_probe_directions
    from typicality_linearity.choice_steering_experiment import make_directions

    data = rows()
    rng = np.random.default_rng(11)
    x = rng.normal(size=(len(data), 8))
    config = {
        "model": "fake",
        "layer": 2,
        "target": "rating_zscore",
        "target_sign": -1,
        "probe_source": "period_loo",
        "directions": {
            "path": str(tmp_path / "d.npz"),
            "prompt_columns": ["p"],
            "position": "period",
            "n_groups": 3,
            "random_seed": 0,
        },
    }
    make_directions(config, "c.yaml", activations=lambda config, metadata: (data, x))
    saved = np.load(tmp_path / "d.npz")
    categories = np.array([r["category"] for r in data])
    typicality = -np.array([float(r["rating_zscore"]) for r in data])
    assert np.allclose(
        saved["item_probe"], loo_probe_directions(x, categories, typicality, 3)
    )
    assert list(saved["item_text"]) == [r["item_text"] for r in data]
    assert list(saved["item_category"]) == list(categories)
    summary = json.loads((tmp_path / "d.json").read_text())
    assert set(summary["item_probe_cosine_with_category_probe"]) == {"toy", "bird"}


@pytest.mark.parametrize("position", ["last_context", "target_last", "target_all"])
def test_score_trials_with_period_loo_probes(tmp_path, monkeypatch, position):
    """Each trial is steered with the leave-one-out probe of its target,
    found by category and item text, at either position."""
    from test_choice_typicality import EXAMPLES, SWAPS, rows

    from typicality_linearity import activations
    from typicality_linearity.choice_steering_experiment import (
        make_settings,
        random_matrix,
        random_names,
        score_trials,
    )
    from typicality_linearity.choice_typicality import make_trials

    model = tiny_model()
    tokenizer = CharTokenizer()
    monkeypatch.setattr(activations, "choose_device", lambda device: "cpu")
    monkeypatch.setattr(activations, "load_model", lambda *a: (tokenizer, model))
    data = rows()
    csv_path = tmp_path / "rosch.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    rng = np.random.default_rng(12)
    item_probe = rng.normal(size=(len(data), 32))
    item_probe /= np.linalg.norm(item_probe, axis=1, keepdims=True)
    # The file is in another order than rosch_csv: the probes are found by
    # category and item text.
    order = rng.permutation(len(data))
    path = tmp_path / "d.npz"
    np.savez(
        path,
        categories=np.array(["toy", "bird"]),
        probe=rng.normal(size=(2, 32)),
        layer=2,
        item_probe=item_probe[order],
        item_category=np.array([data[i]["category"] for i in order]),
        item_text=np.array([data[i]["item_text"] for i in order]),
    )
    config = {
        "model": "fake",
        "device": "cpu",
        "dtype": "float32",
        "prefix_token": None,
        "layer": 2,
        "rosch_csv": str(csv_path),
        "directions": {"path": str(path), "random_seed": 0},
        "n_random_directions": 0,
        "row_batch_size": 6,
        "steer_position": position,
        "probe_source": "period_loo",
    }
    all_trials = make_trials(data, EXAMPLES, SWAPS, "wugawrar", "question")
    trials = all_trials[:4] + [t for t in all_trials if t["category"] == "bird"][:4]
    settings = make_settings([-0.3, 0.0, 0.3], random_names(config))
    metadata = {}
    log_p, _ = score_trials(config, trials, settings, metadata)

    assert random_matrix(config, 32).shape == (0, 32)
    assert len(settings) == 3
    if position == "target_all":
        examples = list(metadata["steered_token_examples"].values())
        assert all(len(e) >= 1 for e in examples)
        assert sum(metadata["n_steered_tokens"].values()) == len(trials)
    for k, t in enumerate(trials):
        steer = t["target_end"] - 1 if position == "target_last" else None
        if position == "target_all":
            # Character tokens: one token per character of the target.
            steer = list(range(t["target_end"] - len(t["target"]), t["target_end"]))
            assert "".join(t["context"][i] for i in steer) == t["target"]
        for s, (name, alpha) in enumerate(settings):
            direction = item_probe[t["target_index"]]
            for c, item in enumerate((t["target"], t["anchor"])):
                ids = tokenizer.encode(t["context"] + " " + item)
                expected = full_pass_log_p(
                    model, ids, len(t["context"]), 2, direction, alpha, steer=steer
                )
                assert log_p[k, s, c] == pytest.approx(expected, abs=1e-4)
