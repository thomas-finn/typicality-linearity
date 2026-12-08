import copy

import pytest
import torch
import yaml

from typicality_linearity.generation_steering import (
    COMMAS,
    CONTINUE,
    FINAL,
    GenerationSteeringHook,
    InputIdsRecorder,
    add_steering,
    cut_completion,
    register_generation_steering,
    sample_completions,
    steering_mask,
)
from typicality_linearity.generation_steering_experiment import (
    NO_DIRECTION,
    NO_MODE,
    check_config,
    generation_rows,
    random_direction,
)
from typicality_linearity.generation_steering_plot import build_plot_data, render_html

CONFIG_PATH = "experiments/steering/generations/config.yaml"


def load_test_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def test_add_steering_masked_position_only():
    hidden = torch.tensor([[[3.0, 4.0], [0.0, 2.0]]])
    direction = torch.tensor([1.0, 0.0])
    steered = add_steering(hidden, direction, 0.5, torch.tensor([[False, True]]))
    assert torch.equal(steered[0, 0], hidden[0, 0])
    # Norm of the last token is 2, so 0.5 * 2 * [1, 0] is added.
    assert torch.allclose(steered[0, 1], torch.tensor([1.0, 2.0]))


def test_add_steering_all_positions_uses_own_norm():
    hidden = torch.tensor([[[3.0, 4.0], [0.0, 2.0]]])
    direction = torch.tensor([0.0, 1.0])
    steered = add_steering(hidden, direction, -1.0, torch.tensor([[True, True]]))
    assert torch.allclose(steered[0, 0], torch.tensor([3.0, -1.0]))
    assert torch.allclose(steered[0, 1], torch.tensor([0.0, 0.0]))


def test_steering_mask_commas():
    ids = torch.tensor([[5, 9, 6, 9], [9, 5, 5, 5]])
    mask = steering_mask(COMMAS, ids, True, torch.tensor([9]))
    assert mask.tolist() == [[False, True, False, True], [True, False, False, False]]
    decode = steering_mask(COMMAS, torch.tensor([[9], [5]]), False, torch.tensor([9]))
    assert decode.tolist() == [[True], [False]]


def run_hook(mode, prefill_ids=(5, 6), decode_id=7, comma_ids=None):
    recorder = InputIdsRecorder()
    hook = GenerationSteeringHook(recorder)
    hook.start(torch.tensor([1.0, 0.0]), 1.0, mode, comma_ids)
    prefill = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])
    decode = torch.tensor([[[0.0, 1.0]]])
    recorder(None, (), {"input_ids": torch.tensor([list(prefill_ids)])})
    out_prefill = hook(None, None, (prefill,))
    recorder(None, (), {"input_ids": torch.tensor([[decode_id]])})
    out_decode = hook(None, None, decode)
    return out_prefill[0], out_decode


def test_hook_final_mode_steers_only_prefill_last_token():
    prefill, decode = run_hook(FINAL)
    assert torch.equal(prefill[0, 0], torch.tensor([0.0, 1.0]))
    assert torch.allclose(prefill[0, 1], torch.tensor([1.0, 1.0]))
    assert torch.equal(decode, torch.tensor([[[0.0, 1.0]]]))


def test_hook_continue_mode_steers_generated_tokens():
    prefill, decode = run_hook(CONTINUE)
    assert torch.equal(prefill[0, 0], torch.tensor([0.0, 1.0]))
    assert torch.allclose(prefill[0, 1], torch.tensor([1.0, 1.0]))
    assert torch.allclose(decode, torch.tensor([[[1.0, 1.0]]]))


def test_hook_commas_mode_steers_comma_tokens_only():
    # Comma id 9: the first prompt token and the generated token.
    prefill, decode = run_hook(COMMAS, (9, 6), 9, {9})
    assert torch.allclose(prefill[0, 0], torch.tensor([1.0, 1.0]))
    assert torch.equal(prefill[0, 1], torch.tensor([0.0, 1.0]))
    assert torch.allclose(decode, torch.tensor([[[1.0, 1.0]]]))
    prefill, decode = run_hook(COMMAS, (5, 6), 7, {9})
    assert torch.equal(prefill, torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]))
    assert torch.equal(decode, torch.tensor([[[0.0, 1.0]]]))


def test_hook_commas_mode_needs_comma_ids():
    hook = GenerationSteeringHook(InputIdsRecorder())
    with pytest.raises(ValueError):
        hook.start(torch.tensor([1.0, 0.0]), 1.0, COMMAS)


def test_hook_rejects_decode_without_cache():
    recorder = InputIdsRecorder()
    hook = GenerationSteeringHook(recorder)
    hook.start(torch.tensor([1.0, 0.0]), 1.0, CONTINUE)
    recorder(None, (), {"input_ids": torch.zeros(1, 3, dtype=torch.long)})
    hook(None, None, torch.zeros(1, 3, 2))
    with pytest.raises(ValueError):
        hook(None, None, torch.zeros(1, 3, 2))


def test_hook_stopped_does_nothing():
    hook = GenerationSteeringHook(InputIdsRecorder())
    hook.start(torch.tensor([1.0, 0.0]), 1.0, CONTINUE)
    hook.stop()
    hidden = torch.ones(1, 2, 2)
    assert hook(None, None, hidden) is hidden


class FakeTokenizer:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(config).eval()


SAMPLING = {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 6}


def generate(model, hook=None, alpha=0.0, mode=FINAL, direction=None, comma_ids=None):
    input_ids = torch.tensor([[5, 6, 7, 8]] * 3)
    attention_mask = torch.ones_like(input_ids)
    if hook is not None:
        hook.start(direction, alpha, mode, comma_ids)
    try:
        return sample_completions(
            model, FakeTokenizer(), input_ids, attention_mask, SAMPLING, seed=1
        )
    finally:
        if hook is not None:
            hook.stop()


def test_same_seed_gives_same_samples():
    model = tiny_model()
    assert generate(model) == generate(model)


def test_steering_changes_tiny_model_generations():
    model = tiny_model()
    hook, handle = register_generation_steering(model, 2)
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    try:
        base = generate(model)
        zero = generate(model, hook, 0.0, CONTINUE, direction)
        steered = generate(model, hook, 1.0, CONTINUE, direction)
    finally:
        handle.remove()
    assert base == zero
    assert steered != base


def test_commas_mode_in_generate():
    model = tiny_model()
    hook, handle = register_generation_steering(model, 2)
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    try:
        base = generate(model)
        # Token 49 is not in the prompt and is rarely sampled.
        unused = generate(model, hook, 1.0, COMMAS, direction, {49})
        # All ids are commas: every prompt and generated token is steered.
        steered = generate(model, hook, 1.0, COMMAS, direction, set(range(50)))
    finally:
        handle.remove()
    sampled = [c["completion"].split(" ") for c in base]
    if not any("49" in tokens for tokens in sampled):
        assert unused == base
    assert steered != base


def test_handle_removes_all_hooks():
    model = tiny_model()
    _, handle = register_generation_steering(model, 2)
    handle.remove()
    assert not model.model._forward_pre_hooks
    assert not model.model.layers[1]._forward_hooks


def test_random_direction_is_unit_and_reproducible():
    a = random_direction(16, 0, 10)
    assert abs(float((a**2).sum()) - 1.0) < 1e-9
    assert (a == random_direction(16, 0, 10)).all()
    assert not (a == random_direction(16, 0, 15)).all()


def test_continue_hook_is_called_once_per_forward_pass():
    model = tiny_model()
    hook, handle = register_generation_steering(model, 1)
    calls = []
    original = hook.__call__

    def counting(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        calls.append(hidden.shape[1])
        return original(module, inputs, output)

    # Replace the block hook; keep the input ids recorder.
    recorder_handle, block_handle = handle.handles
    block_handle.remove()
    block_handle = model.model.layers[0].register_forward_hook(counting)
    try:
        hook.start(torch.ones(16) / 4.0, 0.5, CONTINUE)
        sample_completions(
            model,
            FakeTokenizer(),
            torch.tensor([[5, 6, 7, 8]]),
            torch.ones(1, 4, dtype=torch.long),
            {**SAMPLING, "max_new_tokens": 4},
            seed=1,
        )
    finally:
        hook.stop()
        block_handle.remove()
        recorder_handle.remove()
    # Prefill with 4 tokens, then 1 token for each next step (if no early end).
    assert calls[0] == 4
    assert all(n == 1 for n in calls[1:])


def test_config_is_valid():
    check_config(load_test_config())


@pytest.mark.parametrize(
    "key, value",
    [
        ("steering_layers", [10, 12]),
        ("steer_modes", ["final", "every"]),
        ("steering_constants", [-1.0, 1.0]),
        ("steering_constants", [0.0, 1.0, 1.0]),
        ("initial_prompts", []),
        ("initial_prompts", [{"category": "bird", "prompt": "a"}]),
        (
            "initial_prompts",
            [
                {"category": "bird", "priming": "typical", "prompt": "a"},
                {"category": "bird", "priming": "atypical", "prompt": "a"},
            ],
        ),
        (
            "initial_prompts",
            [
                {"category": "bird", "priming": "typical", "prompt": "a"},
                {"category": "bird", "priming": "typical", "prompt": "b"},
            ],
        ),
        ("direction_kinds", ["typicality", "noise"]),
        ("direction_kinds", []),
    ],
)
def test_check_config_rejects(key, value):
    config = copy.deepcopy(load_test_config())
    config[key] = value
    with pytest.raises(ValueError):
        check_config(config)


def make_rows(config):
    rows = []
    sample = [{"completion": "x", "n_new_tokens": 1, "stop_reason": "max_tokens"}]
    samples = sample * config["n_samples"]
    for prompt_index, entry in enumerate(config["initial_prompts"]):
        prompt = entry["prompt"]
        rows += generation_rows(
            prompt_index, prompt, None, NO_DIRECTION, NO_MODE, 0.0, 0, samples
        )
        for layer in config["steering_layers"]:
            for kind in config["direction_kinds"]:
                for mode in config["steer_modes"]:
                    for alpha in config["steering_constants"]:
                        if float(alpha) != 0:
                            rows += generation_rows(
                                prompt_index,
                                prompt,
                                layer,
                                kind,
                                mode,
                                float(alpha),
                                0,
                                samples,
                            )
    return rows


def test_build_plot_data_has_all_cells():
    config = load_test_config()
    infos = [
        {
            "prompt_index": i,
            "category": entry["category"],
            "priming": entry["priming"],
            "prompt": entry["prompt"],
            "final_token": ",",
            **{f"norm_layer_{layer}": 10.0 for layer in config["steering_layers"]},
        }
        for i, entry in enumerate(config["initial_prompts"])
    ]
    rows = make_rows(config)
    data = build_plot_data(config, infos, rows, "run")
    n_nonzero = sum(1 for c in config["steering_constants"] if float(c) != 0)
    n_cells = 1 + (
        len(config["steering_layers"])
        * len(config["direction_kinds"])
        * len(config["steer_modes"])
        * n_nonzero
    )
    for generations in data["generations"]:
        assert len(generations) == n_cells
        assert all(len(s) == config["n_samples"] for s in generations.values())
    for layer in config["steering_layers"]:
        for kind in config["direction_kinds"]:
            for mode in config["steer_modes"]:
                for alpha, key in zip(data["alphas"], data["alpha_keys"]):
                    if alpha != 0:
                        cell = f"{layer}|{kind}|{mode}|{key}"
                        assert cell in data["generations"][0]
    data["generations"][0]["base"][0]["completion"] = "</script>"
    pairs = [(p["category"], p["priming"]) for p in data["prompts"]]
    assert pairs == [(e["category"], e["priming"]) for e in config["initial_prompts"]]
    page = render_html(config, data)
    assert 'id="category-select"' in page
    assert 'id="priming-select"' in page
    # The data block and the page script: a completion cannot end a script.
    assert page.count("</script>") == 2
    assert page.count("<th>Sample") == config["n_samples"]


def test_n_generate_calls():
    from typicality_linearity.generation_steering_experiment import n_generate_calls

    # 12 prompts x (1 + 4 layers x 1 direction x 1 mode x 14 nonzero alphas)
    assert n_generate_calls(load_test_config()) == 684


def test_cut_completion():
    # eos 0, stop token 9.
    assert cut_completion([3, 4, 0, 0], 0, {9}) == ([3, 4], "eos")
    assert cut_completion([3, 9, 0, 0], 0, {9}) == ([3, 9], "stop_token")
    assert cut_completion([3, 4, 5], 0, {9}) == ([3, 4, 5], "max_tokens")
    assert cut_completion([3, 9, 4], 0, set()) == ([3, 9, 4], "max_tokens")


def test_stop_tokens_end_rows_early():
    model = tiny_model()
    base = generate(model)
    input_ids = torch.tensor([[5, 6, 7, 8]] * 3)
    attention_mask = torch.ones_like(input_ids)
    # Stop at every token except the end token (0): each row has at most one
    # new token, the first token of the unstopped row.
    stopped = sample_completions(
        model,
        FakeTokenizer(),
        input_ids,
        attention_mask,
        SAMPLING,
        seed=1,
        stop_ids=set(range(1, 50)),
    )
    for b, s in zip(base, stopped):
        if b["n_new_tokens"] == 0:
            assert s["stop_reason"] == "eos"
            continue
        assert s["n_new_tokens"] == 1
        assert s["stop_reason"] == "stop_token"
        assert s["completion"] == b["completion"].split(" ")[0]
