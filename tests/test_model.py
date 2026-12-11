import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from second_moment_protection import model as model_module
from second_moment_protection.model import (
    BLOCKS,
    HEADS,
    INITIAL_SCALE,
    MLP_WIDTH,
    WIDTH,
    Classifier,
    _uninitialised,
    new_model,
    resolve_device,
)
from second_moment_protection.task import generator, row_count

BLOCK_PARTS = ("attention_norm", "query", "key", "value", "output", "mlp_norm", "mlp_in", "mlp_out")
NAMES = (
    ["position_embedding", "token_embedding.weight"]
    + [
        f"blocks.{b}.{part}.{kind}"
        for b in range(2)
        for part in BLOCK_PARTS
        for kind in ("weight", "bias")
    ]
    + ["final_norm.weight", "final_norm.bias", "head.weight", "head.bias"]
)


def reference_logits(model, tokens):
    """The forward pass written out: pre-norm blocks, plain attention, exact GELU."""
    p = dict(model.named_parameters())

    def linear(x, name):
        return F.linear(x, p[f"{name}.weight"], p[f"{name}.bias"])

    def norm(x, name):
        return F.layer_norm(x, (128,), p[f"{name}.weight"], p[f"{name}.bias"], eps=1e-5)

    n = len(tokens)
    x = F.embedding(tokens, p["token_embedding.weight"]) + p["position_embedding"]
    for block in ("blocks.0", "blocks.1"):
        h = norm(x, f"{block}.attention_norm")
        q, k, v = (
            linear(h, f"{block}.{part}").view(n, 3, 4, 32).transpose(1, 2)
            for part in ("query", "key", "value")
        )
        scores = q @ k.transpose(-2, -1) / math.sqrt(32)
        mixed = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(n, 3, 128)
        x = x + linear(mixed, f"{block}.output")
        x = x + linear(
            F.gelu(linear(norm(x, f"{block}.mlp_norm"), f"{block}.mlp_in")), f"{block}.mlp_out"
        )
    return linear(norm(x[:, -1], "final_norm"), "head")


def ordinary_tokens(count, vocabulary=256, seed=0):
    """Rows of [vocabulary-1 token, vocabulary-2 token, query]."""
    rng = np.random.default_rng(seed)
    first = rng.integers(0, vocabulary, count)
    second = rng.integers(vocabulary, 2 * vocabulary, count)
    return torch.from_numpy(np.stack([first, second, np.full(count, 2 * vocabulary)], axis=1))


def test_constants():
    assert (WIDTH, HEADS, BLOCKS, MLP_WIDTH, INITIAL_SCALE) == (128, 4, 2, 512, 0.02)


def test_parameter_names_shapes_and_attributes():
    model = new_model(0, 256)
    assert isinstance(model, Classifier)
    assert (model.seed, model.vocabulary) == (0, 256)
    shapes = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    assert list(shapes) == NAMES and len(NAMES) == 38
    assert shapes["position_embedding"] == (3, 128)
    assert shapes["token_embedding.weight"] == (513, 128)
    assert shapes["blocks.1.query.weight"] == (128, 128)
    assert shapes["blocks.1.mlp_in.weight"] == (512, 128)
    assert shapes["blocks.1.mlp_out.weight"] == (128, 512)
    assert shapes["final_norm.weight"] == (128,)
    assert shapes["head.weight"] == (8, 128) and shapes["head.bias"] == (8,)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


@pytest.mark.parametrize(
    "vocabulary, count", [(256, 463_880), (512, 529_416), (1024, 660_488), (4096, 1_446_920)]
)
def test_parameter_count(vocabulary, count):
    model = new_model(0, vocabulary)
    assert sum(parameter.numel() for parameter in model.parameters()) == count
    assert count == 128 * row_count(vocabulary) + 398_216


def test_each_matrix_is_its_own_draw_named_after_its_parameter():
    for name, parameter in new_model(5, 256).named_parameters():
        if parameter.dim() >= 2:
            draw = generator(5, f"model:{name}").standard_normal(
                tuple(parameter.shape), dtype=np.float32
            )
            assert np.array_equal(parameter.detach().numpy(), draw * np.float32(0.02)), name


def test_norm_weights_are_one_and_every_other_vector_is_zero():
    vectors = [(name, p) for name, p in new_model(5, 256).named_parameters() if p.dim() == 1]
    assert len(vectors) == 23
    for name, parameter in vectors:
        expected = 1.0 if name.endswith("norm.weight") else 0.0
        assert bool((parameter == expected).all()), name


def test_initialisation_does_not_depend_on_the_vocabulary():
    small, large = new_model(3, 256), new_model(3, 1024)
    for (name, a), b in zip(small.named_parameters(), large.parameters(), strict=True):
        if name == "token_embedding.weight":
            assert torch.equal(a, b[:513])  # numpy's float32 normal draws are prefix-stable
        else:
            assert torch.equal(a, b), name


def test_one_seed_gives_one_model_and_seeds_differ():
    a, b, c = new_model(3, 256), new_model(3, 256), new_model(4, 256)
    for (name, pa), pb, pc in zip(
        a.named_parameters(), b.parameters(), c.parameters(), strict=True
    ):
        assert torch.equal(pa, pb), name
        if pa.dim() >= 2:
            assert not torch.equal(pa, pc), name


def test_the_global_torch_generator_is_left_as_found():
    before = torch.get_rng_state()
    new_model(0, 256)
    assert torch.equal(torch.get_rng_state(), before)


def test_the_parameters_are_float32_whatever_the_default_dtype():
    expected = new_model(0, 256)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = new_model(0, 256)
        assert torch.get_default_dtype() == torch.float64  # the caller's default is left as set
    finally:
        torch.set_default_dtype(default)
    for (name, parameter), other in zip(
        model.named_parameters(), expected.parameters(), strict=True
    ):
        assert parameter.dtype == torch.float32 and torch.equal(parameter, other), name


def test_numpy_integers_are_accepted_and_stored_as_python_ints():
    model = new_model(np.int64(3), np.int64(256))
    assert type(model.seed) is int and type(model.vocabulary) is int
    assert torch.equal(model.head.weight, new_model(3, 256).head.weight)


@pytest.mark.parametrize(
    "seed, vocabulary, error",
    [
        (0, 100, ValueError),
        (0, 248, ValueError),
        (0, 256.0, TypeError),
        (0, True, TypeError),
        (-1, 256, ValueError),
        (2**32, 256, ValueError),
        ((0, 1), 256, ValueError),
        (True, 256, ValueError),
    ],
)
def test_refusals(seed, vocabulary, error):
    with pytest.raises(error):
        new_model(seed, vocabulary)


def test_logits_are_float32_one_row_of_8_per_example():
    logits = new_model(0, 256)(ordinary_tokens(5))
    assert logits.dtype == torch.float32 and logits.shape == (5, 8)


def test_the_forward_pass_is_the_written_out_computation_bit_for_bit():
    model = new_model(0, 256)
    rng = np.random.default_rng(1)
    with torch.no_grad():  # move norm weights off 1 and biases off 0, so that every term counts
        for parameter in model.parameters():
            parameter.add_(
                torch.from_numpy(rng.standard_normal(tuple(parameter.shape), dtype=np.float32))
                * 0.3
            )
    tokens = ordinary_tokens(64)
    assert torch.equal(model(tokens), reference_logits(model, tokens))


def test_the_embedding_gradient_is_dense_and_exactly_zero_on_rows_absent_from_the_batch():
    model = new_model(0, 256)
    tokens = ordinary_tokens(8)
    F.cross_entropy(model(tokens), torch.arange(8)).backward()
    gradient = model.token_embedding.weight.grad
    assert gradient.layout == torch.strided and not gradient.is_sparse
    present = torch.zeros(513, dtype=torch.bool)
    present[tokens.flatten()] = True
    assert not gradient[~present].any()
    assert bool(gradient[present].ne(0).any(dim=1).all())


def test_device():
    expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device(None) == resolve_device() == expected
    assert resolve_device("cpu") == resolve_device(torch.device("cpu")) == torch.device("cpu")
    assert all(
        parameter.device.type == "cpu" for parameter in new_model(0, 256, device="cpu").parameters()
    )
    # tests/conftest.py hides any GPU, so a model built on the default device is on the CPU here
    assert not torch.cuda.is_available() and new_model(0, 256).head.weight.device.type == "cpu"


def test_an_uninitialised_model_draws_nothing_and_takes_the_weights_it_is_given(monkeypatch):
    def no_draw(*args, **kwargs):
        raise AssertionError("an initial weight was drawn")

    reference = new_model(3, 256)
    monkeypatch.setattr(model_module, "generator", no_draw)
    with pytest.raises(AssertionError):
        new_model(3, 256)  # the stand-in generator would see any draw
    before = torch.get_rng_state()
    model = _uninitialised(3, 256)
    assert torch.equal(torch.get_rng_state(), before)  # torch's global generator is not touched
    assert isinstance(model, Classifier) and (model.seed, model.vocabulary) == (3, 256)

    def layout(m):
        return [
            (name, tuple(p.shape), p.dtype, p.device.type, p.requires_grad)
            for name, p in m.named_parameters()
        ]

    assert layout(model) == layout(reference) == layout(_uninitialised(3, 256, device="cpu"))
    model.load_state_dict(reference.state_dict())
    tokens = ordinary_tokens(16)
    assert torch.equal(model(tokens), reference(tokens))
