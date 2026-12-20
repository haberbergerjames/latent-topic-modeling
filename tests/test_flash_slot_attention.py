
import pytest
import torch

from latent_topic_modeling.attention.slot import (
    FlashSlotAttention,
    FlashSlotAttentionConfig,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="FlashSlotAttention requires CUDA",
)


@pytest.fixture
def device():
    return torch.device("cuda:0")


CONFIGS = [
    {
        "batch_size": 2,
        "n_tokens": 17,
        "n_topics": 7,
        "n_iterations": 1,
        "input_dim": 12,
        "topic_dim": 16,
        "hidden_dim": 32,
        "output_dim": 20,
        "block_n": 16,
        "num_warps": 4,
    },
    {
        "batch_size": 4,
        "n_tokens": 64,
        "n_topics": 16,
        "n_iterations": 2,
        "input_dim": 24,
        "topic_dim": 32,
        "hidden_dim": 64,
        "output_dim": 16,
        "block_n": 32,
        "num_warps": 4,
    },
    {
        "batch_size": 2,
        "n_tokens": 129,
        "n_topics": 32,
        "n_iterations": 3,
        "input_dim": 64,
        "topic_dim": 64,
        "hidden_dim": 128,
        "output_dim": 48,
        "block_n": 32,
        "num_warps": 8,
    },
]


def make_model(params, device):
    config = FlashSlotAttentionConfig(**{
        k: v
        for k, v in params.items()
        if k not in ("batch_size", "n_tokens")
    })

    return FlashSlotAttention(config).to(device)


def make_inputs(params, device):
    batch_size = params["batch_size"]
    n_tokens = params["n_tokens"]
    input_dim = params["input_dim"]

    x = torch.randn(
        batch_size,
        n_tokens,
        input_dim,
        device=device,
    )

    mask = torch.rand(
        batch_size,
        n_tokens,
        device=device,
    ) > 0.2

    # Ensure every sequence has at least one valid token.
    mask[:, 0] = True

    return x, mask


@pytest.mark.parametrize("params", CONFIGS)
def test_forward_shape(params, device):
    model = make_model(params, device)
    x, mask = make_inputs(params, device)

    output = model(x, mask)

    assert output.shape == (
        params["batch_size"],
        params["n_topics"],
        params["output_dim"],
    )

    assert output.device == device
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("params", CONFIGS)
def test_forward_without_mask(params, device):
    model = make_model(params, device)
    x, _ = make_inputs(params, device)

    output = model(x)

    assert output.shape == (
        params["batch_size"],
        params["n_topics"],
        params["output_dim"],
    )

    assert torch.isfinite(output).all()


@pytest.mark.parametrize("params", CONFIGS)
def test_forward_with_custom_slots(params, device):
    model = make_model(params, device)
    x, mask = make_inputs(params, device)

    slots = torch.randn(
        params["batch_size"],
        params["n_topics"],
        params["topic_dim"],
        device=device,
        requires_grad=True,
    )

    output = model(x, mask, slots=slots)

    assert output.shape == (
        params["batch_size"],
        params["n_topics"],
        params["output_dim"],
    )

    output.square().mean().backward()

    assert slots.grad is not None
    assert torch.isfinite(slots.grad).all()
    assert slots.grad.abs().sum() > 0


@pytest.mark.parametrize("params", CONFIGS)
def test_backward(params, device):
    model = make_model(params, device)
    x, mask = make_inputs(params, device)

    x.requires_grad_(True)

    output = model(x, mask)

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient for {name}"
        )

        assert torch.isfinite(parameter.grad).all(), (
            f"Non-finite gradient for {name}"
        )


@pytest.mark.parametrize("params", CONFIGS)
def test_masked_tokens_do_not_affect_output(params, device):
    model = make_model(params, device)
    model.eval()

    x, mask = make_inputs(params, device)

    x_modified = x.clone()

    # Replace masked token values with arbitrary values.
    x_modified[~mask] = torch.randn_like(
        x_modified[~mask]
    ) * 100.0

    with torch.no_grad():
        output = model(x, mask)
        modified_output = model(x_modified, mask)

    torch.testing.assert_close(
        output,
        modified_output,
        rtol=1e-4,
        atol=1e-5,
    )


def test_initial_slots_receive_gradients(device):
    config = FlashSlotAttentionConfig(
        n_topics=8,
        n_iterations=2,
        input_dim=16,
        topic_dim=32,
        hidden_dim=64,
        output_dim=16,
    )

    model = FlashSlotAttention(config).to(device)

    x = torch.randn(2, 32, 16, device=device)
    mask = torch.ones(2, 32, dtype=torch.bool, device=device)

    output = model(x, mask)
    output.square().mean().backward()

    assert model.initial_slots.grad is not None
    assert torch.isfinite(model.initial_slots.grad).all()
    assert model.initial_slots.grad.abs().sum() > 0
