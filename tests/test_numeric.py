# All terribly lazy, AI decided tests. 
import pytest
import torch
import torch.nn.functional as F

from latent_topic_modeling.base.numeric import (
    PeriodicLinearReLU,
    PiecewiseLinearEncoding,
    LearnableRoPE,
    RoPE,
)


# ---------------------------------------------------------------------
# PeriodicLinearReLU
# ---------------------------------------------------------------------

def test_periodic_linear_relu_shape():
    module = PeriodicLinearReLU(
        num_features=5,
        embedding_dim=16,
        num_frequencies=8,
    )

    x = torch.randn(2, 3, 5)
    output = module(x)

    assert output.shape == (2, 3, 5, 16)


def test_periodic_linear_relu_matches_manual_computation():
    torch.manual_seed(42)

    F_, K, D = 3, 4, 8

    module = PeriodicLinearReLU(
        num_features=F_,
        embedding_dim=D,
        num_frequencies=K,
    )

    x = torch.rand(2, F_)

    output = module(x)

    # Check each feature's independent frequency encoding
    # and projection.
    for i in range(F_):
        angles = 2 * torch.pi * x[..., i:i+1] * module.frequencies[i]

        periodic = torch.cat(
            [angles.sin(), angles.cos()],
            dim=-1,
        )

        expected = F.relu(module.projections[i](periodic))

        torch.testing.assert_close(
            output[..., i, :],
            expected,
        )


def test_periodic_linear_relu_feature_independence():
    torch.manual_seed(42)

    module = PeriodicLinearReLU(
        num_features=3,
        embedding_dim=8,
    )

    x = torch.rand(2, 3)
    output1 = module(x)

    # Change only feature 0.
    x2 = x.clone()
    x2[:, 0] += 0.1

    output2 = module(x2)

    # Features 1 and 2 should be unaffected.
    torch.testing.assert_close(
        output1[:, 1:],
        output2[:, 1:],
    )


def test_periodic_linear_relu_gradients():
    module = PeriodicLinearReLU(
        num_features=4,
        embedding_dim=8,
    )

    x = torch.rand(2, 4, requires_grad=True)

    output = module(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    assert module.frequencies.grad is not None
    assert torch.isfinite(module.frequencies.grad).all()
    assert module.frequencies.grad.abs().sum() > 0

    for projection in module.projections:
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()


def test_periodic_linear_relu_rejects_wrong_feature_count():
    module = PeriodicLinearReLU(
        num_features=4,
        embedding_dim=8,
    )

    with pytest.raises(ValueError):
        module(torch.randn(2, 5))


# ---------------------------------------------------------------------
# PiecewiseLinearEncoding
# ---------------------------------------------------------------------

def test_piecewise_linear_encoding_shape():
    module = PiecewiseLinearEncoding(
        num_knots=16,
        embedding_dim=8,
    )

    x = torch.rand(2, 3, 4)

    output = module(x)

    assert output.shape == (2, 3, 4, 8)


def test_piecewise_linear_encoding_exact_at_knots():
    torch.manual_seed(42)

    num_knots = 8
    embedding_dim = 4

    module = PiecewiseLinearEncoding(
        num_knots=num_knots,
        embedding_dim=embedding_dim,
    )

    # Evaluate at every knot.
    x = module.knots

    output = module(x)

    torch.testing.assert_close(
        output,
        module.embeddings,
    )


def test_piecewise_linear_encoding_midpoint_interpolation():
    torch.manual_seed(42)

    module = PiecewiseLinearEncoding(
        num_knots=8,
        embedding_dim=4,
    )

    i = 3

    left = module.knots[i]
    right = module.knots[i + 1]
    midpoint = (left + right) / 2

    output = module(midpoint)

    expected = (
        module.embeddings[i] + module.embeddings[i + 1]
    ) / 2

    torch.testing.assert_close(output, expected)


def test_piecewise_linear_encoding_continuity():
    torch.manual_seed(42)

    module = PiecewiseLinearEncoding(
        num_knots=8,
        embedding_dim=4,
    )

    knot = module.knots[3]
    eps = 1e-6

    left = module(knot - eps)
    at_knot = module(knot)
    right = module(knot + eps)

    torch.testing.assert_close(
        left,
        at_knot,
        atol=1e-5,
        rtol=1e-5,
    )

    torch.testing.assert_close(
        right,
        at_knot,
        atol=1e-5,
        rtol=1e-5,
    )


def test_piecewise_linear_encoding_gradients():
    module = PiecewiseLinearEncoding(
        num_knots=16,
        embedding_dim=8,
    )

    x = torch.rand(2, 5, requires_grad=True)

    output = module(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    assert module.embeddings.grad is not None
    assert torch.isfinite(module.embeddings.grad).all()
    assert module.embeddings.grad.abs().sum() > 0


# ---------------------------------------------------------------------
# LearnableRoPE
# ---------------------------------------------------------------------

def test_learnable_rope_shape():
    module = LearnableRoPE(head_dim=16)

    x = torch.randn(2, 3, 16)
    magnitude = torch.rand(2, 3)

    output = module(x, magnitude)

    assert output.shape == x.shape


def test_learnable_rope_zero_magnitude_is_identity():
    module = LearnableRoPE(head_dim=16)

    x = torch.randn(2, 3, 16)
    magnitude = torch.zeros(2, 3)

    output = module(x, magnitude)

    torch.testing.assert_close(output, x)


def test_learnable_rope_preserves_norm():
    module = LearnableRoPE(head_dim=16)

    x = torch.randn(2, 3, 16)
    magnitude = torch.randn(2, 3)

    output = module(x, magnitude)

    torch.testing.assert_close(
        output.norm(dim=-1),
        x.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_learnable_rope_gradients():
    module = LearnableRoPE(head_dim=16)

    x = torch.randn(2, 3, 16, requires_grad=True)
    magnitude = torch.randn(2, 3, requires_grad=True)

    output = module(x, magnitude)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    assert magnitude.grad is not None
    assert torch.isfinite(magnitude.grad).all()

    assert module.log_freq.grad is not None
    assert torch.isfinite(module.log_freq.grad).all()


# ---------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------

@pytest.mark.parametrize("learnable", [False, True])
def test_rope_shape(learnable):
    module = RoPE(
        head_dim=16,
        learnable=learnable,
    )

    x = torch.randn(2, 3, 16)
    magnitude = torch.rand(2, 3)

    output = module(x, magnitude)

    assert output.shape == x.shape


@pytest.mark.parametrize("learnable", [False, True])
def test_rope_zero_magnitude_is_identity(learnable):
    module = RoPE(
        head_dim=16,
        learnable=learnable,
    )

    x = torch.randn(2, 3, 16)
    magnitude = torch.zeros(2, 3)

    output = module(x, magnitude)

    torch.testing.assert_close(output, x)


@pytest.mark.parametrize("learnable", [False, True])
def test_rope_preserves_norm(learnable):
    module = RoPE(
        head_dim=16,
        learnable=learnable,
    )

    x = torch.randn(2, 3, 16)
    magnitude = torch.randn(2, 3)

    output = module(x, magnitude)

    torch.testing.assert_close(
        output.norm(dim=-1),
        x.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_rope_fixed_frequencies_are_not_parameters():
    module = RoPE(head_dim=16, learnable=False)

    assert "inv_freq" in dict(module.named_buffers())
    assert "log_freq" not in dict(module.named_parameters())


def test_rope_learnable_frequencies_are_parameters():
    module = RoPE(head_dim=16, learnable=True)

    assert "log_freq" in dict(module.named_parameters())


def test_rope_learnable_gradients():
    module = RoPE(
        head_dim=16,
        learnable=True,
    )

    x = torch.randn(2, 3, 16, requires_grad=True)
    magnitude = torch.randn(2, 3, requires_grad=True)

    output = module(x, magnitude)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert magnitude.grad is not None
    assert module.log_freq.grad is not None

    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(magnitude.grad).all()
    assert torch.isfinite(module.log_freq.grad).all()