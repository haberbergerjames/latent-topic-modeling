import torch
import pytest

from latent_topic_modeling.triton.flash import slot_attention_triton


def slot_attention_reference(q, k, v, mask, eps=1e-8):
    """
    PyTorch reference implementation of the Triton slot attention.
    
    q:    [B, S, D]
    k:    [B, N, D]
    v:    [B, N, D]
    mask: [B, N]
    """
    B, S, D = q.shape

    logits = torch.matmul(k, q.transpose(-1, -2)) * (D ** -0.5)

    probs = torch.softmax(logits, dim=-1)

    probs = probs * mask.unsqueeze(-1).to(probs.dtype)

    denom = probs.sum(dim=1)

    numerator = torch.matmul(probs.transpose(1, 2), v)

    output = numerator / (denom.unsqueeze(-1) + eps)

    return output, denom


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "batch_size,n_tokens,n_slots,dim",
    [
        # Baselines
        (2, 64, 8, 16),
        (2, 73, 7, 13),
        (4, 129, 32, 64),

        # Small token counts
        (1, 1, 8, 16),
        (2, 7, 4, 16),
        (2, 31, 8, 16),

        # Token block boundaries (BLOCK_N = 32)
        (2, 32, 8, 16),
        (2, 33, 8, 16),
        (2, 65, 8, 16),
        (2, 100, 7, 13),

        # Few slots
        (2, 64, 1, 16),
        (2, 64, 2, 16),
        (2, 64, 3, 16),

        # Non-power-of-two slot counts
        (2, 64, 7, 16),
        (2, 64, 17, 16),
        (2, 64, 31, 16),

        # Small embedding dimensions
        # All pad to at least 16 for tl.dot.
        (2, 64, 8, 9),
        (2, 64, 8, 13),
        (2, 64, 8, 15),

        # Larger embedding dimensions
        (2, 64, 8, 64),
        (2, 64, 8, 128),

        # Larger slot counts
        (2, 64, 129, 64),

        # Larger overall workload
        (4, 257, 128, 64),
    ],
)
def test_slot_attention_triton_equivalence(
    batch_size,
    n_tokens,
    n_slots,
    dim,
):
    torch.manual_seed(42)

    device = "cuda"
    dtype = torch.float32
    eps = 1e-8

    q = torch.randn(
        batch_size, n_slots, dim,
        device=device, dtype=dtype,
    )

    k = torch.randn(
        batch_size, n_tokens, dim,
        device=device, dtype=dtype,
    )

    v = torch.randn(
        batch_size, n_tokens, dim,
        device=device, dtype=dtype,
    )

    mask = torch.rand(
        batch_size, n_tokens,
        device=device,
    ) > 0.2

    # Ensure every batch has at least one valid token.
    mask[:, 0] = True

    expected_output, expected_denom = slot_attention_reference(
        q, k, v, mask, eps
    )

    actual_output, actual_denom = slot_attention_triton(
        q, k, v, mask, eps
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual_output,
        expected_output,
        rtol=1e-6,
        atol=1e-6,
    )

    torch.testing.assert_close(
        actual_denom,
        expected_denom,
        rtol=1e-6,
        atol=1e-6,
    )
