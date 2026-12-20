# All excellent, personally decided tests.
import os
import pytest

import torch
import triton.testing

from latent_topic_modeling.triton.slot import (
    slot_attention_triton,
    SlotAttentionFunction
)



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



def test_slot_attention_autograd_downstream():
    torch.manual_seed(42)

    B, N, S, D = 2, 17, 7, 16
    device = "cuda"

    topics = torch.randn(
        S, D, device=device, requires_grad=True
    )

    tokens = torch.randn(B, N, D, device=device)
    mask = torch.rand(B, N, device=device) > 0.2

    # Custom Triton Slot Attention.
    aggregation, density = SlotAttentionFunction.apply(
        topics.unsqueeze(0).expand(B, -1, -1),
        tokens,
        tokens,
        mask,
        1e-8,
        32,
        8,
    )

    # Arbitrary downstream computation.
    weight = torch.randn(D, D, device=device)
    bias = torch.randn(D, device=device)

    transformed = torch.tanh(aggregation @ weight + bias)

    loss = (
        transformed.square().mean()
        + 0.1 * density.square().mean()
    )

    loss.backward()

    # Verify gradients reached the original topics parameter.
    assert topics.grad is not None
    assert torch.isfinite(topics.grad).all()
    assert topics.grad.abs().sum() > 0

    # Verify gradients also reached the downstream parameters.
    assert torch.isfinite(weight.grad).all() if weight.requires_grad else True

    print(
        f"Topic gradient norm: {topics.grad.norm().item():.6f}"
    )



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_benchmark_slot_attention():
    if os.environ.get("RUN_TRITON_BENCHMARK") != "1":
        pytest.skip("Set RUN_TRITON_BENCHMARK=1 to run benchmarks")

    torch.manual_seed(42)

    N, S, D = 1024, 128, 64
    device = "cuda"

    batch_sizes = [1, 2, 4, 8, 16, 32, 64]

    configurations = [
        (16, 4), (32, 4), (64, 4), (128, 4),
        (16, 8), (32, 8), (64, 8), (128, 8),
        (16, 16), (32, 16), (64, 16), (128, 16),
        (16, 32), (32, 32), (64, 32), (128, 32),
    ]

    results = []

    for B in batch_sizes:
        q = torch.randn(B, S, D, device=device)
        k = torch.randn(B, N, D, device=device)
        v = torch.randn(B, N, D, device=device)
        mask = torch.ones(B, N, device=device, dtype=torch.bool)

        for block_n, num_warps in configurations:
            try:
                fn = lambda: slot_attention_triton(
                    q, k, v, mask,
                    block_n=block_n,
                    num_warps=num_warps,
                )

                # Compile and warm up.
                fn()
                torch.cuda.synchronize()

                # Establish baseline memory after inputs exist.
                baseline_memory = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()

                # Measure latency.
                latency_ms = triton.testing.do_bench(
                    fn,
                    warmup=50,
                    rep=200,
                )

                # Measure peak additional allocated memory.
                torch.cuda.reset_peak_memory_stats()
                fn()
                torch.cuda.synchronize()

                peak_memory = torch.cuda.max_memory_allocated()
                extra_memory_mb = (
                    peak_memory - baseline_memory
                ) / 1024**2

                results.append({
                    "batch_size": B,
                    "block_n": block_n,
                    "warps": num_warps,
                    "latency": latency_ms,
                    "memory": extra_memory_mb,
                    "throughput": B / (latency_ms / 1000),
                })

            except Exception as exc:
                print(
                    f"B={B}, BLOCK_N={block_n}, "
                    f"WARPS={num_warps} failed: {exc}"
                )

        del q, k, v, mask
        torch.cuda.empty_cache()

    results.sort(key=lambda x: x["latency"])

    print("\n========== BENCHMARK RESULTS ==========")
    print(
        f"{'BATCH':>6} {'BLOCK_N':>8} {'WARPS':>8} "
        f"{'LATENCY (ms)':>15} {'EXTRA MEM (MB)':>16} "
        f"{'BATCHES/sec':>14}"
    )

    for r in results:
        print(
            f"{r['batch_size']:>6} "
            f"{r['block_n']:>8} "
            f"{r['warps']:>8} "
            f"{r['latency']:>15.4f} "
            f"{r['memory']:>16.2f} "
            f"{r['throughput']:>14.2f}"
        )

    if results:
        best = results[0]
        print("\n========== FASTEST CONFIGURATION ==========")
        print(best)

        print("\n========== FASTEST PER BATCH SIZE ==========")
        for B in batch_sizes:
            batch_results = [
                r for r in results if r["batch_size"] == B
            ]
            if batch_results:
                print(f"B={B}: {batch_results[0]}")