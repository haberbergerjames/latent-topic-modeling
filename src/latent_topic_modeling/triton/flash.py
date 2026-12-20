import torch
import triton
import triton.language as tl



@triton.jit
def slot_attention_forward(
    Q, # Slots 
    K, # Tokens (as keys)
    V, # Tokens (as values)
    MASK, # Which tokens are active (KV)
    OUT, # Preallocated output tensor 
    DENOM, # Probability mass per slot.
    N: tl.constexpr, # Total Tokens
    S: tl.constexpr, # Total Slots
    D: tl.constexpr, # Slot Embedding Size
    SCALE: tl.constexpr, # dot product attention factor.
    EPS: tl.constexpr, # Eps for num stability
    BLOCK_N: tl.constexpr, # Per block size
    BLOCK_S: tl.constexpr, # Per block size 
    BLOCK_D: tl.constexpr, # Per block size
):
    # Triton program per batch element.
    batch = tl.program_id(0)

    # Indexing Blocks for slots, dimension, and tokens
    s = tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    n = tl.arange(0, BLOCK_N)

    # Probability mass assigned to each slot, and weighted
    # token representations assigned to each slot. Ultimately will
    # be normalized
    # NOTE: does this run into numerical stability issues? I could 
    # see large accumulations prior to normalization leading to issues.
    # Though, if we are normalizing as we accumulate, that is fine.
    denom = tl.zeros((BLOCK_S,), dtype=tl.float32)
    numerator = tl.zeros(
        (BLOCK_S, BLOCK_D),
        dtype=tl.float32,
    )

    # Load our tokens, which we define using the batch,
    # This creates an indexing matrix of a given block size.
    # Masking is done to reduce power of 2 matricies to proper size.
    q = tl.load(
        Q + batch * S * D + s[:, None] * D + d[None, :],
        mask=(s[:, None] < S) & (d[None, :] < D),
        other=0.0,
    ).to(tl.float32)

    # 
    for start_n in range(0, N, BLOCK_N):

        ni = start_n + n

        # Block seelection from mask.
        valid_n = (ni < N) & tl.load(
            MASK + batch * N + ni,
            mask=ni < N,
            other=0,
        ).to(tl.int1)

        # Block selection from keys.
        k = tl.load(
            K + batch * N * D + ni[:, None] * D + d[None, :],
            mask=(ni[:, None] < N) & (d[None, :] < D),
            other=0.0,
        ).to(tl.float32)

        # Block selection from values.
        v = tl.load(
            V + batch * N * D + ni[:, None] * D + d[None, :],
            mask=(ni[:, None] < N) & (d[None, :] < D),
            other=0.0,
        ).to(tl.float32)

        # Accumulate attention to each topic.
        logits = tl.dot(
            k,
            tl.trans(q),
            input_precision="ieee",
        ) * SCALE

        # Mask invalid tokens
        logits = tl.where(
            valid_n[:, None],
            logits,
            0.0,
        )

        # Mask padded slots.
        logits = tl.where(
            s[None, :] < S,
            logits,
            float("-inf"),
        )

        # Softmax across slots
        maximum = tl.max(logits, axis=1)
        probs = tl.exp(logits - maximum[:, None])

        probs = probs / tl.sum(probs, axis=1)[:, None]

        probs = tl.where(
            valid_n[:, None],
            probs,
            0.0,
        )

        # Accumulate probability mass per slot.
        denom += tl.sum(probs, axis=0)

        # Accumulate weighted values.
        numerator += tl.dot(
            tl.trans(probs),
            v,
            input_precision="ieee",
        )

    # Normalize
    output = numerator / (denom[:, None] + EPS)

    # Post [Batch, slot, slot_dim]
    tl.store(
        OUT + batch * S * D + s[:, None] * D + d[None, :],
        output,
        mask=(s[:, None] < S) & (d[None, :] < D),
    )

    # Post [batch, slot] total density, for normalization.
    tl.store(
        DENOM + batch * S + s,
        denom,
        mask=s < S,
    )


def slot_attention_triton(
    q, k, v, mask,
    eps=1e-8,
    block_n=32,
    num_warps=4,
):
    B, S, D = q.shape
    N = k.shape[1]

    assert k.shape == v.shape
    assert k.shape[0] == B
    assert k.shape[2] == D

    output = torch.empty(
        (B, S, D), device=q.device, dtype=torch.float32
    )
    denom = torch.empty(
        (B, S), device=q.device, dtype=torch.float32
    )

    block_s = triton.next_power_of_2(S)
    block_d = triton.next_power_of_2(D)

    slot_attention_forward[(B,)](
        q, k, v, mask,
        output, denom,
        N, S, D,
        D ** -0.5,
        eps,
        block_n,
        block_s,
        block_d,
        num_warps=num_warps,
    )

    return output, denom



class SlotAttentionFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, q, k, v, mask,
        eps=1e-8,
        block_n=32,
        num_warps=8,
    ):
        output, denom = slot_attention_triton(
            q, k, v, mask,
            eps=eps,
            block_n=block_n,
            num_warps=num_warps,
        )

        ctx.save_for_backward(q, k, v, mask, output, denom)
        ctx.eps = eps

        return output, denom

    @staticmethod
    def backward(ctx, grad_output, grad_denom):
        q, k, v, mask, output, denom = ctx.saved_tensors

        scale = q.shape[-1] ** -0.5

        logits = torch.matmul(
            k.float(),
            q.float().transpose(-1, -2),
        ) * scale

        probs = torch.softmax(logits, dim=-1)
        probs = probs * mask.unsqueeze(-1).to(probs.dtype)

        a = denom.unsqueeze(-1) + ctx.eps

        grad_output = grad_output.float()

        # [B, N, S]
        grad_probs_from_output = torch.einsum(
            "bsd,bnsd->bns",
            grad_output,
            v.float().unsqueeze(2) - output.float().unsqueeze(1),
        ) / a.transpose(1, 2)

        # Gradient through the returned denominator.
        if grad_denom is not None:
            grad_probs_from_denom = grad_denom.unsqueeze(1)
        else:
            grad_probs_from_denom = 0.0

        grad_probs = (
            grad_probs_from_output + grad_probs_from_denom
        )

        grad_logits = probs * (
            grad_probs
            - (probs * grad_probs).sum(dim=-1, keepdim=True)
        )

        grad_q = torch.matmul(
            grad_logits.transpose(1, 2),
            k.float(),
        ) * scale

        grad_k = torch.matmul(
            grad_logits,
            q.float(),
        ) * scale

        grad_v = torch.matmul(
            probs,
            grad_output / a,
        )

        return (
            grad_q.to(q.dtype),
            grad_k.to(k.dtype),
            grad_v.to(v.dtype),
            None,
            None,
            None,
            None,
        )