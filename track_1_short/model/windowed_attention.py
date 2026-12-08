"""Causal sliding-window attention over packed segments, as plain fp32 matrix products: a stand-in for
FlashAttention-3's flash_attn_varlen_func (model/attention.py) on a GPU its binary has no code for.

Semantics, from FA3's source (mask.h, seqlen.h, flash_api_stable.cpp): rows [cu_seqlens[b],
cu_seqlens[b + 1]) are segment b; with causal=True and window_size=(w, 0), query row i attends to the key
rows j of its own segment with i - w <= j <= i; the output is softmax(softmax_scale * q.k) @ v per head.

The arithmetic runs in fp32 and the result is rounded to the inputs' dtype once. FA3 also accumulates in
fp32 but rounds the unnormalised probabilities to bf16 before the product with v, so the two agree to
bf16 rounding, not bit for bit.

Memory: queries are taken QUERY_BLOCK rows at a time against the key rows a block can see, and the
backward recomputes each block's probabilities instead of keeping them, so nothing of size rows x rows
or rows x window outlives a block.
"""

from collections.abc import Iterator

import torch
from torch import Tensor

QUERY_BLOCK = 1024


def _segment_of_row(cu_seqlens: Tensor, num_rows: int) -> Tensor:
    rows = torch.arange(num_rows, dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    return torch.searchsorted(cu_seqlens, rows, right=True)


def _blocks(num_rows: int, window: int) -> Iterator[tuple[slice, slice]]:
    """(query rows, the key rows any of them can see), covering every row once as a query."""
    for start in range(0, num_rows, QUERY_BLOCK):
        stop = min(start + QUERY_BLOCK, num_rows)
        yield slice(start, stop), slice(max(0, start - window), stop)


def _heads_first(x: Tensor) -> Tensor:
    """[rows, heads, dim] -> fp32 [heads, rows, dim]."""
    return x.float().transpose(0, 1)


def _probabilities(
    q: Tensor,
    k: Tensor,
    segment: Tensor,
    queries: slice,
    keys: slice,
    window: int,
    scale: float,
) -> Tensor:
    """[heads, queries, keys]: each query row's attention over the key rows it may see."""
    query_row = torch.arange(queries.start, queries.stop, device=q.device)[:, None]
    key_row = torch.arange(keys.start, keys.stop, device=q.device)[None, :]
    visible = (
        (key_row <= query_row)
        & (query_row - key_row <= window)
        & (segment[queries, None] == segment[None, keys])
    )
    scores = scale * _heads_first(q[queries]) @ _heads_first(k[keys]).mT
    return scores.masked_fill_(~visible, float("-inf")).softmax(dim=-1)


@torch.library.custom_op("nanogpt::windowed_attention", mutates_args=())
def windowed_attention(
    q: Tensor, k: Tensor, v: Tensor, cu_seqlens: Tensor, window: int, scale: float
) -> Tensor:
    """q, k [rows, heads, qk_dim], v [rows, heads, v_dim] -> [rows, heads, v_dim] in v's dtype."""
    segment = _segment_of_row(cu_seqlens, q.shape[0])
    out = torch.empty_like(v)
    for queries, keys in _blocks(q.shape[0], window):
        probabilities = _probabilities(q, k, segment, queries, keys, window, scale)
        out[queries] = (probabilities @ _heads_first(v[keys])).transpose(0, 1)
    return out


@windowed_attention.register_fake
def _(q, k, v, cu_seqlens, window, scale):
    return torch.empty_like(v)


@torch.library.custom_op("nanogpt::windowed_attention_backward", mutates_args=())
def windowed_attention_backward(
    grad_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    window: int,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """The gradients of windowed_attention's q, k and v, in their dtypes, given its output's."""
    segment = _segment_of_row(cu_seqlens, q.shape[0])
    grad_q, grad_k, grad_v = (
        torch.zeros(x.shape, dtype=torch.float32, device=x.device) for x in (q, k, v)
    )
    for queries, keys in _blocks(q.shape[0], window):
        probabilities = _probabilities(q, k, segment, queries, keys, window, scale)
        grad_block = _heads_first(grad_out[queries])
        grad_v[keys] += (probabilities.mT @ grad_block).transpose(0, 1)
        grad_probabilities = grad_block @ _heads_first(v[keys]).mT
        # Through the softmax: each row of scores moves its probabilities along their simplex.
        grad_scores = probabilities * (
            grad_probabilities
            - (grad_probabilities * probabilities).sum(-1, keepdim=True)
        )
        grad_scores *= scale
        grad_q[queries] = (grad_scores @ _heads_first(k[keys])).transpose(0, 1)
        grad_k[keys] += (grad_scores.mT @ _heads_first(q[queries])).transpose(0, 1)
    return grad_q.to(q.dtype), grad_k.to(k.dtype), grad_v.to(v.dtype)


@windowed_attention_backward.register_fake
def _(grad_out, q, k, v, cu_seqlens, window, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v, cu_seqlens, ctx.window, ctx.scale = inputs
    ctx.save_for_backward(q, k, v, cu_seqlens)


def _backward(ctx, grad_out):
    return (
        *windowed_attention_backward(
            grad_out, *ctx.saved_tensors, ctx.window, ctx.scale
        ),
        None,
        None,
        None,
    )


windowed_attention.register_autograd(_backward, setup_context=_setup_context)


def flash_attn_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool,
    softmax_scale: float,
    window_size: tuple[int, int],
) -> Tensor:
    """The call model/attention.py makes. max_seqlen only sizes FA3's buffers: a window that reaches past
    the longest segment is already cut by the segment."""
    assert causal and window_size[1] == 0
    return windowed_attention(q, k, v, cu_seqlens_q, window_size[0], softmax_scale)
