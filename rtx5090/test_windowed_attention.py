from itertools import pairwise

import pytest
import torch
from torch import Tensor

from track_1_short.model import windowed_attention
from track_1_short.model.windowed_attention import flash_attn_varlen_func

SCALE = 0.37
# Two segments, an empty one, a third, then the padding the loader appends: entries equal to the row count.
SEGMENT_ENDS = (0, 7, 7, 12, 23, 23, 23)
# A paired layer passes two rows per token: doubled segment ends, with the window still in rows.
PAIRED_SEGMENT_ENDS = tuple(2 * end for end in SEGMENT_ENDS)
# Smaller than, equal to and larger than a segment or a block; 0 leaves each query only itself.
WINDOWS = (0, 1, 3, 4, 9, 40)
# Query blocks that cut through segments and windows, and one that holds every row.
QUERY_BLOCKS = (1, 4, 5, 1024)
# (heads, query/key width, value width): equal, value wider, value narrower.
HEAD_SHAPES = ((2, 4, 4), (3, 4, 8), (2, 8, 4))

each_window = pytest.mark.parametrize("window", WINDOWS)
each_query_block = pytest.mark.parametrize("query_block", QUERY_BLOCKS)
each_head_shape = pytest.mark.parametrize("head_shape", HEAD_SHAPES)
each_segment_layout = pytest.mark.parametrize(
    "segment_ends", (SEGMENT_ENDS, PAIRED_SEGMENT_ENDS)
)


def visible_keys(segment_ends: tuple[int, ...], window: int) -> Tensor:
    """[rows, rows] bool: FlashAttention's rule for causal=True, window_size=(window, 0), spelled out."""
    visible = torch.zeros(segment_ends[-1], segment_ends[-1], dtype=torch.bool)
    for start, stop in pairwise(segment_ends):
        for query in range(start, stop):
            visible[query, max(start, query - window) : query + 1] = True
    return visible


def dense_attention(q: Tensor, k: Tensor, v: Tensor, visible: Tensor) -> Tensor:
    scores = SCALE * torch.einsum("qhd,khd->hqk", q.float(), k.float())
    probabilities = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, v.float())


def random_qkv(
    head_shape: tuple[int, int, int],
    num_rows: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    heads, qk_dim, v_dim = head_shape
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(num_rows, heads, dim, generator=generator)
        .to(dtype)
        .requires_grad_()
        for dim in (qk_dim, qk_dim, v_dim)
    )


def windowed(
    q: Tensor, k: Tensor, v: Tensor, segment_ends: tuple[int, ...], window: int
) -> Tensor:
    cu_seqlens = torch.tensor(segment_ends, dtype=torch.int32)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=segment_ends[-1],
        max_seqlen_k=segment_ends[-1],
        causal=True,
        softmax_scale=SCALE,
        window_size=(window, 0),
    )


@each_window
@each_query_block
@each_head_shape
@each_segment_layout
def test_output_and_gradients_match_dense_attention(
    monkeypatch: pytest.MonkeyPatch,
    window: int,
    query_block: int,
    head_shape: tuple[int, int, int],
    segment_ends: tuple[int, ...],
) -> None:
    monkeypatch.setattr(windowed_attention, "QUERY_BLOCK", query_block)
    qkv = random_qkv(head_shape, segment_ends[-1])
    expected = dense_attention(*qkv, visible_keys(segment_ends, window))
    actual = windowed(*qkv, segment_ends, window)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    grad_out = torch.randn(expected.shape, generator=torch.Generator().manual_seed(1))
    expected_grads = torch.autograd.grad(expected, qkv, grad_out)
    actual_grads = torch.autograd.grad(actual, qkv, grad_out)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-6)


def test_bf16_inputs_are_computed_in_fp32_and_rounded_once() -> None:
    window = 3
    qkv = random_qkv((2, 4, 8), SEGMENT_ENDS[-1], dtype=torch.bfloat16)
    expected = dense_attention(*qkv, visible_keys(SEGMENT_ENDS, window))
    actual = windowed(*qkv, SEGMENT_ENDS, window)
    assert actual.dtype == torch.bfloat16
    # One bf16 rounding of an fp32 result: half a unit in the last of bf16's 8 significand bits.
    torch.testing.assert_close(actual.float(), expected, rtol=2**-8, atol=0)

    grads = torch.autograd.grad(actual, qkv, torch.ones_like(actual))
    assert [grad.dtype for grad in grads] == [torch.bfloat16] * 3
