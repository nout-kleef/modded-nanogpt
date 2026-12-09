"""The one-process emulation of the ranks against what the ranks' processes compute, spelled out row by
row and rank by rank at toy scale. The Triton kernels are replaced by their plain-torch definitions."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

from track_1_short.perf.live_row_store import LiveRowStore, last_read_cycles
from track_1_short.virtual_ranks import (
    ACTIVATION_SCALE_BUFFERS,
    ActivationScales,
    NgramRanks,
    RankAverage,
    RankGradients,
    ValueEmbedRanks,
    WorldOfOne,
    by_shard,
    owner_first,
)

WORLD_SIZE = 4
RANKS = range(WORLD_SIZE)
BF16, FP16 = torch.bfloat16, torch.float16


def randn(*shape: int, dtype: torch.dtype, seed: int) -> Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def add_in(dtype: torch.dtype, total: Tensor, term: Tensor) -> Tensor:
    """total + term, rounded to `dtype` once: what an atomic add into a `dtype` buffer leaves."""
    return (total.float() + term.float()).to(dtype)


def scatter_add_rows(
    src: Tensor, idx: Tensor, dst: Tensor, row_map: Tensor | None = None
) -> Tensor:
    """perf/kernels/row_scatter.py, one source row after another."""
    targets = idx if row_map is None else row_map[idx.long()]
    for source, target in zip(src, targets.tolist(), strict=True):
        dst[target] = add_in(dst.dtype, dst[target], source)
    return dst


def transpose_add(src: Tensor, dst: Tensor) -> None:
    dst.add_(src.T)


def average_over_ranks(rank_tensors: list[Tensor]) -> Tensor:
    """NCCL's AVG: every rank's tensor times 1 / world, summed in the tensor's dtype."""
    total = rank_tensors[0] * (1 / WORLD_SIZE)
    for rank_tensor in rank_tensors[1:]:
        total = total + rank_tensor * (1 / WORLD_SIZE)
    return total


# -----------------------------------------------------------------------------
# A world of one rank


def test_a_world_of_one_reduces_and_gathers_by_copying() -> None:
    assert (WorldOfOne.get_world_size(), WorldOfOne.get_rank()) == (1, 0)
    grad, reduced = randn(4, 3, dtype=BF16, seed=0), torch.zeros(4, 3, dtype=BF16)
    WorldOfOne.reduce_scatter_tensor(
        reduced, grad, op=WorldOfOne.ReduceOp.AVG, async_op=True
    ).get_future().wait()
    assert torch.equal(reduced, grad)

    # A sharded parameter's one shard is the whole of it, gathered onto itself.
    param = grad.clone()
    WorldOfOne.all_gather_into_tensor(
        param, param[0:4], async_op=True
    ).get_future().wait()
    WorldOfOne.all_reduce(
        param, op=WorldOfOne.ReduceOp.AVG, async_op=True
    ).get_future().wait()
    assert torch.equal(param, grad)


@dataclasses.dataclass(slots=True)
class Bank:
    """The per-matrix tensors of optim/anvil.py AnvilBank, and one scalar all its matrices share."""

    grad: Tensor
    velocity: Tensor
    lane_energy: Tensor
    mantissa: Tensor
    p_slice: Tensor
    eff_lr: Tensor
    momentum: Tensor

    def states(self) -> tuple[Tensor, ...]:
        return (
            self.velocity[0],
            self.velocity[1],
            self.lane_energy,
            self.mantissa,
            self.p_slice,
        )


def test_a_bank_is_updated_one_ranks_shard_at_a_time_in_place() -> None:
    matrices, shard_size = 2 * WORLD_SIZE, 2
    bank = Bank(
        grad=torch.arange(matrices).float().view(matrices, 1, 1),
        velocity=torch.zeros(2, matrices, 1, 1),
        lane_energy=torch.zeros(matrices, 1, 1),
        mantissa=torch.zeros(matrices, 1, 1),
        p_slice=torch.zeros(matrices, 1, 1),
        eff_lr=torch.ones(matrices, 1, 1),
        momentum=torch.tensor(0.5),
    )
    shards_seen = []

    def bank_update(shard: Bank) -> None:
        shards_seen.append(shard.grad.flatten().tolist())
        assert shard.momentum is bank.momentum
        for state in shard.states():
            assert state.shape == (shard_size, 1, 1)
            state += shard.grad * shard.eff_lr

    by_shard(bank_update, WORLD_SIZE)(bank)

    assert shards_seen == [[2.0 * rank, 2.0 * rank + 1] for rank in RANKS]
    for state in bank.states():
        assert torch.equal(state, bank.grad)


# -----------------------------------------------------------------------------
# Dense gradients


def test_rank_average_sums_in_the_tensors_dtype() -> None:
    rank_tensors = [randn(1000, dtype=BF16, seed=rank) for rank in RANKS]
    average = RankAverage(WORLD_SIZE)
    for rank_tensor in rank_tensors:
        average.add("grad", rank_tensor)
    actual = average.take()["grad"]

    assert actual.dtype == BF16
    assert torch.equal(actual, average_over_ranks(rank_tensors))
    in_fp32 = torch.stack([t.float() for t in rank_tensors]).mean(0).to(BF16)
    assert not torch.equal(actual, in_fp32)
    assert average.take() == {}


def optimizer_of(params: dict[str, nn.Parameter], split_embed: bool) -> SimpleNamespace:
    optims = {"bank": "anvil", "lm_head": "adam", "embed": "adam", "scalars": "adam"}
    return SimpleNamespace(
        param_cfgs={
            param: SimpleNamespace(optim=optims[label])
            for label, param in params.items()
        },
        _param_by_label=params,
        split_embed=split_embed,
    )


def two_steps_of_gradients(split_embed: bool):
    """An even step and the Adam step after it; returns (params, per step per rank gradients)."""
    dtypes = {"bank": BF16, "lm_head": BF16, "embed": BF16, "scalars": torch.float32}
    shapes = {"bank": (3, 5), "lm_head": (4, 6), "embed": (6, 4), "scalars": (7,)}
    params = {
        label: nn.Parameter(torch.zeros(shape, dtype=dtypes[label]))
        for label, shape in shapes.items()
    }
    grads = [
        [
            {
                params[label]: randn(
                    *shape, dtype=dtypes[label], seed=100 * step + 10 * rank + i
                )
                for i, (label, shape) in enumerate(shapes.items())
            }
            for rank in RANKS
        ]
        for step in range(2)
    ]
    gradients = RankGradients(
        optimizer_of(params, split_embed), WORLD_SIZE, transpose_add=transpose_add
    )
    return params, grads, gradients


def run_two_steps(params, grads, gradients) -> Tensor:
    """Feeds both steps; returns the bank's gradient after the even step."""
    for rank in RANKS:
        gradients.add(rank, grads[0][rank], do_adam=False)
    gradients.hand_over()
    bank_after_even_step = params["bank"].grad
    assert all(params[label].grad is None for label in ("lm_head", "embed", "scalars"))
    for rank in RANKS:
        gradients.add(rank, grads[1][rank], do_adam=True)
    gradients.hand_over()
    return bank_after_even_step


def of_rank(grads, step: int, rank: int, param: nn.Parameter) -> Tensor:
    return grads[step][rank][param].clone()


def test_tied_adam_step_averages_each_ranks_two_step_sum_with_embed_folded_in() -> None:
    params, grads, gradients = two_steps_of_gradients(split_embed=False)
    bank, lm_head, embed, scalars = params.values()
    expected_bank = [
        average_over_ranks([of_rank(grads, step, rank, bank) for rank in RANKS])
        for step in range(2)
    ]
    expected_lm_head = average_over_ranks(
        [
            of_rank(grads, 0, rank, lm_head)
            + of_rank(grads, 1, rank, lm_head)
            + (of_rank(grads, 0, rank, embed) + of_rank(grads, 1, rank, embed)).T
            for rank in RANKS
        ]
    )
    expected_scalars = average_over_ranks(
        [
            of_rank(grads, 0, rank, scalars) + of_rank(grads, 1, rank, scalars)
            for rank in RANKS
        ]
    )

    bank_after_even_step = run_two_steps(params, grads, gradients)

    assert torch.equal(bank_after_even_step, expected_bank[0])
    assert torch.equal(bank.grad, expected_bank[1])
    assert torch.equal(lm_head.grad, expected_lm_head)
    assert torch.equal(scalars.grad, expected_scalars)
    assert embed.grad is None
    assert gradients.held == [{}] * WORLD_SIZE


def test_untied_adam_step_averages_embed_on_its_own() -> None:
    params, grads, gradients = two_steps_of_gradients(split_embed=True)
    _, lm_head, embed, _ = params.values()
    expected = {
        param: average_over_ranks(
            [
                of_rank(grads, 0, rank, param) + of_rank(grads, 1, rank, param)
                for rank in RANKS
            ]
        )
        for param in (lm_head, embed)
    }

    run_two_steps(params, grads, gradients)

    assert torch.equal(lm_head.grad, expected[lm_head])
    assert torch.equal(embed.grad, expected[embed])


# -----------------------------------------------------------------------------
# fp8 activation scales

SCALE_GAIN = 0.5


class ModelWithActivationScales:
    def __init__(self) -> None:
        for name in ACTIVATION_SCALE_BUFFERS:
            setattr(self, name, torch.full((3,), 1.0 if "scales" in name else 0.0))

    def refresh_activation_scales(self) -> None:
        for amax, scales in (
            (self._mlp_post_amax, self._mlp_post_scales),
            (self._mlp_dpre_amax, self._mlp_dpre_scales),
        ):
            scales.copy_(torch.where(amax > 0, amax * SCALE_GAIN, scales))
            amax.zero_()


def test_each_rank_keeps_its_own_activation_scales() -> None:
    model = ModelWithActivationScales()
    scales = ActivationScales(model, WORLD_SIZE)
    # Each rank's step records its own maxima; rank 0's records none.
    for rank in RANKS:
        scales.load(rank)
        model._mlp_post_amax.fill_(rank)
        model._mlp_dpre_amax.fill_(10 * rank)
        scales.store(rank)

    scales.refresh()

    assert not model._mlp_post_amax.any() and not model._mlp_dpre_amax.any()
    for rank in RANKS:
        scales.load(rank)
        assert model._mlp_post_scales.tolist() == [rank * SCALE_GAIN or 1.0] * 3
        assert model._mlp_dpre_scales.tolist() == [10 * rank * SCALE_GAIN or 1.0] * 3
        assert not model._mlp_post_amax.any() and not model._mlp_dpre_amax.any()


# -----------------------------------------------------------------------------
# The rows the ranks read from a row-sharded table

TABLE_ROWS, ROW_DIM = 32, 8
ROWS_PER_RANK = TABLE_ROWS // WORLD_SIZE
STEPS_PER_CYCLE, TOKENS_PER_STEP = 2, 5


def random_reads(seed: int) -> list[list[tuple[Tensor, Tensor]]]:
    """Per rank, per step of one cycle: (row ids [tokens] int32, their gradient [tokens, ROW_DIM] bf16)."""
    generator = torch.Generator().manual_seed(seed)
    return [
        [
            (
                torch.randint(
                    TABLE_ROWS,
                    (TOKENS_PER_STEP,),
                    generator=generator,
                    dtype=torch.int32,
                ),
                torch.randn(TOKENS_PER_STEP, ROW_DIM, generator=generator).to(BF16),
            )
            for _ in range(STEPS_PER_CYCLE)
        ]
        for _ in RANKS
    ]


def rows_read(rank_reads: list[tuple[Tensor, Tensor]]) -> np.ndarray:
    return np.unique(torch.cat([row_ids for row_ids, _ in rank_reads]).numpy())


# -----------------------------------------------------------------------------
# value_embeds


def test_value_embed_events_sum_each_ranks_rows_per_owner_then_average() -> None:
    param = nn.Parameter(torch.zeros(TABLE_ROWS, ROW_DIM, dtype=BF16))
    reduced = []
    optimizer = SimpleNamespace(
        adam_update_shard=lambda param, grad: reduced.append(grad.clone())
    )
    value_embeds = ValueEmbedRanks(param, optimizer, WORLD_SIZE, grad_dtype=FP16)

    for cycle in range(2):
        reads = random_reads(cycle)
        rank_buffers = torch.zeros(WORLD_SIZE, TABLE_ROWS, ROW_DIM, dtype=FP16)
        value_embeds.open_cycle([rows_read(rank_reads) for rank_reads in reads])
        for step in range(STEPS_PER_CYCLE):
            for rank in RANKS:
                value_embeds.load_rank(rank)
                # The backward (perf/kernels/value_embed.py): one atomic add per token row.
                for row, grad in zip(*reads[rank][step], strict=True):
                    value_embeds.grad_accum[row] = add_in(
                        FP16, value_embeds.grad_accum[row], grad
                    )
                    rank_buffers[rank, row] = add_in(
                        FP16, rank_buffers[rank, row], grad
                    )
                value_embeds.store_rank(rank)
                assert not value_embeds.grad_accum.any()
        expected = torch.zeros(TABLE_ROWS, ROW_DIM, dtype=FP16)
        for row in range(TABLE_ROWS):
            for rank in owner_first(row // ROWS_PER_RANK, WORLD_SIZE):
                expected[row] = add_in(FP16, expected[row], rank_buffers[rank, row])
        expected *= 1 / WORLD_SIZE

        value_embeds.adam_update()

        assert reduced[cycle].dtype == FP16 and torch.equal(reduced[cycle], expected)


# -----------------------------------------------------------------------------
# The n-gram table

NUM_CYCLES = 4
BETA2, LR, WEIGHT_DECAY, EPS = 0.9, 0.05, 0.3, 1e-10


def updated_row(
    row: Tensor, second_moment: Tensor, merged_grad: Tensor
) -> tuple[Tensor, Tensor]:
    """One row's Adam event (perf/kernels/ngram_adam.py) from its second moment as decayed up to the
    event; returns the row and its second moment."""
    grad, weights = merged_grad.float(), row.float()
    second_moment = second_moment * BETA2 + (grad * grad).sum() / ROW_DIM * (
        (1 - BETA2) / WORLD_SIZE**2
    )
    update = grad / WORLD_SIZE / (second_moment.sqrt() + EPS) * LR
    update = update + torch.where(update * weights > 0, weights * WEIGHT_DECAY, 0.0)
    return (weights - update).to(BF16), second_moment


def owner_adam_event(
    shard,
    exp_avg_sq,
    last_event,
    beta2_history,
    entry_of_row,
    own_rows,
    own_grad,
    asked_rows,
    received,
    *,
    event,
    step,
    lr,
    weight_decay,
    eps,
    world_size,
):
    """ngram_table.owner_adam_event: merge the entries per row in bf16, own before received, then update
    each row once, first replaying the decays of the events it slept through."""
    assert (lr, weight_decay, eps, world_size) == (LR, WEIGHT_DECAY, EPS, WORLD_SIZE)
    beta2_history[event] = BETA2
    merged: dict[int, Tensor] = {}
    for rows, grads in ((own_rows, own_grad), (asked_rows, received)):
        for row, grad in zip(rows.tolist(), grads, strict=True):
            merged[row] = add_in(BF16, merged.get(row, torch.zeros(ROW_DIM)), grad)
    for row, grad in merged.items():
        second_moment = exp_avg_sq[row]
        for missed in range(last_event[row] + 1, event):
            second_moment = second_moment * beta2_history[missed]
        shard[row], exp_avg_sq[row] = updated_row(shard[row], second_moment, grad)
        last_event[row] = event


def dense_event(
    table: Tensor, exp_avg_sq: Tensor, reads: list[list[tuple[Tensor, Tensor]]]
) -> None:
    """What the owners' processes leave in a table held whole, one row at a time."""
    exp_avg_sq_before = exp_avg_sq.clone()
    exp_avg_sq *= BETA2
    for row in np.unique(
        np.concatenate([rows_read(rank_reads) for rank_reads in reads])
    ).tolist():
        merged = torch.zeros(ROW_DIM, dtype=BF16)
        for rank in owner_first(row // ROWS_PER_RANK, WORLD_SIZE):
            if row not in rows_read(reads[rank]):
                continue
            summed = torch.zeros(ROW_DIM, dtype=FP16)
            for row_ids, grads in reads[rank]:
                for grad in grads[row_ids == row]:
                    summed = add_in(FP16, summed, grad)
            on_arrival = summed if rank == row // ROWS_PER_RANK else summed.to(BF16)
            merged = add_in(BF16, merged, on_arrival)
        table[row], exp_avg_sq[row] = updated_row(
            table[row], exp_avg_sq_before[row], merged
        )


def test_ngram_cycles_match_a_table_held_whole() -> None:
    cycles = [random_reads(seed) for seed in range(NUM_CYCLES)]
    final_row_ids = torch.arange(0, TABLE_ROWS, 3, dtype=torch.int32)
    cycle_rows = [
        np.unique(np.concatenate([rows_read(r) for r in reads])) for reads in cycles
    ]
    store = LiveRowStore(
        last_read_cycles(TABLE_ROWS, [*cycle_rows, final_row_ids.numpy()]),
        ROW_DIM,
        BF16,
        gpu_slots=TABLE_ROWS // 4,
        host_slots=TABLE_ROWS,
        device=torch.device("cpu"),
    )
    cache = torch.zeros(2 * STEPS_PER_CYCLE * TOKENS_PER_STEP, ROW_DIM, dtype=BF16)
    ngram = NgramRanks(
        cache,
        store,
        max_events=NUM_CYCLES,
        world_size=WORLD_SIZE,
        grad_accum_dtype=FP16,
        grad_wire_dtype=BF16,
        scatter_add_rows=scatter_add_rows,
        owner_adam_event=owner_adam_event,
    )
    table = torch.zeros(TABLE_ROWS, ROW_DIM, dtype=BF16)
    exp_avg_sq = torch.zeros(TABLE_ROWS)

    for step, reads in enumerate(cycles):
        ngram.open_cycle([rows_read(rank_reads) for rank_reads in reads])
        for cycle_step in range(STEPS_PER_CYCLE):
            for rank in RANKS:
                row_ids, grads = reads[rank][cycle_step]
                ngram.load_rank(rank)
                slots = ngram.slots(rank, row_ids)
                assert torch.equal(cache[slots.long()], table[row_ids.long()])
                ngram.accumulate_grad(rank, slots, grads)
        ngram.adam_update(step, LR, WEIGHT_DECAY, EPS)
        dense_event(table, exp_avg_sq, reads)
        assert table.any()

    slots = ngram.load_eval_batch(final_row_ids)
    assert torch.equal(cache[slots.long()], table[final_row_ids.long()])
    # The moments of the rows the last event touched are current; the others are owed their decays.
    touched = torch.from_numpy(cycle_rows[-1]).long()
    assert torch.equal(ngram.exp_avg_sq[touched], exp_avg_sq[touched])
