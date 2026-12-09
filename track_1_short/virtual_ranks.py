"""The speedrun's 8 ranks in one process: their microbatches run one after another on one model.

Every rank holds the same weights during a step, so one model can run each rank's forward and backward
in turn. What a rank's process keeps to itself is kept once per rank here, and what the ranks exchange
is combined from the per-rank pieces, in the precisions the collectives see:

  RankGradients     each rank's dense gradient as it stands at the reduce, and the reduce's average
  ActivationScales  the fp8 MLP's delayed activation scales, which follow a rank's own microbatches
  ValueEmbedRanks   value_embeds' per-rank gradient buffers and its update event (perf/value_embed_pull.py)
  NgramRanks        the n-gram table's cycles and update events (ngram_table.py), on the rows a
                    LiveRowStore holds in place of the 8 shards

The optimizer itself runs as a world of one (WorldOfOne): its reduces are handed the average, and its
one shard is the whole parameter. Adam's update is per element; ANVIL's is per matrix, and runs on one
rank's matrices at a time (by_shard).

The Triton kernels and the constants defined beside them are handed in by the caller, so this module
imports, and its arithmetic is tested, where Triton is not installed.
"""

import dataclasses
from collections.abc import Callable, Hashable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from track_1_short.perf.live_row_store import LiveRowStore
from track_1_short.sharded_rows import RowOwners


class _Done:
    """A collective's handle, for one rank: nothing was left in flight."""

    def get_future(self) -> "_Done":
        return self

    def wait(self):
        pass


class WorldOfOne:
    """torch.distributed's collectives as the optimizer and the tail averages call them, for the one
    process that stands for every rank: the average over one rank is the rank's own tensor, and its
    one shard is the whole tensor, so each collective is a copy, or nothing. A one-rank NCCL group
    computes the same; starting it takes 0.7 GiB of GPU memory, which the 5090's largest steps lack."""

    ReduceOp = torch.distributed.ReduceOp

    @staticmethod
    def get_world_size() -> int:
        return 1

    @staticmethod
    def get_rank() -> int:
        return 0

    @staticmethod
    def reduce_scatter_tensor(
        output: Tensor, input: Tensor, op, async_op: bool = False
    ) -> _Done:
        output.copy_(input)
        return _Done()

    @staticmethod
    def all_gather_into_tensor(
        output_tensor: Tensor, input_tensor: Tensor, async_op: bool = False
    ) -> _Done:
        output_tensor.copy_(input_tensor)
        return _Done()

    @staticmethod
    def all_reduce(tensor: Tensor, op, async_op: bool = False) -> _Done:
        return _Done()


def by_shard(bank_update: Callable[..., None], world_size: int) -> Callable[..., None]:
    """An ANVIL bank's update (optim/anvil.py anvil_bank_update) on each rank's shard of the bank in turn.
    The update is per matrix, but its compiled code follows the shard's shape: on the whole bank the
    lane energies of qk_bank come out summed in another order."""

    def update(bank):
        shard_size = bank.grad.shape[0] // world_size
        for rank in range(world_size):
            shard = slice(rank * shard_size, (rank + 1) * shard_size)
            bank_update(
                dataclasses.replace(
                    bank,
                    grad=bank.grad[shard],
                    velocity=bank.velocity[:, shard],
                    lane_energy=bank.lane_energy[shard],
                    mantissa=bank.mantissa[shard],
                    p_slice=bank.p_slice[shard],
                    eff_lr=bank.eff_lr[shard],
                )
            )

    return update


def owner_first(owner: int, world_size: int) -> list[int]:
    """The ranks in the order an owner sums a row's gradient: its own, then what its peers sent."""
    return [owner, *(rank for rank in range(world_size) if rank != owner)]


# -----------------------------------------------------------------------------
# Dense gradients


class RankAverage:
    """An AVG reduce over the ranks, fed one rank at a time. NCCL scales each rank's tensor by 1 / world
    and sums in the tensor's own dtype, in an order it does not specify: here, rank order."""

    def __init__(self, world_size: int):
        self.share = 1 / world_size
        self.sums: dict[Hashable, Tensor] = {}

    def add(self, key: Hashable, rank_tensor: Tensor):
        share = rank_tensor * self.share
        self.sums[key] = self.sums[key].add_(share) if key in self.sums else share

    def take(self) -> dict[Hashable, Tensor]:
        sums, self.sums = self.sums, {}
        return sums


class RankGradients:
    """The gradients AnvilAndAdam.step reduces, built rank by rank as each rank's process holds them: an
    ANVIL bank's is the step's own; an Adam parameter's is summed over the steps since the last Adam
    step, and lm_head's takes embed's, transposed, while the two are tied (optim/anvil.py, Phase 1)."""

    def __init__(
        self,
        optimizer,
        world_size: int,
        *,
        transpose_add: Callable[[Tensor, Tensor], None],
    ):
        """optimizer: the AnvilAndAdam. transpose_add: perf/kernels/transpose.py."""
        self.optimizer = optimizer
        self.transpose_add = transpose_add
        self.average = RankAverage(world_size)
        # Per rank: its Adam gradients since the last Adam step.
        self.held: list[dict[nn.Parameter, Tensor]] = [{} for _ in range(world_size)]

    @torch.no_grad()
    def add(self, rank: int, grads: dict[nn.Parameter, Tensor], do_adam: bool):
        """One rank's gradients of this step (the parameters that got one); on an Adam step, also the
        rank's accumulated Adam gradients."""
        cfgs, held = self.optimizer.param_cfgs, self.held[rank]
        for param, grad in grads.items():
            if cfgs[param].optim == "anvil":
                self.average.add(param, grad)
                continue
            held[param] = held[param].add_(grad) if param in held else grad
        if not do_adam:
            return
        if not self.optimizer.split_embed:
            by_label = self.optimizer._param_by_label
            self.transpose_add(held.pop(by_label["embed"]), held[by_label["lm_head"]])
        for param, grad in held.items():
            self.average.add(param, grad)
        held.clear()

    def hand_over(self):
        """Every rank added: the averages become the gradients the optimizer step reads."""
        for param, grad in self.average.take().items():
            param.grad = grad


# -----------------------------------------------------------------------------
# fp8 activation scales

ACTIVATION_SCALE_BUFFERS = (
    "_mlp_post_scales",
    "_mlp_post_amax",
    "_mlp_dpre_scales",
    "_mlp_dpre_amax",
)


class ActivationScales:
    """Each rank's delayed fp8 scales of the MLP activations, and the maxima its last training step
    recorded for the next ones (model/gpt.py). The model's buffers hold one rank's at a time."""

    def __init__(self, model: nn.Module, world_size: int):
        """model: the uncompiled GPT."""
        self.model = model
        self.buffers = [getattr(model, name) for name in ACTIVATION_SCALE_BUFFERS]
        self.of_rank = [
            [buffer.clone() for buffer in self.buffers] for _ in range(world_size)
        ]

    @torch.no_grad()
    def load(self, rank: int):
        for buffer, saved in zip(self.buffers, self.of_rank[rank]):
            buffer.copy_(saved)

    @torch.no_grad()
    def store(self, rank: int):
        for buffer, saved in zip(self.buffers, self.of_rank[rank]):
            saved.copy_(buffer)

    @torch.no_grad()
    def refresh(self):
        """Each rank's scales from its own maxima, as its process's quantize_mlp_fp8 sets them. It leaves
        the model's maxima zero, so the model's own quantize_mlp_fp8 then keeps the loaded scales."""
        for rank in range(len(self.of_rank)):
            self.load(rank)
            self.model.refresh_activation_scales()
            self.store(rank)


# -----------------------------------------------------------------------------
# The rows a rank reads in a cycle


@dataclass(slots=True)
class RankRows:
    """The rows of a table one rank's steps of the open cycle read ("want"), and their gradient so far."""

    # [n] sorted-unique row ids
    rows: Tensor
    # rows[owner_cuts[r]:owner_cuts[r + 1]] are the rows rank r owns
    owner_cuts: list[int]
    # [n, row_dim]: the cycle's gradient summed per row, in the table's accumulation dtype
    grad: Tensor

    @classmethod
    def of_cycle(
        cls,
        want: np.ndarray,
        owners: RowOwners,
        grad_like: Tensor,
        grad_dtype: torch.dtype,
    ):
        """want: the sorted-unique rows. grad_like: a tensor of the gradient's row width and device."""
        grad = torch.zeros(
            len(want), grad_like.shape[1], dtype=grad_dtype, device=grad_like.device
        )
        return cls(
            torch.from_numpy(want).to(grad_like.device),
            np.searchsorted(want, owners.bounds).tolist(),
            grad,
        )

    def owned_by(self, owner: int) -> slice:
        return slice(self.owner_cuts[owner], self.owner_cuts[owner + 1])


# -----------------------------------------------------------------------------
# value_embeds


class ValueEmbedRanks:
    """value_embeds' gradient and update event (perf/value_embed_pull.py).

    A rank's backward adds into `grad_accum`, which holds that rank's gradient of the cycle while
    the rank runs and zeros otherwise: a rank's buffer is nonzero only at the rows its cycle
    reads, so between its steps those rows are all that is kept of it. The event sums the ranks'
    rows per owner and runs Adam on the whole parameter, which every rank's shard update together
    would leave.
    """

    def __init__(
        self,
        param: nn.Parameter,
        optimizer,
        world_size: int,
        *,
        grad_dtype: torch.dtype,
    ):
        """optimizer: the AnvilAndAdam. grad_dtype: perf/kernels/value_embed.py GRAD_DTYPE."""
        self.param = param
        self.optimizer = optimizer
        self.world_size = world_size
        self.owners = RowOwners(param.shape[0], 0, world_size)
        self.grad_accum = torch.zeros(
            param.shape, dtype=grad_dtype, device=param.device
        )

    def open_cycle(self, wants: list[np.ndarray]):
        """wants[r]: the sorted-unique rows rank r's steps of the cycle read."""
        # int64: index_copy_ takes no other index.
        self.ranks = [
            RankRows.of_cycle(
                want.astype(np.int64), self.owners, self.grad_accum, self.grad_accum.dtype
            )
            for want in wants
        ]

    @torch.no_grad()
    def load_rank(self, rank: int):
        """Before `rank`'s backward: grad_accum holds its gradient of the cycle so far."""
        cycle = self.ranks[rank]
        self.grad_accum.index_copy_(0, cycle.rows, cycle.grad)

    @torch.no_grad()
    def store_rank(self, rank: int):
        """After `rank`'s backward: its rows are kept, and grad_accum is zeros again."""
        cycle = self.ranks[rank]
        torch.index_select(self.grad_accum, 0, cycle.rows, out=cycle.grad)
        self.grad_accum.index_fill_(0, cycle.rows, 0)

    @torch.no_grad()
    def adam_update(self):
        """The event: each owner's rows of the gradient are its own rows plus every peer's, then
        / world, then Adam."""
        grad = torch.zeros_like(self.grad_accum)
        for owner in range(self.world_size):
            for rank in owner_first(owner, self.world_size):
                cycle = self.ranks[rank]
                owned = cycle.owned_by(owner)
                grad.index_add_(0, cycle.rows[owned], cycle.grad[owned])
        grad.mul_(1.0 / self.world_size)
        self.optimizer.adam_update_shard(self.param, grad)


# -----------------------------------------------------------------------------
# The n-gram table


class NgramRanks:
    """The n-gram table as the 8 ranks train it (ngram_table.py), without their shards.

    The store holds the table's live rows. Each rank's forward reads its own rows of the cycle
    through the model's cache, filled from the store, and sums its gradient per row of its own;
    the event reads the cycle's rows of all ranks, runs each owner's merge and Adam on them, and
    commits them to the store. Adam's per-row state stays dense: 8 bytes a row.
    """

    def __init__(
        self,
        cache: Tensor,
        store: LiveRowStore,
        max_events: int,
        world_size: int,
        *,
        grad_accum_dtype: torch.dtype,
        grad_wire_dtype: torch.dtype,
        scatter_add_rows: Callable[..., Tensor],
        owner_adam_event: Callable[..., None],
    ):
        """cache: the model's ngram_cache. The dtypes and owner_adam_event: ngram_table.py.
        scatter_add_rows: perf/kernels/row_scatter.py."""
        self.cache = cache
        self.store = store
        self.world_size = world_size
        self.grad_accum_dtype = grad_accum_dtype
        self.grad_wire_dtype = grad_wire_dtype
        self.scatter_add_rows = scatter_add_rows
        self.owner_adam_event = owner_adam_event
        num_rows = store.last_read_cycle.numel()
        self.owners = RowOwners(num_rows, 0, world_size)
        self.exp_avg_sq = torch.zeros(
            num_rows, dtype=torch.float32, device=cache.device
        )
        self.last_event = torch.zeros(num_rows, dtype=torch.int32, device=cache.device)
        self.beta2_history = torch.zeros(
            max_events + 1, dtype=torch.float32, device=cache.device
        )
        self.adam_events = 0

    def open_cycle(self, wants: list[np.ndarray]):
        """wants[r]: the sorted-unique rows rank r's steps of the cycle read."""
        self.rows = torch.from_numpy(np.unique(np.concatenate(wants))).to(
            self.cache.device
        )
        self.ranks = [
            RankRows.of_cycle(want, self.owners, self.cache, self.grad_accum_dtype)
            for want in wants
        ]

    # ---- one rank's step ----

    def load_rank(self, rank: int):
        """The cache holds `rank`'s rows of the cycle, as its process's cache does."""
        rows = self.ranks[rank].rows
        self.store.gather(rows, self.cache[: rows.numel()])

    def slots(self, rank: int, row_ids: Tensor) -> Tensor:
        """Cache slots of `row_ids` ([2T] int32), all of them rows of `rank`'s cycle."""
        return torch.searchsorted(self.ranks[rank].rows, row_ids, out_int32=True)

    @torch.no_grad()
    def accumulate_grad(self, rank: int, slots: Tensor, sink_grad: Tensor):
        self.scatter_add_rows(sink_grad, slots, self.ranks[rank].grad)

    # ---- the event ----

    def _entries(self, rank: int, owner: int) -> tuple[Tensor, Tensor]:
        """Of `rank`'s rows that `owner` owns: (their places among the cycle's rows, their gradient)."""
        cycle = self.ranks[rank]
        owned = cycle.owned_by(owner)
        return torch.searchsorted(
            self.rows, cycle.rows[owned], out_int32=True
        ), cycle.grad[owned]

    @torch.no_grad()
    def adam_update(self, step: int, lr: float, weight_decay: float, eps: float):
        """The cycle's Adam event, owner by owner as the ranks run it, on the cycle's rows: an owner
        takes its own rows' gradient as it summed it, and its peers' as they round it for the wire.
        The rows, as updated, go to the store: event e closes cycle e - 1."""
        rows = self.rows.long()
        values = torch.empty(
            rows.numel(),
            self.cache.shape[1],
            dtype=self.cache.dtype,
            device=rows.device,
        )
        self.store.gather(self.rows, values)
        exp_avg_sq, last_event = self.exp_avg_sq[rows], self.last_event[rows]
        entry_of_row = torch.empty_like(last_event)
        self.adam_events += 1
        for owner in range(self.world_size):
            (own_slots, own_grad), *sent = (
                self._entries(rank, owner)
                for rank in owner_first(owner, self.world_size)
            )
            self.owner_adam_event(
                values,
                exp_avg_sq,
                last_event,
                self.beta2_history,
                entry_of_row,
                own_slots,
                own_grad,
                torch.cat([slots for slots, _ in sent]),
                torch.cat([grad.to(self.grad_wire_dtype) for _, grad in sent]),
                event=self.adam_events,
                step=step,
                lr=lr,
                weight_decay=weight_decay,
                eps=eps,
                world_size=self.world_size,
            )
        self.exp_avg_sq[rows], self.last_event[rows] = exp_avg_sq, last_event
        self.store.commit(self.adam_events - 1, self.rows, values)

    # ---- validation ----

    def load_eval_batch(self, row_ids: Tensor) -> Tensor:
        """One eval batch's rows into the cache; returns its slots (as NgramTable.load_eval_batch)."""
        rows = torch.unique(row_ids)
        self.store.gather(rows, self.cache[: rows.numel()])
        return torch.searchsorted(rows, row_ids, out_int32=True)


# -----------------------------------------------------------------------------
# Both tables' events in the optimizer step


@dataclass(slots=True)
class TableEvent:
    """Both tables' updates, at their place in AnvilAndAdam.step (optim/anvil.py SparseUpdate). Nothing
    travels between ranks, so only the update itself is left."""

    ngram: NgramRanks
    value_embeds: ValueEmbedRanks
    step: int
    lr: float
    weight_decay: float
    eps: float

    def launch(self):
        pass

    def update(self):
        self.value_embeds.adam_update()
        self.ngram.adam_update(self.step, self.lr, self.weight_decay, self.eps)

    def finish(self):
        pass


@dataclass(slots=True)
class RankTables:
    """What TrainingManager.step_optimizers asks for the tables' event (as perf/row_prefetch.py RowPrefetch)."""

    ngram: NgramRanks
    value_embeds: ValueEmbedRanks
    is_update: Callable[[int], bool]

    def optimizer_event(
        self, step: int, lr: float, weight_decay: float, eps: float
    ) -> TableEvent | None:
        if not self.is_update(step):
            return None
        return TableEvent(self.ngram, self.value_embeds, step, lr, weight_decay, eps)
