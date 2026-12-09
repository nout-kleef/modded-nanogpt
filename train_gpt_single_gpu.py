"""NanoGPT speedrun, track 1, on one GPU: the run train_gpt.py makes on 8xH100, one rank at a time.

Launch: python train_gpt_single_gpu.py

Each step runs the 8 ranks' microbatches one after another on one model, keeps per rank what each
rank's process keeps, and combines their gradients as the collectives do (track_1_short/virtual_ranks.py);
the optimizer then steps as a world of one. It is slower in every way and learns the same:

  - the n-gram table's 8 shards (121 GiB) do not fit: a LiveRowStore holds the rows that are live,
    which takes one pass of the loaders over the whole run before training, to learn each row's last read
  - FlashAttention-3 has no code for this GPU: model/windowed_attention.py computes the same attention
  - the fused MLP kernel's row-major fp8 results are rebuilt from its transposed ones (see
    row_major_fp8_from_transposed)
  - no CUDA graphs, no warmup (it only compiles and captures, then resets every state it touched), no
    overlap machinery: every kernel and exchange runs where its result is first needed
  - only the final validation, with no checkpoint or evals: a mid-run reader of the n-gram table has no
    place in the store's read schedule
"""

import os
import sys

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_1_short.run_log import log_environment, read_source, start_run_log

# Read the source ASAP, for the run log.
code = read_source(sys.argv[0])

import functools
import resource
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch

torch.empty(
    1, device="cuda", requires_grad=True
).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
from torch import Tensor, nn

from track_1_short import data, tail_average
from track_1_short.canonical_mask import build_canonical_mask
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.data import (
    Batch,
    ScheduledBatches,
    cu_seqlens_rows,
    distributed_data_generator,
)
from track_1_short.distributed import WORLD_SIZE
from track_1_short.model import attention, gpt, windowed_attention
from track_1_short.model.gpt import ATTN_BANK_ORDER, GPT, ForwardScheduleConfig
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.ngram_table import (
    GRAD_ACCUM_DTYPE,
    GRAD_WIRE_DTYPE,
    NGRAM_DIM,
    NGRAM_VOCAB_SIZE,
    is_update_step,
    owner_adam_event,
    sorted_unique_rows,
)
from track_1_short.optim import anvil
from track_1_short.optim.anvil import anvil_bank_update
from track_1_short.perf import replicated_adam
from track_1_short.perf.kernels import mlp
from track_1_short.perf.kernels.row_scatter import scatter_add_rows
from track_1_short.perf.kernels.transpose import transpose_add
from track_1_short.perf.kernels.value_embed import GRAD_DTYPE
from track_1_short.perf.live_row_store import LiveRowStore, last_read_cycles
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.perf.row_prefetch import cycle_wants
from track_1_short.perf.value_embed_pull import value_embed_rows
from track_1_short.sampled_softmax import CandidateBuilder, SampledSoftmax
from track_1_short.schedule import TrainingSchedule
from track_1_short.tail_average import TailAverages
from track_1_short.training import TrainingManager
from track_1_short.virtual_ranks import (
    ActivationScales,
    NgramRanks,
    RankAverage,
    RankGradients,
    RankTables,
    ValueEmbedRanks,
    WorldOfOne,
    by_shard,
)

# One compiled graph per (stage, sampled-softmax P, train/eval) combination, as in train_gpt.py.
dynamo.config.recompile_limit = 64
RANKS = range(WORLD_SIZE)
# The live row store's two tiers, in n-gram rows (1.43 GiB per million). Together they must hold the
# most rows ever live at once: 36,467,665 on the default schedule.
NGRAM_GPU_ROWS = int(os.environ.get("NGRAM_GPU_ROWS", "600000"))
NGRAM_HOST_ROWS = int(os.environ.get("NGRAM_HOST_ROWS", "35900000"))
# Validation's loss is row-local (model/gpt.py), so slabs of any size give the same losses; these
# leave the GPU's memory to the 262,144-token forward.
EVAL_CE_SLAB_ROWS = 4096
GIB = 2**30
MIB = 2**20


def row_major_fp8_from_transposed(
    linear_relu_square: Callable[..., tuple],
) -> Callable[..., tuple]:
    """The fused MLP kernel (perf/kernels/mlp.py) writes each fp8 result tile twice, row-major and
    transposed, and returns the two as its last results. On this GPU the row-major copy comes out
    corrupted in every second half tile, while the transposed one, and every bf16 result, is right
    (checked against a plain matmul): Triton's code for that store differs from the H100's. So the
    row-major copy is rebuilt from the transposed one."""

    def launch(a: Tensor, b: Tensor, aux: Tensor | None = None, **kwargs) -> tuple:
        *others, row_major, transposed = linear_relu_square(a, b, aux, **kwargs)
        # The bf16 forward (validation) emits no fp8 result.
        if transposed is None:
            return (*others, row_major, transposed)
        return (*others, torch.ops.nanogpt.glue_fp8_t(transposed), transposed)

    return launch


# -----------------------------------------------------------------------------
# Every rank's batches


class FullyIndexedShard(data.Shard):
    """A shard whose document index is whole before its first batch. The loader starts on a partial
    index and switches when a background scan ends: long before the partial one runs out when a training
    step separates the batches, but the read-schedule pass draws them back to back."""

    def __init__(self, tokens: Tensor, world_size: int = 1):
        super().__init__(tokens, world_size)
        self._loader_thread.join()


def shared_between_ranks(
    load_shard: Callable[[Path], Tensor],
) -> Callable[[Path], Tensor]:
    """Every rank's loader reads the same shards: one copy of the current and of the next one."""
    cached = functools.lru_cache(maxsize=2)(load_shard)
    one_at_a_time = threading.Lock()

    def load(file: Path) -> Tensor:
        with one_at_a_time:
            return cached(file)

    return load


class HostStaging:
    """In place of PinnedBatchStaging for batches that are only read on the host."""

    def upload(self, *host_tensors: Tensor) -> tuple[Tensor, ...]:
        return host_tensors


def training_batches(
    args: Hyperparameters, schedule: TrainingSchedule, staging
) -> list[ScheduledBatches]:
    """Each rank's batches of the whole run, from a fresh loader."""
    first_stage = TRAINING_STAGES[0]
    return [
        ScheduledBatches(
            distributed_data_generator(
                args.train_files,
                first_stage.batch_size,
                first_stage.train_max_seq_len,
                staging,
                rank=rank,
                world_size=WORLD_SIZE,
            ),
            schedule,
            range(schedule.total_steps),
        )
        for rank in RANKS
    ]


def validation_batches(args: Hyperparameters, staging, rank: int) -> Iterator[Batch]:
    loader = distributed_data_generator(
        args.val_files,
        args.val_batch_size,
        -1,
        staging,
        align_to_bos=False,
        rank=rank,
        world_size=WORLD_SIZE,
    )
    return islice(loader, args.val_tokens // args.val_batch_size)


# -----------------------------------------------------------------------------
# The n-gram table's cycles and read schedule


def update_cycles(total_steps: int) -> tuple[list[range], range]:
    """(the steps of each n-gram update cycle, which end on its event; the steps after the last event)."""
    event_ends = [step + 1 for step in range(total_steps) if is_update_step(step)]
    *cycles, trailing = (
        range(start, end) for start, end in pairwise([0, *event_ends, total_steps])
    )
    return cycles, trailing


def last_read_cycle_of_each_row(
    args: Hyperparameters,
    schedule: TrainingSchedule,
    cycles: list[range],
    trailing: range,
) -> np.ndarray:
    """Per n-gram row, the last cycle to read it: the live row store's schedule, from one pass of every
    rank's loader over the run. The trailing steps and all validation batches read as one last cycle."""
    batches = training_batches(args, schedule, HostStaging())

    def take_rows(cycle: range) -> list[np.ndarray]:
        return [
            rank_batches.take(step).ngram_ids_cpu
            for step in cycle
            for rank_batches in batches
        ]

    def reads() -> Iterator[np.ndarray]:
        for cycle in cycles:
            yield sorted_unique_rows(take_rows(cycle))
        yield sorted_unique_rows(
            [
                *take_rows(trailing),
                *(
                    batch.ngram_ids_cpu
                    for rank in RANKS
                    for batch in validation_batches(args, HostStaging(), rank)
                ),
            ]
        )

    return last_read_cycles(NGRAM_VOCAB_SIZE, reads())


# -----------------------------------------------------------------------------
# Training


@dataclass(slots=True)
class Run:
    # uncompiled: the fp8 refresh and the buffers are read on the module itself
    model: GPT
    compiled_model: nn.Module
    params: list[nn.Parameter]
    training_manager: TrainingManager
    batches: list[ScheduledBatches]
    sampled_softmax: SampledSoftmax
    candidate_builders: list[CandidateBuilder]
    activation_scales: ActivationScales
    rank_gradients: RankGradients
    tables: RankTables


def open_cycle(run: Run, cycle: range):
    """Both tables learn the rows each rank's steps of the cycle read."""
    model = run.model
    rows_of_tokens = functools.partial(
        value_embed_rows,
        vocab_size=model.vocab_size,
        num_planes=model.value_embeds.shape[0] // model.vocab_size,
    )
    ngram_wants, value_embed_wants = zip(
        *(
            cycle_wants([batches.peek(step) for step in cycle], rows_of_tokens)
            for batches in run.batches
        )
    )
    run.tables.ngram.open_cycle(list(ngram_wants))
    run.tables.value_embeds.open_cycle(list(value_embed_wants))


def rank_backward(run: Run, step: int, rank: int) -> Tensor:
    """One rank's microbatch of `step`: its forward and backward on the weights every rank holds, with
    the state its process keeps to itself. Returns its mean training loss per token."""
    batch = run.batches[rank].take(step)
    ngram, value_embeds = run.tables.ngram, run.tables.value_embeds
    run.activation_scales.load(rank)
    value_embeds.load_rank(rank)
    ngram.load_rank(rank)
    ngram_slots = ngram.slots(rank, batch.ngram_ids)
    run.sampled_softmax.builder = run.candidate_builders[rank]
    run.sampled_softmax.upload(step, batch.targets_cpu)
    sampled_loss = run.sampled_softmax.gather(step, run.model.lm_head_f8_col)
    # The zeros leaf the forward adds to its looked-up n-gram rows: its gradient is the rows' gradient.
    ngram_sink = torch.zeros(
        2 * batch.inputs.numel(),
        NGRAM_DIM,
        dtype=run.model.ngram_cache.dtype,
        device=batch.inputs.device,
        requires_grad=True,
    )
    loss = run.compiled_model(
        batch.inputs,
        batch.targets,
        batch.cum_seqlens,
        ngram_slots,
        run.training_manager.get_forward_args(sampled_loss),
        ngram_sink=ngram_sink,
        value_embed_grad=value_embeds.grad_accum,
    ).sum()
    # A kernel that goes wrong on this GPU shows here first, and nothing else would stop the run.
    assert torch.isfinite(loss), f"step {step}, rank {rank}: the loss is {loss.item()}"
    *grads, ngram_grad = torch.autograd.grad(
        loss, [*run.params, ngram_sink], allow_unused=True
    )
    run.sampled_softmax.mark_readers_done()
    run.activation_scales.store(rank)
    value_embeds.store_rank(rank)
    ngram.accumulate_grad(rank, ngram_slots, ngram_grad)
    run.rank_gradients.add(
        rank,
        {p: grad for p, grad in zip(run.params, grads) if grad is not None},
        run.training_manager.is_adam_step(step),
    )
    return loss.detach() / batch.inputs.numel()


def train_step(run: Run, step: int) -> Tensor:
    """One optimizer step on the 8 ranks' microbatches, then the fp8 refresh the next forward reads.
    Returns the step's mean training loss per token."""
    run.training_manager.advance_schedule(step)
    rank_losses = torch.stack([rank_backward(run, step, rank) for rank in RANKS])
    run.rank_gradients.hand_over()
    run.training_manager.step_optimizers(step, run.tables, frozenset())
    run.model.quantize_attn_fp8()
    run.activation_scales.refresh()
    # lm_head is Adam-updated, i.e. only on Adam steps, so its fp8 copies only change then.
    run.model.quantize_mlp_fp8(refresh_lm=run.training_manager.is_adam_step(step))
    return rank_losses.mean()


def memory_report(store: LiveRowStore) -> str:
    free, total = torch.cuda.mem_get_info()
    return (
        f"gpu_mib allocated:{torch.cuda.memory_allocated() // MIB} peak:{torch.cuda.max_memory_allocated() // MIB} "
        f"reserved:{torch.cuda.memory_reserved() // MIB} device:{(total - free) // MIB} "
        f"host_peak_gib:{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB:.1f} "
        f"live_rows gpu:{store.gpu_tier.slots_in_use} host:{store.host_tier.slots_in_use}"
    )


def train(
    model: GPT,
    compiled_model: nn.Module,
    schedule: TrainingSchedule,
    ngram: NgramRanks,
    args: Hyperparameters,
    batch_staging: PinnedBatchStaging,
    cycles: list[range],
    trailing_steps: range,
    print0: Callable[..., None],
    flush_log: Callable[[], None],
) -> tuple[ForwardScheduleConfig, float]:
    """The whole training run, up to the tail-averaged weights the final validation reads. Returns that
    validation's forward arguments and the training time in ms. Everything only training needs (the
    optimizer's state, the tail averages, the ranks' gradients) is released on return."""
    max_step_tokens = max(s.batch_size for s in TRAINING_STAGES) // WORLD_SIZE
    # One set of device buffers; each rank brings its own candidate builder, whose sweep starts at the
    # rank's offset.
    sampled_softmax = SampledSoftmax(
        schedule,
        model.vocab_size,
        model_dim=model.lm_head.in_features,
        max_rows=max_step_tokens,
        rank=0,
        world_size=WORLD_SIZE,
        device=model.device,
    )
    candidate_builders = [
        CandidateBuilder(
            model.vocab_size, max(sampled_softmax.loss_inputs), max_step_tokens
        )
        for _ in RANKS
    ]
    for rank, builder in enumerate(candidate_builders):
        builder.reset(rank, WORLD_SIZE)
    print0(
        f"sampled softmax: P by step change {[(s, sampled_softmax.counts[s]) for s in [0, *sampled_softmax.count_change_steps()]]}"
    )

    training_manager = TrainingManager(
        compiled_model, schedule, bank_update=by_shard(anvil_bank_update, WORLD_SIZE)
    )
    optimizer = training_manager.optimizer
    tail_averages = TailAverages(
        optimizer,
        rank=0,
        value_embed_updates=is_update_step,
        total_steps=schedule.total_steps,
    )
    run = Run(
        model=model,
        compiled_model=compiled_model,
        params=list(optimizer.param_cfgs),
        training_manager=training_manager,
        batches=training_batches(args, schedule, batch_staging),
        sampled_softmax=sampled_softmax,
        candidate_builders=candidate_builders,
        activation_scales=ActivationScales(model, WORLD_SIZE),
        rank_gradients=RankGradients(
            optimizer, WORLD_SIZE, transpose_add=transpose_add
        ),
        tables=RankTables(
            ngram,
            ValueEmbedRanks(
                model.value_embeds, optimizer, WORLD_SIZE, grad_dtype=GRAD_DTYPE
            ),
            is_update_step,
        ),
    )

    # start the clock: compilation, which train_gpt.py does in its warmup, is on it here
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # The prefix table, as train_gpt.py assembles it: the max over the 8 ranks' buckets.
    for bucket in RANKS:
        torch.maximum(
            model.prefix_table,
            build_prefix_table_bucket(model.vocab_size, bucket, WORLD_SIZE).to(
                model.device
            ),
            out=model.prefix_table,
        )
    # The candidate build maps prefix targets on the host.
    sampled_softmax.set_prefix_table(model.prefix_table.cpu().numpy())

    def train_cycle(cycle: range):
        open_cycle(run, cycle)
        for step in cycle:
            train_loss = train_step(run, step)
            tail_averages.tick(step)
            training_time_ms = 1000 * (time.perf_counter() - t0)
            print0(
                f"step:{step + 1}/{schedule.total_steps} train_time:{training_time_ms:.0f}ms "
                f"step_avg:{training_time_ms / (step + 1):.2f}ms train_loss:{train_loss:.4f} {memory_report(ngram.store)}",
                console=True,
            )
            flush_log()

    for cycle in cycles:
        train_cycle(cycle)
    # The steps after the last event read their rows like a cycle, and no event follows them.
    if trailing_steps:
        train_cycle(trailing_steps)

    training_manager.advance_schedule(schedule.total_steps)
    training_manager.apply_final_ws_ext()
    # Evaluate (and keep) the tail-averaged weights, not the final iterate.
    tail_averages.ship()
    # stop the clock
    torch.cuda.synchronize()
    return training_manager.get_forward_args(), 1000 * (time.perf_counter() - t0)


# -----------------------------------------------------------------------------
# Validation


def validation_loss(
    compiled_model: nn.Module,
    ngram: NgramRanks,
    forward_args: ForwardScheduleConfig,
    args: Hyperparameters,
    staging: PinnedBatchStaging,
) -> Tensor:
    """Each rank's mean loss over its validation batches, averaged over the ranks as the reduce to rank 0 does."""
    assert args.val_tokens % args.val_batch_size == 0
    val_steps = args.val_tokens // args.val_batch_size
    rank_losses = RankAverage(WORLD_SIZE)
    compiled_model.eval()
    with torch.no_grad():
        for rank in RANKS:
            val_loss = 0
            for batch in validation_batches(args, staging, rank):
                ngram_slots = ngram.load_eval_batch(batch.ngram_ids)
                val_loss += compiled_model(
                    batch.inputs,
                    batch.targets,
                    batch.cum_seqlens,
                    ngram_slots,
                    forward_args,
                ).mean()
            rank_losses.add("val_loss", val_loss / val_steps)
    return rank_losses.take()["val_loss"]


def main():
    args = Hyperparameters()
    assert not (args.val_loss_every or args.save_checkpoint or args.run_evals), (
        "the live row store's read schedule holds the training steps and the final validation only"
    )
    device = torch.device("cuda", 0)
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)
    # What differs on one GPU from the 8-GPU run's modules, in one place.
    anvil.dist = replicated_adam.dist = tail_average.dist = WorldOfOne
    attention.flash_attn_interface = windowed_attention
    mlp.linear_relu_square = row_major_fp8_from_transposed(mlp.linear_relu_square)
    gpt.EVAL_CE_SLAB_ROWS = EVAL_CE_SLAB_ROWS
    data.Shard = FullyIndexedShard
    data._load_data_shard = shared_between_ranks(data._load_data_shard)

    # Tokens per rank of a validation batch, and of every batch the pinned slots carry.
    val_tokens_per_rank = args.val_batch_size // WORLD_SIZE
    batch_tokens = [s.batch_size // WORLD_SIZE for s in TRAINING_STAGES] + [
        val_tokens_per_rank
    ]
    batch_staging = PinnedBatchStaging(
        max(batch_tokens), max(map(cu_seqlens_rows, batch_tokens)), device
    )
    schedule = TrainingSchedule(
        TRAINING_STAGES,
        args.num_scheduled_iterations,
        args.num_extension_iterations,
        device=device,
        cooldown_frac=LR_COOLDOWN_FRAC,
        split_embed_stage=SPLIT_EMBED_STAGE,
        ws_post_yarn_ext=WS_POST_YARN_EXT,
    )

    print0, flush_log = start_run_log(True, args.run_id)
    log_environment(print0, code)
    flush_log()

    # world_size shapes the banks and the scalars' padding: the 8 ranks', which this process emulates.
    model = GPT(
        vocab_size=50257,
        num_layers=11,
        num_heads=6,
        head_dim=128,
        model_dim=768,
        max_seq_len=val_tokens_per_rank,
        ngram_dim=NGRAM_DIM,
        world_size=WORLD_SIZE,
        device=device,
    ).cuda()
    attn_widths = {
        layer: (model.attn_qk_dim(layer), model.attn_v_dim(layer))
        for layer in ATTN_BANK_ORDER
    }
    print0(
        f"attention heads={model.num_heads} (qk, v) head widths by layer, in bank order={attn_widths} "
        f"seed={'random' if args.train_seed is None else args.train_seed} "
        f"steps={schedule.total_steps} stage boundaries={schedule.boundaries}"
    )
    model.cast_matrix_weights_bf16()
    # Only validation reads the canonical mask. Its build takes 2.5 GiB of host memory, which is free
    # now and not once the live row store has grown.
    model.canon_mask.copy_(torch.from_numpy(build_canonical_mask(model.vocab_size)))
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    # The fused MLP kernel picks its pipeline depth by trial launch, which cannot run under compile.
    mlp.prime_stage_cache()
    compiled_model = torch.compile(model, dynamic=False, fullgraph=True)

    cycles, trailing_steps = update_cycles(schedule.total_steps)
    print0(
        f"Reading the run's batches for the n-gram table's read schedule ({len(cycles)} update cycles)",
        console=True,
    )
    schedule_t0 = time.perf_counter()
    store = LiveRowStore(
        last_read_cycle_of_each_row(args, schedule, cycles, trailing_steps),
        NGRAM_DIM,
        model.ngram_cache.dtype,
        NGRAM_GPU_ROWS,
        NGRAM_HOST_ROWS,
        device,
    )
    print0(
        f"read schedule: {time.perf_counter() - schedule_t0:.0f}s; live row store of {NGRAM_GPU_ROWS} GPU rows "
        f"and {NGRAM_HOST_ROWS} host rows",
        console=True,
    )
    ngram = NgramRanks(
        model.ngram_cache,
        store,
        max_events=schedule.total_steps,
        world_size=WORLD_SIZE,
        grad_accum_dtype=GRAD_ACCUM_DTYPE,
        grad_wire_dtype=GRAD_WIRE_DTYPE,
        scatter_add_rows=scatter_add_rows,
        owner_adam_event=owner_adam_event,
    )

    forward_args, training_time_ms = train(
        model,
        compiled_model,
        schedule,
        ngram,
        args,
        batch_staging,
        cycles,
        trailing_steps,
        print0,
        flush_log,
    )
    print0(f"training done: {memory_report(store)}", console=True)
    val_loss = validation_loss(compiled_model, ngram, forward_args, args, batch_staging)
    print0(
        f"step:{schedule.total_steps}/{schedule.total_steps} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms "
        f"step_avg:{training_time_ms / schedule.total_steps:.2f}ms",
        console=True,
    )

    print0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB",
        console=True,
    )
    print0(
        f"final: {memory_report(store)}; live row store peak: {store.gpu_tier.peak_slots_in_use} GPU rows, "
        f"{store.host_tier.peak_slots_in_use} host rows",
        console=True,
    )


if __name__ == "__main__":
    main()
