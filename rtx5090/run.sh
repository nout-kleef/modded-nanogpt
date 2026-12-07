#!/bin/sh
# usage: [TRAIN_SEED=n] rtx5090/run.sh torchrun --standalone --nproc_per_node=1 /modded-nanogpt/train_gpt.py
set -eu

tree=$(dirname "$(dirname "$(realpath "$0")")")
name=modded-nanogpt
version=4ea6b93
mirror=/srv/mirror
dataset=$mirror/hf/datasets/kjj0/fineweb10B-gpt2/889765ea1f903759787add96995d81171b632d0c
fa3=$mirror/hf/devenpzak/flash-attn3-12864/64c1e6d1f2780e7931839f41426ddcdb564a7cb9
gpt2=$mirror/files/openaipublic.blob.core.windows.net/gpt-2/encodings/main

# The trainer writes logs/ under its working directory, so that sits on the volume.
# tiktoken finds a cached file by the SHA-1 of the URL it would otherwise download.
exec podman run --rm --pull=never --network=none --device=nvidia.com/gpu=all \
    --cap-drop=all --security-opt=no-new-privileges \
    --volume="$tree:/modded-nanogpt:ro" \
    --volume="$name-$version-cache:/root" \
    --volume="$dataset:/data/data/fineweb10B:ro" \
    --volume="$fa3:/fa3:ro" \
    --volume="$gpt2/vocab.bpe:/tiktoken/6d1cbeee0f20b3d9449abfede4726ed8212e3aee:ro" \
    --volume="$gpt2/encoder.json:/tiktoken/6c7ea1a7e38e3a7f062df639a5b80947f075ffe6:ro" \
    --env=DATA_PATH=/data \
    --env=LOCAL_KERNELS=devenpzak/flash-attn3-12864=/fa3 \
    --env=TIKTOKEN_CACHE_DIR=/tiktoken \
    --env=TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
    --env=PYTHONDONTWRITEBYTECODE=1 \
    --env=TRAIN_SEED \
    --env=NUM_SCHEDULED_ITERATIONS \
    --workdir=/root/runs \
    "localhost/$name:$version" "$@"
