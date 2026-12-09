#!/bin/sh
# usage: [TRAIN_SEED=n] rtx5090/run.sh python /modded-nanogpt/train_gpt_single_gpu.py
set -eu

here=$(dirname "$(realpath "$0")")
. "$here/image.sh"
dataset=$mirror/hf/datasets/kjj0/fineweb10B-gpt2/889765ea1f903759787add96995d81171b632d0c
gpt2=$mirror/files/openaipublic.blob.core.windows.net/gpt-2/encodings/main

# The trainer writes logs/ under its working directory, so that sits on the volume.
# tiktoken finds a cached file by the SHA-1 of the URL it would otherwise download.
# The host has no swap: past this limit the container is killed, not the host's other processes.
exec podman run --rm --pull=never --network=none --device=nvidia.com/gpu=all \
    --memory="${CONTAINER_MEMORY:-58g}" \
    --cap-drop=all --security-opt=no-new-privileges \
    --volume="$(dirname "$here"):/modded-nanogpt:ro" \
    --volume="$name-$version-cache:/root" \
    --volume="$dataset:/data/data/fineweb10B:ro" \
    --volume="$gpt2/vocab.bpe:/tiktoken/6d1cbeee0f20b3d9449abfede4726ed8212e3aee:ro" \
    --volume="$gpt2/encoder.json:/tiktoken/6c7ea1a7e38e3a7f062df639a5b80947f075ffe6:ro" \
    --env=DATA_PATH=/data \
    --env=TIKTOKEN_CACHE_DIR=/tiktoken \
    --env=TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
    --env=PYTHONDONTWRITEBYTECODE=1 \
    --env=PYTHONUNBUFFERED=1 \
    --env=TRAIN_SEED \
    --env=NUM_SCHEDULED_ITERATIONS \
    --env=NGRAM_GPU_ROWS \
    --env=NGRAM_HOST_ROWS \
    --workdir=/root/runs \
    "localhost/$name:$version" "$@"
