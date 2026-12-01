#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
image=${GPT_NEOX_IMAGE:-gpt-neox:te}
devices=${GPU_DEVICES:-0,1}
user="$(id -u):$(id -g)"
security=$(docker info --format '{{json .SecurityOptions}}')
if [[ $security == *rootless* ]]; then user=0:0; fi
mkdir -p "$suite/runs"
run=$(mktemp -d "$suite/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
git -C "$repo" rev-parse HEAD > "$run/commit.txt"
docker image inspect --format '{{.Id}}' "$image" > "$run/image.txt"
echo "$run"
exec docker run --rm --user "$user" --network none --shm-size=1g --gpus "\"device=$devices\"" \
    --volume "$repo:/checkout:ro" --volume "$run:/results" \
    --env HOME=/tmp --env OMP_NUM_THREADS=1 --env PYTHONDONTWRITEBYTECODE=1 \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/checkout \
    --env NCCL_SOCKET_IFNAME=lo --env GLOO_SOCKET_IFNAME=lo --env NCCL_IB_DISABLE=1 \
    --env NCCL_P2P_DISABLE=1 --env NCCL_SHM_DISABLE=1 --env NCCL_CUMEM_ENABLE=0 \
    --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --entrypoint bash "$image" /checkout/logs/moe_layer_indices_testing/inside.sh "$@"
