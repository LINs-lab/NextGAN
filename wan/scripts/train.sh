#!/usr/bin/env bash
# Launch one worker per GPU. Set WORLD_SIZE and RANK to the node count and node rank.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RCM_MEMORY_PEAK_LOG=0
: "${RCM_DATA_ROOT:?Set RCM_DATA_ROOT to the mounted video asset root}"
: "${IMAGINAIRE_OUTPUT_ROOT:?Set an independent mounted output root}"
: "${NPROC_PER_NODE:?Set the number of GPUs per node}"
config="${1:?Usage: train.sh method/configs/experiments/METHOD/RECIPE.py [key=value ...]}"
shift
# train.py validates current configuration paths inside the source tree.
nodes="${WORLD_SIZE:-1}"
if [ "$nodes" -eq 1 ]; then
  exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" \
    --max-restarts=0 scripts/train.py --config="$config" -- "$@"
fi
exec python -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$NPROC_PER_NODE" \
  --node_rank="${RANK:?Missing node rank}" \
  --master_addr="${MASTER_ADDR:?Missing master address}" \
  --master_port="${MASTER_PORT:?Missing master port}" --max-restarts=0 \
  scripts/train.py --config="$config" -- "$@"
