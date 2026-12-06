#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# Usage: bash scripts/eval_adl.sh [checkpoint data_directory results_directory]
CHECKPOINT="checkpoints/mop-adl"
DATA_DIR="data/MoP-ADL-eval"
RESULTS_DIR="outputs/eval-adl"
export MOP_BASE_MODEL="${MOP_BASE_MODEL:-checkpoints/base-vlm}"
NUM_GPUS="${NPROC_PER_NODE:-1}"

# Three command-line paths override the defaults above.
if [ "$#" -ge 3 ]; then
    CHECKPOINT="$1"
    DATA_DIR="$2"
    RESULTS_DIR="$3"
    shift 3
fi

# Evaluate ego RGB, exo RGB, and depth with the same checkpoint.
torchrun --standalone --nproc-per-node "$NUM_GPUS" --module evaluation.evaluate \
    adl "$CHECKPOINT" "$DATA_DIR" "$RESULTS_DIR" "$@"
