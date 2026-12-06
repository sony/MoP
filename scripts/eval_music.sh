#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# Usage: bash scripts/eval_music.sh [checkpoint data_directory results_directory]
CHECKPOINT="checkpoints/mop-music"
DATA_DIR="data/MusicAVQA"
RESULTS_DIR="outputs/eval-music"
export MOP_BASE_MODEL="${MOP_BASE_MODEL:-checkpoints/base-vlm}"
NUM_GPUS="${NPROC_PER_NODE:-1}"

# Three command-line paths override the defaults above.
if [ "$#" -ge 3 ]; then
    CHECKPOINT="$1"
    DATA_DIR="$2"
    RESULTS_DIR="$3"
    shift 3
fi

# Evaluate audio and video with the same checkpoint.
torchrun --standalone --nproc-per-node "$NUM_GPUS" --module evaluation.evaluate \
    music "$CHECKPOINT" "$DATA_DIR" "$RESULTS_DIR" "$@"
