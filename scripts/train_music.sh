#!/bin/bash
set -e
cd "$(dirname "$0")/.."

# Paths for MUSIC-AVQA training. Edit the defaults here or set the variables in your shell.
BASE_MODEL="${MOP_BASE_MODEL:-checkpoints/base-vlm}"
DATA_ROOT="${DATA_ROOT:-data}"
MANIFEST_DIR="${MANIFEST_DIR:-$DATA_ROOT/training_jsons}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/mop-music}"

# Training data and MoP settings
TRAINING_JSONS=(
    "$MANIFEST_DIR/music_und/train_instr_musicavqa_ALL.json"
    "$MANIFEST_DIR/music_und/train_instr_musicavqa_ALL-VIDEOONLY.json"
)
DOMAINS=(video audio)
LOSS_WEIGHT=10
MAX_FRAMES=40

# Single-node training. The paper runs used an effective batch of 128.
NUM_GPUS="${NPROC_PER_NODE:-4}"
LOCAL_BATCH_SIZE="${LOCAL_BATCH_SIZE:-4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
if (( NUM_GPUS < 1 || LOCAL_BATCH_SIZE < 1 || GLOBAL_BATCH_SIZE < 1 )); then
    echo "GPU count and batch sizes must be positive." >&2
    exit 1
fi
BATCH_PER_STEP=$((NUM_GPUS * LOCAL_BATCH_SIZE))
if (( GLOBAL_BATCH_SIZE % BATCH_PER_STEP != 0 )); then
    echo "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS times LOCAL_BATCH_SIZE." >&2
    exit 1
fi
GRADIENT_ACCUMULATION_STEPS=$((GLOBAL_BATCH_SIZE / BATCH_PER_STEP))

torchrun --standalone --nproc-per-node "$NUM_GPUS" --module mop.train \
    --model_type mop_qwen2 \
    --model_path "$BASE_MODEL" \
    --vision_encoder DAMO-NLP-SG/SigLIP-NaViT \
    --mm_projector_type mlp2x_gelu \
    --interaction_module_name cross_attention \
    --interaction_module_layers all \
    --include_general_domain True \
    --num_visual_probes 8 \
    --include_visual_tokens True \
    --include_visual_probes True \
    --enable_probe_diversity_loss True \
    --diversity_loss_weight "$LOSS_WEIGHT" \
    --domain_names "${DOMAINS[@]}" \
    --shuffle_data True \
    --data_path "${TRAINING_JSONS[@]}" \
    --data_folder "$DATA_ROOT" \
    --primary_modality audio \
    --audio_target_length 1024 \
    --image_merge_size 2 \
    --video_merge_size 2 \
    --fps 1 \
    --max_frames "$MAX_FRAMES" \
    --model_max_length 16384 \
    --mm_max_length 10240 \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --bf16 True \
    --tf32 True \
    --gradient_checkpointing True \
    --deepspeed scripts/zero2.json \
    --output_dir "$OUTPUT_DIR" \
    --per_device_train_batch_size "$LOCAL_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --num_train_epochs 1 \
    --mm_projector_lr 1e-5 \
    --llm_lr 1e-5 \
    --mop_lr 2e-6 \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --save_strategy no \
    --dataloader_num_workers 8 \
    --report_to none \
    "$@"
