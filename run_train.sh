#!/usr/bin/env bash
set -euo pipefail
set -x

export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000  # timeout set to 1 hour (unit: seconds)
export WANDB_MODE=online
export WANDB_BASE_URL="http://10.12.1.245:8080"
export WANDB_API_KEY="local-37151658708fac20809135dce9e234842db32f97"
export NO_ALBUMENTATIONS_UPDATE=1
export MASTER_PORT=29600 
export CUDA_VISIBLE_DEVICES="1"
export WANDB_PROJECT="GR00T"
export WANDB_ENTITY="jjho1314"

export NUM_GPUS=1

torchrun --nproc_per_node=$NUM_GPUS --master_port=29500 \
    gr00t/experiment/launch_finetune.py \
    --base_model_path  /data/LFT-W02_data/junjie/weights/GR00T-N1.6-3B \
    --dataset_path /data/LFT-W02_data/junjie/data/test_world_model/G1_Inspire_1201 \
    --embodiment_tag UNITREE_G1_INSPIRE \
    --num_gpus $NUM_GPUS \
    --output_dir ./outputs/g1_finetune \
    --save_total_limit 5 \
    --max_steps 10000 \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate 1e-4 \
    --use_wandb \
    --global_batch_size 64 \
    --dataloader_num_workers 6 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
