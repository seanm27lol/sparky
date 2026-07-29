#!/bin/bash
# SFT v6: stratified OpenMathInstruct-2 distillation (140K rows incl. harder/longer), 4096 ctx.
# Loads persona-fixed d20v4 (step 599), patches RoPE (NTK base 40000), saves to chatsft_checkpoints/d20v6.
# v5 lesson: shortest-first data was too easy (10.0%); v6 stratifies length buckets + keeps >=35% MATH rows.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_sft_v6 \
    --source=sft --model_tag=d20v4 --step=599 \
    --device_batch_size=4 --dtype=float16 \
    --init_lr_frac=0.05 \
    --eval_every=200 --eval_steps=20 \
    --eval_metrics_every=1000 --eval_metrics_max_problems=256
