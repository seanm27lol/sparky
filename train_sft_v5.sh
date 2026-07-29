#!/bin/bash
# SFT v5: short-CoT distillation (OpenMathInstruct-2) + context extension 2048->4096.
# Loads persona-fixed d20v4 (step 599), patches RoPE (NTK base 40000), saves to chatsft_checkpoints/d20v5.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_sft_v5 \
    --source=sft --model_tag=d20v4 --step=599 \
    --device_batch_size=4 --dtype=float16 \
    --init_lr_frac=0.05 \
    --eval_every=200 --eval_steps=20 \
    --eval_metrics_every=1000 --eval_metrics_max_problems=256
