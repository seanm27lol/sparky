#!/bin/bash
# SFT v4: strong persona overwrite from d20v2 (step 3825) -> chatsft_checkpoints/d20v4
# v3 (2% LR, identity x3) was too gentle: stock nanochat persona persisted.
# This run: identity oversampled x10 (~23% of mixture) + init_lr_frac=0.2 (10x stronger than v3).
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_sft_v4 \
    --source=sft --model_tag=d20v2 --step=3825 \
    --num_iterations=600 --init_lr_frac=0.2 \
    --device_batch_size=4 --dtype=float16 \
    --eval_every=100 --eval_steps=20 \
    --eval_metrics_every=300 --eval_metrics_max_problems=256
