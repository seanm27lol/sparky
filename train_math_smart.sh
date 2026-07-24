#!/bin/bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

# MICRO-SPOON SETTINGS:
# --total_batch_size=2048 : Stretches the dataset to ~700 steps.

$CMD --standalone --nproc_per_node=1 -m scripts.mid_train \
    --model_tag=d20 \
    --step=0 \
    --device_batch_size=4 \
    --total_batch_size=2048 \
    --num_iterations=200 \
    --eval_every=20 \
    --dtype=float16
