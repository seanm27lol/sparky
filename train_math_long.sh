#!/bin/bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# FORCE OFFLINE MODE: Stop pinging Hugging Face!
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.mid_train \
    --model_tag=d20 \
    --step=0 \
    --device_batch_size=4 \
    --total_batch_size=32768 \
    --num_iterations=600 \
    --eval_every=50 \
    --dtype=float16
