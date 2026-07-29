#!/bin/bash
# SFT v2: enriched mixture (~123K rows: +80K MetaMathQA, 30K SmolTalk) from mid step 813.
# Loads mid/d20 step 813, saves to chatsft_checkpoints/d20v2 (v1 checkpoint preserved).
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_sft_v2 \
    --source=mid --model_tag=d20 --step=813 \
    --device_batch_size=4 --dtype=float16 \
    --eval_every=100 --eval_steps=20 \
    --eval_metrics_every=500 --eval_metrics_max_problems=256
