#!/bin/bash
# SFT v3: persona touch-up from d20v2 (step 3825) -> chatsft_checkpoints/d20v3
# Small mixture (~41K rows: sparky identity x3, 10K SmolTalk, 8K GSM8K, 20K MetaMathQA), 500 steps.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_sft_v3 \
    --source=sft --model_tag=d20v2 --step=3825 \
    --num_iterations=500 \
    --device_batch_size=4 --dtype=float16 \
    --eval_every=100 --eval_steps=20 \
    --eval_metrics_every=250 --eval_metrics_max_problems=256
