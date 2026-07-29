#!/bin/bash
# RL v2 (GRPO-style / REINFORCE) on GSM8K, off the persona-fixed d20v5 distilled checkpoint.
# Loads chatsft_checkpoints/d20v5 (last step), saves to chatrl_checkpoints/d20v5.
# Measured pace on GB10 with num_samples=4: ~30s/step -> full epoch (934 steps) ~8h.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
# .venv torch 2.5.1+cu124 has no sm_121 (GB10) kernels; shim in the working torch 2.11.0+cu130
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_rl \
    --source=sft --model_tag=d20v5 \
    --dtype=bfloat16 \
    --device_batch_size=4 \
    --examples_per_step=8 \
    --num_samples=4 \
    --max_new_tokens=256 \
    --temperature=1.0 \
    --top_k=50 \
    --num_epochs=1 \
    --save_every=100 \
    --eval_every=200 \
    --eval_examples=50
