#!/bin/bash
# RL epoch 2: continue GRPO/REINFORCE from the RL v2 champion (chatrl d20v4 step 933).
# Loads chatrl_checkpoints/d20v4 step 933, saves to chatrl_checkpoints/d20v4_e2.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

$CMD --standalone --nproc_per_node=1 -m scripts.chat_rl \
    --source=rl --model_tag=d20v4 --step=933 --save_tag=d20v4_e2 \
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
