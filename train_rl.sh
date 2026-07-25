#!/bin/bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export HF_DATASETS_OFFLINE=1
# .venv torch 2.5.1+cu124 has no sm_121 (GB10) kernels; shim in the working torch 2.11.0+cu130
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

# RL (GRPO-style / REINFORCE) on GSM8K.
# PREREQUISITE: run chat SFT first so that ~/.cache/nanochat/chatsft_checkpoints/d20/ exists.
# scripts/chat_rl.py auto-loads model_tag=d20 at the LATEST step in chatsft_checkpoints/d20
# (there is no --model_tag/--step CLI flag in chat_rl.py; it guesses largest tag + last step).
#
# NOTE on dtype: chat_rl.py only supports float32|bfloat16. Passing float16 would be
# silently treated as bfloat16 (dtype = float32 if 'float32' else bfloat16).
# GB10 (sm_121) supports bf16 natively, so we use bfloat16 here.
#
# Settings sized for a single GB10 (~128GB unified memory):
#   device_batch_size=4  -> no forward/generate pass exceeds batch 4 (matches other train_math_*.sh)
#   num_samples=8        -> 8 rollouts per question (Karpathy default 16; halved for speed)
#   examples_per_step=8  -> 64 sequences per optimizer step; num_steps = 7473//8 = 934 for 1 epoch
#   eval_every=100, eval_examples=200 -> val pass@1..4 on 200 test examples every 100 steps
# Constraints respected: num_samples % device_batch_size == 0, examples_per_step % nproc == 0.
# Lean config (2026-07-25): measured 9.5 min/step at num_samples=8 -> ~6 days. Halved
# rollouts (num_samples=4) and cut eval cost (eval_examples=50, every 200) -> ~5 min/step, ~3 days.

$CMD --standalone --nproc_per_node=1 -m scripts.chat_rl \
    --source=sft \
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
