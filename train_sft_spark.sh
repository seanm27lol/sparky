#!/bin/bash

# 1. Ensure libraries are visible
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 2. Launch SFT (Instruction Tuning)
#    --model_tag=d20   : Load the base model we just built
#    --step=21400      : Load the final checkpoint (not an earlier one)
#    --device_batch_size=16 : Fits in your GPU memory
#    --eval_every=100  : Check performance often
torchrun --standalone --nproc_per_node=1 -m scripts.mid_train \
    --model_tag=d20 \
    --step=21400 \
    --device_batch_size=16 \
    --eval_every=100
