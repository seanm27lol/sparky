#!/bin/bash

# 1. Explicitly tell the script to use the first GPU (Index 0)
#    This forces the script to see the GPU so it doesn't fallback to CPU.
export CUDA_VISIBLE_DEVICES=0

# 2. Run with 1 process
#    This matches your 1 Superchip hardware.
torchrun --standalone --nproc_per_node=1 -m scripts.base_train \
    --depth=20 \
    --save_every=2000
