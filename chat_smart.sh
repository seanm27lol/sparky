#!/bin/bash

export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Launch Chat with the SFT (Smart) Model
# -i mid  : Tells it to look in 'mid_checkpoints' (Instruction Tuned)
# -g d20  : The tag name
torchrun --standalone --nproc_per_node=1 -m scripts.chat_cli \
    -i mid \
    -g d20
