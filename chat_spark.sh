#!/bin/bash

# 1. Ensure libraries are visible
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# 2. Launch Chat CLI with correct flags
#    -i base : Tells it we are loading a "base" (pre-trained) model
#    -g d20  : Tells it to load the model tag "d20"
torchrun --standalone --nproc_per_node=1 -m scripts.chat_cli \
    -i base \
    -g d20
