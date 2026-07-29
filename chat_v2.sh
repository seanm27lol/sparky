#!/bin/bash
# Chat with SFT v2 champion (d20v2, step 3825)
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/home/seanjazm27/nanochat/.torchshim
cd /home/seanjazm27/nanochat
.venv/bin/torchrun --standalone --nproc_per_node=1 -m scripts.chat_cli -i sft -g d20v2 -s 3825 "$@"
