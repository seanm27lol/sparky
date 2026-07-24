#!/bin/bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

CMD="/home/seanjazm27/nanochat/.venv/bin/torchrun"

# Changes:
# --total_batch_size=32768 : Update the brain much more often (creates more steps)
# --dtype=float16          : Force FP16 mode (lighter memory usage)
# --device_batch_size=4    : Lowered to 4 to prevent Out of Memory in FP16
# --eval_every=10          : Check score often

$CMD --standalone --nproc_per_node=1 -m scripts.mid_train \
    --model_tag=d20 \
    --step=813 \
    --device_batch_size=4 \
    --total_batch_size=32768 \
    --eval_every=10 \
    --dtype=float16
