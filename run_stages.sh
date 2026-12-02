#!/bin/bash
# Run the degradation and enhancement stages for one model group (resumable). GPU: $GPU (default 2).
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6
python -m prc.runner --stage degrade --models "$1" && python -m prc.runner --stage enhance --models "$1"
echo "ALL STAGES DONE $1 $(date)"
