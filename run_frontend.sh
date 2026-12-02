#!/bin/bash
# Part II front-end study for one model group on GPU $GPU (resumable). Usage: GPU=0 ./run_frontend.sh mast3r,dust3r [extra]
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6
python -m prc.frontend --models "$1" ${2:+--extra "$2"}
echo "FRONTEND DONE $1 $(date)"
