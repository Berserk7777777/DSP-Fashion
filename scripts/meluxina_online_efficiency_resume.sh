#!/bin/bash
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
export PYTHONDONTWRITEBYTECODE=1
OUTPUT=/home/users/u105014/difashion-stream-results/online-efficiency-strict50-v1
env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK srun --jobid=5433506 --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --input=none --open-mode=append --output="$OUTPUT/rank-%t.log" env EFFICIENCY_OUTPUT="$OUTPUT" bash scripts/meluxina_online_efficiency_worker.sh --tasks 12 --repeats 3
/project/home/p201573/conda-envs/difashion/bin/python scripts/summarize_online_efficiency.py "$OUTPUT"
echo 'Efficiency finished; allocation retained until hard deadline.'
