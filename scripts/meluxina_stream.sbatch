#!/bin/bash -l
#SBATCH --job-name=di50-stream
#SBATCH --account=p201573
#SBATCH --partition=gpu
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --time=6-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/home/users/u105014/DSP-Fashion/stream-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=/home/users/u105014/model-cache/torch
export STREAM_OUTPUT=${STREAM_OUTPUT:-/home/users/u105014/difashion-stream-results/strict50_bon16_psp32}
cd /home/users/u105014/DSP-Fashion
mkdir -p "$STREAM_OUTPUT"
trap 'exit 143' TERM INT
# Slurm owns all four processes and frees every CPU/GPU on exit or failure.
srun --kill-on-bad-exit=1 --gpu-bind=single:1 --output="$STREAM_OUTPUT/rank-%t.log" bash scripts/meluxina_stream_worker.sh "$@"
