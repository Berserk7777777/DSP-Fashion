#!/bin/bash -l
#SBATCH --job-name=di50-table
#SBATCH --account=p201573
#SBATCH --partition=cpu
#SBATCH --qos=dev
#SBATCH --reservation=cpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/home/users/u105014/DSP-Fashion/stream-export-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export STREAM_OUTPUT=${STREAM_OUTPUT:-/home/users/u105014/difashion-stream-results/strict50_bon16_psp32}
cd /home/users/u105014/DSP-Fashion
/project/home/p201573/conda-envs/difashion/bin/python -u scripts/export_difashion_stream_table.py \
  --output-root "$STREAM_OUTPUT" --require-complete
