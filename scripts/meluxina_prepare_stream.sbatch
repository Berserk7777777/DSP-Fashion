#!/bin/bash -l
#SBATCH --job-name=di-stream-prepare
#SBATCH --account=p201573
#SBATCH --partition=cpu
#SBATCH --qos=dev
#SBATCH --reservation=cpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/home/users/u105014/DSP-Fashion/stream-prepare-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
cd /home/users/u105014/DSP-Fashion
/project/home/p201573/conda-envs/difashion/bin/python -u scripts/meluxina_prepare_stream.py
