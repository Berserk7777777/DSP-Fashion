#!/bin/bash -l
#SBATCH --job-name=di-stream-preflight
#SBATCH --account=p201573
#SBATCH --partition=cpu
#SBATCH --qos=dev
#SBATCH --reservation=cpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=/home/users/u105014/DSP-Fashion/stream-preflight-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
cd /home/users/u105014/DSP-Fashion
/project/home/p201573/conda-envs/difashion/bin/python -u scripts/meluxina_stream_preflight.py
