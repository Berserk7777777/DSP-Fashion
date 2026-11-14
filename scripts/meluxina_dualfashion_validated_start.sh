#!/bin/bash
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
/project/home/p201573/conda-envs/dualfashion/bin/python -m unittest fashion_psp.experiments.test_dualfashion_stream_metrics
exec bash scripts/meluxina_dualfashion_stream_control.sh
