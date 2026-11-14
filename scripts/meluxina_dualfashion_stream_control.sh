#!/bin/bash
# CPU controller inside the existing allocation. Never releases the allocation.
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
JOB=${SLURM_JOB_ID:?}
PYTHON=/project/home/p201573/conda-envs/dualfashion/bin/python
BASE=/home/users/u105014/dualfashion-stream-results
export PYTHONDONTWRITEBYTECODE=1
run_workers() {
  local output=$1
  shift
  mkdir -p "$output"
  env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
    srun --jobid="$JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
    --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --input=none \
    --open-mode=append --output="$output/rank-%t.log" \
    env DUAL_STREAM_OUTPUT="$output" bash scripts/meluxina_dualfashion_stream_worker.sh "$@"
}
echo 'Verifying checkpoint bytes against local source manifest.'
"$PYTHON" scripts/verify_dualfashion_checkpoint.py
echo 'Smoke: 4 GPUs, representative slots for all sparse tiers; native scorer verification.'
SMOKE="$BASE/strict28-smoke-v2"
run_workers "$SMOKE" --max-tasks 4 --groups 0 --candidate-slots 0,15,16,23,24,31 --verify-scorer --verify-batch
"$PYTHON" scripts/export_dualfashion_stream_table.py --output-root "$SMOKE" --require-complete
echo 'Starting full PFITB strict28: groups0/1/2, BoN16, PSP32; PSP7/14 and DSP7/21 replay nodes.'
run_workers "$BASE/strict28_bon16_psp32"
"$PYTHON" scripts/export_dualfashion_stream_table.py --output-root "$BASE/strict28_bon16_psp32"
echo 'Workers ended; metrics exported. GPU allocation retained by existing holder until hard deadline.'
