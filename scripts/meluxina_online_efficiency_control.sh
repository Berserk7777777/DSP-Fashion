#!/bin/bash
# Runs only as a CPU control step in the EXISTING allocation. Never releases it.
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
JOB=${SLURM_JOB_ID:?}
PYTHON=/project/home/p201573/conda-envs/difashion/bin/python
BASE=/home/users/u105014/difashion-stream-results
export PYTHONDONTWRITEBYTECODE=1
run_workers() {
  local output=$1
  shift
  mkdir -p "$output"
  env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
    srun --jobid="$JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
    --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --input=none \
    --open-mode=append --output="$output/rank-%t.log" \
    env EFFICIENCY_OUTPUT="$output" bash scripts/meluxina_online_efficiency_worker.sh "$@"
}
echo 'Smoke: strict50 online batches, both task types, all methods/multipliers.'
SMOKE="$BASE/online-efficiency-strict50-smoke-v1"
run_workers "$SMOKE" --tasks 1 --repeats 1
"$PYTHON" - "$SMOKE" <<'PY'
import json,math,sys
from pathlib import Path
root=Path(sys.argv[1])
for rank in range(4):
    complete=json.loads((root/('complete_rank%d.json'%rank)).read_text())
    assert complete['complete'] and complete['measurement_records']==6
    rows=[json.loads(x) for x in (root/('measurements_rank%d.jsonl'%rank)).read_text().splitlines()]
    assert len(rows)==6 and any(r['status']=='ok' for r in rows)
    for row in rows:
        if row['status']!='ok':
            assert row['status'] in ('oom','skipped_after_config_oom')
            continue
        assert row['unet_launches']==50
        assert row['particle_steps']==50*row['multiplier']
        assert row['runtime_s']>0 and math.isfinite(row['runtime_s'])
        assert row['peak_reserved_gib']>=row['peak_allocated_gib']>0
assert not list(root.rglob('*.png')) and not list(root.rglob('*.pt'))
print('PASS smoke: active batch budgets, finite timings, memory and zero image/latent files.',flush=True)
PY
"$PYTHON" scripts/summarize_online_efficiency.py "$SMOKE"
echo 'Starting 12 paired PFITB/GOR task conditions, 3 repeats, 24 configurations.'
run_workers "$BASE/online-efficiency-strict50-v1" --tasks 12 --repeats 3
"$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-strict50-v1"
echo 'Efficiency experiment ended. Existing allocation remains held until Slurm deadline.'
