#!/bin/bash
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
PYTHON=/project/home/p201573/conda-envs/difashion/bin/python
BASE=/home/users/u105014/difashion-stream-results
JOB=${SLURM_JOB_ID:?}
run_workers() {
  local phase=$1
  local logs="$BASE/online-efficiency-bon-extra-control/$phase"
  mkdir -p "$logs"
  env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
    srun --jobid="$JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
    --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --input=none \
    --open-mode=append --output="$logs/rank-%t.log" bash scripts/meluxina_extra_bon_worker.sh "$phase"
}
"$PYTHON" -m unittest fashion_psp.benchmarks.test_difashion_extra_bon
"$PYTHON" - <<'PY'
import hashlib,json
from pathlib import Path
root=Path('/home/users/u105014/difashion-stream-results/online-efficiency-strict50-v1')
config=json.loads((root/'config_rank0.json').read_text())
for name,digest in config['sources'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
print('PASS original benchmark and generator source fingerprints unchanged.',flush=True)
PY
echo 'Smoke: paired first task, BoN3/6/12/24, PFITB/GOR, default allocator.'
run_workers smoke
"$PYTHON" scripts/validate_extra_bon_smoke.py
"$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-bon-extra-smoke-v1"
echo 'Separate OOM probes: expandable allocator and audited U-Net microbatch64.'
run_workers oom-smoke
for label in bon24-expandable psp16-expandable dsp16-expandable bon24-microbatch64; do
  "$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-oom-probes-v1/$label" --expected-ranks 1
done
echo 'Full supplementary benchmark: same12 tasks,3 repeats,4 seed counts,PFITB/GOR.'
run_workers full
"$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-bon-extra-v1"
for label in bon24-gor-expandable-v1 bon24-gor-microbatch64-v1; do
  if [[ -d "$BASE/online-efficiency-$label" ]]; then
    "$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-$label"
  fi
done
echo 'Supplement finished. DualFashion remains paused; allocation stays held until hard deadline.'
