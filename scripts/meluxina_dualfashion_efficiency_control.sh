#!/bin/bash
# CPU controller inside existing allocation. Never cancel/release allocation.
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
PYTHON=/project/home/p201573/conda-envs/dualfashion/bin/python
BASE=/home/users/u105014/dualfashion-stream-results
JOB=${SLURM_JOB_ID:?}
echo 'Waiting for the previous efficiency step to finish; DualFashion quality pool stays paused.'
while squeue --steps -j "$JOB" -h -o '%i' | grep -qx "$JOB.70"; do
  sleep 30
done
"$PYTHON" -m unittest fashion_psp.benchmarks.test_dualfashion_online_efficiency
"$PYTHON" - <<'PY'
import hashlib,json,pathlib,sqlite3
root=pathlib.Path('/home/users/u105014/dualfashion-stream-results/strict28_bon16_psp32')
checked=0
for p in sorted(root.glob('metrics_rank*.sqlite')):
    with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
        d=json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
    for name,digest in d.get('source_sha256',{}).items():
        assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()==digest,name
        checked+=1
assert checked,'Frozen DualFashion source contract not found'
print('PASS frozen quality-pool sources unchanged:',checked,flush=True)
PY
run_workers() {
  local phase=$1
  local logs="$BASE/online-efficiency-control-v2/$phase"
  mkdir -p "$logs"
  env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
    srun --jobid="$JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
    --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --input=none \
    --open-mode=append --output="$logs/rank-%t.log" bash scripts/meluxina_dualfashion_efficiency_worker.sh "$phase"
}
echo 'Four-GPU native online smoke, no generated images or latents.'
run_workers smoke
"$PYTHON" scripts/validate_dualfashion_efficiency.py "$BASE/online-efficiency-strict28-smoke-v2" --smoke
"$PYTHON" scripts/summarize_dualfashion_efficiency.py "$BASE/online-efficiency-strict28-smoke-v2"
echo 'Full online benchmark: 12 tasks x 3 repeats x 2 task types x 16 policies = 1152 records.'
run_workers full
"$PYTHON" scripts/validate_dualfashion_efficiency.py "$BASE/online-efficiency-strict28-v1"
"$PYTHON" scripts/summarize_dualfashion_efficiency.py "$BASE/online-efficiency-strict28-v1"
if [[ -d "$BASE/online-efficiency-strict28-microbatch32-v1" ]]; then
  "$PYTHON" scripts/summarize_dualfashion_efficiency.py "$BASE/online-efficiency-strict28-microbatch32-v1" \
    --retry-baseline "$BASE/online-efficiency-strict28-v1"
fi
echo 'DualFashion online efficiency complete. Quality experiment remains paused; allocation retained.'
