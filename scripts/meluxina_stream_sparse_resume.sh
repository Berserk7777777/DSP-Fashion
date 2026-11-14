#!/bin/bash
# Run INSIDE the existing allocation via a one-CPU, --overlap, --gres=none step.
# Never cancels/requeues the GPU allocation. Freeze only its batch shell so the
# original srun's intentional termination cannot release it during continuation.
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
STREAM_JOB=${SLURM_JOB_ID:?}
STREAM_BATCH_PID=${1:?verified batch shell PID}
STREAM_OLD_STEP=${2:?verified original generator step ID}
STREAM_OUTPUT=/home/users/u105014/difashion-stream-results/strict50_bon16_psp32
export STREAM_OUTPUT
export STREAM_MODULE=fashion_psp.experiments.run_difashion_stream_sparse_metrics
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=/home/users/u105014/model-cache/torch
STREAM_PYTHON=/project/home/p201573/conda-envs/difashion/bin/python

"$STREAM_PYTHON" - "$STREAM_BATCH_PID" "$STREAM_JOB" "$STREAM_OLD_STEP" <<'PY'
import os,sys
pid,job,step=sys.argv[1:]
command=open(f'/proc/{int(pid)}/cmdline','rb').read().replace(b'\0',b' ').decode()
if f'/var/spool/parastation/jobs/{job}' not in command or step != f'{job}.0':
    raise SystemExit('Unexpected batch shell/step; refusing to signal')
if os.stat(f'/proc/{pid}').st_uid != os.getuid():
    raise SystemExit('Unexpected batch shell owner')
print('Verified allocation holder:',command,flush=True)
PY

if [[ -f "$STREAM_OUTPUT/before_sparse_resume/snapshot.json" ]]; then
  echo 'Reusing the verified preserved snapshot; allocation is still held.'
else
bash scripts/meluxina_stream_worker.sh --preflight-only > "$STREAM_OUTPUT/sparse-preflight.log"
"$STREAM_PYTHON" - "$STREAM_OUTPUT" <<'PY'
import json,pathlib,sqlite3,sys
root=pathlib.Path(sys.argv[1])
text=(root/'sparse-preflight.log').read_text()
expected=json.loads(text[text.index('{'):])
for p in sorted(root.glob('metrics_rank*.sqlite')):
    db=sqlite3.connect(f'file:{p.as_posix()}?mode=ro',uri=True)
    try:
        actual=json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
        if actual!=expected:
            raise RuntimeError(f'Frozen generation contract mismatch: {p}')
    finally:
        db.close()
print('All frozen generation contracts match; safe to resume existing results.',flush=True)
PY

date -Is
echo 'Holding allocation; stopping only the original generator step.'
kill -STOP "$STREAM_BATCH_PID"
scancel --signal=TERM "$STREAM_OLD_STEP"
# No database reads/writes until the old generator processes have exited.
for STREAM_ATTEMPT in $(seq 1 30); do
  if ! pgrep -u "$(id -u)" -f '^/project/home/p201573/conda-envs/difashion/bin/python -u -m fashion_psp.experiments.run_difashion_stream_metrics ' >/dev/null; then
    break
  fi
  sleep 2
done
if pgrep -u "$(id -u)" -f '^/project/home/p201573/conda-envs/difashion/bin/python -u -m fashion_psp.experiments.run_difashion_stream_metrics ' >/dev/null; then
  echo 'Original workers still present; allocation remains held for recovery.'
  exit 3
fi

"$STREAM_PYTHON" - "$STREAM_OUTPUT" <<'PY'
import datetime,json,pathlib,sqlite3
root=pathlib.Path(__import__('sys').argv[1])
snapshot=root/'before_sparse_resume'
snapshot.mkdir(exist_ok=False)
counts={}
for p in sorted(root.glob('metrics_rank*.sqlite')):
    source=sqlite3.connect(p)
    target=sqlite3.connect(snapshot/p.name)
    try:
        if source.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
            raise RuntimeError(f'Integrity failure: {p}')
        source.backup(target)
        counts[p.name]={'completed':source.execute('SELECT COUNT(*) FROM completed').fetchone()[0],
                        'scores':source.execute('SELECT COUNT(*) FROM scores').fetchone()[0]}
    finally:
        target.close()
        source.close()
record={'time':datetime.datetime.now().astimezone().isoformat(),'preserved':counts,
        'allocation':__import__('os').environ['SLURM_JOB_ID']}
(snapshot/'snapshot.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
PY

fi

echo 'Checking the sparse policy on four tasks against preserved full trajectories.'
STREAM_SMOKE=/home/users/u105014/difashion-stream-results/sparse-policy-smoke
mkdir -p "$STREAM_SMOKE"
env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK srun --jobid="$STREAM_JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
  --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
  --open-mode=append --output="$STREAM_SMOKE/rank-%t.log" \
  env STREAM_OUTPUT="$STREAM_SMOKE" bash scripts/meluxina_stream_worker.sh \
  --max-tasks 4 --groups 0 --verify-scorer
"$STREAM_PYTHON" -u scripts/export_difashion_stream_table.py --output-root "$STREAM_SMOKE" --require-complete
"$STREAM_PYTHON" - "$STREAM_OUTPUT" "$STREAM_SMOKE" <<'PY'
import json,pathlib,sqlite3,sys
root,smoke=map(pathlib.Path,sys.argv[1:])
maximum={k:0. for k in ('cs','cis','lpips','compatibility','personal')}
compared=0
for rank in range(4):
    db=sqlite3.connect(smoke/f'metrics_rank{rank}.sqlite')
    db.row_factory=sqlite3.Row
    old=sqlite3.connect(root/'before_sparse_resume'/f'metrics_rank{rank}.sqlite')
    old.row_factory=sqlite3.Row
    try:
        for row in db.execute('SELECT * FROM scores'):
            ref=old.execute('SELECT * FROM scores WHERE method=? AND group_id=? AND task_index=? AND seed=? AND step=?',
                            tuple(row[k] for k in ('method','group_id','task_index','seed','step'))).fetchone()
            if ref is None:
                raise RuntimeError('Smoke reference missing')
            for key in maximum:
                if row[key] is not None:
                    delta=abs(row[key]-ref[key])
                    maximum[key]=max(maximum[key],delta)
                    if delta>5e-5:
                        raise RuntimeError(f'Native metric mismatch: {key} {delta}')
            compared+=1
    finally:
        old.close()
        db.close()
report=dict(compared_step_records=compared,max_absolute_metric_difference=maximum,
            terminal_and_requested_steps_match_preserved_full_run=True)
(smoke/'native_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
PY

echo 'Starting sparse continuation in the SAME allocation.'
set +e
env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK srun --jobid="$STREAM_JOB" --overlap --nodes=1 --ntasks=4 --cpus-per-task=16 \
  --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
  --open-mode=append --output="$STREAM_OUTPUT/rank-%t-sparse.log" bash scripts/meluxina_stream_worker.sh
STREAM_RESULT=$?
set -e
if (( STREAM_RESULT != 0 )); then
  echo "Sparse workers returned $STREAM_RESULT; allocation remains held for recovery."
  exit "$STREAM_RESULT"
fi
"$STREAM_PYTHON" -u scripts/export_difashion_stream_table.py --output-root "$STREAM_OUTPUT" --require-complete
echo 'All candidates verified and table exported. Retaining allocation until Slurm hard deadline.'
# User instruction 2026-11-11: completion must not release the allocation.
# Never resume the stopped original batch shell here. Slurm enforces its limit.
while :; do sleep 60; done
