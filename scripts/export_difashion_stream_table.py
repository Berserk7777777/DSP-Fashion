"""Export metric shards to one CSV row per seed, without any GPU dependencies."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fashion_psp.experiments.stream_metric_schedule import FULL, SPARSE, read_plans, required_steps

METRICS = ('cs','cis','lpips','compatibility','personal')
IDENTITY = ('method','group_id','task_index','uid','oid','candidate_index','seed')
COLUMNS = (*IDENTITY, 'evaluation_policy', *METRICS, *(f'{metric}_s{step:02d}' for step in range(1,51)
                                 for metric in ('compatibility','personal')))


def export(root, require_complete=False):
    root = Path(root)
    first = root/'metrics_rank0.sqlite'
    if not first.is_file():
        raise FileNotFoundError(first)
    with closing(sqlite3.connect(f'file:{first.as_posix()}?mode=ro',uri=True)) as db:
        protocol = json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
    code = Path(__file__).resolve().parents[1]
    for name, expected in protocol['source_sha256'].items():
        if hashlib.sha256((code/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Generation/scoring source changed: {name}')
    expected_candidates = protocol['task_count']*len(protocol['groups'])*sum(
        protocol[f'{m}_candidates'] for m in protocol['methods'])
    # A plan table is registered before sparse candidates are committed. Original
    # full trajectories remain valid and contribute their extra rows below.
    sparse_active = False
    for path in root.glob('metrics_rank*.sqlite'):
        with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)) as db:
            policies, _ = read_plans(db, code)
            sparse_active = sparse_active or bool(policies)
    active_policy = SPARSE if sparse_active else FULL
    expected_steps = protocol['task_count']*len(protocol['groups'])*sum(
        len(required_steps(m, slot, active_policy)) for m in protocol['methods']
        for slot in range(protocol[f'{m}_candidates']))
    table = root/'candidate_metrics.csv'
    temporary = table.with_suffix('.csv.tmp')
    candidate_count = metric_rows = 0
    policy_counts = {FULL: 0, SPARSE: 0}
    with temporary.open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle,fieldnames=COLUMNS)
        writer.writeheader()
        for rank in range(protocol['world_size']):
            path = root/f'metrics_rank{rank}.sqlite'
            if not path.is_file():
                continue
            with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)) as db:
                db.row_factory = sqlite3.Row
                if json.loads(db.execute('SELECT json FROM protocol').fetchone()[0]) != protocol:
                    raise ValueError(f'Mixed protocols: {path}')
                completed = {tuple(r[:4]):r[4] for r in db.execute('SELECT method,group_id,task_index,seed,metric_rows FROM completed')}
                policies, candidate_plans = read_plans(db, code)
                if not set(candidate_plans) <= set(completed):
                    raise ValueError('Evaluation plan without committed candidate')
                seen_candidates = set()
                active = None
                trajectory = []
                def write_candidate():
                    nonlocal candidate_count, expected_steps
                    if not trajectory:
                        return
                    first_row = trajectory[0]
                    method = first_row['method']
                    key = tuple(first_row[k] for k in ('method','group_id','task_index','seed'))
                    steps = [r['step'] for r in trajectory]
                    slot = first_row['candidate_index']
                    policy = policies[candidate_plans[key]] if key in candidate_plans else FULL
                    expected = list(required_steps(method, slot, policy))
                    if steps != expected or completed.get(key) != len(expected):
                        raise ValueError(f'Incomplete/uncommitted candidate: {key}')
                    task = first_row['task_index']
                    group = first_row['group_id']
                    seed = (42 if method=='bon' else 2026)+group*1000000+task*10000+slot
                    if (method not in protocol['methods'] or group not in protocol['groups']
                            or not 0<=task<protocol['task_count'] or task%protocol['world_size']!=rank
                            or not 0<=slot<protocol[f'{method}_candidates'] or first_row['seed']!=seed):
                        raise ValueError(f'Candidate identity/seed/shard mismatch: {key}')
                    result = {k:first_row[k] for k in IDENTITY}
                    result['evaluation_policy'] = policy
                    for r in trajectory:
                        required = METRICS if r['step']==50 else ('compatibility','personal')
                        if any(r[k] is None or not math.isfinite(r[k]) for k in required):
                            raise ValueError(f'Invalid metric in {key}, step={r["step"]}')
                        if r['step']!=50 and any(r[k] is not None for k in ('cs','cis','lpips')):
                            raise ValueError('Unexpected nonterminal diagnostic metrics')
                        for metric in ('compatibility','personal'):
                            result[f'{metric}_s{r["step"]:02d}'] = r[metric]
                    result.update({m:trajectory[-1][m] for m in METRICS})
                    writer.writerow(result)
                    seen_candidates.add(key)
                    candidate_count += 1
                    policy_counts[policy] += 1
                    expected_steps += len(expected) - len(required_steps(method, slot, active_policy))
                for record in db.execute('SELECT * FROM scores ORDER BY method,group_id,task_index,seed,step'):
                    key = tuple(record[k] for k in ('method','group_id','task_index','seed'))
                    if active != key:
                        write_candidate()
                        active = key
                        trajectory = []
                    trajectory.append(record)
                    metric_rows += 1
                write_candidate()
                if seen_candidates != set(completed):
                    raise ValueError(f'Completion ledger/metrics mismatch in {path}')
    if any(p.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.pt','.npz'} for p in root.rglob('*') if p.is_file()):
        raise ValueError('Unexpected image/latent artifact in metrics output')
    os.replace(temporary,table)
    report = dict(complete=candidate_count==expected_candidates and metric_rows==expected_steps,
        expected_candidates=expected_candidates,completed_candidates=candidate_count,
        expected_metric_rows=expected_steps,metric_rows=metric_rows,
        table_rows=candidate_count,table_columns=len(COLUMNS),generated_images_saved=0,
        evaluation_policy_counts=policy_counts,active_evaluation_policy=active_policy,
        table=str(table),note='One row per candidate seed. All terminal five metrics. Original full trajectories are preserved; sparse-plan unrequested intermediate cells and BoN intermediate cells are intentionally blank.')
    temp_status = root/'status.json.tmp'
    temp_status.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    os.replace(temp_status,root/'status.json')
    print(json.dumps(report,indent=2),flush=True)
    if require_complete and not report['complete']:
        raise SystemExit(2)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--require-complete',action='store_true')
    args = parser.parse_args()
    export(args.output_root,args.require_complete)
