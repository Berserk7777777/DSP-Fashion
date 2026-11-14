"""Validate strict28 metric shards and atomically export one CSV row per seed."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fashion_psp.experiments.dualfashion_stream_schedule import POLICY, required_steps, seeds

METRICS=('cs','cis','lpips','compatibility','personal')
IDENTITY=('method','group_id','task_index','uid','oid','candidate_index','seed')
COLUMNS=(*IDENTITY,'evaluation_policy',*METRICS,*(f'{m}_s{s:02d}' for s in range(1,29) for m in ('compatibility','personal')))


def export(root,require_complete=False):
    root=Path(root)
    with closing(sqlite3.connect(f'file:{(root/"metrics_rank0.sqlite").as_posix()}?mode=ro',uri=True)) as db:
        protocol=json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
    if protocol['model']!='dualfashion' or protocol['actual_steps']!=28 or protocol['evaluation_policy']!=POLICY:
        raise ValueError('Not the strict28 DualFashion protocol')
    for name,expected in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen source changed: '+name)
    expected_candidates=protocol['task_count']*len(protocol['groups'])*sum(len(x) for x in protocol['slots'].values())
    expected_metrics=protocol['task_count']*len(protocol['groups'])*sum(
        len(required_steps(m,s)) for m,slots in protocol['slots'].items() for s in slots)
    count=metric_count=0
    table=root/'candidate_metrics.csv'
    temp=table.with_suffix('.csv.tmp')
    with temp.open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=COLUMNS)
        writer.writeheader()
        for rank in range(protocol['world_size']):
            path=root/f'metrics_rank{rank}.sqlite'
            if not path.exists():
                continue
            with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)) as db:
                db.row_factory=sqlite3.Row
                if json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])!=protocol:
                    raise ValueError('Mixed shard contracts')
                done={tuple(r[:4]):r[4] for r in db.execute('SELECT method,group_id,task_index,seed,metric_rows FROM completed')}
                seen=set()
                active=None
                trajectory=[]
                def write():
                    nonlocal count,metric_count
                    if not trajectory:
                        return
                    first=trajectory[0]
                    m,g,t,s,slot=(first[x] for x in ('method','group_id','task_index','seed','candidate_index'))
                    key=(m,g,t,s)
                    if (m not in protocol['methods'] or g not in protocol['groups'] or not 0<=t<protocol['task_count']
                            or t%protocol['world_size']!=rank or slot not in protocol['slots'][m]
                            or s!=seeds(t,g,m,[slot])[0]):
                        raise ValueError('Invalid seed/task/shard identity: '+str(key))
                    expected=list(required_steps(m,slot))
                    if [r['step'] for r in trajectory]!=expected or done.get(key)!=len(expected):
                        raise ValueError('Incomplete candidate: '+str(key))
                    result={k:first[k] for k in IDENTITY}
                    result['evaluation_policy']=POLICY
                    for r in trajectory:
                        if any(r[k]!=first[k] for k in IDENTITY):
                            raise ValueError('Inconsistent trajectory identity')
                        required=METRICS if r['step']==28 else ('compatibility','personal')
                        if any(r[k] is None or not math.isfinite(r[k]) for k in required):
                            raise ValueError('Missing/nonfinite required metric')
                        if r['step']!=28 and any(r[k] is not None for k in ('cs','cis','lpips')):
                            raise ValueError('Unexpected intermediate diagnostic')
                        for metric in ('compatibility','personal'):
                            result[f'{metric}_s{r["step"]:02d}']=r[metric]
                    result.update({m:trajectory[-1][m] for m in METRICS})
                    writer.writerow(result)
                    seen.add(key)
                    count+=1
                    metric_count+=len(trajectory)
                for record in db.execute('SELECT * FROM scores ORDER BY method,group_id,task_index,seed,step'):
                    key=tuple(record[k] for k in ('method','group_id','task_index','seed'))
                    if key!=active:
                        write()
                        trajectory=[]
                        active=key
                    trajectory.append(record)
                write()
                if seen!=set(done):
                    raise ValueError('Completion ledger mismatch')
    if any(p.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.pt','.npz') for p in root.rglob('*') if p.is_file()):
        raise ValueError('Unexpected generated images/latents in metric output')
    os.replace(temp,table)
    report=dict(model='dualfashion',complete=count==expected_candidates and metric_count==expected_metrics,
        expected_candidates=expected_candidates,completed_candidates=count,expected_metric_rows=expected_metrics,metric_rows=metric_count,
        table_rows=count,table_columns=len(COLUMNS),table=str(table),generated_images_saved=0,saved_latents=0,
        policy_replay_nodes=protocol['policy_replay_nodes'],allocation_release_requested=False)
    temporary=root/'status.json.tmp'
    temporary.write_text(json.dumps(report,indent=2)+'\n')
    os.replace(temporary,root/'status.json')
    print(json.dumps(report,indent=2),flush=True)
    if require_complete and not report['complete']:
        raise SystemExit(2)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--require-complete',action='store_true')
    a=p.parse_args()
    export(a.output_root,a.require_complete)
